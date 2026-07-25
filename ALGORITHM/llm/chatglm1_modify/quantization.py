"""
quantization.py - ChatGLM 量化工具

提供 Int4 / Int8 权重量化支持，用于减少显存占用。

改造说明:
    与官方 ChatGLM-6B 的 quantization.py 一致，无实质性改动。
    在 RLHF 训练中，量化不直接使用（因需要梯度更新），
    但保留以支持 LoRA + 4-bit 量化训练（QLoRA）。

核心组件:
    1. W8A16Linear: 自定义 autograd Function，8-bit 权重 + 16-bit 激活
       - 支持前向传播（weight decompression + matmul）
       - 支持反向传播（梯度计算）
    2. QuantizedLinear: 替换 nn.Linear 的量化线性层
       - 将 fp16 权重压缩为 int4/int8
       - 前向时动态解压缩进行 matmul
    3. quantize(): 遍历模型所有注意力层和 MLP 层的线性层替换为量化版

量化流程:
    compress_int4_weight: fp16 (n, m) → int4 (n, m/2) (CPU/CUDA 混合 kernel)
    extract_weight_to_half: int4/int8 → fp16 (使用 CUDA kernel 动态解压)
"""

from torch.nn import Linear
from torch.nn.parameter import Parameter

import bz2
import torch
import base64
import ctypes
from transformers.utils import logging

from typing import List
from functools import partial

logger = logging.get_logger(__name__)

try:
    # cpm_kernels: 基于 CUDA C 的高性能 kernel（由 THUDM 提供）
    from cpm_kernels.kernels.base import LazyKernelCModule, KernelFunction, round_up

    class Kernel:
        """CUDA Kernel 包装器：将 base64 编码的 PTX 代码编译为可调用函数"""
        def __init__(self, code: bytes, function_names: List[str]):
            self.code = code
            self._function_names = function_names
            self._cmodule = LazyKernelCModule(self.code)
            for name in self._function_names:
                setattr(self, name, KernelFunction(self._cmodule, name))

    # base64 + bz2 压缩的 CUDA PTX 代码（预编译，避免运行时编译）
    quantization_code = "$Qlpo..."  # (base64 + bz2 压缩的 CUDA kernel 代码)

    # 加载 CUDA kernel: 包含 5 个核函数
    kernels = Kernel(
        bz2.decompress(base64.b64decode(quantization_code)),
        [
            "int4WeightCompression",      # Int4 权重压缩
            "int4WeightExtractionFloat",   # Int4 解压为 float32
            "int4WeightExtractionHalf",    # Int4 解压为 float16
            "int8WeightExtractionFloat",   # Int8 解压为 float32
            "int8WeightExtractionHalf",    # Int8 解压为 float16
        ],
    )
except Exception as exception:
    kernels = None
    logger.warning("Failed to load cpm_kernels:" + str(exception))


class W8A16Linear(torch.autograd.Function):
    """
    8-bit 权重 + 16-bit 激活的线性层（自定义 autograd Function）。

    前向:
        1. 将 int4/int8 权重解压为 fp16
        2. 执行 matmul(input, weight^T)
    反向:
        1. 重新解压权重（因为前向时没有保存 fp16 权重）
        2. 计算 grad_input 和 grad_weight
    """

    @staticmethod
    def forward(ctx, inp: torch.Tensor, quant_w: torch.Tensor,
                scale_w: torch.Tensor, weight_bit_width):
        """
        前向传播: input · weight^T

        参数:
            inp: 激活值, shape=(batch, in_features)
            quant_w: 量化权重, shape=(out_features, in_features // (8/bit_width))
            scale_w: 缩放因子, shape=(out_features,)
            weight_bit_width: 量化位数（4 或 8）
        """
        ctx.inp_shape = inp.size()
        ctx.weight_bit_width = weight_bit_width
        out_features = quant_w.size(0)
        inp = inp.contiguous().view(-1, inp.size(-1))
        # 解压量化权重为 fp16
        weight = extract_weight_to_half(quant_w, scale_w, weight_bit_width)
        ctx.weight_shape = weight.size()
        output = inp.mm(weight.t())  # (batch, out_features)
        # 保存用于反向传播的中间变量
        ctx.save_for_backward(inp, quant_w, scale_w)
        return output.view(*(ctx.inp_shape[:-1] + (out_features,)))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """
        反向传播: 计算梯度
        """
        inp, quant_w, scale_w = ctx.saved_tensors
        # 重新解压权重
        weight = extract_weight_to_half(quant_w, scale_w, ctx.weight_bit_width)
        grad_output = grad_output.contiguous().view(-1, weight.size(0))
        grad_input = grad_output.mm(weight)           # (batch, in_features)
        grad_weight = grad_output.t().mm(inp)         # (out_features, in_features)
        return grad_input.view(ctx.inp_shape), grad_weight.view(ctx.weight_shape), None, None


def compress_int4_weight(weight: torch.Tensor):
    """
    将 fp16 权重压缩为 Int4 格式（基于 CUDA kernel）。

    Int4 压缩: (n, m) → (n, m/2) — 每两个 fp16 值打包为一个 int8
    """
    with torch.cuda.device(weight.device):
        n, m = weight.size(0), weight.size(1)
        assert m % 2 == 0
        m = m // 2
        out = torch.empty(n, m, dtype=torch.int8, device="cuda")
        stream = torch.cuda.current_stream()
        gridDim = (n, 1, 1)
        blockDim = (min(round_up(m, 32), 1024), 1, 1)
        kernels.int4WeightCompression(
            gridDim, blockDim, 0, stream,
            [ctypes.c_void_p(weight.data_ptr()), ctypes.c_void_p(out.data_ptr()),
             ctypes.c_int32(n), ctypes.c_int32(m)],
        )
        return out


def extract_weight_to_half(weight: torch.Tensor, scale_list: torch.Tensor,
                           source_bit_width: int):
    """
    将量化权重解压为 fp16（基于 CUDA kernel）。

    根据量化位数选择对应的解压 kernel:
        - Int8: 直接按比例缩放
        - Int4: 解压为 (n, m*2) 的 fp16 矩阵
    """
    if source_bit_width == 8:
        func = kernels.int8WeightExtractionHalf
    elif source_bit_width == 4:
        func = kernels.int4WeightExtractionHalf
    else:
        assert False, "Unsupported bit-width"

    with torch.cuda.device(weight.device):
        n, m = weight.size(0), weight.size(1)
        out = torch.empty(n, m * (8 // source_bit_width), dtype=torch.half, device="cuda")
        stream = torch.cuda.current_stream()
        gridDim = (n, 1, 1)
        blockDim = (min(round_up(m, 32), 1024), 1, 1)
        func(
            gridDim, blockDim, 0, stream,
            [ctypes.c_void_p(weight.data_ptr()), ctypes.c_void_p(scale_list.data_ptr()),
             ctypes.c_void_p(out.data_ptr()), ctypes.c_int32(n), ctypes.c_int32(m)],
        )
        return out


class QuantizedLinear(Linear):
    """
    量化线性层（替换 nn.Linear）。

    前向时动态解压权重执行 matmul，反向时自动计算梯度。
    weight 和 weight_scale 都是不可训练的 Parameter（requires_grad=False）。

    在 RLHF 训练中此层不直接使用（需要梯度时用原始 fp16 层），
    但在 QLoRA 微调场景中会用到（4-bit 量化 + LoRA adapter）。
    """

    def __init__(self, weight_bit_width: int, weight_tensor=None,
                 bias_tensor=None, empty_init=False, *args, **kwargs):
        super(QuantizedLinear, self).__init__(*args, **kwargs)
        self.weight_bit_width = weight_bit_width

        shape = self.weight.shape
        del self.weight

        if weight_tensor is None or empty_init:
            # 空初始化：创建空的量化权重存储
            self.weight = torch.empty(
                shape[0], shape[1] * weight_bit_width // 8,
                dtype=torch.int8, device=kwargs["device"]
            )
            self.weight_scale = torch.empty(
                shape[0], dtype=kwargs["dtype"], device=kwargs["device"]
            )
        else:
            # 从原始 fp16 权重进行量化
            self.weight_scale = (weight_tensor.abs().max(dim=-1).values /
                                 ((2 ** (weight_bit_width - 1)) - 1)).half()
            self.weight = torch.round(weight_tensor / self.weight_scale[:, None]).to(torch.int8)
            if weight_bit_width == 4:
                self.weight = compress_int4_weight(self.weight)

        self.weight = Parameter(self.weight.to(kwargs["device"]), requires_grad=False)
        self.weight_scale = Parameter(self.weight_scale.to(kwargs["device"]), requires_grad=False)
        if bias_tensor is not None:
            self.bias = Parameter(bias_tensor.to(kwargs["device"]), requires_grad=False)
        else:
            self.bias = None

    def forward(self, input):
        """前向: W8A16Linear autograd function"""
        output = W8A16Linear.apply(input, self.weight, self.weight_scale, self.weight_bit_width)
        if self.bias is not None:
            output = output + self.bias
        return output


def quantize(model, weight_bit_width, empty_init=False, **kwargs):
    """
    遍历模型所有线性层，替换为量化版（Int4/Int8）。

    替换范围:
        - SelfAttention.query_key_value   (QKV 投影)
        - SelfAttention.dense            (注意力输出投影)
        - MLP.dense_h_to_4h             (FFN 上投影)
        - MLP.dense_4h_to_h             (FFN 下投影)

    参数:
        model: ChatGLMModel 实例
        weight_bit_width: 量化位数（4 或 8）
        empty_init: 是否使用空初始化（不加载权重）

    返回值:
        model: 量化后的模型
    """
    for layer in model.layers:
        # 量化 SelfAttention 的 QKV 投影层
        layer.attention.query_key_value = QuantizedLinear(
            weight_bit_width=weight_bit_width,
            weight_tensor=layer.attention.query_key_value.weight.to(torch.cuda.current_device()),
            bias_tensor=layer.attention.query_key_value.bias,
            in_features=layer.attention.query_key_value.in_features,
            out_features=layer.attention.query_key_value.out_features,
            bias=True, dtype=torch.half,
            device=layer.attention.query_key_value.weight.device,
            empty_init=empty_init
        )
        # 量化 SelfAttention 的输出投影层
        layer.attention.dense = QuantizedLinear(
            weight_bit_width=weight_bit_width,
            weight_tensor=layer.attention.dense.weight.to(torch.cuda.current_device()),
            bias_tensor=layer.attention.dense.bias,
            in_features=layer.attention.dense.in_features,
            out_features=layer.attention.dense.out_features,
            bias=True, dtype=torch.half,
            device=layer.attention.dense.weight.device,
            empty_init=empty_init
        )
        # 量化 MLP 的上投影层
        layer.mlp.dense_h_to_4h = QuantizedLinear(
            weight_bit_width=weight_bit_width,
            weight_tensor=layer.mlp.dense_h_to_4h.weight.to(torch.cuda.current_device()),
            bias_tensor=layer.mlp.dense_h_to_4h.bias,
            in_features=layer.mlp.dense_h_to_4h.in_features,
            out_features=layer.mlp.dense_h_to_4h.out_features,
            bias=True, dtype=torch.half,
            device=layer.mlp.dense_h_to_4h.weight.device,
            empty_init=empty_init
        )
        # 量化 MLP 的下投影层
        layer.mlp.dense_4h_to_h = QuantizedLinear(
            weight_bit_width=weight_bit_width,
            weight_tensor=layer.mlp.dense_4h_to_h.weight.to(torch.cuda.current_device()),
            bias_tensor=layer.mlp.dense_4h_to_h.bias,
            in_features=layer.mlp.dense_4h_to_h.in_features,
            out_features=layer.mlp.dense_4h_to_h.out_features,
            bias=True, dtype=torch.half,
            device=layer.mlp.dense_4h_to_h.weight.device,
            empty_init=empty_init
        )
    return model
