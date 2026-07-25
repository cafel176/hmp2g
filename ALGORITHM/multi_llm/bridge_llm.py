"""
bridge_llm.py - 多 LLM 模型桥接层

负责加载和管理多个大语言模型实例（主模型、高温模型、奖励模型），
支持 LoRA (Low-Rank Adaptation) 微调加载。

核心功能:
    1. load_static_model(): 加载冻结的 ChatGLM 模型（供高温采样/参考）
    2. load_trainable_model(): 加载可训练的 ChatGLM 模型（适用于 LoRA 微调）
    3. load_trainable_headless_model(): 加载裁剪版 ChatGLM（供 Critic 使用）
    4. ChatGLMCritic: 基于裁剪版 ChatGLM 的价值网络

设计思路:
    - Actor 模型可训练，使用 LoRA 减少显存占用
    - Launcher（高温）模型完全冻结，用于多样化问题生成
    - Critic 模型裁剪 transformer 层数以节省显存
"""

import sys
import torch
import json
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
import random
from collections import defaultdict
import numpy as np
from config import GlobalConfig
from torch import nn
from peft import get_peft_config, get_peft_model, LoraConfig, TaskType


def load_static_model(device=None):
    """
    加载冻结的 ChatGLM 模型（不可训练）。

    用于 Launcher LLM（高温生成问题）或 Reference 模型。
    模型全部参数冻结，不参与梯度更新。

    参数:
        device (str, optional): 模型目标设备，如 'cuda:0'

    返回值:
        tuple: (model, tokenizer)
            - model: 冻结的 ChatGLMForConditionalGeneration 实例
            - tokenizer: 对应的 HuggingFace tokenizer
    """
    # 步骤1: 从 AlgorithmConfig 获取模型路径
    from .foundation import AlgorithmConfig
    path = AlgorithmConfig.model_path

    # 步骤2: 导入完整的 ChatGLM 条件生成模型（含 lm_head）
    from .chatglm1_modify.modeling_chatglm import ChatGLMForConditionalGeneration as Model

    # 步骤3: 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)

    # 步骤4: 加载预训练模型
    model = Model.from_pretrained(path, trust_remote_code=True)

    # 步骤5: 转换为半精度 float16（减少显存占用约50%）
    model = model.half().to(device)

    # 步骤6: 标记无可训练参数（完全冻结）
    model.training_para_list = None

    return model, tokenizer


def load_trainable_model(device=None):
    """
    加载可训练的 ChatGLM 模型（支持 LoRA 微调）。

    加载预训练权重后，加载已有的 LoRA adapter 权重，
    并通过 PeftModel 保持 LoRA 参数可训练。

    参数:
        device (str, optional): 模型目标设备，如 'cuda:1'

    返回值:
        tuple: (model, tokenizer)
            - model: 加载 LoRA adapter 后的 PeftModel（仅 adapter 层可训练）
            - tokenizer: 对应的 HuggingFace tokenizer
    """
    # 步骤1: 获取模型路径
    from .foundation import AlgorithmConfig
    path = AlgorithmConfig.model_path

    # 步骤2: 导入完整模型类
    from .chatglm1_modify.modeling_chatglm import ChatGLMForConditionalGeneration as Model
    from peft import get_peft_config, get_peft_model, LoraConfig, PeftModel

    # 步骤3: 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)

    # 步骤4: 加载预训练基础模型
    model = Model.from_pretrained(path, trust_remote_code=True)
    model = model.half().to(device)

    # 步骤5: 冻结全部基础模型参数
    model.requires_grad_(False)

    # 步骤6: 加载之前训练好的 LoRA adapter 权重
    # 如果 adapter 不存在，此步骤会报错，需要在首次训练时改为新创建 LoRA
    lora_path = 'RESULT/llm_trainer_critical/llm_model/saved'
    model = PeftModel.from_pretrained(model, lora_path, is_trainable=True)

    # 可选方案（注释掉的代码）：从头创建新的 LoRA 配置
    # lora_config = LoraConfig(
    #     r=16,               # LoRA 秩（rank）: 低秩矩阵的维度
    #     lora_alpha=32,      # LoRA 缩放参数
    #     lora_dropout=0.05,  # Dropout 率
    #     bias="none",
    #     task_type="CAUSAL_LM",
    # )
    # model = get_peft_model(model, lora_config)

    # 步骤7: 打印可训练参数统计
    model.print_trainable_parameters()

    # 步骤8: 收集所有可训练参数（仅 LoRA adapter 的参数）
    training_para_list = []
    for _, param in model.named_parameters():
        if param.requires_grad:
            training_para_list.append(param)

    # 步骤9: 将可训练参数列表保存到模型属性，供优化器使用
    model.training_para_list = training_para_list

    return model, tokenizer


def load_trainable_headless_model(device=None):
    """
    加载裁剪版 ChatGLM 模型（不含 lm_head，轻量级）。

    用于构建 ChatGLMCritic 价值网络。由于 Critic 只需要提取
    特征来估计价值，不需要完整的生成能力，因此将 transformer
    层数缩减为原始模型的 1/14，大幅减少参数量。

    参数:
        device (str, optional): 模型目标设备

    返回值:
        tuple: (model, tokenizer)
            - model: 裁剪后的 ChatGLMModel（仅含 1/14 的 transformer 层）
            - tokenizer: 对应的 HuggingFace tokenizer
    """
    from .foundation import AlgorithmConfig
    path = AlgorithmConfig.model_path

    # 导入不含 lm_head 的基础 ChatGLM 模型
    from .chatglm1_modify.modeling_chatglm import ChatGLMModel as Model

    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)

    model = Model.from_pretrained(path, trust_remote_code=True)

    # 转换为半精度
    model = model.half().to(device)

    # 裁剪 transformer 层：仅保留 1/14
    layers_keep = len(model.layers) // 14
    model.layers = model.layers[:layers_keep]

    # 再次确认半精度并移到目标设备
    model = model.half().cuda(device)

    # 无可训练参数（Critic 的新增线性层在外部定义）
    model.training_para_list = None

    return model, tokenizer


"""
ChatGLMCritic: 基于裁剪版 ChatGLM 的价值网络

设计原理:
    Critic 的词表最好和 Actor 模型的词表一致，便于对每个生成的 token 进行打分。
    不一致的词表会导致打分不对齐。因此选择使用相同的模型架构但加评分输出头。
    为减小模型大小，把 transformer 层数缩减（1/14），直接继承原始 token embedding。

    输出: 每个 token 位置的状态价值 V(s)，经 tanh 激活后映射到 [-1, 1] 区间。
"""
class ChatGLMCritic(nn.Module):
    def __init__(self, device) -> None:
        """
        初始化 ChatGLMCritic 价值网络。

        参数:
            device (str): 模型运行设备

        工作流程:
            1. 调用 load_trainable_headless_model 加载裁剪版 ChatGLM
            2. 在模型顶部添加线性层（hidden_size → 1）输出标量价值
            3. 保存 dtype 和 device 供前向传播使用
        """
        super().__init__()
        # 步骤1: 加载裁剪版 ChatGLM 作为特征提取器
        self.model, _ = load_trainable_headless_model(device=device)

        # 步骤2: 添加价值输出头，将隐状态映射到标量价值
        self.output_linear = nn.Linear(
            self.model.hidden_size, 1,
            device=self.model.device,
            dtype=self.model.dtype
        )

        # 步骤3: 保存数据类型和设备信息
        self.dtype = self.model.dtype
        self.device = self.model.device

    def forward(self, **kwargs):
        """
        前向传播：计算每个 token 位置的状态价值。

        参数:
            **kwargs: 包含 input_ids 等输入参数

        工作流程:
            1. ChatGLM 前向传播获取各 token 的隐状态
            2. 线性层 + tanh 将隐状态映射到 [-1, 1] 区间
            3. 维度转置 → squeeze → (seq_len, batch)

        返回值:
            torch.Tensor: shape=(seq_len, batch)，每个 token 的状态价值
        """
        # 步骤1: 裁剪版 ChatGLM 提取特征
        output = self.model(**kwargs)

        # 步骤2: 线性映射 + tanh 激活得到价值
        # output.last_hidden_state: (batch, seq_len, hidden_size)
        # self.output_linear: (batch, seq_len, 1)
        # torch.tanh: 约束到 [-1, 1]
        values = torch.tanh(self.output_linear(output.last_hidden_state))

        # 步骤3: 维度调整 → (seq_len, batch) 兼容后续 GAE 计算
        return values.transpose(0, 1).squeeze(-1)
