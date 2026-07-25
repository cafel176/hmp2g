"""
bridge_llm.py - ChatGLM 模型桥接层

负责加载和管理 ChatGLM 模型，提供统一的接口供强化学习算法调用。
支持加载预训练模型和 LoRA 微调后的模型。

核心功能：
1. load_llm_model(): 加载 ChatGLM 模型，支持 Actor（完整模型）和 Critic（裁剪模型）两种模式
2. ChatGLMCritic: 基于裁剪版 ChatGLM 的价值网络，为每个 token 输出状态价值估计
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


def load_llm_model(full_head=True, tokenizer=True, device=None):
    """
    加载 ChatGLM 大语言模型，支持完整模型和裁剪模型两种模式。

    参数说明:
        full_head (bool): 
            - True: 加载完整的 ChatGLMForConditionalGeneration 模型（作为 Actor 策略网络）
                      此时冻结大部分层，仅 lm_head（输出头）和前2层 transformer 可训练
            - False: 加载裁剪的 ChatGLMModel 模型（作为 Critic 价值网络）
                     仅保留前 1/14 的 transformer 层以节省显存
        tokenizer (bool): 是否同时加载 tokenizer。Critic 模式下不需要 tokenizer 可设为 False
        device (str): 模型加载目标设备，如 'cuda:0', 'cuda:1' 等

    返回值:
        tuple: (model, tokenizer) — model 为 ChatGLM 模型实例，tokenizer 为对应的分词器（可能为 None）
    
    工作流程:
        1. 从 AlgorithmConfig 中获取模型路径
        2. 根据 full_head 标志选择导入完整模型或裁剪模型
        3. 使用 HuggingFace from_pretrained 加载预训练权重
        4. 转换为半精度 (float16) 以减少显存占用
        5. 根据模式设置可训练参数：
           - Actor 模式: 冻结全部层 → 仅解冻 lm_head + 前2层 transformer
           - Critic 模式: 仅保留 1/14 层，大幅减少参数量
        6. 将可训练参数列表保存到 model.training_para_list 供优化器使用
    """
    from .foundation import AlgorithmConfig

    # --- 步骤1: 根据 full_head 标志选择导入的模型类 ---
    if full_head:
        # Actor 模式: 使用完整的条件生成模型（含 lm_head 输出头）
        from .chatglm1_modify.modeling_chatglm import ChatGLMForConditionalGeneration as Model
    else:
        # Critic 模式: 使用不含 lm_head 的基础模型（仅 transformer 部分）
        from .chatglm1_modify.modeling_chatglm import ChatGLMModel as Model

    # --- 步骤2: 获取模型路径 ---
    path = AlgorithmConfig.model_path

    # --- 步骤3: 可选加载 tokenizer ---
    if tokenizer:
        # 使用 HuggingFace AutoTokenizer 加载与模型匹配的分词器
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    else:
        tokenizer = None

    # --- 步骤4: 加载预训练模型权重 ---
    model = Model.from_pretrained(path, trust_remote_code=True)
    # 转换为半精度 float16（仅适用于 GPU），可减少约 50% 显存
    model = model.half().to(device)

    # --- 步骤5: 根据模式设置可训练参数 ---
    if full_head:
        # ===== Actor 模式: 部分微调 =====
        # 只更新 lm_head（输出层）和浅层 transformer，其余层冻结
        # 这是 parameter-efficient fine-tuning 策略，减少过拟合风险
        training_para_list = []
        # 5.1 冻结全部参数
        model.requires_grad_(False)
        # 5.2 解冻 lm_head（语言模型输出头）—— 负责将隐状态映射到词表概率
        model.lm_head.requires_grad_(True)
        training_para_list.extend(list(model.lm_head.parameters()))
        # 5.3 解冻前 2 层 transformer（浅层编码语义，不改变深层知识）
        for i, layer in enumerate(model.transformer.layers):
            if i < 2:
                layer.requires_grad_(True)
                training_para_list.extend(list(layer.parameters()))
        # 5.4 将可训练参数列表保存到模型属性，供外部优化器使用
        model.training_para_list = training_para_list
    else:
        # ===== Critic 模式: 浅层裁剪 =====
        # 仅保留前 1/14 的 transformer 层，大幅减小模型尺寸
        # 因为 Critic 只需要提取特征来估计价值，不需要完整的生成能力
        layers_keep = len(model.layers) // 14
        model.layers = model.layers[:layers_keep]
        # 再次确保半精度并移动到目标设备
        model = model.half().cuda(device)

    return model, tokenizer


"""
ChatGLMCritic: 基于 ChatGLM 的价值网络

设计原理：
  - Critic（评论家）的词表最好和 Actor（策略）模型的词表一致，这样便于对每个生成的 token 进行打分。
    如果不一致会导致打分不对齐，因此选择使用相同的模型架构，但添加评分输出头。
  - 为减小 Critic 模型的大小，将 transformer 的层数大幅缩减（仅保留 1/14），
    这样可以直接继承原始 token embedding，无需额外的嵌入层。
  - 输出: 每个 token 位置的状态价值 V(s)，经 tanh 激活后映射到 [-1, 1] 区间。
"""
class ChatGLMCritic(nn.Module):
    def __init__(self, device) -> None:
        """
        初始化 ChatGLMCritic。

        参数:
            device (str): 模型运行设备，如 'cuda:0'

        工作流程:
            1. 调用 load_llm_model(full_head=False) 加载裁剪版 ChatGLM
            2. 在模型顶部添加一个线性层，将隐状态映射为标量价值
            3. 保存 dtype 和 device 供前向传播使用
        """
        super().__init__()
        from .bridge_llm import load_llm_model

        # 步骤1: 加载裁剪版 ChatGLM（仅保留 1/14 层）作为特征提取器
        # 注意这里导入自身模块的函数，形成桥接调用
        self.model, _ = load_llm_model(full_head=False, device=device)

        # 步骤2: 添加价值输出头 —— 将 ChatGLM 的隐状态映射到标量价值
        # hidden_size 是 ChatGLM 的隐层维度（如 4096）
        # 输出 1 个标量：该 token 位置的状态价值 V(s)
        self.output_linear = nn.Linear(
            self.model.hidden_size, 1,
            device=self.model.device,
            dtype=self.model.dtype
        )

        # 保存数据类型和设备信息
        self.dtype = self.model.dtype
        self.device = self.model.device

    def forward(self, **kwargs):
        """
        前向传播：计算每个 token 位置的状态价值。

        参数:
            **kwargs: 传递给 ChatGLM 的关键字参数，必须包含 input_ids

        工作流程:
            1. 通过裁剪版 ChatGLM 获取每个 token 的隐状态
            2. 通过线性层将隐状态映射为标量
            3. 使用 tanh 激活将价值约束到 [-1, 1] 区间
            4. 转置维度并去除最后一维，返回 shape 为 (batch, seq_len) 的价值序列

        返回值:
            torch.Tensor: shape = (batch_size, seq_len)，每个 token 位置的状态价值
        """
        # 步骤1: ChatGLM 前向传播，获取所有 token 的隐状态
        output = self.model(**kwargs)
        # output.last_hidden_state.shape = (batch, seq_len, hidden_size)

        # 步骤2: 线性层 + tanh 激活，得到每个 token 的价值
        # 线性层: (batch, seq_len, hidden_size) → (batch, seq_len, 1)
        # tanh: 将价值约束到 [-1, 1] 区间，增加训练稳定性
        values = torch.tanh(self.output_linear(output.last_hidden_state))

        # 步骤3: 维度调整
        # transpose(0,1): (batch, seq_len, 1) → (seq_len, batch, 1)
        # squeeze(-1): (seq_len, batch, 1) → (seq_len, batch)
        # 返回 shape = (seq_len, batch)，即 (时间步, 批次) 格式
        return values.transpose(0, 1).squeeze(-1)
