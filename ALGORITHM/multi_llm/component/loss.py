"""
loss.py - LLM 微调损失函数

实现目标语言模型损失（TargetLMLoss），只计算 target 部分的损失。

核心功能:
    对于 SFT 微调，模型应只学习 assistant 回复的模式。
    通过 target_mask 标识出回复部分的位置，只计算这些位置的交叉熵损失。
    对于 input（human 提问）部分，损失被忽略（ignore_index 机制）。

设计思路:
    数据集中的 target_mask:
        - 0: 表示 input 部分（如 human 的问题、系统提示词）
          → loss 不计算这些位置
        - 1: 表示 target 部分（如 assistant 的回答）
          → loss 只计算这些位置
"""

import torch
import torch.nn as nn


class Loss(object):
    """
    所有 loss 类的父类。

    定义了 loss 计算的标准接口:
        __call__(model, inputs, training_args, return_outputs=False)

    参数说明:
        model: 模型实例
        inputs: 模型输入 dict（含 input_ids, attention_mask, target_mask）
        training_args: 训练配置参数
        return_outputs: 是否返回模型输出（train=True, eval/predict=False）
    """

    def __call__(self, model, inputs, training_args, return_outputs=False):
        """
        计算 loss。

        HuggingFace Trainer 源码约定：
            - return_outputs=True: train 时调用，返回 (loss, outputs)
            - return_outputs=False: eval/predict 时调用，仅返回 loss

        参数:
            model: 模型
            inputs: 模型输入，dict
            training_args: 训练配置参数
            return_outputs: 是否返回模型的输出

        返回:
            loss 或 (loss, outputs)
        """
        raise NotImplementedError("Subclasses must implement this method.")


class TargetLMLoss(Loss):
    """
    目标语言模型损失（只计算 target 部分的交叉熵）。

    Loss 计算公式:
        loss = CrossEntropyLoss(
            shift_logits[:-1],              # 预测的 logits（右移对齐）
            shift_labels[1:]                # 实际 token（右移对齐）
        )
        其中 shift_labels 中 target_mask=0 的位置被设为 ignore_index（-100），
        PyTorch 的 CrossEntropyLoss 会自动忽略这些位置。
    """

    def __init__(self, ignore_index):
        """
        初始化 TargetLMLoss。

        参数:
            ignore_index (int): 被忽略的标签值
                - 通常为 -100 或 pad_token_id
                - CrossEntropyLoss 不会计算 ignore_index 位置的梯度
        """
        super().__init__()
        self.ignore_index = ignore_index
        # 初始化交叉熵损失函数（设置 ignore_index）
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def __call__(self, model, inputs, training_args, return_outputs=False):
        """
        计算 target 部分的交叉熵损失。

        工作流程:
            1. 从 inputs 中提取 input_ids, attention_mask, target_mask
            2. 模型前馈预测，得到 logits
            3. 将 labels 中不属于 target 的部分设为 ignore_index
            4. 对齐 logits 和 labels（shift: logits[:-1] vs labels[1:]）
            5. 展平并计算交叉熵损失

        参数:
            model: 模型实例
            inputs: 模型输入 dict
                - input_ids: token IDs, shape=(batch, seq_len)
                - attention_mask: 注意力掩码, shape=(batch, seq_len)
                - target_mask: 目标掩码, shape=(batch, seq_len)
                  1=计算loss, 0=忽略
            training_args: 训练配置参数
            return_outputs: 是否返回模型输出

        返回值:
            loss (torch.Tensor): 标量损失值
            若 return_outputs=True，返回 (loss, outputs) 二元组
        """
        # 步骤1: 提取输入数据
        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']
        target_mask = inputs['target_mask']

        # 步骤2: 模型前馈预测
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        # 从 outputs 中提取 logits
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs[0]

        # 步骤3: 设置 labels —— 只有 target 部分参与 loss 计算
        # 对于 target_mask=0 的位置（input 部分），设为 ignore_index
        # 对于 target_mask=1 的位置（target 部分），设为 input_ids
        labels = torch.where(target_mask == 1, input_ids, self.ignore_index)

        # 步骤4: 对齐 logits 和 labels
        # 自回归语言模型：logits[t] 预测 token[t+1]
        # 因此预测(shift_logits) = logits[:-1], 标签(shift_labels) = labels[1:]
        shift_logits = logits[..., :-1, :].contiguous()   # (batch, seq_len-1, vocab)
        shift_labels = labels[..., 1:].contiguous()        # (batch, seq_len-1)

        # 步骤5: 展平并计算交叉熵损失
        # shift_logits: (batch*(seq_len-1), vocab)
        # shift_labels: (batch*(seq_len-1),)
        # CrossEntropyLoss 会自动忽略 ignore_index 位置的贡献
        loss = self.loss_fn(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )

        # 步骤6: 根据 return_outputs 决定返回格式
        return (loss, outputs) if return_outputs else loss
