"""
collator.py - LLM 微调数据整理器

实现 SFT (Supervised Fine-Tuning) 的数据整理和批处理。
负责将 Dataset 返回的单个样本整理为 batch（自动 padding 和截断）。

核心功能:
    - 找出 batch 中所有样本的最大长度
    - 将短序列右侧 padding 到该最大长度（使用 pad_token_id）
    - 对超过 max_seq_length 的序列进行截断
    - 将 list 转换为 tensor，返回最终的模型输入
"""

from typing import Any, Dict, List
import torch


class SFTDataCollator(object):
    """
    SFT 数据整理器。

    将 DynamicSFTDataset 输出的多个样本（dict 列表）整理为
    一个 batch（包含 input_ids, attention_mask, target_mask 的 tensor），
    并对短序列进行 padding，对长序列进行截断。
    """

    def __init__(self, tokenizer, max_seq_length):
        """
        初始化数据整理器。

        参数:
            tokenizer: HuggingFace tokenizer（用于获取 pad_token_id）
            max_seq_length (int): 最大序列长度阈值
        """
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        将样本列表整理为一个 batch。

        工作流程:
            1. 找出 batch 中各样本的最大长度（不超过 max_seq_length）
            2. 对每个样本进行:
               a. 右侧 padding 到 batch 最大长度
               b. 截断到 max_seq_length
            3. 将所有样本堆叠为 tensor
            4. 返回包含 input_ids, attention_mask, target_mask 的 dict

        参数:
            batch (list of dict): 从 Dataset 中采样的一批样本

        返回值:
            dict: 包含以下键
                - input_ids: torch.LongTensor, shape=(batch_size, max_len)
                - attention_mask: torch.LongTensor, shape=(batch_size, max_len)
                - target_mask: torch.LongTensor, shape=(batch_size, max_len)
        """
        # 步骤1: 找出 batch 中各样本的长度
        lengths = [len(x['input_ids']) for x in batch]

        # 步骤2: 计算 batch 使用的最大长度
        # 取 batch 中的最大长度，但不超过全局最大序列长度
        batch_max_len = min(max(lengths), self.max_seq_length)

        # 步骤3: 初始化批处理容器
        input_ids_batch, attention_mask_batch, target_mask_batch = [], [], []

        # 步骤4: 逐个样本进行 padding 和截断
        for x in batch:
            # 4.1 取出样本的各个字段
            input_ids = x['input_ids']
            attention_mask = x['attention_mask']
            target_mask = x['target_mask']

            # 4.2 计算需要 padding 的长度
            padding_len = batch_max_len - len(input_ids)

            # 4.3 右侧 padding（短序列在右侧补充 pad token）
            #     attention_mask: padding 部分设为 0
            #     target_mask: padding 部分设为 0（不计算 loss）
            input_ids = input_ids + [self.pad_token_id] * padding_len
            attention_mask = attention_mask + [0] * padding_len
            target_mask = target_mask + [0] * padding_len

            # 4.4 截断到全局最大序列长度
            input_ids = input_ids[:self.max_seq_length]
            attention_mask = attention_mask[:self.max_seq_length]
            target_mask = target_mask[:self.max_seq_length]

            # 4.5 收集到 batch 容器
            input_ids_batch.append(input_ids)
            attention_mask_batch.append(attention_mask)
            target_mask_batch.append(target_mask)

        # 步骤5: 将 list 转换为 tensor
        input_ids_batch = torch.tensor(input_ids_batch, dtype=torch.long)
        attention_mask_batch = torch.tensor(attention_mask_batch, dtype=torch.long)
        target_mask_batch = torch.tensor(target_mask_batch, dtype=torch.long)

        # 步骤6: 构建最终的模型输入 dict
        inputs = {
            'input_ids': input_ids_batch,
            'attention_mask': attention_mask_batch,
            'target_mask': target_mask_batch
        }
        return inputs
