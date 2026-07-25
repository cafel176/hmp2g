"""
dataset.py - LLM 微调数据集

实现动态 SFT 数据集，支持从 JSON 文件加载训练数据。

核心功能:
    1. DynamicSFTDataset: 基础的 SFT 数据集类
    2. SFTDataset: 与 DynamicSFTDataset 相同（功能冗余，保留兼容性）
    3. ChatGLM2SFTDataset: ChatGLM2 格式的 SFT 数据集

数据格式:
    每条数据为 JSONL 的一行，格式为:
        {
            "conversation": [
                {"human": "问题1", "assistant": "回答1"},
                {"human": "问题2", "assistant": "回答2"},
                ...
            ]
        }

    模型输入格式:
        <s>input1</s>target1</s>input2</s>target2</s>...
    
    target_mask:
        - input 部分设为 0（不计算 loss）
        - target 部分设为 1（计算 loss）
"""

import json
from loguru import logger
from torch.utils.data import Dataset


class DynamicSFTDataset(Dataset):
    """
    动态 SFT 训练数据集。

    从 JSONL 文件动态加载多轮对话数据，构造为模型输入格式。
    "动态" 意指在 __getitem__ 时实时构建输入序列。
    """

    def __init__(self, file, tokenizer, max_seq_length):
        """
        初始化数据集。

        参数:
            file (str): JSONL 数据文件路径
            tokenizer: HuggingFace tokenizer
            max_seq_length (int): 最大序列长度（超出截断）
        """
        # 保存配置
        self.tokenizer = tokenizer
        self.bos_token_id = tokenizer.bos_token_id   # 序列开始 token
        self.eos_token_id = tokenizer.eos_token_id   # 序列结束 token
        self.max_seq_length = max_seq_length

        # 从 JSONL 文件加载数据
        logger.info('Loading data: {}'.format(file))
        with open(file, 'r', encoding='utf8') as f:
            data_list = f.readlines()
        logger.info("there are {} data in dataset".format(len(data_list)))
        self.data_list = data_list

    def __len__(self):
        """返回数据集大小"""
        return len(self.data_list)

    def __getitem__(self, index):
        """
        获取一条训练数据，动态构建输入序列和 target_mask。

        工作流程:
            1. 解析 JSON，提取多轮对话
            2. 将每轮对话的 human 和 assistant 语句分别编码
            3. 构造输入序列: <s>input1</s>target1</s>input2</s>target2</s>
            4. 构造 target_mask: input=0, target=1
            5. 截断到最大长度

        返回值:
            dict: 包含 input_ids, attention_mask, target_mask
        """
        # 步骤1: 解析 JSON 对话数据
        data = self.data_list[index]
        data = json.loads(data)
        conversation = data['conversation']

        # 步骤2: 收集所有的 human 和 assistant 语句
        utterances = []
        for x in conversation:
            utterances.append(x['human'])
            utterances.append(x['assistant'])

        # 步骤3: 将各语句 tokenize（不加特殊token）
        utterances_ids = self.tokenizer(utterances, add_special_tokens=False).input_ids

        # 步骤4: 构造输入序列（<s>+input1+</s>+target1+</s>+input2+</s>+target2+</s>）
        input_ids = [self.bos_token_id]   # 序列开始 token
        target_mask = [0]                 # bos_token 不计算 loss

        for i, utterances_id in enumerate(utterances_ids):
            # 添加语句 + 结束符 eos_token
            input_ids += (utterances_id + [self.eos_token_id])
            if i % 2 == 0:
                # human 语句（input 部分，不计算 loss）
                target_mask += [0] * (len(utterances_id) + 1)
            else:
                # assistant 语句（target 部分，计算 loss）
                target_mask += [1] * (len(utterances_id) + 1)

        # 步骤5: 验证序列长度一致性
        assert len(input_ids) == len(target_mask)

        # 步骤6: 截断到最大序列长度
        input_ids = input_ids[:self.max_seq_length]
        target_mask = target_mask[:self.max_seq_length]
        attention_mask = [1] * len(input_ids)  # 全部有效（padding 在 collator 中处理）

        # 步骤7: 验证各数组长度一致
        assert len(input_ids) == len(target_mask) == len(attention_mask)

        # 步骤8: 返回 dict（后续由 SFTDataCollator 进行 padding 和 batch）
        inputs = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'target_mask': target_mask
        }
        return inputs


class SFTDataset(Dataset):
    """
    与 DynamicSFTDataset 功能相同的 SFT 数据集类。

    （保留兼容性，功能与 DynamicSFTDataset 完全一致）
    """

    def __init__(self, file, tokenizer, max_seq_length):
        self.tokenizer = tokenizer
        self.bos_token_id = tokenizer.bos_token_id
        self.eos_token_id = tokenizer.eos_token_id
        self.max_seq_length = max_seq_length
        logger.info('Loading data: {}'.format(file))
        with open(file, 'r', encoding='utf8') as f:
            data_list = f.readlines()
        logger.info("there are {} data in dataset".format(len(data_list)))
        self.data_list = data_list

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        """同 DynamicSFTDataset.__getitem__"""
        # 步骤1: 解析 JSON
        data = self.data_list[index]
        data = json.loads(data)
        conversation = data['conversation']

        # 步骤2: 收集语句
        utterances = []
        for x in conversation:
            utterances.append(x['human'])
            utterances.append(x['assistant'])
        utterances_ids = self.tokenizer(utterances, add_special_tokens=False).input_ids

        # 步骤3: 构造输入序列
        input_ids = [self.bos_token_id]
        target_mask = [0]
        for i, utterances_id in enumerate(utterances_ids):
            input_ids += (utterances_id + [self.eos_token_id])
            if i % 2 == 0:
                target_mask += [0] * (len(utterances_id) + 1)
            else:
                target_mask += [1] * (len(utterances_id) + 1)

        # 步骤4: 截断
        assert len(input_ids) == len(target_mask)
        input_ids = input_ids[:self.max_seq_length]
        target_mask = target_mask[:self.max_seq_length]
        attention_mask = [1] * len(input_ids)
        assert len(input_ids) == len(target_mask) == len(attention_mask)

        inputs = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'target_mask': target_mask
        }
        return inputs


class ChatGLM2SFTDataset(SFTDataset):
    """
    ChatGLM2 格式的 SFT 数据集。

    与 SFTDataset 的不同点:
        - 使用 ChatGLM2 的对话模板格式
        - 格式: [Round 1]\n\n问：{input1}\n\n答：{target1}</s>...
        - human 语句不需要添加 eos_token（因为在 template 中已经包含）
    """

    def __getitem__(self, index):
        """
        获取一条 ChatGLM2 格式的训练数据。

        工作流程:
            1. 解析 JSON 对话数据
            2. 使用 ChatGLM2 模板格式化: [Round N]\n\n问：{q}\n\n答：{a}
            3. 仅 target（assistant）部分后添加 eos_token
            4. 构造 target_mask: input=0, target=1

        返回值:
            dict: 包含 input_ids, attention_mask, target_mask
        """
        # 步骤1: 解析 JSON
        data = self.data_list[index]
        data = json.loads(data)
        conversation = data['conversation']

        # 步骤2: ChatGLM2 对话模板格式
        input_format = '[Round {}]\n\n问：{}\n\n答：'
        target_format = '{}'

        # 步骤3: 按模板格式化各轮对话
        utterances = []
        for i, x in enumerate(conversation):
            human = input_format.format(i + 1, x['human'])
            assistant = target_format.format(x['assistant'])
            utterances += ([human, assistant])

        # 步骤4: tokenize（不加特殊token）
        utterances_ids = self.tokenizer(utterances, add_special_tokens=False).input_ids

        # 步骤5: 构造输入序列
        # 格式: [Round 1]\n\n问：{input1}\n\n答：{target1}</s>...
        # 注意: human 部分不需要 eos_token（模板已处理）
        #       assistant 部分后需要 eos_token（表示回复结束）
        input_ids = []
        target_mask = []
        for i, utterances_id in enumerate(utterances_ids):
            input_ids += utterances_id
            if i % 2 == 0:
                # human 输入（不计算 loss）
                target_mask += [0] * (len(utterances_id))
            else:
                # assistant 回答 + eos_token（计算 loss）
                input_ids += [self.eos_token_id]
                target_mask += [1] * (len(utterances_id) + 1)

        # 步骤6: 验证 + 截断
        assert len(input_ids) == len(target_mask)
        input_ids = input_ids[:self.max_seq_length]
        target_mask = target_mask[:self.max_seq_length]
        attention_mask = [1] * len(input_ids)
        assert len(input_ids) == len(target_mask) == len(attention_mask)

        inputs = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'target_mask': target_mask
        }
        return inputs
