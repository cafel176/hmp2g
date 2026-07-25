"""
temp.py - ChatGLM RLHF 辅助工具集

提供 ChatGLM 的 RLHF (Reinforcement Learning from Human Feedback) 训练所需的
各类辅助函数和模型：

核心功能模块:
    1. RewardBySimilarity: 基于 BERT 语义相似度的奖励模型
       - 使用余弦相似度 + Jaccard 系数比较生成文本与好/坏答案
       - 输出终末稀疏奖励（单个标量）
    
    2. Token 处理工具:
       - tokenize_qa(): 将 Q&A 对格式化为 ChatGLM 的对话模板
       - sample_good_QA_from_turns(): 从回合中采样好回答
    
    3. 概率计算:
       - get_log_prob(): 从生成结果中提取 log_probs
       - get_log_probs_with_input_ids(): 自回归计算 token 的 log_probs
    
    4. GAE 优势计算:
       - gae_vectorize(): 向量化实现的广义优势估计
       - get_decay_up_matrix_T(): 生成 GAE 衰减矩阵

设计原理:
    - Critic、Reward 模型均以 ChatGLM/BERT 为基座，保持与 Actor 一致的词表
    - 避免因词表不一致导致的打分不对齐问题
"""

"""
RLHF 各组件设计说明:
    - ChatGLMCritic: 以裁剪版 ChatGLM 为基座的价值网络
    - Action model (Actor): ChatGLM 本身（故此处不重复定义）
    - Reward model (RewardBySimilarity): 基于 BERT 的语义相似度

    核心设计思路:
        不需要把生成的 token ids 转成文字再转到目标 ids，所以直接用 ChatGLM 
        做基模型。只需要取最后的 token 算出对整句生成的奖励分数。
"""

import torch
from .chatglm1_modify.modeling_chatglm import ChatGLMModel
from torch import nn
from transformers import BertTokenizer, BertModel
import numpy as np
from functools import partial


# ============================================================
# 辅助函数: Mean Pooling
# ============================================================
def mean_pooling(model_output, attention_mask):
    """
    对 BERT 输出的 token 嵌入进行均值池化，得到句子级别的嵌入向量。

    均值池化将句子中所有 token 的嵌入向量按注意力掩码加权平均：
        sentence_embedding = sum(token_embeddings * mask) / sum(mask)

    参数:
        model_output: BERT 模型输出，包含 last_hidden_state
                      shape = (batch_size, seq_len, hidden_dim)
        attention_mask: 注意力掩码（1=有效token, 0=padding）
                        shape = (batch_size, seq_len)

    返回值:
        torch.Tensor: 句子级嵌入向量，shape = (batch_size, hidden_dim)
    """
    # 获取所有 token 的嵌入向量
    # model_output[0] 即 last_hidden_state（第一个输出）
    token_embeddings = model_output[0]

    # 将 attention_mask 扩展为与 token_embeddings 相同维度
    # unsqueeze(-1): (batch, seq_len) → (batch, seq_len, 1)
    # expand: (batch, seq_len, 1) → (batch, seq_len, hidden_dim)
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()

    # 加权求和: 对每个序列的有效 token 嵌入求和
    # 然后除以有效 token 数量（取平均，得到句子级嵌入）
    return torch.sum(token_embeddings * input_mask_expanded, 1) / \
           torch.clamp(input_mask_expanded.sum(1), min=1e-9)


def jaccard(s1, s2):
    """
    计算两个字符串的 Jaccard 相似度（基于字符集合）。

    Jaccard(A, B) = |A ∩ B| / |A ∪ B|
    
    衡量两个字符串在字符层面上的重合程度。
    注意: 可能有字符串重合但语义不一致的问题，可以采用多阶 Jaccard 改进。

    参数:
        s1 (str): 第一个字符串
        s2 (str): 第二个字符串

    返回值:
        float: [0, 1] 之间的相似度值
    """
    assert len(s1) + len(s2) > 0
    s1 = set(s1)
    s2 = set(s2)
    s_or = s1 | s2       # 并集: 所有出现的字符
    s_and = s1 & s2      # 交集: 共同出现的字符
    jaccard_distance = len(s_and) / len(s_or)
    return jaccard_distance


# ============================================================
# 奖励模型: 基于语义相似度的 Reward 模型
# ============================================================
class RewardBySimilarity(nn.Module):
    """
    基于 BERT 语义相似度的奖励模型，具有通用性和易学习性。

    核心思路:
        将 Actor 生成的文本与数据集中的 good_answers 和 bad_answers 
        进行语义相似度比较，综合余弦相似度和 Jaccard 系数得出奖励分数。
        
        如果生成文本与好答案更相似 → 正奖励
        如果生成文本与坏答案更相似 → 负奖励

    基座模型: shibing624/text2vec-base-chinese (基于 BERT 的中文语义嵌入模型)
    """

    def __init__(self, device="cpu") -> None:
        """
        初始化奖励模型。

        参数:
            device (str): 模型运行设备，如 'cuda:0', 'cpu'
        """
        super().__init__()
        # 加载中文 BERT 语义嵌入模型（从 HuggingFace Hub）
        # text2vec-base-chinese 是针对中文优化的句子嵌入模型
        # BERT 比 GPT 具有更好的下文关联能力，适合做文本相似度比较
        tokenizer = BertTokenizer.from_pretrained('shibing624/text2vec-base-chinese')
        model = BertModel.from_pretrained('shibing624/text2vec-base-chinese')
        model.eval()  # 奖励模型不参与训练，保持冻结状态
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device

    def forward(self, gen_texts_batch, good_answers_batch, bad_answers_batch,
                weight_for_cos_and_jaccard=[0.5, 0.5]):
        """
        计算 batch 中每个生成文本的奖励分数。

        参数:
            gen_texts_batch (list): batch 的生成文本列表
            good_answers_batch (list): 好答案列表，每个元素是一个 list of str
            bad_answers_batch (list): 坏答案列表，每个元素是一个 list of str
            weight_for_cos_and_jaccard (list): 余弦相似度和 Jaccard 系数的权重
                                               [weight_cos, weight_jaccard]

        返回值:
            torch.Tensor: 奖励分数，shape = (batch_size,)
        """
        reward_batch = []
        # 逐个处理 batch 中的每个样本
        for gen_texts, good_answers, bad_answers in zip(
            gen_texts_batch, good_answers_batch, bad_answers_batch
        ):
            reward = self.forward_(
                gen_texts, good_answers, bad_answers, weight_for_cos_and_jaccard
            )
            reward_batch.append(reward)
        return torch.stack(reward_batch)

    def forward_(self, gen_texts, good_answers, bad_answers, weight_for_cos_and_jaccard):
        """
        计算单个生成文本的奖励分数（核心逻辑）。

        工作流程:
            1. 将生成文本和参考答案（好/坏）一起进行 tokenization
            2. 通过 BERT 获取所有句子的语义嵌入向量
            3. 对每个生成文本:
               a. 计算与每个参考答案的余弦相似度
               b. 计算与每个参考答案的 Jaccard 系数
               c. 综合相似度 = w_cos * cos_sim + w_jaccard * jaccard
               d. 找到最相似的参考答案
               e. 奖励 = 相似度 × 方向（好答案=+1, 坏答案=-1）

        参数:
            gen_texts (str): Actor 生成的文本
            good_answers (list): 好答案列表
            bad_answers (list): 坏答案列表
            weight_for_cos_and_jaccard (list): 余弦/Jaccard 权重

        返回值:
            torch.Tensor: 标量奖励值
        """
        # ---------- 步骤1: 构建句子列表 ----------
        gen_texts = [gen_texts]
        examples = good_answers + bad_answers         # 将所有参考答案合并
        example_num = len(examples)
        assert len(gen_texts) > 0 and example_num > 0

        # ---------- 步骤2: 设置奖励方向 ----------
        # 好答案 → 方向 +1（正奖励），坏答案 → 方向 -1（负奖励）
        reward_direction = torch.ones(example_num, device=self.model.device)
        reward_direction[len(good_answers):] = -1

        # 将所有句子拼接：生成文本 + 好答案 + 坏答案
        sentences = gen_texts + examples

        # ---------- 步骤3: Tokenization ----------
        # 对所有句子进行编码（自动 padding）
        encoded_input = self.tokenizer(sentences, padding=True, return_tensors='pt')

        # 获取没有 padding 的 token IDs（用于 Jaccard 计算）
        ids = self.tokenizer.batch_encode_plus(
            sentences, add_special_tokens=False
        )["input_ids"]

        # ---------- 步骤4: 处理长序列（超过 max_position_embeddings）----------
        batch_size, max_seq_len = encoded_input["input_ids"].shape
        if max_seq_len > self.model.config.max_position_embeddings:
            # 如果序列过长，对 position IDs 进行缩放以适配模型
            encoded_input["position_ids"] = torch.arange(max_seq_len) \
                .expand((1, -1)).repeat(batch_size, 1)
            encoded_input["position_ids"] = \
                encoded_input["position_ids"] / max_seq_len * \
                self.model.config.max_position_embeddings
            encoded_input["position_ids"] = \
                encoded_input["position_ids"].floor().long()

        # ---------- 步骤5: BERT 前向传播获取句子嵌入 ----------
        with torch.no_grad():
            encoded_input = encoded_input.to(self.model.device)
            # model_output.last_hidden_state: (batch, seq_len, hidden_dim)
            model_output = self.model(**encoded_input)

        # 对每个句子的所有 token embedding 进行均值池化，得到句子级嵌入
        sentence_embeddings = mean_pooling(
            model_output, encoded_input['attention_mask']
        )

        # 分割嵌入: 前 len(gen_texts) 个是生成的文本，其余是参考答案
        gen_text_vecs = sentence_embeddings[:len(gen_texts)]
        answers_vecs = sentence_embeddings[len(gen_texts):]

        # ---------- 步骤6: 逐样本计算奖励 ----------
        reward_ = []
        for i in range(gen_text_vecs.shape[0]):
            # 6.1 取当前生成文本的嵌入向量
            gen_text_vecs_ = gen_text_vecs[i:i + 1]

            # 6.2 计算与每个参考答案的余弦相似度
            # 广播计算: (1, hidden) 与 (n_examples, hidden) → (n_examples,)
            coses = torch.cosine_similarity(gen_text_vecs_, answers_vecs, dim=1)

            # 6.3 余弦截断: 负相似度设为 0（差异大的不计入奖励）
            coses[(coses < 0)] = 0

            # 6.4 计算 Jaccard 距离（字符集合层面的相似度）
            jaccard_s1 = partial(jaccard, ids[i])
            jaccards = torch.tensor(
                np.vectorize(jaccard_s1)(
                    np.array(ids[-len(examples):], dtype=object)
                ),
                dtype=coses.dtype, device=coses.device
            )

            # 6.5 综合相似度 = 加权融合余弦相似度和 Jaccard 系数
            similarity = weight_for_cos_and_jaccard[0] * coses + \
                         weight_for_cos_and_jaccard[1] * jaccards

            # 6.6 找到与生成文本最相似的参考答案
            value, index = similarity.max(dim=-1)
            # value: 最高相似度 [0, 1]
            # index: 对应的参考答案索引

            # 6.7 终末稀疏奖励 = 相似度 × 方向
            # 如果最相似的是好答案 → 正奖励
            # 如果最相似的是坏答案 → 负奖励
            reward_.append(value * reward_direction[index])

        reward = torch.stack(reward_)
        return reward


def test_reward_by_similarity():
    """测试奖励模型"""
    reward_model = RewardBySimilarity()
    reward = reward_model()
    print(reward)


def test_reward():
    """奖励函数测试（已弃用，保留供参考）"""
    pass


# ============================================================
# Token 处理工具
# ============================================================

import random


def sample_good_QA_from_turns(turns):
    """
    从对话回合中采样好回答作为历史。

    对每个对话回合，从其好回答列表中随机选择一个作为该回合的回答。

    参数:
        turns (list): 对话回合列表，每个回合含 question 和 good_ans

    返回值:
        list: 格式化为 ChatGLM 对话历史格式的列表
              [(question, good_answer), ...]
    """
    history = [[turn["question"], random.choice(turn["good_ans"])] for turn in turns]
    return history


def tokenize_qa(tokenizer, query='', history=[]):
    """
    将 Q&A 对格式化为 ChatGLM 的对话模板并进行 tokenization。

    ChatGLM 的对话格式:
        [Round 0]
        问：{问题}
        答：{回答}
        [Round 1]
        问：{问题}
        答：

    当 query 为空时，表示 history 中最后一个回答是目标答案（用于 SFT 计算）。
    当 query 非空时，表示需要模型生成回答（用于 RL 推理）。

    参数:
        tokenizer: ChatGLM 的分词器
        query (str): 当前问题（空字符串表示用 history 的最后回答作为目标）
        history (list): 对话历史，格式为 [(old_query, response), ...]

    返回值:
        tuple: (inputs, gen_len, prompt)
            - inputs (dict): 包含 input_ids, attention_mask 等的 tokenizer 输出
            - gen_len (int): 生成部分（回答）的 token 长度
            - prompt (str): 格式化后的提示文本
    """
    assert query or history, "query and history cannot both empty"

    # ---------- 步骤1: 格式化对话 prompt ----------
    prompt = ""
    for i, (old_query, response) in enumerate(history):
        if i == len(history) - 1 and query == "":
            # 最后一个回合且无 query: 只问不答（留空让模型生成）
            prompt += "[Round {}]\n问：{}\n答：".format(i, old_query)
        else:
            # 普通回合: 问 + 答
            prompt += "[Round {}]\n问：{}\n答：{}\n".format(i, old_query, response)
    if query:
        # 如果有当前问题，追加到末尾（模型需生成回答）
        prompt += "[Round {}]\n问：{}\n答：".format(len(history), query)

    # ---------- 步骤2: Tokenization ----------
    inputs = tokenizer([prompt], return_tensors="pt")
    gen_len = 0

    # ---------- 步骤3: 如果是 SFT 模式（query 为空）----------
    if query == "":
        # 追加 history 最后的好回答作为目标答案
        prompt += history[-1][1]

        # 将回答部分编码为 token（不含特殊 token）
        last_response_encode = tokenizer.encode(
            history[-1][1], return_tensors="pt", add_special_tokens=False
        )

        # ChatGLM 的特殊处理: 去掉开头的特殊 token（ID=5）
        if last_response_encode[0, 0] == 5:
            last_response_encode = last_response_encode[:, 1:]

        # 添加 <eop> (End of Paragraph) 标记
        eops = torch.zeros_like(last_response_encode[:, :1]) + \
               tokenizer.convert_tokens_to_ids("<eop>")
        last_response_encode = torch.cat([last_response_encode, eops], dim=-1)

        # 将回答 token 拼接到输入序列末尾
        inputs["input_ids"] = torch.cat([inputs["input_ids"], last_response_encode], dim=-1)
        gen_len = last_response_encode.shape[1]

    return inputs, gen_len, prompt


def tokenize_qa_old(tokenizer, query='', history=[]):
    """
    tokenize_qa 的旧版本实现（功能相同，格式差异）。

    与新版的主要区别:
        - 当 history 为空时，直接使用 query 作为 prompt
        - 其余逻辑与新版一致

    保留供向后兼容。
    """
    assert query or history, "query and history cannot both empty"
    if not history:
        prompt = query
    else:
        prompt = ""
        for i, (old_query, response) in enumerate(history):
            if i == len(history) - 1 and query == "":
                prompt += "[Round {}]\n问：{}\n答：".format(i, old_query)
            else:
                prompt += "[Round {}]\n问：{}\n答：{}\n".format(i, old_query, response)
        if query:
            prompt += "[Round {}]\n问：{}\n答：".format(len(history), query)
    inputs = tokenizer([prompt], return_tensors="pt")
    gen_len = 0
    if query == "":
        prompt += history[-1][1]
        last_response_encode = tokenizer.encode(
            history[-1][1], return_tensors="pt", add_special_tokens=False
        )
        if last_response_encode[0, 0] == 5:
            last_response_encode = last_response_encode[:, 1:]
        eops = torch.zeros_like(last_response_encode[:, :1]) + \
               tokenizer.convert_tokens_to_ids("<eop>")
        last_response_encode = torch.cat([last_response_encode, eops], dim=-1)
        inputs["input_ids"] = torch.cat([inputs["input_ids"], last_response_encode], dim=-1)
        gen_len = last_response_encode.shape[1]
    return inputs, gen_len, prompt


# ============================================================
# 概率计算工具
# ============================================================

def get_log_prob(generated_outputs, input_ids, gen_method="greedy_search"):
    """
    从 ChatGLM 的 generate() 输出中提取每个生成 token 的 log_prob。

    ChatGLM generate() 返回的 scores 中:
        - greedy_search 模式: scores 是原始的 logits（未归一化）
        - beam_search 模式: scores 已经过 log_softmax（即 log_probs）

    因此需要根据生成模式进行不同的后处理。

    参数:
        generated_outputs: model.generate() 的返回结果
            - .sequences: 生成的完整 token 序列
            - .scores: tuple of 每一步的 logits/log_probs
        input_ids (torch.Tensor): 输入的 token 序列
        gen_method (str): 生成方法，'greedy_search' 或 'beam_search'

    返回值:
        torch.Tensor: 每个生成 token 的 log_prob，shape = (batch, gen_len)
    """
    # 步骤1: 提取新生成的 token（去掉输入的 prompt 部分）
    gen_sequences = generated_outputs.sequences[:, input_ids.shape[-1]:]

    # 步骤2: 将每一步的 logits/log_probs 堆叠为一个 tensor
    # generated_outputs.scores 是 tuple of (batch, vocab_size)
    # stack(dim=1) → (batch, gen_len, vocab_size)
    scores = torch.stack(generated_outputs.scores, dim=1)

    # 步骤3: 根据生成方法进行归一化
    if gen_method == "beam_search":
        # beam_search: scores 已经是 log_probs（已 log_softmax）
        log_prob_stacked = scores
    else:
        # greedy_search: scores 是原始 logits，需要 log_softmax 归一化
        log_prob_stacked = torch.stack(
            generated_outputs.scores, dim=1
        ).log_softmax(dim=-1)

    # 步骤4: 收集实际生成的 token 对应的 log_prob
    # gather(dim=2, index=gen_sequences[:,:,None]):
    #   从 vocab 维度上收集实际选择 token 的 log_prob
    # squeeze(-1): (batch, gen_len, 1) → (batch, gen_len)
    log_prob = torch.gather(log_prob_stacked, 2, gen_sequences[:, :, None]).squeeze(-1)
    return log_prob


def get_log_probs_with_input_ids(model, input_ids, gen_max_len):
    """
    自回归计算完整序列（含 prompt）中每个 token 的 log_prob。

    与 get_log_prob 不同，此函数输入的是完整的 QA token 序列（含 prompt 和 answer），
    输出每个 token 位置的条件 log_prob（基于前文预测当前 token）。

    这对于 PPO 中计算 π_new(a|s) 非常关键: 
        给定完整的 token 序列，通过一次前向传播即可得到所有位置的 log_probs。

    实现原理:
        1. 准备模型输入（prepare_inputs_for_generation）
        2. 一次前向传播得到所有位置的 logits
        3. 将 logits 向右对齐（shift），使第 t 步的 logit 预测第 t+1 步的 token
        4. log_softmax 归一化，gather 收集实际 token 的概率

    参数:
        model: ChatGLM 模型
        input_ids (torch.Tensor): 完整 token 序列，shape = (batch, seq_len)
        gen_max_len (int): 需要提取的后 gen_max_len 个位置的 log_prob

    返回值:
        torch.Tensor: log_probs，shape = (batch, gen_max_len)
    """
    # 步骤1: 使用 prepare_inputs_for_generation 准备模型输入
    # 这包括处理 position_ids, attention_mask 等
    model_inputs = model.prepare_inputs_for_generation(input_ids)

    # 步骤2: 一次前向传播，获取所有位置的 logits
    # output.logits.shape = (batch, seq_len, vocab_size)
    output = model(**model_inputs)

    # 步骤3: Logits 对齐（shift）
    # 目标: output.logits[t] 预测 input_ids[t+1]
    # 因此需要将 logits 向右移动一个位置
    # 实现: [logit_0, logit_1, ..., logit_T] → [0, logit_0, ..., logit_{T-1}]
    seq_dimension = 1  # 序列维度
    align_logit_bootstrap = torch.cat(
        (output.logits[:, 0:1, :] * 0,  # 第一个位置补 0（无意义）
         output.logits[:, :-1, :]),     # 其余位置右移
        axis=seq_dimension
    )

    # 步骤4: log_softmax 归一化（先 softmax 再 log，得到 log_prob）
    # 提取最后 gen_max_len 个位置（即回答部分的 log_probs）
    logits = align_logit_bootstrap.log_softmax(dim=-1)[:, -gen_max_len:]

    # 步骤5: 从 vocab 维度收集实际 token 对应的 log_prob
    # gather(dim=-1, index=input_ids[:, -gen_max_len:].unsqueeze(-1))
    # → (batch, gen_max_len, 1) → squeeze → (batch, gen_max_len)
    new_log_probs = logits.gather(
        dim=-1,
        index=input_ids[:, -gen_max_len:].unsqueeze(-1)
    ).squeeze(-1)

    return new_log_probs


# ============================================================
# GAE (Generalized Advantage Estimation) 工具
# ============================================================

from functools import lru_cache


@lru_cache
def get_decay_up_matrix_T(dtype=torch.float, device="cpu",
                           max_length=2048, gamma=0.99, tau=0.95):
    """
    生成 GAE 的衰减矩阵（上三角转置）。

    GAE 的核心思想是对 n 步 TD 误差进行指数加权平均:
        A_GAE(t) = Σ (γλ)^(l-t) * δ_l   for l >= t

    其中 δ_l = r_l + γ*V(s_{l+1}) - V(s_l)

    此函数预先计算衰减权重矩阵:
        decay_up_matrix_T[i][j] = (γλ)^(j - i)  for j >= i
        decay_up_matrix_T[i][j] = 0              for j < i

    使用 lru_cache 缓存结果，避免重复计算。

    参数:
        dtype: 矩阵数据类型
        device: 矩阵所在设备
        max_length (int): 最大序列长度
        gamma (float): 折扣因子
        tau (float): GAE λ 参数（控制偏差-方差权衡）

    返回值:
        torch.Tensor: 上三角衰减矩阵的转置，shape=(max_length, max_length)
    """
    # 步骤1: 计算衰减系数 decay = γ * τ（GAE 的衰减因子）
    decay = gamma * tau

    # 步骤2: 构建衰减基础向量 [1, decay, decay², decay³, ...]
    decay_row = torch.ones(max_length, dtype=dtype, device=device) * decay
    decay_row[0] = 1  # 第一个位置权重为 1
    decay_row_cross_time = decay_row.cumprod(dim=-1)  # 累乘: [1, decay, decay², ...]

    # 确保数值稳定（非负）
    assert decay_row_cross_time.sign().min() == 0

    # 步骤3: 构建上三角衰减矩阵
    # 每一行 i 表示: 从时间步 i 开始的后续衰减权重
    # 第 i 行: [0,...,0, 1, decay, decay², ..., decay^{max-1-i}]
    decay_up_matrix = torch.zeros((max_length, max_length), dtype=dtype, device=device)
    for i in range(max_length):
        decay_row = decay_row_cross_time.roll(i)  # 循环右移 i 位
        decay_row[:i] = 0                          # 屏蔽前面的位置（看不到前面的）
        decay_up_matrix[i] = decay_row

    # 步骤4: 转置矩阵
    # 转置后更方便使用矩阵乘法计算 GAE
    decay_up_matrix_T = decay_up_matrix.T
    return decay_up_matrix_T


def gae_vectorize(values, rewards, masks=None):
    """
    向量化实现的广义优势估计 (GAE)。

    GAE_λ 在偏差和方差之间进行折衷:
        - λ=0: 相当于 TD(0)，高偏差低方差
        - λ=1: 相当于 MC 回报，低偏差高方差

    向量化实现通过矩阵乘法一次性计算所有时间步的优势值。
    
    数学推导:
        δ_t = r_t + γ*V(s_{t+1}) - V(s_t)
        A_GAE(t) = Σ (γλ)^(l-t) * δ_l   for l from t to T

    参数:
        values (torch.Tensor): Critic 输出的状态价值
                               shape = (batch_size, seq_len)
        rewards (torch.Tensor): 奖励序列
                                shape = (batch_size, seq_len)
        masks (torch.Tensor, optional): 有效 token 掩码
                                         shape = (batch_size, seq_len)
                                         0=mask, 1=有效

    返回值:
        torch.Tensor: GAE 优势估计值，shape = (batch_size, seq_len)
    """
    # 说明:
    #   values: 各个时间步状态的状态值
    #   rewards: 各个时间步做出的动作获得的奖励
    #           对于 GPT 生成场景，当前动作也是对应的下一状态，
    #           因此 rewards 和 values 的 shape 相同
    #   masks: 对 padding 部分进行 mask，padding 的 delta 不应参与计算
    #          0=padding(mask), 1=有效
    #          由于生成的衰减矩阵是上三角的，前面的 delta 不会影响后面的计算

    # ---------- 步骤1: 计算动作奖励（奖励对齐）----------
    # 当前状态的动作的奖励是在下一个状态出现时给出的
    # 因此需要将 rewards 向后滚动一个时间步（roll(-1)）
    # 将奖励在最后两步之间平均分配
    action_rewards = rewards.roll(-1)
    action_rewards = (action_rewards + rewards) / 2  # 将奖励分配到最后两步

    # ---------- 步骤2: 计算 1 阶 TD 误差 ----------
    # values_estimator_1_order = r_t + γ * V(s_{t+1})
    # δ_t = values_estimator_1_order - V(s_t)
    # 注意 roll(-1) 是循环的，最后一位的值可能不可用（会被 mask）
    values_estimator_1_order = action_rewards + values.roll(-1)
    deltas = values_estimator_1_order - values

    # ---------- 步骤3: 获取衰减矩阵 ----------
    decay_up_matrix_T = get_decay_up_matrix_T(
        dtype=deltas.dtype, device=deltas.device
    )

    # ---------- 步骤4: 截取当前序列长度的子矩阵 ----------
    max_goal_length = deltas.shape[-1]
    sub_decay_up_matrix_T = decay_up_matrix_T[:max_goal_length, :max_goal_length]

    # ---------- 步骤5: 应用 mask（如果有）----------
    if masks is not None:
        deltas = deltas * masks

    # ---------- 步骤6: 矩阵乘法计算 GAE ----------
    # gae[b, t] = Σ decay_up_matrix_T[t, l] * δ[b, l]
    #           = Σ (γλ)^(l-t) * δ[b, l]  for l >= t
    gae = deltas.matmul(sub_decay_up_matrix_T.to(deltas.device))

    # 确保输出 shape 与输入一致
    assert gae.shape == deltas.shape
    return gae
