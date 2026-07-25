"""
temp.py - ChatGLM RLHF 辅助工具集 (multi_llm 版)

为 multi_llm 框架提供 ChatGLM RLHF 训练所需的各类辅助函数和模型。

核心功能模块:
    1. RewardBySimilarity: 基于 BERT 语义相似度的奖励模型
       使用余弦相似度 + Jaccard 系数比较生成文本与好/坏答案
    2. Token 处理: tokenize_qa, sample_good_QA_from_turns
    3. 概率计算: get_log_prob, get_log_probs_with_input_ids, compute_sft_loss
    4. GAE: gae_vectorize, get_decay_up_matrix_T

设计原理:
    - Critic、Reward 模型均以 ChatGLM/BERT 为基座
    - 保持与 Actor 一致的词表以避免打分不对齐
    - 不需要把生成的 token ids 转成文字再转到目标 ids
"""

"""
RLHF 各组件设计说明:
    - ChatGLMCritic: 以裁剪版 ChatGLM 为基座的价值网络
    - Action model (Actor): ChatGLM 本身（故可省略）
    - Reward model (RewardBySimilarity): 基于 BERT 的语义相似度

    一样的原因，不需要再把生成的 token ids 转成文字再转到目标 ids，
    所以也用 ChatGLM 直接做基模型。只需取最后的 token 算出对整句生成的奖励分数。
"""

import torch
from .chatglm1_modify.modeling_chatglm import ChatGLMModel
from torch import nn
from transformers import BertTokenizer, BertModel
import numpy as np
from functools import partial


# ============================================================
# Mean Pooling: 对 BERT 输出的 token 嵌入进行均值池化
# ============================================================
def mean_pooling(model_output, attention_mask):
    """
    均值池化：对 BERT 输出的 token 嵌入按注意力掩码加权平均。

    attention_mask 主要考虑每个句子的长度，用 0 去 pad 短句子。
    池化后得到句子级别的语义嵌入向量。

    工作流程:
        1. 从 model_output 中取出 last_hidden_state（所有 token 的嵌入）
        2. 将 attention_mask 扩展为与 token_embeddings 同维
        3. 加权求和（有效 token 求和，padding 部分被 0 掩码）
        4. 除以有效 token 数量得到平均值

    参数:
        model_output: BERT 模型输出，包含 last_hidden_state
        attention_mask: 注意力掩码（1=有效, 0=padding）

    返回值:
        torch.Tensor: 句子级嵌入向量，shape=(batch_size, hidden_dim)
    """
    # 取出所有 token 的嵌入 (batch_size, sentence_len, core_dim)
    token_embeddings = model_output[0]

    # 将 attention_mask 扩展为与 token_embeddings 相同维度
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(
        token_embeddings.size()
    ).float()

    # 将 pad 部分清零后求和，再除以句子长度
    # token_embeddings * input_mask_expanded: 将 pad 部分清零
    # torch.sum: 将各个句子 token_embeddings 求和
    # input_mask_expanded.sum(1): 各个句子的长度
    return torch.sum(token_embeddings * input_mask_expanded, 1) / \
           torch.clamp(input_mask_expanded.sum(1), min=1e-9)


def jaccard(s1, s2):
    """
    计算两个字符串的 Jaccard 相似度（基于字符集合）。

    Jaccard(A, B) = |A ∩ B| / |A ∪ B|

    注意: 可能有字符串重合但是语义不一致问题。
    TODO: 可以用多阶的 jaccard 来解决。

    参数:
        s1 (str): 第一个字符串
        s2 (str): 第二个字符串

    返回值:
        float: [0, 1] 之间的相似度值
    """
    assert len(s1) + len(s2) > 0
    s1 = set(s1)
    s2 = set(s2)
    s_or = s1 | s2       # 并集
    s_and = s1 & s2      # 交集
    jaccard_distance = len(s_and) / len(s_or)
    return jaccard_distance


# ============================================================
# RewardBySimilarity: 基于语义相似度的奖励模型
# 基于和 good_answers 和 bad_answers 比较的 Reward 模型，
# 具有通用性和易学习性，基本基于 Bert 余弦值。
# ============================================================
class RewardBySimilarity(nn.Module):
    """
    基于语义相似度的奖励模型。

    将 Actor 生成的文本与数据集中的好/坏参考答案比较，
    综合余弦相似度和 Jaccard 系数得出奖励分数。

    Bert 比 GPT 具有更好的下文关联能力，适合做文本相似度比较。
    """

    def __init__(self, device="cpu") -> None:
        """
        初始化奖励模型。

        加载中文 BERT 语义嵌入模型 (shibing624/text2vec-base-chinese)。

        参数:
            device (str): 模型运行设备
        """
        super().__init__()
        # 从 HuggingFace Hub 加载中文 BERT 嵌入模型
        tokenizer = BertTokenizer.from_pretrained(
            'shibing624/text2vec-base-chinese'
        )
        model = BertModel.from_pretrained(
            'shibing624/text2vec-base-chinese'
        )
        model.eval()  # 冻结，不参与训练
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device

    def forward(self, gen_texts_batch, good_answers_batch, bad_answers_batch,
                weight_for_cos_and_jaccard=[0.5, 0.5]):
        """
        Batch 计算奖励。

        逐个处理 batch 中每个样本的奖励。

        参数:
            gen_texts_batch (list): batch 的生成文本
            good_answers_batch (list): 好答案列表（每个元素是 list of str）
            bad_answers_batch (list): 坏答案列表
            weight_for_cos_and_jaccard: 余弦和 Jaccard 权重 [w_cos, w_jaccard]

        返回值:
            torch.Tensor: 奖励分数，shape=(batch_size,)
        """
        reward_batch = []
        for gen_texts, good_answers, bad_answers in zip(
            gen_texts_batch, good_answers_batch, bad_answers_batch
        ):
            reward = self.forward_(
                gen_texts, good_answers, bad_answers,
                weight_for_cos_and_jaccard
            )
            reward_batch.append(reward)
        return torch.stack(reward_batch)

    def forward_(self, gen_texts, good_answers, bad_answers,
                  weight_for_cos_and_jaccard):
        """
        计算单个生成文本的奖励（核心逻辑）。

        工作流程:
            1. 合并生成文本 + 好答案 + 坏答案
            2. BERT 编码得到句子级嵌入
            3. 计算与每个参考答案的余弦相似度 + Jaccard
            4. 综合相似度加权求和
            5. 找到最相似的参考答案
            6. 好答案=+1方向, 坏答案=-1方向

        参数:
            gen_texts (str): 生成文本
            good_answers (list): 好答案列表
            bad_answers (list): 坏答案列表

        返回值:
            torch.Tensor: 标量奖励值
        """
        gen_texts = [gen_texts]
        examples = good_answers + bad_answers
        example_num = len(examples)
        assert len(gen_texts) > 0 and example_num > 0

        # 设置奖励方向: 好样本=+1, 坏样本=-1
        reward_direction = torch.ones(example_num, device=self.model.device)
        reward_direction[len(good_answers):] = -1

        sentences = gen_texts + examples  # 生成文本 + 好答案 + 坏答案

        # Tokenize (padding 对齐)
        encoded_input = self.tokenizer(sentences, padding=True, return_tensors='pt')
        # 不包含 pad 的 token IDs（用于 Jaccard 计算）
        ids = self.tokenizer.batch_encode_plus(
            sentences, add_special_tokens=False
        )["input_ids"]

        # 处理超长序列（超过 max_position_embeddings）
        batch_size, max_seq_len = encoded_input["input_ids"].shape
        if max_seq_len > self.model.config.max_position_embeddings:
            # 缩放 position_ids 以适配模型
            encoded_input["position_ids"] = torch.arange(max_seq_len) \
                .expand((1, -1)).repeat(batch_size, 1)
            encoded_input["position_ids"] = \
                encoded_input["position_ids"] / max_seq_len * \
                self.model.config.max_position_embeddings
            encoded_input["position_ids"] = \
                encoded_input["position_ids"].floor().long()

        # BERT 前向传播获取 token 嵌入
        with torch.no_grad():
            encoded_input = encoded_input.to(self.model.device)
            model_output = self.model(**encoded_input)  # BERT 中文模型

        # 均值池化得到句子级语义嵌入
        sentence_embeddings = mean_pooling(
            model_output, encoded_input['attention_mask']
        )
        # 分割: 前部分是生成文本，后部分是参考答案
        gen_text_vecs = sentence_embeddings[:len(gen_texts)]
        answers_vecs = sentence_embeddings[len(gen_texts):]

        reward_ = []
        for i in range(gen_text_vecs.shape[0]):
            gen_text_vecs_ = gen_text_vecs[i:i+1]

            # 与每个好/坏答案的余弦相似度
            coses = torch.cosine_similarity(
                gen_text_vecs_, answers_vecs, dim=1
            )
            # 余弦截断: 负相似度不计入（差异大的忽略）
            coses[(coses < 0)] = 0

            # Jaccard 字符集合相似度
            jaccard_s1 = partial(jaccard, ids[i])
            jaccards = torch.tensor(
                np.vectorize(jaccard_s1)(
                    np.array(ids[-len(examples):], dtype=object)
                ),
                dtype=coses.dtype,
                device=coses.device
            )

            # 加权综合相似度
            similarity = weight_for_cos_and_jaccard[0] * coses + \
                         weight_for_cos_and_jaccard[1] * jaccards

            # 找到与生成文本最相似的参考答案
            value, index = similarity.max(dim=-1)
            # 如果最相似的是好答案 → +value；坏答案 → -value
            reward_.append(value * reward_direction[index])

        reward = torch.stack(reward_)
        return reward  # 终末稀疏奖励


def test_reward_by_similarity():
    """奖励模型测试"""
    reward_model = RewardBySimilarity()
    reward = reward_model()
    print(reward)


def test_reward():
    """奖励函数测试（已弃用）"""
    pass


# ============================================================
# Token 处理工具
# ============================================================
import random


def sample_good_QA_from_turns(turns):
    """
    从对话回合中采样好回答。

    对每个回合，从其好回答列表中随机选择一个作为该回合的回答。

    参数:
        turns (list): 对话回合列表，每回合含 question 和 good_ans

    返回值:
        list: ChatGLM 对话历史格式 [(question, good_answer), ...]
    """
    history = [
        [turn["question"], random.choice(turn["good_ans"])]
        for turn in turns
    ]
    return history


def tokenize_qa(tokenizer, query='', history=[]):
    """
    将 Q&A 对格式化为 ChatGLM 对话模板并 tokenize。

    ChatGLM 对话格式:
        [Round 0]
        问：{问题}
        答：{回答}
        [Round 1]
        问：{问题}
        答：

    query="" 时: 表示 history 中最后一个回答是目标答案（用于 SFT 计算）
    query 非空时: 表示需要模型生成回答（用于 RL 推理）

    参数:
        tokenizer: ChatGLM tokenizer
        query (str): 当前问题（空字符串=用 history 最后回答作为目标）
        history (list): 对话历史 [(old_query, response), ...]

    返回值:
        tuple: (inputs, gen_len, prompt)
    """
    assert query or history, "query and history cannot both empty"

    # 格式化对话 prompt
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
        # query 为空代表 history 的最后一个回答是目标答案
        prompt += history[-1][1]

        last_response_encode = tokenizer.encode(
            history[-1][1], return_tensors="pt", add_special_tokens=False
        )
        if last_response_encode[0, 0] == 5:
            last_response_encode = last_response_encode[:, 1:]
            # TODO batch化

        # 添加 <eop> (End of Paragraph) 标记
        eops = torch.zeros_like(last_response_encode[:, :1]) + \
               tokenizer.convert_tokens_to_ids("<eop>")
        # TODO 后续用 scatter 来放到可能多个句子的带 padding 的正确位置
        # 暂时先放到最后，因为现在只有一句
        last_response_encode = torch.cat([last_response_encode, eops], dim=-1)
        inputs["input_ids"] = torch.cat(
            [inputs["input_ids"], last_response_encode], dim=-1
        )
        gen_len = last_response_encode.shape[1]

    return inputs, gen_len, prompt


def tokenize_qa_old(tokenizer, query='', history=[]):
    """
    tokenize_qa 旧版本（格式差异，保留兼容性）。

    与新版的主要区别:
        - 当 history 为空时直接使用 query 作为 prompt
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


def compute_sft_loss(main_model_result, input_ids):
    """
    计算 SFT (Supervised Fine-Tuning) 的交叉熵损失。

    用于监督微调阶段，计算模型生成的 logits 与目标 token 之间的交叉熵。

    参数:
        main_model_result (dict): 模型生成结果，含 "scores"
        input_ids (torch.Tensor): 目标 token 序列

    返回值:
        torch.Tensor: 交叉熵损失
    """
    # logits 是模型每一步预测的结果
    logits, = main_model_result["scores"]

    # 对齐: logits[:-1] 预测 input_ids[1:]
    shift_logits = logits[:-1].contiguous()
    shift_labels = input_ids[1:].contiguous()

    # 交叉熵损失
    loss = nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1)
    )
    return loss


# ============================================================
# 概率计算工具
# ============================================================

def get_log_prob(generated_outputs, input_ids, gen_method="greedy_search"):
    """
    从 ChatGLM generate() 输出中提取每个生成 token 的 log_prob。

    根据生成模式的不同处理:
        - beam_search: scores 已经是 log_softmax 后的 log_probs
        - greedy_search: scores 是原始 logits，需要 log_softmax

    参数:
        generated_outputs: model.generate() 的结果
        input_ids (torch.Tensor): 输入的 prompt token 序列
        gen_method (str): 生成方法

    返回值:
        torch.Tensor: log_probs, shape=(batch, gen_len)
    """
    # 提取新生成的 token（去掉 prompt 部分）
    gen_sequences = generated_outputs.sequences[:, input_ids.shape[-1]:]

    # 将每步的 logits/log_probs 堆叠
    scores = torch.stack(generated_outputs.scores, dim=1)

    # 根据生成方法处理
    if gen_method == "beam_search":
        # beam_search 拿到的已经是 log_softmax
        log_prob_stacked = scores
    else:
        # greedy_search 拿到的是 logit，需要 log_softmax
        log_prob_stacked = torch.stack(
            generated_outputs.scores, dim=1
        ).log_softmax(dim=-1)

    # gather 收集实际选择 token 的 log_prob
    log_prob = torch.gather(
        log_prob_stacked, 2, gen_sequences[:, :, None]
    ).squeeze(-1)
    return log_prob


def get_log_probs_with_input_ids(model, input_ids, gen_max_len):
    """
    自回归计算完整序列中每个 token 的 log_prob。

    用于 PPO 中计算 π_new(a|s)：
        将已经生成的序列放进去计算，再次计算得到目标 action
        也就是后续字符的概率或 log_prob 值。

    工作流程:
        1. 通过 prepare_inputs_for_generation 准备模型输入
        2. 一次前向传播得到所有位置的 logits
        3. 对齐: logits 右移，使 logit[t] 预测 token[t+1]
        4. log_softmax 后 gather 收集实际 token 的 log_prob

    参数:
        model: ChatGLM 模型
        input_ids (torch.Tensor): 完整 token 序列, shape=(batch, seq_len)
        gen_max_len (int): 需要提取的最后 gen_max_len 个位置的 log_prob

    返回值:
        torch.Tensor: log_probs, shape=(batch, gen_max_len)
    """
    # 步骤1: 准备模型输入（处理 position_ids, attention_mask 等）
    # input_ids torch.Size([3, 23])
    model_inputs = model.prepare_inputs_for_generation(input_ids)

    # 步骤2: 一次前向传播获取所有位置的 logits
    # output.logits.shape = (batch, seq_len, vocab_size)
    output = model(**model_inputs)

    # 步骤3: Logits 对齐（右移）
    # 目标: logits[t] 预测 token[t+1]
    seq_dimension = 1
    align_logit_bootstrap = torch.cat(
        (output.logits[:, 0:1, :] * 0,  # 第一个位置补 0（无意义）
         output.logits[:, :-1, :]),     # 其余右移
        axis=seq_dimension
    )

    # 步骤4: log_softmax + gather
    # 先 softmax 再 log，解决 nan 问题
    # 只取最后 gen_max_len 个位置（回答部分）
    logits = align_logit_bootstrap.log_softmax(dim=-1)[:, -gen_max_len:]

    # 从 vocab 维度收集实际 token 的 log_prob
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

    GAE: A_GAE(t) = Σ (γλ)^(l-t) * δ_l  for l >= t

    其中 δ_l = r_l + γ*V(s_{l+1}) - V(s_l)

    此函数预先计算衰减权重矩阵并缓存，避免重复计算。

    参数:
        dtype: 数据类型
        device: 设备
        max_length: 最大序列长度
        gamma: 折扣因子
        tau: GAE lambda 参数

    返回值:
        torch.Tensor: 上三角衰减矩阵的转置, (max_length, max_length)
    """
    decay = gamma * tau  # GAE 衰减因子

    # 构建衰减基础向量 [1, decay, decay², ...]
    decay_row = torch.ones(max_length, dtype=dtype, device=device) * decay
    decay_row[0] = 1
    decay_row_cross_time = decay_row.cumprod(dim=-1)  # 累乘
    assert decay_row_cross_time.sign().min() == 0

    # 构建上三角衰减矩阵
    decay_up_matrix = torch.zeros((max_length, max_length), dtype=dtype, device=device)
    for i in range(max_length):
        decay_row = decay_row_cross_time.roll(i)  # 循环右移 i 位
        decay_row[:i] = 0  # 确保看不见前面的（不可见未来）
        decay_up_matrix[i] = decay_row

    # 转置，方便使用矩阵乘法
    decay_up_matrix_T = decay_up_matrix.T
    return decay_up_matrix_T


def gae_vectorize(values, rewards, masks=None):
    """
    向量化实现的广义优势估计 (GAE)。

    values: 各个时间步状态的状态值。shape=(batch, seq_len)
    rewards: 各个时间步做出的动作的奖励。
             对于 GPT 当前动作也是动作对应的下一状态，所以 shape 和 values 一样。
    masks: 对 padding 部分进行 mask（0=mask, 1=有效）。
           因为衰减矩阵是上三角的，前面的 delta 不会影响后面的计算。

    工作流程:
        1. 对齐 rewards（向后滚动一个时间步，奖励分配到最后两步）
        2. 计算 TD 误差: δ = r + γ*V(s_{t+1}) - V(s_t)
        3. 矩阵乘法计算 GAE: gae = δ · decay_matrix_T
    """
    # 当前状态的动作的奖励是下一个状态出现时给出的，
    # 而奖励是基于状态计算的，所以需要 shift 一个时间步回去
    action_rewards = rewards.roll(-1)

    # 为了学到最后输出的 <eop>，给最后的状态赋予一个 rewards
    # 将奖励分配到最后两步
    action_rewards = (action_rewards + rewards) / 2

    # 计算 1 阶 TD 误差
    # action + 下一个时刻的值函数减去当前值函数 = 当前 action 的优势
    values_estimator_1_order = action_rewards + values.roll(-1)
    deltas = values_estimator_1_order - values

    # 获取衰减矩阵
    decay_up_matrix_T = get_decay_up_matrix_T(
        dtype=deltas.dtype, device=deltas.device
    )

    # 截取当前序列长度的子矩阵
    max_goal_length = deltas.shape[-1]
    sub_decay_up_matrix_T = decay_up_matrix_T[:max_goal_length, :max_goal_length]

    # 应用 mask
    if masks is not None:
        deltas = deltas * masks

    # 矩阵乘法: gae = deltas · sub_decay_up_matrix_T^T
    gae = deltas.matmul(sub_decay_up_matrix_T.to(deltas.device))

    assert gae.shape == deltas.shape
    return gae
