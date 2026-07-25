"""
foundation.py - LLM 强化学习算法基础框架

使用 ChatGLM 等大语言模型作为策略网络，通过 PPO 算法进行 RLHF (Reinforcement 
Learning from Human Feedback) 风格微调。将 LLM 的自回归生成过程建模为序列决策问题，
每个 token 生成步骤相当于强化学习中的一个时间步。

核心架构:
    1. Actor (策略网络): ChatGLM-6B 完整模型（部分层可训练）
    2. Reference Model (参考模型): 冻结的 ChatGLM-6B（用于 KL 散度约束）
    3. Critic (价值网络): ChatGLMCritic（裁剪版 ChatGLM + 线性输出头）
    4. Reward Model (奖励模型): RewardBySimilarity（基于 BERT 语义相似度）
    5. 优化器: Adam（同时优化 Actor 可训练参数 + Critic 参数）

训练流程:
    sample_qa() → Actor 生成回答 → 计算 log_probs → 
    Reward Model 打分 → GAE 计算优势 → PPO 更新参数

继承关系:
    LLM_Foundation → RLAlgorithmBase → AlgorithmBase
"""

import os, time, torch, json, random
import numpy as np
from UTIL.colorful import *
from config import GlobalConfig
from UTIL.tensor_ops import repeat_at
from ALGORITHM.common.rl_alg_base import RLAlgorithmBase
from ALGORITHM.common.logit2act import Logit2Act
from .temp import sample_good_QA_from_turns, get_log_prob, get_log_probs_with_input_ids
from UTIL.tensor_ops import repeat_at, _2tensor, scatter_righthand
from .temp import RewardBySimilarity, gae_vectorize
from .bridge_llm import ChatGLMCritic
from pathlib import Path
from torch.optim import Adam
from .temp import tokenize_qa
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 算法配置类 —— 可通过 JSONC 配置文件注入覆盖
# ============================================================
class AlgorithmConfig:
    '''
    算法超参数配置，所有字段均可通过 JSONC 配置文件在运行时注入覆盖。
    （参见 UTIL.config_args 了解配置注入机制）

    配置注入示例 (JSONC):
        "ALGORITHM.llm.foundation.py->AlgorithmConfig": {
            "gamma": 0.99,
            "lr": 1e-4
        }
    '''
    # ---------- PPO 基础参数 ----------
    gamma = 0.99                   # 折扣因子
    tau = 0.95                     # GAE lambda 参数（偏差-方差权衡）
    train_traj_needed = 512        # 每次训练所需的最小轨迹数

    # ---------- 数据集与模型路径 ----------
    dataset_path = './ALGORITHM/llm/profile_instance.json.insert.json'  # 训练数据（Q&A 配对 JSON）
    model_path = "/home/hmp/Miraclemarvel55_RLHF/chatglm_6b"             # ChatGLM 预训练模型路径

    # ---------- 生成参数 ----------
    max_source_length = 64         # 输入 prompt 的最大 token 长度
    mini_batch_size = 18           # 每批次采样的样本数
    max_gen_tokens = 64            # 每次生成的最大 token 数量

    # ---------- 调试 ----------
    debug = False                  # 调试模式开关

    # ---------- 多 GPU 设备配置 ----------
    device_override = "cuda:0,1"   # 覆盖全局设备设置（如需多卡）
    device_main = 'cuda:1'         # 主 GPU（运行 Actor + Critic + Reward Model）
    device_secondary = 'cuda:0'    # 次 GPU（运行 Reference Model，与主模型分开减少显存争用）

    # ---------- 模型保存 ----------
    save_step = 50                 # 每隔多少步保存一次模型


def override_cuda_settings(AlgorithmConfig):
    """
    覆盖全局 CUDA 设备设置。

    当 algorithm 需要不同于 GlobalConfig 的 GPU 设置时（例如多团队使用不同 GPU），
    此函数会重新初始化 GPU 环境。

    工作流程:
        1. 检查 AlgorithmConfig.device_override 是否为 "no-override"
        2. 断言 GlobalConfig.device 为 'cpu'（防止设备冲突）
        3. 将 GlobalConfig.device 设置为 AlgorithmConfig 指定的设备
        4. 重新调用 main.pytorch_gpu_init() 初始化 GPU
        5. 刷新 tensor_ops 中缓存的 CUDA 设置
    """
    if AlgorithmConfig.device_override != "no-override":
        # 确保全局设备设置为 cpu，避免设备冲突
        assert GlobalConfig.device == 'cpu', \
            "please set GlobalConfig.device=cpu if you want to use different GPUs for different teams"
        
        # 将全局设备覆盖为 algorithm 指定的设备
        GlobalConfig.device = AlgorithmConfig.device_override
        
        # 重新初始化 GPU（设置 CUDA_VISIBLE_DEVICES 等）
        from main import pytorch_gpu_init
        pytorch_gpu_init(GlobalConfig)
        
        # 刷新 tensor_ops 中的 CUDA 缓存
        from UTIL.tensor_ops import cuda_cfg
        cuda_cfg.read_cfg()


# ============================================================
# LLM 强化学习算法主类
# ============================================================
class LLM_Foundation(RLAlgorithmBase):
    """
    基于 ChatGLM 的 RLHF 强化学习微调框架。

    将 HMAP 强化学习框架扩展到 LLM 微调领域，每个生成步骤对应一个决策步骤。
    支持 PPO 算法进行策略优化，同时使用 KL 散度约束防止策略退化。

    关键组件:
        - llm_model: Actor 策略网络（ChatGLM-6B）
        - llm_model_ref: 参考模型（冻结，用于 KL 散度约束）
        - reward_model: 基于 BERT 语义相似度的奖励模型
        - critic: 基于裁剪版 ChatGLM 的价值网络
        - optimizer: Adam 优化器
    """

    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        """
        初始化 LLM 强化学习框架。

        参数:
            n_agent (int): 智能体数量（LLM 场景中固定为 1）
            n_thread (int): 并行线程数
            space (dict): 动作空间和观测空间定义
            mcv: 日志记录器
            team (int): 团队编号

        工作流程:
            1. 覆盖 CUDA 设备设置（如需特定 GPU）
            2. 加载训练数据集（Q&A 配对 JSON）
            3. 展平数据集为统一格式
            4. 加载 Actor 模型（ChatGLM-6B，部分可训练）
            5. 加载 Reference 模型（冻结，用于 KL 约束）
            6. 初始化奖励模型、Critic、优化器
        """
        # 步骤1: 覆盖 CUDA 设置为 algorithm 指定的多 GPU 方案
        override_cuda_settings(AlgorithmConfig)
        from .bridge_llm import load_llm_model

        self.n_agent = n_agent

        # 步骤2: 加载训练数据集（JSON 格式的 Q&A 配对）
        self.data_set = json.loads(
            Path(AlgorithmConfig.dataset_path).read_text(encoding="utf8")
        )

        # 步骤3: 将原始数据集展平为标准化的样本集合
        self.flat_samples(self.data_set)

        # 步骤4: 加载 Actor 模型（完整 ChatGLM-6B，部分层可训练）
        # full_head=True: 加载完整的 ChatGLMForConditionalGeneration（含 lm_head）
        self.llm_model, self.tokenizer = load_llm_model(
            full_head=True, device=AlgorithmConfig.device_main
        )

        # 步骤5: 加载 Reference 模型（用于 KL 散度约束）
        # tokenizer=False: 不需要重复加载分词器
        self.llm_model_ref, _ = load_llm_model(
            full_head=True, tokenizer=False, device=AlgorithmConfig.device_secondary
        )
        # 冻结 Reference 模型全部参数（不参与梯度更新）
        self.llm_model_ref.requires_grad_(False)

        # 步骤6: 初始化奖励模型（基于 BERT 的语义相似度）
        self.reward_model = RewardBySimilarity(device=AlgorithmConfig.device_main)

        # 步骤7: 初始化 Critic 价值网络（裁剪版 ChatGLM + 线性输出头）
        self.critic = ChatGLMCritic(device=AlgorithmConfig.device_main)

        # 步骤8: 设置优化器 —— 同时优化 Actor 的可训练参数 + Critic 全部参数
        optimize_params = self.llm_model.training_para_list + list(self.critic.parameters())
        self.optimizer = Adam(optimize_params, lr=1e-4, eps=1e-3)

        # 步骤9: 初始化 Logit2Act 处理器（兼容 HMAP 接口）
        self.logic_processor = Logit2Act()

        # 重复加载数据集（保留，可能有副作用）
        self.data_set = json.loads(
            Path(AlgorithmConfig.dataset_path).read_text(encoding="utf8")
        )
        self.mcv = mcv

    def flat_samples(self, data_set):
        """
        将原始数据集展平为标准化的样本集合。

        原始数据格式是嵌套列表：
            [
                [{"question": "...", "good_ans": [...], "bad_ans": [...]}],
                ...
            ]

        展平后格式（numpy 对象数组）:
            [
                {'question': str, 'good_ans_demos': list, 'bad_ans_demos': list, 'score': 1},
                ...
            ]

        参数:
            data_set (list): 原始 JSON 数据集
        """
        self.data_set_collection = []
        for i in range(len(data_set)):
            # 从嵌套结构中提取 question 和好/坏回答
            question = data_set[i][0]['question']
            good_ans = data_set[i][0]['good_ans']
            bad_ans = data_set[i][0]['bad_ans']
            # 构建标准化样本（后续采样时使用）
            self.data_set_collection.append({
                'question': question,
                'good_ans_demos': good_ans,    # 好的回答示例（正样本）
                'bad_ans_demos': bad_ans,      # 坏的回答示例（负样本）
                'score': 1                     # 初始分数（暂未使用）
            })

        # 转换为 numpy 对象数组以支持随机索引采样
        self.data_set_collection = np.array(self.data_set_collection, dtype=object)
        return

    def sample_qa(self):
        """
        从数据集中采样一批 Q&A 样本，并进行 tokenization 和 padding。

        工作流程:
            1. 如果未初始化采样器，创建 BatchSampler 用于随机小批量采样
            2. 尝试获取下一批样本索引；若 epoch 结束则重置采样器
            3. 对每个样本：
               a. 随机选择一个 good_ans_demo 作为 SFT 监督信号
               b. 构建 QA prompt（问+答格式）：用于计算 log_probs_sft_sim
               c. 构建 Q prompt（仅问题格式）：用于 Actor 生成回答
            4. 对所有序列进行 padding 对齐

        返回值:
            dict: 包含以下字段
                - token_qa_prompt_array: padded 的 QA token 序列
                - token_q_prompt_array: padded 的 Q token 序列
                - tokenlen_qa_pad: QA 序列的 length
                - tokenlen_q_pad: Q 序列的 length
                - tokenlen_a_pad: 回答部分的 length (= QA_len - Q_len)
                - good_ans_demos / bad_ans_demos: 好/坏回答示例
                - good_ans_demo: 本次随机选择的好回答（用于 SFT 模拟）
        """
        # ---------- 步骤1: 初始化/重置采样器 ----------
        if not hasattr(self, 'sampler'):
            from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
            big_batch_size = len(self.data_set_collection)
            # 创建小批量随机采样器（drop_last=True 丢弃最后不足 batch 的样本）
            self.sampler = BatchSampler(
                SubsetRandomSampler(range(big_batch_size)),
                AlgorithmConfig.mini_batch_size, drop_last=True
            )
            self.sampler = iter(self.sampler)

        # ---------- 步骤2: 获取本批次的样本索引 ----------
        try:
            indices = next(self.sampler)
        except StopIteration:
            # 一个 epoch 结束，重新初始化采样器
            from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
            big_batch_size = len(self.data_set_collection)
            self.sampler = BatchSampler(
                SubsetRandomSampler(range(big_batch_size)),
                AlgorithmConfig.mini_batch_size, drop_last=True
            )
            self.sampler = iter(self.sampler)
            indices = next(self.sampler)

        # ---------- 步骤3: 获取样本数据 ----------
        samples = self.data_set_collection[indices]
        pad_id = self.tokenizer.convert_tokens_to_ids("<pad>")  # padding token ID

        query = [s['question'] for s in samples]
        good_ans_demos = [s['good_ans_demos'] for s in samples]
        bad_ans_demos = [s['bad_ans_demos'] for s in samples]

        # ---------- 步骤4: 初始化结果容器 ----------
        res = {
            "token_qa_prompt_array": [],    # QA 格式的 token 序列（用于 SFT 模拟）
            "token_q_prompt_array": [],     # Q 格式的 token 序列（用于 Actor 生成）
            "tokenlen_qa_prompt_array": [], # QA 序列的长度
            "tokenlen_q_prompt_array": [],  # Q 序列的长度
            "good_ans_demos": [],
            "bad_ans_demos": [],
            "good_ans_demo": [],
        }

        # ---------- 步骤5: 逐个样本进行 tokenization ----------
        for i, q in enumerate(query):
            # 5.1 从好回答列表中随机选择一个作为本轮的 SFT 监督信号
            good_ans_demo = random.choice(good_ans_demos[i])

            # 5.2 QA prompt: 将 (问题, 好回答) 作为历史对话进行 tokenize
            # 用于后续计算 SFT 监督的 log_probs
            token_qa_prompt, gen_len, prompt = tokenize_qa(
                self.tokenizer, query="", history=[[q, good_ans_demo]]
            )
            token_qa_prompt = token_qa_prompt['input_ids'].tolist()[0]
            res["token_qa_prompt_array"].append(token_qa_prompt)
            res["tokenlen_qa_prompt_array"].append(len(token_qa_prompt))

            # 5.3 Q prompt: 仅 tokenize 问题部分
            # 用于 Actor 模型生成回答
            token_q_prompt, gen_len, prompt = tokenize_qa(
                self.tokenizer, query=q, history=[]
            )
            token_q_prompt = token_q_prompt['input_ids'].tolist()[0]
            res["token_q_prompt_array"].append(token_q_prompt)
            res["tokenlen_q_prompt_array"].append(len(token_q_prompt))

            # 保存 good/bad 示例供奖励模型使用
            res["good_ans_demo"].append(good_ans_demo)
            res["good_ans_demos"].append(good_ans_demos[i])
            res["bad_ans_demos"].append(bad_ans_demos[i])

        # ---------- 步骤6: padding 对齐（使 batch 内所有序列等长）---------
        def pad(arr):
            """将序列列表通过左侧填充 pad_id 对齐到最大长度"""
            len_list = [len(token_qa_prompt) for i, token_qa_prompt in enumerate(arr)]
            max_len = max(len_list)
            for i, token_qa_prompt in enumerate(arr):
                # 在序列左侧填充 pad_id（左侧填充保持有效 token 在右侧对齐）
                arr[i] = [pad_id] * (max_len - len_list[i]) + token_qa_prompt
            return np.array(arr)

        res["token_qa_prompt_array"] = pad(res["token_qa_prompt_array"])
        res["token_q_prompt_array"] = pad(res["token_q_prompt_array"])
        res["tokenlen_q_pad"] = res["token_q_prompt_array"].shape[-1]
        res["tokenlen_qa_pad"] = res["token_qa_prompt_array"].shape[-1]
        res["tokenlen_a_pad"] = res["tokenlen_qa_pad"] - res["tokenlen_q_pad"]

        return res

    def interact_with_env(self, StateRecall):
        '''
        与环境交互的标准 HMAP 接口。

        这是 RLHF 训练的主循环，每个调用执行以下完整流程:
            1. 采样一批 Q&A 样本
            2. Actor (ChatGLM) 生成回答
            3. 计算生成序列的 log_probs
            4. Reference Model 计算 KL 散度约束
            5. Reward Model 对生成文本打分
            6. Critic 计算状态价值
            7. GAE 计算优势函数
            8. PPO 更新 Actor 和 Critic

        参数:
            StateRecall (dict): HMAP 框架传递的运行状态（含当前观测等）

        返回值:
            tuple: (action, StateRecall) — 兼容 HMAP 框架接口
                action: shape=(1,1) 的占位动作（LLM 场景中实际动作为文本生成）
        '''
        from .temp import tokenize_qa

        # ================================================================
        # 阶段1: 采样 Q&A 数据并进行 tokenization
        # ================================================================
        res = self.sample_qa()

        # ================================================================
        # 阶段2: Actor 模型推理生成（不计算梯度）
        # ================================================================
        with torch.no_grad():
            # ---------- 2.1 生成第一阶段: Actor 回答问题 ----------
            # 将仅包含问题的 prompt 输入 Actor，让模型自回归生成回答
            input_ids = _2tensor(res['token_q_prompt_array']).to(AlgorithmConfig.device_main)
            num_beams, num_return_sequences = 1, 1  # greedy search, 单序列返回
            assert num_beams >= num_return_sequences, \
                "candidates num should greater than returns num"
            gen_method = "greedy_search" if num_beams == 1 else "beam_search"

            # 执行 ChatGLM 的 generate() 进行自回归文本生成
            model_result = self.llm_model.generate(
                input_ids=input_ids,
                do_sample=False,
                num_beams=num_beams,
                max_new_tokens=AlgorithmConfig.max_gen_tokens,
                num_return_sequences=num_return_sequences,
                use_cache=True,
                num_beam_groups=1,
                output_scores=True,            # 输出每一步的 logits 分数
                output_hidden_states=False,
                return_dict_in_generate=True   # 返回结构化结果（含 sequences, scores）
            )

            # 提取生成的完整 token 序列
            sequences1 = model_result.sequences

            # 计算生成序列的 log_probs（用于后续 PPO 的 ratio 计算）
            log_probs1 = get_log_prob(
                generated_outputs=model_result,
                input_ids=input_ids,
                gen_method=gen_method
            )

            # 解码并打印生成的文本（用于监控）
            gen_texts1 = self.tokenizer.batch_decode(sequences1)
            print(gen_texts1[0])

            # ---------- 2.2 SFT 模拟: 使用 QA prompt（含好回答）计算监督 log_probs ----------
            # 将问题+好回答作为完整序列输入，计算该好回答序列的 log_probs
            # 这相当于 SFT (Supervised Fine-Tuning) 的监督信号
            input_ids = _2tensor(res['token_qa_prompt_array']).to(AlgorithmConfig.device_main)
            gen_texts_sft_sim = res["good_ans_demo"]
            log_probs_sft_sim = get_log_probs_with_input_ids(
                self.llm_model, input_ids, res["tokenlen_a_pad"]
            )
            sequences_sft_sim = input_ids

        # ================================================================
        # 阶段3: 合并生成结果和 SFT 模拟结果，构建完整训练 batch
        # ================================================================
        # 将 Actor 生成结果和 SFT 模拟结果拼接在一起
        gen_texts = gen_texts1 + gen_texts_sft_sim
        good_answers_batch = res['good_ans_demos'] + res['good_ans_demos']
        bad_answers_batch = res['bad_ans_demos'] + res['bad_ans_demos']

        # 对齐序列长度（取较短的维度进行截断）
        clip_size = sequences_sft_sim.shape[-1]
        log_clip_size = log_probs_sft_sim.shape[-1]

        sequences = torch.cat(
            (sequences1[..., :clip_size], sequences_sft_sim[..., :clip_size]), 0
        )
        log_probs = torch.cat(
            (log_probs1[..., :log_clip_size], log_probs_sft_sim[..., :log_clip_size]), 0
        )

        # ================================================================
        # 阶段4: 奖励计算
        # ================================================================
        # 使用 RewardBySimilarity 模型计算每个生成文本的终末稀疏奖励
        reward = self.reward_model(
            gen_texts_batch=gen_texts,
            good_answers_batch=good_answers_batch,
            bad_answers_batch=bad_answers_batch
        )

        # 将终末稀疏奖励放置到序列的对应位置（最后一个有效 token 处）
        rewards, masks = self.place_reward(
            res["tokenlen_q_pad"], sequences, reward,
            self.tokenizer.convert_tokens_to_ids("<pad>")
        )

        # 清理 GPU 缓存
        torch.cuda.empty_cache()

        # ================================================================
        # 阶段5: PPO 策略优化
        # ================================================================
        self.ppo(
            ppo_epochs=5,
            sequences=sequences,
            log_probs=log_probs,
            rewards=rewards,
            masks=masks,
            clip_param=0.2
        )

        # ================================================================
        # 阶段6: 定期保存模型
        # ================================================================
        # 构造占位 action（兼容 HMAP 框架接口，LLM 场景实际不使用此 action）
        action = np.zeros(shape=(1, 1))

        # 每隔 save_step 步保存一次模型
        if StateRecall['Current-Obs-Step'][0] % AlgorithmConfig.save_step == 1:
            self.save_model(out_dir=f'RESULT/{GlobalConfig.note}/llm_model')

        # 返回 action 和更新后的状态
        return action, StateRecall

    def save_model(self, out_dir):
        """
        保存训练后的模型（Actor + tokenizer）。

        保存策略:
            - 先复制原始 ChatGLM 权重到目标目录
            - 然后用训练后的权重覆盖（只保存可训练部分的更新）
            - 同时保存 tokenizer

        参数:
            out_dir (str): 输出目录路径
        """
        import shutil
        os.makedirs(out_dir, exist_ok=True)          # 创建输出目录
        model_path = os.path.join(out_dir, 'saved')   # 模型子目录
        shutil.rmtree(model_path, ignore_errors=True) # 清除旧版本

        # 复制原始模型权重作为基础
        shutil.copytree(AlgorithmConfig.model_path, model_path)

        # 用训练后的权重覆盖（仅保存可训练部分）
        self.llm_model.save_pretrained(model_path)
        self.tokenizer.save_pretrained(model_path)

    def place_reward(self, len_of_query, sequences, reward, pad_id):
        """
        将终末稀疏奖励放置到序列中的正确位置。

        强化学习中，奖励通常在 episode 结束时给出。在文本生成场景中，
        奖励在生成完整个回答后给出，位置是回答部分的最后一个有效 token。

        工作流程:
            1. 初始化 rewards 矩阵为 NaN（所有位置无效）
            2. 将非 pad 位置设为 0（有效 token 位置的即时奖励为 0）
            3. 将 query 部分设为 NaN（query 不参与奖励计算）
            4. 找到每个序列的回答结束位置
            5. 将终末奖励 scatter 到结束位置
            6. 将剩余 NaN 替换为 0

        参数:
            len_of_query (int): query 部分的长度（前面这段不计算奖励）
            sequences (torch.Tensor): token 序列，shape=(batch, seq_len)
            reward (torch.Tensor): 终末稀疏奖励，shape=(batch,)
            pad_id (int): padding token 的 ID

        返回值:
            tuple: (rewards, masks)
                - rewards: 放置好奖励的矩阵，shape=(batch, seq_len)
                - masks: 有效 token 的掩码，shape=(batch, seq_len)
        """
        # 步骤1: 初始化 rewards 为 NaN
        rewards = torch.zeros_like(sequences, dtype=reward.dtype, device=reward.device) + np.nan

        # 步骤2: 非 pad token 位置设即时奖励为 0
        rewards[sequences != pad_id] = 0

        # 步骤3: query 部分设为 NaN（不参与奖励计算）
        rewards[..., :len_of_query] = np.nan

        # 步骤4: 创建有效 token 掩码
        masks = ~torch.isnan(rewards)

        # 步骤5: 找到每个序列的回答结束位置
        sentence_end_point = (~torch.isnan(rewards)).sum(-1) + len_of_query - 1

        # 步骤6: 将终末奖励 scatter 到结束位置
        rewards = scatter_righthand(rewards, reward, sentence_end_point.unsqueeze(-1), check=True)

        # 步骤7: 将剩余 NaN 替换为 0
        rewards = torch.nan_to_num(rewards, 0)

        return rewards, masks

    def ppo(self, ppo_epochs, sequences, log_probs, rewards, masks, clip_param):
        """
        PPO (Proximal Policy Optimization) 策略优化。

        实现标准的 PPO-Clip 算法，同时包含以下损失项:
            1. Actor Loss: 裁剪的 surrogate 目标函数
            2. Critic Loss: 价值函数估计的 MSE
            3. KL Divergence Loss: 防止策略与 Reference 模型偏离过远

        工作流程:
            for each PPO epoch:
                1. 计算当前策略下序列中每个 token 的 log_probs
                2. 计算 Reference 模型下的 log_probs（用于 KL 散度）
                3. Critic 计算每个 token 的状态价值 V(s)
                4. GAE 计算优势函数
                5. 计算 PPO ratio = exp(new_log_probs - old_log_probs)
                6. 计算裁剪的 surrogate 损失
                7. 计算价值损失 (MSE)
                8. 计算 KL 散度损失
                9. 反向传播并更新参数

        参数:
            ppo_epochs (int): PPO 更新轮数
            sequences (torch.Tensor): token 序列
            log_probs (torch.Tensor): 采样时的旧 log_probs（用于 ratio 计算）
            rewards (torch.Tensor): 奖励矩阵
            masks (torch.Tensor): 有效 token 掩码
            clip_param (float): PPO 裁剪参数 epsilon
        """
        for ppo_epoch in range(ppo_epochs):
            # ---------- 步骤1: 计算当前策略下的新 log_probs ----------
            new_log_probs = get_log_probs_with_input_ids(
                self.llm_model, sequences, log_probs.shape[1]
            )

            # ---------- 步骤2: 计算 Reference 模型下的 log_probs（用于 KL 散度）----------
            with torch.no_grad():
                new_log_probs_ref = get_log_probs_with_input_ids(
                    self.llm_model_ref,
                    sequences.to(self.llm_model_ref.device),
                    log_probs.shape[1]
                )

            # ---------- 步骤3: Critic 计算状态价值 ----------
            input_ids_critic = sequences.to(AlgorithmConfig.device_main)
            values = self.critic(input_ids=input_ids_critic)

            # ---------- 步骤4: GAE 计算优势函数 ----------
            gae = gae_vectorize(values=values, rewards=rewards, masks=masks)
            # 根据参考输出的长度截断优势值
            advantages = gae[:, -log_probs.shape[-1]:].to(new_log_probs.device)

            # ---------- 步骤5: 计算时序差分误差（作为价值估计的偏差）----------
            value_estimator_delta = advantages

            # ---------- 步骤6: 计算 PPO ratio ----------
            # ratio = π_new(a|s) / π_old(a|s)
            ratio = (new_log_probs - log_probs).exp()

            # 如果 ratio 出现无穷值，提前终止该 epoch（数值不稳定）
            if torch.isinf(ratio).any():
                break

            # ---------- 步骤7: 计算裁剪的 surrogate 目标 ----------
            surr1 = ratio * advantages                                   # 未裁剪项
            surr2 = torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param) * advantages  # 裁剪项
            actor_loss = -torch.min(surr1, surr2).mean()                 # PPO-Clip 目标

            # ---------- 步骤8: 计算 Critic 价值损失 (MSE) ----------
            critic_loss = value_estimator_delta.square().mean()

            # ---------- 步骤9: 计算 KL 散度约束损失 ----------
            # KL(π_new || π_ref) 防止策略与原始模型偏离太远
            kl_div_loss = F.kl_div(
                new_log_probs_ref.to(new_log_probs.device),
                new_log_probs,
                log_target=True,
                reduction="none"
            ).mean()

            # ---------- 步骤10: 组合总损失并优化 ----------
            # 总损失 = Critic损失 + Actor损失 + KL散度损失 * 0.001
            loss = critic_loss + actor_loss + kl_div_loss * 0.001

            # 记录训练指标到日志
            self.mcv.rec(critic_loss.item(), 'critic_loss')
            self.mcv.rec(actor_loss.item(), 'actor_loss')
            self.mcv.rec(kl_div_loss.item(), 'kl_div_loss')
            self.mcv.rec_show()

            # 反向传播和参数更新
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            print("loss", loss.item())
