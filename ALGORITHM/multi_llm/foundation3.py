"""
foundation3.py - 多 LLM 强化学习算法基础框架（v3 版本）

多 LLM 强化学习算法的第三个版本迭代。

与 V2 (foundation.py) 的主要区别:
    1. 使用 ChatGLM 自身模型进行奖励评估（非 GPT API）
    2. 包含高温 Launcher 模型 + 主模型 + 奖励模型三个 ChatGLM 实例
    3. 简化了训练流程（不包含 SFT 数据集积累阶段）
    4. 奖励基于"是否夹杂英文"等简单规则

核心流程:
    1. Launcher 使用高温 beam search 生成多样化问题
    2. Main LLM 用 greedy search 回答问题
    3. Reward LLM 评估回答质量（如是否夹杂英文）
    4. PPO 更新策略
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
import void_terminal as vt

# void_terminal 配置（使用 Azure GPT-3.5）
vt.set_conf(key="API_KEY", value="6424e9d19e674092815cea1cb35e67a5")
vt.set_conf(key="AZURE_ENDPOINT", value="https://rhtjjjjjj.openai.azure.com/")
vt.set_conf(key="AZURE_ENGINE", value="qqwe")
vt.set_conf(key="LLM_MODEL", value="azure-gpt-3.5")


class Generator:
    """生成器协程包装器"""
    def __init__(self, gen):
        self.gen = gen

    def __iter__(self):
        self.value = yield from self.gen


class AlgorithmConfig:
    '''
        AlgorithmConfig: 算法超参数配置。
        可通过 JSONC 配置文件在运行时注入覆盖。
    '''
    # ---------- PPO 基础参数 ----------
    gamma = 0.99
    tau = 0.95
    train_traj_needed = 512

    # ---------- 模型路径与生成参数 ----------
    dataset_path = './ALGORITHM/llm/profile_instance.json.insert.json'
    model_path = "/home/hmp/Miraclemarvel55_RLHF/chatglm_6b"
    max_source_length = 100
    max_gen_tokens = 100
    mini_batch_size = 18
    debug = False

    # ---------- 多 GPU 配置 ----------
    device_override = "cuda:0,1"
    device_launcher_llm = 'cuda:0'   # 高温模型（提问）
    device_main_llm = 'cuda:1'       # 主模型（回答）
    device_reward_llm = 'cuda:0'     # 奖励模型（评估）

    save_step = 50


def override_cuda_settings(AlgorithmConfig):
    """覆盖全局 CUDA 设备设置"""
    if AlgorithmConfig.device_override != "no-override":
        assert GlobalConfig.device == 'cpu', \
            "please set GlobalConfig.device=cpu if you want to use different GPUs for different teams"
        GlobalConfig.device = AlgorithmConfig.device_override
        from main import pytorch_gpu_init
        pytorch_gpu_init(GlobalConfig)
        from UTIL.tensor_ops import cuda_cfg
        cuda_cfg.read_cfg()


class LLM_Foundation(RLAlgorithmBase):
    """
    多 LLM 强化学习算法主类（V3 版本）。

    不依赖 GPT API，完全使用本地 ChatGLM 模型完成
    问题生成、问答、奖励评估全过程。

    核心架构:
        - Launcher LLM: 冻结 + 高温 sampling → 多样化问题
        - Main LLM: 可训练 + LoRA → 回答问题
        - Reward LLM: 冻结 → 评估回答质量
        - Critic: 裁剪版 ChatGLM → 状态价值估计
    """

    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        """
        初始化 V3 多 LLM 框架。

        工作流程:
            1. 覆盖 CUDA 设置
            2. 加载 Launcher 模型（高温，冻结）
            3. 加载 Main 模型（可训练，LoRA）
            4. 加载 Critic 模型（裁剪）
            5. 创建优化器
        """
        # 步骤1: 覆盖 CUDA 设置
        override_cuda_settings(AlgorithmConfig)
        self.n_agent = n_agent

        # 步骤2: 话题列表
        self.topics = [
            "房价过高", "内卷", "AI威胁", "量子计算",
            "房地产调控", "汇率", "视觉中国", "守望先锋",
        ]

        # 步骤3: 加载模型加载函数
        from .bridge_llm import load_static_model, load_trainable_model, \
            load_trainable_headless_model

        # 步骤4: 加载高温 Launcher（冻结，多样化问题生成）
        self.launcher_llm_model, self.tokenizer = load_static_model(
            device=AlgorithmConfig.device_launcher_llm
        )

        # 步骤5: 加载主模型（可训练，LoRA 微调）
        self.main_llm_model, _ = load_trainable_model(
            device=AlgorithmConfig.device_main_llm
        )

        # 步骤6: 初始化 Critic
        self.critic = ChatGLMCritic(device=AlgorithmConfig.device_main_llm)

        # 步骤7: 创建优化器
        optimize_params = self.main_llm_model.training_para_list + \
                          list(self.critic.parameters())
        self.optimizer = Adam(optimize_params, lr=1e-4, eps=1e-3)

        # 步骤8: Logit2Act 占位
        self.logic_processor = Logit2Act()
        self.mcv = mcv

    def topic_launcher_propose_question(self):
        """
        使用高温 Launcher 模型生成多样化问题。

        策略: 提高温度 (temperature=2.5) + beam search (num_beams=4)，
        使得生成的问题更多样化、更有创造性。

        工作流程:
            1. 随机选择话题
            2. 构造话题 prompt: "针对{话题}话题，提出一个引人深思的问题。限20字。"
            3. 生成5个候选问题
            4. 解码并返回

        返回值:
            list: 生成的问题文本列表
        """
        def pad(arr):
            pad_id = self.tokenizer.convert_tokens_to_ids("<pad>")
            len_list = [len(token_qa_prompt) for i, token_qa_prompt in enumerate(arr)]
            max_len = max(len_list)
            for i, token_qa_prompt in enumerate(arr):
                arr[i] = [pad_id] * (max_len - len_list[i]) + token_qa_prompt
            return np.array(arr)

        # 步骤1: 构造话题 prompt
        token_q_prompt_array = []
        for _ in range(5):
            prompt = f"针对\"{random.choice(self.topics)}\"话题，提出一个引人深思的问题。限20字。"
            token_q_prompt, gen_len, _ = tokenize_qa(
                self.tokenizer, query=prompt, history=[]
            )
            token_q_prompt = token_q_prompt['input_ids'].tolist()[0]
            token_q_prompt_array.append(token_q_prompt)
        token_q_prompt_array = pad(token_q_prompt_array)

        # 步骤2: 高温 beam search 生成
        num_beams = 4
        num_return_sequences = 2
        input_ids = _2tensor(token_q_prompt_array).to(AlgorithmConfig.device_launcher_llm)
        question_token_len = input_ids.shape[-1]

        model_result = self.launcher_llm_model.generate(
            input_ids=input_ids,
            do_sample=True,       # 采样模式（非贪心）
            num_beams=num_beams,
            max_new_tokens=AlgorithmConfig.max_gen_tokens,
            num_return_sequences=num_return_sequences,
            use_cache=True,
            num_beam_groups=1,
            output_scores=False,
            temperature=2.50,     # 高温 → 更多样化的输出
            output_hidden_states=False,
            return_dict_in_generate=True
        )

        # 步骤3: 解码
        sequences = model_result.sequences
        gen_texts = self.tokenizer.batch_decode(sequences)
        gen_texts_answer_only = self.tokenizer.batch_decode(
            sequences[:, question_token_len:]
        )

        for c in gen_texts_answer_only:
            print(c)

        return gen_texts_answer_only

    def main_llm_answer_question(self, topic_launcher_questions):
        """
        使用主模型回答问题（greedy search）。

        工作流程:
            1. 将问题列表 tokenize + padding
            2. Greedy search 生成回答
            3. 提取 log_probs（供 PPO 使用）
            4. 解码

        参数:
            topic_launcher_questions (list): 问题列表

        返回值:
            tuple: (sequences, log_probs, answer_texts, question_token_len)
        """
        def pad(arr):
            pad_id = self.tokenizer.convert_tokens_to_ids("<pad>")
            len_list = [len(token_qa_prompt) for i, token_qa_prompt in enumerate(arr)]
            max_len = max(len_list)
            for i, token_qa_prompt in enumerate(arr):
                arr[i] = [pad_id] * (max_len - len_list[i]) + token_qa_prompt
            return np.array(arr)

        # 步骤1: tokenize 问题
        token_q_prompt_array = []
        for q in topic_launcher_questions:
            token_q_prompt, gen_len, prompt = tokenize_qa(
                self.tokenizer, query=q + '\n请用一句话回答。', history=[]
            )
            token_q_prompt = token_q_prompt['input_ids'].tolist()[0]
            token_q_prompt_array.append(token_q_prompt)
        token_q_prompt_array = pad(token_q_prompt_array)

        # 步骤2: 移到 GPU
        input_ids = _2tensor(token_q_prompt_array).to(AlgorithmConfig.device_main_llm)
        tokenlen_q_pad = question_token_len = input_ids.shape[-1]

        # 步骤3: greedy search
        num_beams = num_return_sequences = 1
        assert num_beams >= num_return_sequences
        gen_method = "greedy_search" if num_beams == 1 else "beam_search"

        main_model_result = self.main_llm_model.generate(
            input_ids=input_ids,
            do_sample=False,
            num_beams=num_beams,
            max_new_tokens=AlgorithmConfig.max_gen_tokens,
            num_return_sequences=num_return_sequences,
            use_cache=True,
            num_beam_groups=1,
            output_scores=True,
            output_hidden_states=False,
            return_dict_in_generate=True
        )

        # 步骤4: 提取结果
        main_sequences = main_model_result.sequences
        main_log_probs = get_log_prob(
            generated_outputs=main_model_result,
            input_ids=input_ids,
            gen_method=gen_method
        )
        main_gen_texts = self.tokenizer.batch_decode(main_sequences)
        main_gen_texts_only_answer = self.tokenizer.batch_decode(
            main_sequences[:, question_token_len:]
        )

        for c in main_gen_texts_only_answer:
            print(c)

        return main_sequences, main_log_probs, main_gen_texts_only_answer, tokenlen_q_pad

    def reward_eval_answer_question(self, topic_launcher_questions, main_gen_texts_only_answer):
        """
        使用 GPT API 评估回答质量。

        对每个 (问题, 回答) 对，询问 GPT 以下问题:
            "以上文本的回答部分是否通俗，让中学学历的人也能看懂？"
        
        回答 "是" → 奖励 0.0
        回答 "否" → 奖励 -1.0（扣分，去鼓励模型生成更通俗的回答）

        参数:
            topic_launcher_questions (list): 问题列表
            main_gen_texts_only_answer (list): 回答列表

        返回值:
            tuple: (gen_texts_answer_only, rewards)
                - rewards: shape=(batch, 1)
        """
        # 步骤1: 调用 GPT API
        from void_terminal.crazy_functions.crazy_utils import \
            request_gpt_model_multi_threads_with_very_awesome_ui_and_high_efficiency

        inputs_array = []
        history_array = []
        preference = '是'

        # 1.1 构造评估 prompt
        for q, a in zip(topic_launcher_questions, main_gen_texts_only_answer):
            inputs = (
                f"问题：{q}\n\n回答：{a}\n\n"
                f"判断：以上文本的回答部分是否通俗，让中学学历的人也能看懂？"
                f"仅回答\"是\"或\"否\"。"
            )
            inputs_array.append(inputs)
            history_array.append([])

        # 1.2 并发请求 GPT
        default_args = vt.get_plugin_default_kwargs()
        results = \
            request_gpt_model_multi_threads_with_very_awesome_ui_and_high_efficiency(
                inputs_array, inputs_array,
                default_args["llm_kwargs"],
                default_args["chatbot_with_cookie"],
                history_array,
                ["仅回答\"是\"或\"否\"" for _ in inputs_array],
                refresh_interval=0.2,
                scroller_max_len=30,
                handle_token_exceed=True,
                show_user_at_complete=False,
            )

        # 步骤2: 处理返回结果
        gen = Generator(results)
        for i in gen:
            pass
        results = gen.value
        gen_texts_answer_only = results[1::2]

        for c in gen_texts_answer_only:
            print(c)

        # 步骤3: 根据 GPT 回复分配奖励
        rewards = []
        for c in gen_texts_answer_only:
            if c.startswith(preference):  # "是" → 通俗
                rewards.append(0.0)
            else:                         # "否" → 不通俗
                rewards.append(-1.0)

        # 步骤4: 保存到日志文件
        with open(f'RESULT/{GlobalConfig.note}/hmp_generated_datasets.jsonl',
                  'a', encoding='utf8') as f:
            for q, a, g, r in zip(topic_launcher_questions, main_gen_texts_only_answer,
                                   gen_texts_answer_only, rewards):
                pp = {
                    "topic_launcher_questions": q,
                    "main_gen_texts_only_answer": a,
                    "gen_texts_answer_only": g,
                    "rewards": r,
                }
                write_line = json.dumps(pp, ensure_ascii=False) + '\n'
                f.write(write_line)

        rewards = np.expand_dims(np.array(rewards), -1)
        return gen_texts_answer_only, rewards

    def reward_eval_answer_question_(self, topic_launcher_questions, main_gen_texts_only_answer):
        """
        奖励评估的备选方案（使用 ChatGLM 而非 GPT API）。

        判断回答是否夹杂英文:
            - "否" → 奖励 1.0（点赞，鼓励全中文）
            - "是" → 奖励 0.0

        此版本使用本地 ChatGLM 做奖励评估，不依赖 GPT API。
        （被上面 GPT API 版本取代，效果更好）
        """
        def pad(arr):
            pad_id = self.tokenizer.convert_tokens_to_ids("<pad>")
            len_list = [len(token_qa_prompt) for i, token_qa_prompt in enumerate(arr)]
            max_len = max(len_list)
            for i, token_qa_prompt in enumerate(arr):
                arr[i] = [pad_id] * (max_len - len_list[i]) + token_qa_prompt
            return np.array(arr)

        # 构造评估 prompt
        token_q_prompt_array = []
        for q, a in zip(topic_launcher_questions, main_gen_texts_only_answer):
            prompt = f"问题：{q}\n回答：{a}\n\n以上回答是否包含夹杂英文？仅回答\"是\"或\"否\"。"
            token_q_prompt, gen_len, _ = tokenize_qa(
                self.tokenizer, query=prompt, history=[]
            )
            token_q_prompt = token_q_prompt['input_ids'].tolist()[0]
            token_q_prompt_array.append(token_q_prompt)
        token_q_prompt_array = pad(token_q_prompt_array)

        # ChatGLM 生成评估
        input_ids = _2tensor(token_q_prompt_array).to(AlgorithmConfig.device_reward_llm)
        question_token_len = input_ids.shape[-1]
        num_beams = num_return_sequences = 1
        model_result = self.reward_llm_model.generate(
            input_ids=input_ids,
            do_sample=True,
            num_beams=num_beams,
            max_new_tokens=AlgorithmConfig.max_gen_tokens,
            num_return_sequences=num_return_sequences,
            use_cache=True,
            num_beam_groups=1,
            output_scores=False,
            temperature=0.1,  # 低温 → 确定性评估
            output_hidden_states=False,
            return_dict_in_generate=True
        )
        sequences = model_result.sequences
        gen_texts = self.tokenizer.batch_decode(sequences)
        gen_texts_answer_only = self.tokenizer.batch_decode(
            sequences[:, question_token_len:]
        )

        # 分配奖励
        rewards = []
        for c in gen_texts_answer_only:
            print(c)
            if c.startswith('否'):  # 不含英文 → 好
                rewards.append(1.0)
            else:
                rewards.append(0.0)

        rewards = np.expand_dims(np.array(rewards), -1)
        return gen_texts_answer_only, rewards

    def interact_with_env(self, StateRecall):
        """
        与环境交互的主接口（V3 版本训练循环）。

        每个调用执行一次完整迭代:
        1. Launcher 提出话题问题
        2. Main LLM 回答问题
        3. GPT API 评估奖励
        4. PPO 更新策略
        5. 定期保存模型

        参数:
            StateRecall (dict): HMAP 运行状态

        返回值:
            tuple: (action, StateRecall)
        """
        print('\n\n\n')

        # ==== 阶段1: 生成问题 ====
        with torch.no_grad():
            topic_launcher_questions = self.topic_launcher_propose_question()
        torch.cuda.empty_cache()
        print('-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=--=-=-=-=-')

        # ==== 阶段2: Main LLM 回答问题 ====
        with torch.no_grad():
            main_sequences, main_log_probs, main_gen_texts_only_answer, tokenlen_q_pad = \
                self.main_llm_answer_question(topic_launcher_questions)
        torch.cuda.empty_cache()
        print('-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=--=-=-=-=-')

        # ==== 阶段3: GPT 奖励评估 ====
        with torch.no_grad():
            gen_texts_answer_only, rewards = self.reward_eval_answer_question(
                topic_launcher_questions, main_gen_texts_only_answer
            )
            rewards, masks = self.place_reward(
                tokenlen_q_pad, main_sequences, rewards,
                self.tokenizer.convert_tokens_to_ids("<pad>")
            )
        torch.cuda.empty_cache()
        print('-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=--=-=-=-=-')

        # ==== 阶段4: PPO 更新 ====
        torch.cuda.empty_cache()
        self.ppo(
            ppo_epochs=5, sequences=main_sequences,
            log_probs=main_log_probs, rewards=rewards,
            masks=masks, clip_param=0.2
        )

        # ==== 阶段5: 返回 ====
        action = np.zeros(shape=(1, 1))

        if StateRecall['Current-Obs-Step'][0] % AlgorithmConfig.save_step == 1:
            self.save_model(out_dir=f'RESULT/{GlobalConfig.note}/llm_model')

        return action, StateRecall

    def flat_samples(self, data_set):
        """展平数据集（兼容接口）"""
        self.data_set_collection = []
        for i in range(len(data_set)):
            question = data_set[i][0]['question']
            good_ans = data_set[i][0]['good_ans']
            bad_ans = data_set[i][0]['bad_ans']
            self.data_set_collection.append({
                'question': question,
                'good_ans_demos': good_ans,
                'bad_ans_demos': bad_ans,
                'score': 1
            })
        self.data_set_collection = np.array(self.data_set_collection, dtype=object)

    def sample_qa(self):
        """采样 Q&A 样本（兼容接口）"""
        if not hasattr(self, 'sampler'):
            from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
            big_batch_size = len(self.data_set_collection)
            self.sampler = BatchSampler(
                SubsetRandomSampler(range(big_batch_size)),
                AlgorithmConfig.mini_batch_size, drop_last=True
            )
            self.sampler = iter(self.sampler)

        try:
            indices = next(self.sampler)
        except StopIteration:
            from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
            big_batch_size = len(self.data_set_collection)
            self.sampler = BatchSampler(
                SubsetRandomSampler(range(big_batch_size)),
                AlgorithmConfig.mini_batch_size, drop_last=True
            )
            self.sampler = iter(self.sampler)
            indices = next(self.sampler)

        samples = self.data_set_collection[indices]
        pad_id = self.tokenizer.convert_tokens_to_ids("<pad>")

        query = [s['question'] for s in samples]
        good_ans_demos = [s['good_ans_demos'] for s in samples]
        bad_ans_demos = [s['bad_ans_demos'] for s in samples]

        res = {
            "token_qa_prompt_array": [], "token_q_prompt_array": [],
            "tokenlen_qa_prompt_array": [], "tokenlen_q_prompt_array": [],
            "good_ans_demos": [], "bad_ans_demos": [], "good_ans_demo": [],
        }
        for i, q in enumerate(query):
            good_ans_demo = random.choice(good_ans_demos[i])
            token_qa_prompt, gen_len, prompt = tokenize_qa(
                self.tokenizer, query="", history=[[q, good_ans_demo]]
            )
            token_qa_prompt = token_qa_prompt['input_ids'].tolist()[0]
            res["token_qa_prompt_array"].append(token_qa_prompt)
            res["tokenlen_qa_prompt_array"].append(len(token_qa_prompt))
            token_q_prompt, gen_len, prompt = tokenize_qa(
                self.tokenizer, query=q, history=[]
            )
            token_q_prompt = token_q_prompt['input_ids'].tolist()[0]
            res["token_q_prompt_array"].append(token_q_prompt)
            res["tokenlen_q_prompt_array"].append(len(token_q_prompt))
            res["good_ans_demo"].append(good_ans_demo)
            res["good_ans_demos"].append(good_ans_demos[i])
            res["bad_ans_demos"].append(bad_ans_demos[i])

        def pad(arr):
            len_list = [len(token_qa_prompt) for i, token_qa_prompt in enumerate(arr)]
            max_len = max(len_list)
            for i, token_qa_prompt in enumerate(arr):
                arr[i] = [pad_id] * (max_len - len_list[i]) + token_qa_prompt
            return np.array(arr)

        res["token_qa_prompt_array"] = pad(res["token_qa_prompt_array"])
        res["token_q_prompt_array"] = pad(res["token_q_prompt_array"])
        res["tokenlen_q_pad"] = res["token_q_prompt_array"].shape[-1]
        res["tokenlen_qa_pad"] = res["token_qa_prompt_array"].shape[-1]
        res["tokenlen_a_pad"] = res["tokenlen_qa_pad"] - res["tokenlen_q_pad"]
        return res

    def save_model(self, out_dir):
        """保存 LoRA adapter 权重 + tokenizer"""
        import shutil
        os.makedirs(out_dir, exist_ok=True)
        model_path = os.path.join(out_dir, 'saved')
        shutil.rmtree(model_path, ignore_errors=True)
        # 先复制基础权重，再覆盖 LoRA adapter
        shutil.copytree(AlgorithmConfig.model_path, model_path)
        self.main_llm_model.save_pretrained(model_path)
        self.tokenizer.save_pretrained(model_path)

    def place_reward(self, len_of_query, sequences, reward, pad_id):
        """将终末稀疏奖励放置到序列的正确位置"""
        reward = _2tensor(reward).to(AlgorithmConfig.device_main_llm)
        rewards = torch.zeros_like(sequences, dtype=reward.dtype, device=reward.device) + np.nan
        rewards[sequences != pad_id] = 0
        rewards[..., :len_of_query] = np.nan
        masks = ~torch.isnan(rewards)
        sentence_end_point = (~torch.isnan(rewards)).sum(-1) + len_of_query - 1
        rewards = scatter_righthand(rewards, reward, sentence_end_point.unsqueeze(-1), check=True)
        rewards = torch.nan_to_num(rewards, 0)
        return rewards, masks

    def ppo(self, ppo_epochs, sequences, log_probs, rewards, masks, clip_param):
        """
        PPO 策略优化（简化版）。

        工作流程:
            for each epoch:
                1. 计算新策略 log_probs
                2. Critic 计算价值
                3. GAE 计算优势
                4. PPO-Clip 目标
                5. 反向传播
        """
        for ppo_epoch in range(ppo_epochs):
            # 步骤1: 新策略 log_probs
            new_log_probs = get_log_probs_with_input_ids(
                self.main_llm_model, sequences, log_probs.shape[1]
            )

            # 步骤2: 无 Reference 模型（KL 散度弃用）
            with torch.no_grad():
                new_log_probs_ref = None

            # 步骤3: Critic 价值估计
            input_ids_critic = sequences.to(AlgorithmConfig.device_main_llm)
            values = self.critic(input_ids=input_ids_critic)

            # 步骤4: GAE
            gae = gae_vectorize(values=values, rewards=rewards, masks=masks)
            advantages = gae[:, -log_probs.shape[-1]:].to(new_log_probs.device)

            # 步骤5: PPO surrogate loss
            value_estimator_delta = advantages
            ratio = (new_log_probs - log_probs).exp()
            if torch.isinf(ratio).any():
                break
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = value_estimator_delta.square().mean()

            loss = critic_loss + actor_loss
            if new_log_probs_ref is not None:
                loss += kl_div_loss * 0.001

            self.mcv.rec(critic_loss.item(), 'critic_loss')
            self.mcv.rec(actor_loss.item(), 'actor_loss')
            if new_log_probs_ref is not None:
                self.mcv.rec(kl_div_loss.item(), 'kl_div_loss')
            self.mcv.rec_show()

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            print("loss", loss.item())
