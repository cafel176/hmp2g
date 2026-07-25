"""
foundation.py - 多 LLM 强化学习算法基础框架（集成 GPT API 版）

支持多个大语言模型协同的强化学习框架。与单 LLM 版本相比：
1. 使用 void_terminal (vt) 封装调用 GPT-3.5/4 API，不再局限于 ChatGLM
2. 支持 Topic Launcher（话题生成器）+ Main LLM（主回答模型）双模型架构
3. 集成 SFT 和 RL 两种训练模式
4. 通过 GPT API 进行奖励评估和答案修订

核心架构:
    - TopicLauncher: 使用"高温"模型提出多样化的问题
    - Main LLM: 使用可训练模型回答问题（支持 LoRA 微调）
    - RewardEvaluator: 使用 GPT API 评估回答质量给出奖励
    - Reviser: 使用 GPT API 修订回答，生成 SFT 训练数据
    - Critic: 使用裁剪版 ChatGLM 作为价值网络
"""

import os, time, torch, json, random
import numpy as np
from UTIL.colorful import *
from config import GlobalConfig
from UTIL.tensor_ops import repeat_at
from ALGORITHM.common.rl_alg_base import RLAlgorithmBase
from ALGORITHM.common.logit2act import Logit2Act
from .temp import sample_good_QA_from_turns, get_log_prob, get_log_probs_with_input_ids
from UTIL.tensor_ops import repeat_at, _2tensor, scatter_righthand, my_view
from .temp import RewardBySimilarity, gae_vectorize
from .bridge_llm import ChatGLMCritic
from pathlib import Path
from torch.optim import Adam
from .temp import tokenize_qa
import torch.nn as nn
import torch.nn.functional as F
import void_terminal as vt
from .llm_util_base import VtTopicLauncher, TopicLauncher, RewardEvaluator, Reviser, SimpleDatasetManager

# void_terminal (vt) 是 GPT API 调用库
# 配置 Azure/OpenAI API key 和模型
# vt.set_conf(key="API_KEY", value="6424e9d19e674092815cea1cb35e67a5")
# vt.set_conf(key="AZURE_ENDPOINT", value="https://rhtjjjjjj.openai.azure.com/")
# vt.set_conf(key="AZURE_ENGINE", value="qqwe")
# vt.set_conf(key="LLM_MODEL", value="azure-gpt-3.5")

vt.set_conf(key="API_KEY", value="fk195831-IdP9Pb3W6DCMUIbQwVX6MsSiyxwqybyS")
vt.set_conf(key="LLM_MODEL", value="api2d-gpt-3.5-turbo")


class Generator:
    """生成器包装器：将协程生成器转化为可迭代对象"""
    def __init__(self, gen):
        self.gen = gen

    def __iter__(self):
        self.value = yield from self.gen


class AlgorithmConfig:
    '''
        AlgorithmConfig: 算法超参数配置类。
        可通过 JSONC 配置文件在运行时注入覆盖。
        （详见 UTIL.config_args 的透明注入机制）
    '''
    # ---------- PPO 基础参数 ----------
    gamma = 0.99                   # 折扣因子
    tau = 0.95                     # GAE lambda 参数
    train_traj_needed = 512        # 训练所需最小轨迹数

    # ---------- 数据集与模型 ----------
    dataset_path = './ALGORITHM/llm/profile_instance.json.insert.json'
    model_path = "/home/hmp/Miraclemarvel55_RLHF/chatglm_6b"

    # ---------- 生成参数 ----------
    max_source_length = 100        # 输入最大长度
    max_gen_tokens = 100           # 生成最大 token 数
    mini_batch_size = 16           # RL 小批量大小
    sft_batch_size = 16            # SFT 小批量大小
    debug = False

    # ---------- 多 GPU 设备配置 ----------
    device_override = "cuda:0,1"
    device_launcher_llm = 'cuda:0'   # 高温提问模型（冻结）
    device_main_llm = 'cuda:1'       # 主回答模型（可训练）
    device_reward_llm = 'cuda:0'     # 奖励模型（冻结）

    # ---------- 训练模式 ----------
    enable_rl = False      # 是否启用强化学习（PPO 更新）
    enable_stf = True      # 是否启用 SFT（监督微调）

    # ---------- 模型保存 ----------
    save_step = 50

    # ---------- 话题与提示词 ----------
    topics = [
        "房价过高", "内卷", "AI威胁", "量子计算",
        "房地产调控", "汇率", "字幕组", "网红",
        "GDP", "家庭", "视觉", "守望先锋",
        "金砖国家", "俄罗斯", "月球", "美国中央情报局",
        "被骗到缅北", "平壤", "特斯拉", "未来生活"
    ]
    topic_launcher_prompt = f"针对\"TOPIC_REPLACE\"话题，提出一个引人深思的问题。限20字。"
    reward_model_prompt = f"问题：Q_REPLACE\n\n回答：A_REPLACE\n\n判断：以上文本的回答部分是否通俗，让中学学历的人也能看懂？仅回答\"是\"或\"否\"。"
    reviser_prompt_input = "\n使用抬杠的语气否定该问题的正确性。将你的回复放入json的answer字段，40字以内。"

    dataset_size = 1000  # SFT 数据集目标大小


def override_cuda_settings(AlgorithmConfig):
    """
    根据 AlgorithmConfig 覆盖全局 CUDA 设备设置。

    当 algorithm 需要指定 GPU 时，覆盖 GlobalConfig.device，
    重新初始化 CUDA 环境。
    """
    if AlgorithmConfig.device_override != "no-override":
        assert GlobalConfig.device == 'cpu', \
            "please set GlobalConfig.device=cpu if you want to use different GPUs for different teams"
        GlobalConfig.device = AlgorithmConfig.device_override
        from main import pytorch_gpu_init
        pytorch_gpu_init(GlobalConfig)
        from UTIL.tensor_ops import cuda_cfg
        cuda_cfg.read_cfg()


class LLM_Foundation(RLAlgorithmBase, VtTopicLauncher, RewardEvaluator,
                        Reviser, SimpleDatasetManager):
    """
    多 LLM 强化学习算法主类（多继承版）。

    通过多继承组合以下功能:
        - RLAlgorithmBase: HMAP 强化学习基类
        - VtTopicLauncher: GPT API 话题/问题生成
        - RewardEvaluator: GPT API 奖励评估
        - Reviser: GPT API 答案修订
        - SimpleDatasetManager: 数据集管理

    训练流程（每个 interact_with_env 调用）:
        1. 判断 SFT 数据集大小是否达标
        2. 若不足: 自动生成 Q&A 数据（话题→问答→修订→存储）
        3. 若 enable_sft: 在已有数据集上做 SFT 训练
        4. 若 enable_rl: 用 PPO 做强化学习训练
    """

    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        """
        初始化多 LLM 框架。

        工作流程:
            1. 覆盖 CUDA 设备设置
            2. 加载 Launcher 模型（高温，冻结，用于问题生成）
            3. 加载 Main 模型（可训练，用于问答，支持 LoRA）
            4. 初始化 ChatGLMCritic 价值网络
            5. 创建 Adam 优化器
            6. 立即保存初始 checkpoint
        """
        # 步骤1: 覆盖 CUDA 设备设置
        override_cuda_settings(AlgorithmConfig)
        self.n_agent = n_agent
        self.topics = AlgorithmConfig.topics

        # 步骤2: 导入模型加载函数
        from .bridge_llm import load_static_model, load_trainable_model, load_trainable_headless_model

        # 步骤3: 加载主模型（可训练，含 LoRA）
        self.main_llm_model, self.tokenizer = load_trainable_model(
            device=AlgorithmConfig.device_main_llm
        )

        # 步骤4: 立即保存初始 checkpoint
        self.save_model(out_dir=f'RESULT/{GlobalConfig.note}/llm_model')

        # 步骤5: 加载高温模型（冻结，多样化问题生成）
        self.launcher_llm_model, _ = load_static_model(
            device=AlgorithmConfig.device_launcher_llm
        )

        # 步骤6: 初始化 Critic（裁剪 ChatGLM + 线性输出头）
        self.critic = ChatGLMCritic(device=AlgorithmConfig.device_main_llm)

        # 步骤7: 创建优化器（主模型可训练参数 + Critic 参数）
        optimize_params = self.main_llm_model.training_para_list + \
                          list(self.critic.parameters())
        self.optimizer = Adam(optimize_params, lr=1e-4, eps=1e-3)

        # 步骤8: 初始化 Logit2Act（兼容 HMAP 接口占位）
        self.logic_processor = Logit2Act()
        self.mcv = mcv

    def main_llm_answer_question(self, topic_launcher_questions):
        """
        使用主模型回答问题（批量处理）。

        工作流程:
            1. 将问题列表格式化为 ChatGLM prompt
            2. 左侧 padding 对齐序列长度
            3. 主模型 greedy generate 生成回答
            4. 提取 log_probs 用于后续 PPO
            5. 解码为文本

        参数:
            topic_launcher_questions (list): 问题列表

        返回值:
            tuple: (main_sequences, main_log_probs, main_gen_texts_only_answer, tokenlen_q_pad)
                - main_sequences: token 序列 tensor
                - main_log_probs: 每步的 log_prob
                - main_gen_texts_only_answer: 回答文本列表
                - tokenlen_q_pad: 问题部分的 token 长度
        """
        # ---------- 步骤1: 定义左侧 padding 函数 ----------
        def pad(arr):
            pad_id = self.tokenizer.convert_tokens_to_ids("<pad>")
            len_list = [len(token_qa_prompt) for i, token_qa_prompt in enumerate(arr)]
            max_len = max(len_list)
            for i, token_qa_prompt in enumerate(arr):
                arr[i] = [pad_id] * (max_len - len_list[i]) + token_qa_prompt
            return np.array(arr)

        # ---------- 步骤2: 将问题列表 tokenize 并 padding ----------
        token_q_prompt_array = []
        for q in topic_launcher_questions:
            token_q_prompt, gen_len, prompt = tokenize_qa(
                self.tokenizer, query=q, history=[]
            )
            token_q_prompt = token_q_prompt['input_ids'].tolist()[0]
            token_q_prompt_array.append(token_q_prompt)
        token_q_prompt_array = pad(token_q_prompt_array)

        # ---------- 步骤3: 移动到 GPU ----------
        input_ids = _2tensor(token_q_prompt_array).to(AlgorithmConfig.device_main_llm)
        tokenlen_q_pad = question_token_len = input_ids.shape[-1]

        # ---------- 步骤4: 设置生成参数 ----------
        num_beams = num_return_sequences = 1  # greedy search
        assert num_beams >= num_return_sequences
        gen_method = "greedy_search"

        # ---------- 步骤5: 执行生成 ----------
        main_model_result = self.main_llm_model.generate(
            input_ids=input_ids,
            do_sample=False,
            num_beams=num_beams,
            max_new_tokens=AlgorithmConfig.max_gen_tokens,
            num_return_sequences=num_return_sequences,
            use_cache=True,
            num_beam_groups=1,
            output_scores=True,           # 需要 scores 计算 log_probs
            output_hidden_states=False,
            return_dict_in_generate=True
        )

        # ---------- 步骤6: 提取结果 ----------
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

        # 打印生成的回答
        for c in main_gen_texts_only_answer:
            print(c)

        return main_sequences, main_log_probs, main_gen_texts_only_answer, tokenlen_q_pad

    def main_llm_sft(self, n_step):
        """
        对主模型进行 SFT (Supervised Fine-Tuning) 训练。

        使用 self.read_ds(tag='sft') 读取之前生成并修订好的问答数据，
        对主模型进行监督微调（标准语言模型交叉熵损失）。

        工作流程:
            1. 读取 SFT 数据集（问题 + 修订后的好回答）
            2. for _ in range(n_step):
               a. 随机采样一个 mini-batch
               b. 格式化为 QA prompt（含回答部分，用于 SFT）
               c. 计算语言模型交叉熵损失
               d. 反向传播更新参数

        参数:
            n_step (int): SFT 训练步数
        """
        from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

        # 步骤1: 读取 SFT 数据集
        dataset = self.read_ds(tag='sft')

        for _ in range(n_step):
            # ---------- 步骤2: 随机采样 ----------
            big_batch_size = len(dataset)
            self.sampler = BatchSampler(
                SubsetRandomSampler(range(big_batch_size)),
                AlgorithmConfig.sft_batch_size,
                drop_last=False
            )
            self.sampler = iter(self.sampler)
            indices = next(self.sampler)
            samples = dataset[indices]

            # ---------- 步骤3: 定义 padding 函数 ----------
            def pad(arr):
                pad_id = self.tokenizer.convert_tokens_to_ids("<pad>")
                len_list = [len(token_qa_prompt) for i, token_qa_prompt in enumerate(arr)]
                max_len = max(len_list)
                for i, token_qa_prompt in enumerate(arr):
                    arr[i] = [pad_id] * (max_len - len_list[i]) + token_qa_prompt
                return np.array(arr)

            # ---------- 步骤4: 格式化 QA prompt ----------
            token_q_prompt_array = []
            for q, a in samples:
                a = a[:AlgorithmConfig.max_gen_tokens]
                # query="" 表示 history 最后一个是目标答案
                token_q_prompt, gen_len, prompt = tokenize_qa(
                    self.tokenizer, query="", history=[[q, a]]
                )
                token_q_prompt = token_q_prompt['input_ids'].tolist()[0]
                token_q_prompt_array.append(token_q_prompt)
            token_q_prompt_array = pad(token_q_prompt_array)

            # ---------- 步骤5: 移动到 GPU ----------
            input_ids = _2tensor(token_q_prompt_array).to(AlgorithmConfig.device_main_llm)

            # ---------- 步骤6: 前向传播计算 loss ----------
            # 使用 prepare_inputs_for_generation 准备输入
            model_inputs = self.main_llm_model.prepare_inputs_for_generation(input_ids)
            output = self.main_llm_model(**model_inputs)
            logits = output.logits

            # 自回归对齐: logits[:-1] 预测 input_ids[1:]
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = input_ids[..., 1:].contiguous()

            # 计算交叉熵损失（标准语言模型 loss）
            loss = nn.functional.cross_entropy(
                my_view(shift_logits, [-1, 0]),
                my_view(shift_labels, [-1])
            )

            # ---------- 步骤7: 反向传播优化 ----------
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # 记录日志
            self.mcv.rec(loss.item(), 'stf_loss')
            self.mcv.rec_show()
            print(loss.item())

    def interact_with_env(self, StateRecall):
        """
        与环境交互的主接口（HMAP 标准方法）。

        每个调用执行一次完整的训练迭代:
        阶段1: 检查数据集大小，如不足则自动生成数据
            a. TopicLauncher 生成问题
            b. Main LLM 回答问题
            c. RewardEvaluator 评估并记录奖励
            d. Reviser 修订答案并存入 SFT 数据集

        阶段2: SFT 训练（如启用）

        阶段3: RL/PPO 训练（如启用）

        参数:
            StateRecall (dict): HMAP 框架的运行状态

        返回值:
            tuple: (action, StateRecall)
        """
        print('\n\n\n')

        # ============ 阶段1: 数据集不足时自动生成 ============
        if self.ds_size(tag='sft') < AlgorithmConfig.dataset_size:
            # 1a: Launcher 提出话题问题（冻结模型，不计算梯度）
            with torch.no_grad():
                topic_launcher_questions = self.topic_launcher_propose_question()
            torch.cuda.empty_cache()
            print('-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=--=-=-=-=-')

            # 1b: 主模型回答问题（冻结，后续 PPO 会二次计算）
            with torch.no_grad():
                main_sequences, main_log_probs, main_gen_texts_only_answer, \
                    tokenlen_q_pad = self.main_llm_answer_question(
                        topic_launcher_questions
                    )
            torch.cuda.empty_cache()
            print('-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=--=-=-=-=-')

            # 1c: 奖励评估（如启用 RL）
            if AlgorithmConfig.enable_rl:
                with torch.no_grad():
                    gen_texts_answer_only, rewards = \
                        self.reward_eval_answer_question(
                            topic_launcher_questions, main_gen_texts_only_answer
                        )
                    rewards, masks = self.place_reward(
                        tokenlen_q_pad, main_sequences, rewards,
                        self.tokenizer.convert_tokens_to_ids("<pad>")
                    )
                torch.cuda.empty_cache()
                print('-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=--=-=-=-=-')

            # 1d: 答案修订（如启用 SFT）
            if AlgorithmConfig.enable_stf:
                with torch.no_grad():
                    revised_answer = self.revise_answer_question(
                        topic_launcher_questions, main_gen_texts_only_answer
                    )
                torch.cuda.empty_cache()
                print('-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=--=-=-=-=-')

        # ============ 阶段2: SFT 训练 ============
        if AlgorithmConfig.enable_stf:
            self.main_llm_sft(5)
            torch.cuda.empty_cache()
            print('-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=--=-=-=-=-')

        # ============ 阶段3: RL/PPO 训练 ============
        if AlgorithmConfig.enable_rl:
            torch.cuda.empty_cache()
            self.ppo(
                ppo_epochs=5, sequences=main_sequences,
                log_probs=main_log_probs, rewards=rewards,
                masks=masks, clip_param=0.2
            )

        # ============ 阶段4: 返回兼容 HMAP 的结果 ============
        action = np.zeros(shape=(1, 1))

        # 定期保存模型
        if StateRecall['Current-Obs-Step'][0] % AlgorithmConfig.save_step == 1:
            self.save_model(out_dir=f'RESULT/{GlobalConfig.note}/llm_model')

        return action, StateRecall

    def flat_samples(self, data_set):
        """
        展平原始数据集（与单 LLM 版本兼容）。

        将嵌套的 JSON 数据集展平为 numpy 对象数组。
        """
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
        """
        从数据集中采样 Q&A 样本（与单 LLM 版本兼容）。

        使用 BatchSampler 随机采样，返回 tokenized 和 padded 的序列。
        """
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
        """
        保存 LoRA adapter 权重 + tokenizer。

        与单 LLM 版本不同，此版本只保存 LoRA adapter 权重（而非完整模型），
        因为基础模型通常太大不适合重复保存。
        """
        import shutil
        os.makedirs(out_dir, exist_ok=True)
        model_path = os.path.join(out_dir, 'saved')
        shutil.rmtree(model_path, ignore_errors=True)
        # 只保存 LoRA adapter 权重
        self.main_llm_model.save_pretrained(model_path)
        self.tokenizer.save_pretrained(model_path)

    def place_reward(self, len_of_query, sequences, reward, pad_id):
        """
        将终末稀疏奖励放置到序列中的正确位置。

        工作流程:
            1. 初始化 rewards 为 NaN
            2. 非 pad 位置设 0（中间时间步奖励）
            3. query 部分设 NaN（不参与计算）
            4. 找到回答结束位置，放入终末奖励
            5. 剩余 NaN 填 0
        """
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
        PPO 策略优化（简化版，不含 KL 散度约束）。

        工作流程:
            for each epoch:
                1. 计算新策略的 log_probs
                2. Critic 计算状态价值
                3. GAE 计算优势
                4. PPO ratio → surrogate loss
                5. 反向传播

        与单 LLM 版本的区别:
            - 不加载 Reference 模型（无 KL 散度约束）
            - 仅 Actor + Critic 联合优化
        """
        for ppo_epoch in range(ppo_epochs):
            # 步骤1: 计算当前策略下的新 log_probs
            new_log_probs = get_log_probs_with_input_ids(
                self.main_llm_model, sequences, log_probs.shape[1]
            )

            # 步骤2: 无 Reference 模型（KL 散度暂不启用）
            with torch.no_grad():
                new_log_probs_ref = None

            # 步骤3: Critic 计算状态价值
            input_ids_critic = sequences.to(AlgorithmConfig.device_main_llm)
            values = self.critic(input_ids=input_ids_critic)

            # 步骤4: GAE 计算优势
            gae = gae_vectorize(values=values, rewards=rewards, masks=masks)
            advantages = gae[:, -log_probs.shape[-1]:].to(new_log_probs.device)

            # 步骤5: 计算 PPO ratio 和 surrogate loss
            value_estimator_delta = advantages
            ratio = (new_log_probs - log_probs).exp()
            if torch.isinf(ratio).any():
                break
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = value_estimator_delta.square().mean()

            # 步骤6: 组合 loss 并优化
            loss = critic_loss + actor_loss
            if new_log_probs_ref is not None:
                loss += kl_div_loss * 0.001

            # 记录日志
            self.mcv.rec(critic_loss.item(), 'critic_loss')
            self.mcv.rec(actor_loss.item(), 'actor_loss')
            self.mcv.rec_show()

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            print("loss", loss.item())
