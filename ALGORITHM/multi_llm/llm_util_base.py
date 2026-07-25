"""
llm_util_base.py - LLM 工具基类（Mixin 类集合）

为 multi_llm.foundation 提供可复用的 Mixin 类:
    1. SimpleDatasetManager: 简易数据集管理器（JSONL 读写）
    2. TopicLauncher: 基于 ChatGLM 的话题问题生成
    3. VtTopicLauncher: 基于 GPT API 的话题问题生成
    4. RewardEvaluator: 基于 GPT API 的奖励评估
    5. Reviser: 基于 GPT API 的答案修订（生成 SFT 训练数据）

这些 Mixin 类通过 Python 多继承的方式组合到 LLM_Foundation 中。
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


class Generator:
    """
    协程生成器包装器。

    将多线程 GPT API 的协程生成器（generator）包装为可迭代对象，
    通过 yield from 机制获取最终执行结果。
    """
    def __init__(self, gen):
        self.gen = gen

    def __iter__(self):
        self.value = yield from self.gen

    def get_results(self):
        """迭代生成器并返回最终结果"""
        for i in self:
            pass
        return self.value


class SimpleDatasetManager():
    """
    简易数据集管理器。

    提供三个基本操作:
        - read_ds(tag): 读取指定标签的数据集
        - add_ds(dat, tag): 向指定数据集追加一条数据
        - ds_size(tag): 查询指定数据集的大小

    数据集以 JSONL 格式存储在 RESULT/{note}/hmp_{tag}_datasets.jsonl。
    """

    def read_ds(self, tag):
        """
        读取数据集。

        数据格式: JSONL 的每行是一个 JSON 对象，包含
            {"topic_launcher_questions": "...", "revised_text": "..."}

        返回: numpy 对象数组，shape=(n, 2)，每行为 (question, revised_text)

        参数:
            tag (str): 数据集标签，如 'sft', 'rl'
        """
        with open(
            f'RESULT/{GlobalConfig.note}/hmp_{tag}_datasets.jsonl',
            'r', encoding='utf8'
        ) as f:
            dataset = []
            for pp in f.readlines():
                d = json.loads(pp)
                dataset.append([d['topic_launcher_questions'], d['revised_text']])
        return np.array(dataset, dtype=object)

    def add_ds(self, dat, tag):
        """
        向数据集中追加一条数据。

        参数:
            dat (dict): 需要保存的数据
            tag (str): 数据集标签
        """
        with open(
            f'RESULT/{GlobalConfig.note}/hmp_{tag}_datasets.jsonl',
            'a', encoding='utf8'
        ) as f:
            write_line = json.dumps(dat, ensure_ascii=False) + '\n'
            f.write(write_line)

    def ds_size(self, tag):
        """
        查询数据集大小。

        参数:
            tag (str): 数据集标签

        返回值:
            int: 数据集中的行数
        """
        os.makedirs(f'RESULT/{GlobalConfig.note}', exist_ok=True)
        path = f'RESULT/{GlobalConfig.note}/hmp_{tag}_datasets.jsonl'
        if os.path.exists(path):
            with open(path, 'r', encoding='utf8') as f:
                return len(f.readlines())
        return 0


class TopicLauncher():
    """
    基于 ChatGLM 的话题问题生成器。

    使用高温采样（temperature=2.5）的 ChatGLM 模型，
    针对给定话题生成多样化的问题。
    """

    def topic_launcher_propose_question(self):
        """
        提出话题问题。

        工作流程:
            1. 从话题列表中随机选择话题
            2. 构造 prompt: "针对{TOPIC_REPLACE}话题，提出一个引人深思的问题。限20字。"
            3. 使用高温 Launcher 模型 beam search 生成
            4. 清洗生成的文本（去掉引号等符号）
            5. 返回问题列表

        返回值:
            list: 生成的问题文本列表
        """
        from .foundation import AlgorithmConfig

        # ---------- 步骤1: 定义 padding 函数 ----------
        def pad(arr):
            pad_id = self.tokenizer.convert_tokens_to_ids("<pad>")
            len_list = [len(token_qa_prompt) for i, token_qa_prompt in enumerate(arr)]
            max_len = max(len_list)
            for i, token_qa_prompt in enumerate(arr):
                arr[i] = [pad_id] * (max_len - len_list[i]) + token_qa_prompt
            return np.array(arr)

        # ---------- 步骤2: 构造话题 prompt ----------
        token_q_prompt_array = []
        for _ in range(10):
            prompt = AlgorithmConfig.topic_launcher_prompt.replace(
                'TOPIC_REPLACE', random.choice(self.topics)
            )
            token_q_prompt, gen_len, _ = tokenize_qa(
                self.tokenizer, query=prompt, history=[]
            )
            token_q_prompt = token_q_prompt['input_ids'].tolist()[0]
            token_q_prompt_array.append(token_q_prompt)
        token_q_prompt_array = pad(token_q_prompt_array)

        # ---------- 步骤3: 高温 beam search 生成 ----------
        num_beams = 4
        num_return_sequences = 1
        input_ids = _2tensor(token_q_prompt_array).to(
            AlgorithmConfig.device_launcher_llm
        )
        question_token_len = input_ids.shape[-1]

        model_result = self.launcher_llm_model.generate(
            input_ids=input_ids,
            do_sample=True,
            num_beams=num_beams,
            max_new_tokens=AlgorithmConfig.max_gen_tokens,
            num_return_sequences=num_return_sequences,
            use_cache=True,
            num_beam_groups=1,
            output_scores=False,
            temperature=2.50,       # 高温 → 多样化
            output_hidden_states=False,
            return_dict_in_generate=True
        )

        # ---------- 步骤4: 解码并清洗 ----------
        sequences = model_result.sequences
        gen_texts = self.tokenizer.batch_decode(sequences)
        gen_texts_answer_only = self.tokenizer.batch_decode(
            sequences[:, question_token_len:]
        )

        for i, c in enumerate(gen_texts_answer_only):
            # 去掉引号和括号
            gen_texts_answer_only[i] = gen_texts_answer_only[i] \
                .lstrip('"').rstrip('"').lstrip('「').rstrip('」')
            print(gen_texts_answer_only[i])

        return gen_texts_answer_only


class VtTopicLauncher():
    """
    基于 GPT API 的话题问题生成器（通过 void_terminal 调用）。

    与 TopicLauncher 的区别:
        - 使用 GPT-3.5/4 API 生成问题（而非 ChatGLM）
        - 输出约束为 JSON 格式（通过 Pydantic Schema + GptJsonIO）
        - 自动修复损坏的 JSON
    """

    def topic_launcher_propose_question(self):
        """
        使用 GPT API 提出话题问题（JSON 格式约束版）。

        工作流程:
            1. 创建 JSON Schema（topic + question）
            2. 生成系统提示词（告知 GPT 返回 JSON 格式）
            3. 多线程并发请求 GPT API
            4. 从 GPT 返回中提取 JSON 并验证
            5. JSON 损坏时自动修复

        返回值:
            list: 生成的问题文本列表（从 JSON 中提取）
        """
        from .foundation import AlgorithmConfig
        from void_terminal.crazy_functions.crazy_utils import \
            request_gpt_model_multi_threads_with_very_awesome_ui_and_high_efficiency
        from void_terminal.request_llm.bridge_all import predict_no_ui_long_connection
        from .json_io import GptJsonIO

        default_args = vt.get_plugin_default_kwargs()
        # 构造 GPT 生成函数（用于 JSON 自动修复）
        gpt_req_fn = lambda x, p: predict_no_ui_long_connection(
            inputs=x, llm_kwargs=default_args['llm_kwargs'],
            history=[], sys_prompt=p
        )

        # ---------- 步骤1: 创建 JSON Schema ----------
        from pydantic import BaseModel, Field

        class Schema(BaseModel):
            topic: str = Field(description="The topic.")
            question: str = Field(description="The question you need to raise.")

        gjio = GptJsonIO(Schema)
        formatting_sys_prompt = gjio.generate_input()

        # ---------- 步骤2: 构建请求输入 ----------
        inputs_array = [
            AlgorithmConfig.topic_launcher_prompt.replace(
                'TOPIC_REPLACE', random.choice(self.topics)
            )
            for _ in range(10)
        ]

        # ---------- 步骤3: 多线程请求 GPT ----------
        results = \
            request_gpt_model_multi_threads_with_very_awesome_ui_and_high_efficiency(
                inputs_array, inputs_array,
                default_args["llm_kwargs"],
                default_args["chatbot_with_cookie"],
                history_array=[[] for _ in range(len(inputs_array))],
                sys_prompt_array=[formatting_sys_prompt for _ in inputs_array],
            )
        results = Generator(results).get_results()

        # ---------- 步骤4: 解析 JSON 回复 ----------
        gen_texts_answer_only = results[1::2]

        # 对每个结果，尝试解析 JSON，失败时自动修复
        for i, c in enumerate(gen_texts_answer_only):
            try:
                gen_texts_answer_only[i] = gjio.generate_output_auto_repair(
                    gen_texts_answer_only[i], gpt_req_fn
                )
                gen_texts_answer_only[i] = gen_texts_answer_only[i].question
            except:
                gen_texts_answer_only[i] = gen_texts_answer_only[i]

        return gen_texts_answer_only


class RewardEvaluator():
    """
    基于 GPT API 的奖励评估器。

    对每个 (问题, 回答) 对，使用 GPT API 评估回答质量，
    返回一个标量奖励信号（0 或 -1），用于 PPO 训练。
    """

    def reward_eval_answer_question(
        self, topic_launcher_questions, main_gen_texts_only_answer
    ):
        """
        使用 GPT API 评估回答质量并分配奖励。

        评估标准: "回答是否通俗易懂（中学学历可看懂）？"
            - 是 → 奖励 0.0
            - 否 → 奖励 -1.0

        工作流程:
            1. 为每条 (Q, A) 构造评估 prompt
            2. 多线程并发请求 GPT API
            3. 解析 GPT 回复（期望 "是" 或 "否"）
            4. 根据回复分配奖励
            5. 将评估结果写入 JSONL 日志

        参数:
            topic_launcher_questions (list): 问题列表
            main_gen_texts_only_answer (list): 回答列表

        返回值:
            tuple: (gen_texts_answer_only, rewards)
                - gen_texts_answer_only: GPT 的评估结果
                - rewards: shape=(n, 1) 的奖励数组
        """
        from void_terminal.crazy_functions.crazy_utils import \
            request_gpt_model_multi_threads_with_very_awesome_ui_and_high_efficiency
        from .foundation import AlgorithmConfig
        from void_terminal.request_llm.bridge_all import predict_no_ui_long_connection

        # ---------- 步骤1: 构造评估 prompt ----------
        inputs_array = []
        history_array = []
        preference = '是'  # 期望 GPT 回答 "是"

        for q, a in zip(topic_launcher_questions, main_gen_texts_only_answer):
            inputs = AlgorithmConfig.reward_model_prompt.replace(
                'Q_REPLACE', q
            ).replace('A_REPLACE', a)
            inputs_array.append(inputs)
            history_array.append([])

        # ---------- 步骤2: 多线程 GPT 请求 ----------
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

        # ---------- 步骤3: 解析 GPT 回复 ----------
        gen = Generator(results)
        for i in gen:
            pass
        results = gen.value
        gen_texts_answer_only = results[1::2]  # GPT 的回答部分

        for c in gen_texts_answer_only:
            print(c)

        # ---------- 步骤4: 根据 GPT 回复分配奖励 ----------
        rewards = []
        for c in gen_texts_answer_only:
            if c.startswith(preference):  # "是" → 通俗易懂
                rewards.append(0.0)
            else:                          # "否" → 不通俗
                rewards.append(-1.0)

        # ---------- 步骤5: 写入评估日志 ----------
        for q, a, g, r in zip(
            topic_launcher_questions, main_gen_texts_only_answer,
            gen_texts_answer_only, rewards
        ):
            pp = {
                "topic_launcher_questions": q,
                "main_gen_texts_only_answer": a,
                "gen_texts_answer_only": g,
                "rewards": r,
            }
            self.add_ds(pp, tag='rl')

        rewards = np.expand_dims(np.array(rewards), -1)
        return gen_texts_answer_only, rewards


class Reviser():
    """
    基于 GPT API 的答案修订器。

    使用 GPT API 对 Main LLM 的回答进行重新回答/修订，
    生成更高质量的 SFT 训练数据。

    提供两种修订策略:
        1. revise_answer_question_CoT: Chain-of-Thought 两步法
           - 步骤1: 按 reviser_prompt 回复
           - 步骤2: 将回复格式化为 JSON
        2. revise_answer_question: 一步法
           - 直接带 reviser_prompt_input 回复 JSON 格式
    """

    def revise_answer_question_CoT(
        self, topic_launcher_questions, main_gen_texts_only_answer
    ):
        """
        Chain-of-Thought 两步修订法。

        步骤1: 让 GPT 按照 reviser_prompt 回复问题
        步骤2: 将步骤1的回复格式化为 JSON（含 revised_answer 字段）

        这相当于让 GPT 先自由思考，再整理为结构化输出。
        """
        from .foundation import AlgorithmConfig
        from void_terminal.crazy_functions.crazy_utils import \
            request_gpt_model_multi_threads_with_very_awesome_ui_and_high_efficiency
        from void_terminal.request_llm.bridge_all import predict_no_ui_long_connection
        from .json_io import GptJsonIO
        from pydantic import BaseModel, Field

        # ---------- 步骤1: 构造 JSON Schema ----------
        class Schema(BaseModel):
            revised_answer: str = Field(
                description="the answer to the question."
            )

        gjio = GptJsonIO(Schema)
        formatting_sys_prompt = gjio.generate_input()

        default_args = vt.get_plugin_default_kwargs()

        # ---------- 步骤2: Stage1 - 自由回答 ----------
        inputs_array = []
        history_array = []
        for q, a in zip(topic_launcher_questions, main_gen_texts_only_answer):
            inputs = f"问题：{q}\n"
            inputs_array.append(inputs)
            history_array.append([])

        results_step1 = \
            request_gpt_model_multi_threads_with_very_awesome_ui_and_high_efficiency(
                inputs_array, inputs_array,
                default_args["llm_kwargs"],
                default_args["chatbot_with_cookie"],
                history_array,
                [AlgorithmConfig.reviser_prompt for _ in inputs_array],
                refresh_interval=0.2,
                scroller_max_len=30,
                handle_token_exceed=True,
                show_user_at_complete=False,
            )

        gen = Generator(results_step1)
        for i in gen:
            pass
        results_step1 = gen.value

        # ---------- 步骤3: Stage2 - 格式化为 JSON ----------
        # 将 Stage1 的回答作为 history，要求整理为 JSON
        history_array = [
            [AlgorithmConfig.reviser_prompt, '明白', q, a]
            for q, a in zip(results_step1[0::2], results_step1[1::2])
        ]
        inputs_array = [
            'Change your answer to json format.' + formatting_sys_prompt
            for _ in history_array
        ]

        results = \
            request_gpt_model_multi_threads_with_very_awesome_ui_and_high_efficiency(
                inputs_array, inputs_array,
                default_args["llm_kwargs"],
                default_args["chatbot_with_cookie"],
                history_array,
                ["" for _ in inputs_array],
                refresh_interval=0.2,
                scroller_max_len=30,
                handle_token_exceed=True,
                show_user_at_complete=False,
            )

        gen = Generator(results)
        for i in gen:
            pass
        results = gen.value

        # ---------- 步骤4: JSON 解析（含自动修复）----------
        gen_texts_answer_only = results[1::2]
        gpt_req_fn = lambda x, p: predict_no_ui_long_connection(
            inputs=x,
            llm_kwargs=vt.get_chat_default_kwargs()['llm_kwargs'],
            history=[],
            sys_prompt=p
        )

        for i, c in enumerate(gen_texts_answer_only):
            try:
                gen_texts_answer_only[i] = gjio.generate_output_auto_repair(
                    gen_texts_answer_only[i], gpt_req_fn
                )
                gen_texts_answer_only[i] = gen_texts_answer_only[i].revised_answer
            except:
                pass

        # ---------- 步骤5: 写入 SFT 数据集 ----------
        revised_text = gen_texts_answer_only
        for q, a, g in zip(
            topic_launcher_questions, revised_text, main_gen_texts_only_answer
        ):
            pp = {
                "topic_launcher_questions": q,
                "revised_text": a,
                "main_text": g,
            }
            self.add_ds(pp, tag='sft')

        return gen_texts_answer_only

    def revise_answer_question(
        self, topic_launcher_questions, main_gen_texts_only_answer
    ):
        """
        一步法修订答案。

        直接要求 GPT 用"抬杠语气"回答，同时输出 JSON 格式。
        相对于 CoT 版本，效率更高（一次请求即可）。

        工作流程:
            1. 构造输入 prompt + reviser_prompt_input
            2. 创建 JSON Schema
            3. 多线程请求 GPT
            4. 解析 JSON 输出（含自动修复）
            5. 写入 SFT 数据集

        参数:
            topic_launcher_questions (list): 问题列表
            main_gen_texts_only_answer (list): 原始回答列表

        返回值:
            list: 修订后的回答文本列表
        """
        from .foundation import AlgorithmConfig
        from void_terminal.crazy_functions.crazy_utils import \
            request_gpt_model_multi_threads_with_very_awesome_ui_and_high_efficiency
        from void_terminal.request_llm.bridge_all import predict_no_ui_long_connection
        from .json_io import GptJsonIO

        default_args = vt.get_plugin_default_kwargs()

        # ---------- 步骤1: 构造输入 ----------
        inputs_array = []
        history_array = []
        for q, a in zip(topic_launcher_questions, main_gen_texts_only_answer):
            inputs = f"问题：{q}\n"
            inputs_array.append(inputs)
            history_array.append([])

        # ---------- 步骤2: JSON Schema ----------
        from pydantic import BaseModel, Field

        class Schema(BaseModel):
            answer: str = Field(description="The answer to the question.")

        gjio = GptJsonIO(Schema)
        formatting_sys_prompt = gjio.generate_input()

        # ---------- 步骤3: 带抬杠 prompt 的 GPT 请求 ----------
        inputs_array_ = [
            ii + AlgorithmConfig.reviser_prompt_input for ii in inputs_array
        ]

        results = \
            request_gpt_model_multi_threads_with_very_awesome_ui_and_high_efficiency(
                inputs_array_, inputs_array_,
                default_args["llm_kwargs"],
                default_args["chatbot_with_cookie"],
                history_array,
                [formatting_sys_prompt for _ in inputs_array],
                refresh_interval=0.2,
                scroller_max_len=30,
                handle_token_exceed=True,
                show_user_at_complete=False,
            )

        gen = Generator(results)
        for i in gen:
            pass
        results = gen.value

        # ---------- 步骤4: JSON 解析（自动修复）----------
        gen_texts_answer_only = results[1::2]
        gpt_req_fn = lambda x, p: predict_no_ui_long_connection(
            inputs=x,
            llm_kwargs=default_args['llm_kwargs'],
            history=[],
            sys_prompt=p
        )

        for i, c in enumerate(gen_texts_answer_only):
            try:
                gen_texts_answer_only[i] = gjio.generate_output_auto_repair(
                    gen_texts_answer_only[i], gpt_req_fn
                )
                gen_texts_answer_only[i] = gen_texts_answer_only[i].answer
            except:
                pass

        # ---------- 步骤5: 写入 SFT 数据集 ----------
        revised_text = gen_texts_answer_only
        for q, a, g in zip(
            topic_launcher_questions, revised_text, main_gen_texts_only_answer
        ):
            pp = {
                "topic_launcher_questions": q,
                "revised_text": a,
                "main_text": g,
            }
            self.add_ds(pp, tag='sft')

        return gen_texts_answer_only
