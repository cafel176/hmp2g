"""
eval_model.py - LLM 评估脚本（交互式推理）

加载经过 RLHF 训练后保存的 ChatGLM 模型，进入交互式评估循环。
用户可以在终端中与微调后的模型进行对话，测试模型的生成效果。

使用方式:
    python ALGORITHM/llm/eval_model.py

技术要点:
    - 加载的模型路径为 'RESULT/llm_trainer/llm_model/saved'
    - 模型以半精度 (float16) 加载并冻结所有参数（仅推理）
    - 采用 Greedy Search（贪心搜索）生成，保证确定性输出
    - 支持 max_new_tokens=64 的最大生成长度
"""

from config import GlobalConfig
from transformers import AutoTokenizer, AutoModel
from ALGORITHM.llm.chatglm1_modify.modeling_chatglm import ChatGLMForConditionalGeneration as Model
from UTIL.tensor_ops import repeat_at, _2tensor, scatter_righthand
from ALGORITHM.llm.temp import tokenize_qa
import torch


# ============================================================
# 步骤1: 模型加载
# ============================================================

# 指定训练后保存的模型路径（由 foundation.py 中的 save_model 方法保存）
path = 'RESULT/llm_trainer/llm_model/saved'

# 1.1 加载与模型匹配的分词器
# trust_remote_code=True 允许加载自定义的 ChatGLM tokenizer 代码
tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)

# 1.2 加载完整的 ChatGLMForConditionalGeneration 模型（含 lm_head 输出头）
model = Model.from_pretrained(path, trust_remote_code=True)

# 1.3 转换为半精度 float16 并转移到目标设备（GPU/CPU）
model = model.half().to(GlobalConfig.device)

# 1.4 冻结所有模型参数（评估模式下不需要梯度计算和参数更新）
model.requires_grad_(False)

# 生成文本的最大新 token 数量
max_gen_tokens = 64


# ============================================================
# 步骤2: 交互式评估循环（无限循环，Ctrl+C 退出）
# ============================================================
while True:
    # ------------------------------------------------
    # 2.1 构建输入 prompt
    # 使用 tokenize_qa 工具函数，将问题 "清旭是谁" 格式化为 ChatGLM 的对话模板
    # token_qa_prompt: 包含 input_ids、attention_mask 等的 dict
    # gen_len: 生成部分的长度（这里 query 非空，所以为 0）
    # prompt: 格式化后的提示文本字符串
    # ------------------------------------------------
    token_qa_prompt, gen_len, prompt = tokenize_qa(tokenizer, query="清旭是谁", history=[])

    # 2.2 将 token 序列转换为 tensor 并移到目标设备
    input_ids = torch.Tensor(token_qa_prompt['input_ids']).to(GlobalConfig.device)

    # 2.3 设置生成参数
    num_beams = 1                     # beam search 的 beam 数量，1 = greedy search
    num_return_sequences = 1          # 返回的最佳序列数量
    # 确保 beam 数量 >= 返回序列数量
    assert num_beams >= num_return_sequences, "candidates num should greater than returns num"
    # 根据 beam 数量选择生成方法：1 个 beam 用 greedy，多个用 beam search
    gen_method = "greedy_search" if num_beams == 1 else "beam_search"

    # ------------------------------------------------
    # 2.4 执行模型生成
    # do_sample=False: 确定性生成（概率最大路径）
    # use_cache=True: 使用 KV cache 加速自回归生成
    # output_scores=True: 返回每一步的 logits 分数
    # return_dict_in_generate=True: 返回包含 scores, sequences 等的结构化结果
    # ------------------------------------------------
    model_result = model.generate(
        input_ids=input_ids,
        do_sample=False,
        num_beams=num_beams,
        max_new_tokens=max_gen_tokens,
        num_return_sequences=num_return_sequences,
        use_cache=True,
        num_beam_groups=1,
        output_scores=True,
        output_hidden_states=False,
        return_dict_in_generate=True
    )

    # 2.5 从生成结果中提取完整的 token 序列
    sequences = model_result.sequences

    # 2.6 将 token 序列解码为可读文本
    gen_texts = tokenizer.batch_decode(sequences)

    # 2.7 打印生成的回答
    print(gen_texts[0])
    print(gen_texts[0])  # 重复打印一次，便于观察
