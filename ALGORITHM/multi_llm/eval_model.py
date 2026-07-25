"""
eval_model.py - 多 LLM 评估脚本（交互式推理）

加载经过 LoRA 微调后保存的 ChatGLM 模型，进入交互式评估循环。
用户可以在终端中输入问题，模型给出回答。

与 ALGORITHM/llm/eval_model.py 的区别:
    - 此版本使用 LoRA 微调后的 adapter 权重
    - 基础模型 + LoRA adapter 共同加载后进行评估

使用方式:
    python ALGORITHM/multi_llm/eval_model.py

关键流程:
    1. 从 model_path 加载基础 ChatGLM 权重
    2. 从 lora_path 加载训练好的 LoRA adapter
    3. 将合并后的模型以半精度移至目标设备
    4. 冻结所有参数，进入交互式推理循环
"""

from config import GlobalConfig
from transformers import AutoTokenizer, AutoModel
from UTIL.tensor_ops import repeat_at, _2tensor, scatter_righthand
from ALGORITHM.llm.temp import tokenize_qa
import torch
from peft import get_peft_config, get_peft_model, LoraConfig, PeftModel


# ============================================================
# 步骤1: 模型和路径配置
# ============================================================

# 预训练 ChatGLM 基础模型路径
model_path = "/home/hmp/Miraclemarvel55_RLHF/chatglm_6b"

# 训练好的 LoRA adapter 路径（由 foundation.py 的 save_model 方法保存）
lora_path = 'RESULT/llm_trainer_critical/llm_model/saved'


# ============================================================
# 步骤2: 加载模型
# ============================================================

# 2.1 加载 tokenizer（基础模型的分词器）
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# 2.2 加载基础 ChatGLM 模型
model = AutoModel.from_pretrained(model_path, trust_remote_code=True)

# 2.3 加载 LoRA adapter 并合并到基础模型
model = PeftModel.from_pretrained(model, lora_path)

# 2.4 转换为半精度并移设备
model = model.half().to(GlobalConfig.device)

# 2.5 冻结所有参数（推理模式，不更新梯度）
model.requires_grad_(False)

# 最大生成 token 数量
max_gen_tokens = 128


# ============================================================
# 步骤3: 交互式推理循环
# ============================================================
while True:
    # 3.1 读取用户输入
    q = input('>>')

    # 3.2 将用户问题格式化为 ChatGLM 对话模板并 tokenize
    token_qa_prompt, gen_len, prompt = tokenize_qa(tokenizer, query=q, history=[])

    # 3.3 转换为 tensor 并移设备
    input_ids = torch.Tensor(token_qa_prompt['input_ids']).to(GlobalConfig.device)

    # 3.4 设置生成参数（greedy search，单一序列）
    num_beams, num_return_sequences = 1, 1
    assert num_beams >= num_return_sequences, "candidates num should greater than returns num"
    gen_method = "greedy_search" if num_beams == 1 else "beam_search"

    # 3.5 执行模型自回归生成
    model_result = model.generate(
        input_ids=input_ids,
        do_sample=False,               # 确定性生成（贪心）
        num_beams=num_beams,
        max_new_tokens=max_gen_tokens,
        num_return_sequences=num_return_sequences,
        use_cache=True,                # 使用 KV cache 加速
        num_beam_groups=1,
        output_scores=True,            # 返回每步的 logits 分数
        output_hidden_states=False,
        return_dict_in_generate=True   # 返回结构化结果
    )

    # 3.6 提取完整生成序列
    sequences = model_result.sequences

    # 3.7 解码 token 序列为可读文本
    gen_texts = tokenizer.batch_decode(sequences)

    # 3.8 打印结果
    print(gen_texts[0])
