# -*- coding: utf-8 -*-
"""
llm_operators.py - LLM 算子工具

提供 LLM 相关的辅助操作函数，包括:
1. LLM_Trainable_Config: QLoRA 微调的训练超参数配置类
2. find_all_linear_names(): 查找模型中所有全连接层，用于添加 LoRA adapter
3. verify_model_dtype(): 查看模型中各数据类型的参数分布
4. LLM_Operator: LLM 微调算子核心类（集成 QLoRA、SFT、RL 功能）

依赖:
    - bitsandbytes: 4-bit 量化训练
    - peft: LoRA/QLoRA 参数高效微调
    - transformers: HuggingFace 模型框架
    - component/: 自定义组件（训练器、损失函数、数据集、整理器、参数）
"""

from .component.argument import QLoRAArguments
from transformers import (
    AutoTokenizer,
    HfArgumentParser,
    TrainingArguments,
    BitsAndBytesConfig,
    AutoModelForCausalLM
)
import bitsandbytes as bnb
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from collections import defaultdict
from component.collator import SFTDataCollator
from component.dataset import DynamicSFTDataset
from component.argument import QLoRAArguments
from component.trainer import LoRATrainer
from component.loss import TargetLMLoss


class LLM_Trainable_Config(object):
    """
    QLoRA 微调训练超参数配置。

    所有字段均可通过 JSONC 配置文件覆盖。
    这些参数控制 QLoRA 训练的各个方面：模型路径、数据路径、
    训练 epoch、batch size、学习率、LoRA 参数等。
    """
    # ---------- 输出与模型 ----------
    output_dir = "output/firefly-qwen-7b"            # 模型输出目录
    model_name_or_path = "/home/hmp/llms/Qwen-7B"    # 预训练模型路径（Qwen-7B）

    # ---------- 数据 ----------
    train_file = "./data/dummy_data.jsonl"            # 训练数据（JSONL 格式）

    # ---------- 训练超参数 ----------
    num_train_epochs = 1                              # 训练 epoch 数
    per_device_train_batch_size = 8                   # 每设备 batch size
    gradient_accumulation_steps = 2                   # 梯度累积步数
    learning_rate = 2e-4                              # 学习率
    max_seq_length = 1024                             # 最大序列长度
    logging_steps = 300                               # 日志打印间隔
    save_steps = 500                                  # 模型保存间隔
    save_total_limit = 1                              # 最多保存的 checkpoint 数
    lr_scheduler_type = "constant_with_warmup"        # 学习率调度器类型
    warmup_steps = 3000                               # 预热步数

    # ---------- LoRA 参数 ----------
    lora_rank = 64                                    # LoRA 秩（rank）
    lora_alpha = 16                                   # LoRA 缩放参数
    lora_dropout = 0.05                               # LoRA dropout 率

    # ---------- 高级训练参数 ----------
    gradient_checkpointing = True                     # 梯度检查点（节省显存）
    disable_tqdm = False                              # 是否禁用进度条
    optim = "paged_adamw_32bit"                       # 优化器类型
    seed = 42                                         # 随机种子
    fp16 = True                                       # 混合精度训练
    report_to = "tensorboard"                         # 日志记录后端
    dataloader_num_workers = 0                        # 数据加载工作线程数
    save_strategy = "steps"                           # 保存策略
    weight_decay = 0                                  # 权重衰减
    max_grad_norm = 0.3                               # 梯度裁剪范数
    remove_unused_columns = False                     # 保留所有列

    # ---------- 分布式训练 ----------
    ddp_find_unused_parameters = False                # DDP 查找未使用参数


def find_all_linear_names(model):
    """
    找出模型中所有全连接层（nn.Linear / bnb.nn.Linear4bit）的名称，
    用于为这些层添加 LoRA adapter。

    通常 LoRA 应用于所有全连接层（Q/K/V/Out 投影 + MLP 上下投影），
    但不包括 lm_head（语言模型输出头）。

    参数:
        model: HuggingFace 模型实例

    返回值:
        list: 全连接层的层名后缀列表（去重后的集合）
    """
    # 步骤1: 指定要查找的层类型
    cls = bnb.nn.Linear4bit  # 4-bit 量化的线性层

    # 步骤2: 遍历模型所有命名模块，收集全连接层的名字
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split('.')
            # 取最内层的名字（如 "q_proj", "v_proj", "o_proj"）
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    # 步骤3: 排除 lm_head（通常不对输出头施加 LoRA）
    if 'lm_head' in lora_module_names:
        lora_module_names.remove('lm_head')

    return list(lora_module_names)


def verify_model_dtype(model):
    """
    查看模型中各数据类型的参数分布（用于调试和监控）。

    输出:
        - 全部参数中各数据类型的参数量和占比
        - 可训练参数中各数据类型的参数量

    参数:
        model: HuggingFace 模型实例
    """
    # 步骤1: 初始化计数器
    dtype2param_num = defaultdict(int)          # 每种数据类型的参数量
    dtype2param_name = defaultdict(list)        # 每种数据类型的参数名称
    dtype2trainable_param_num = defaultdict(int)  # 每种数据类型参与训练的参数量
    dtype2trainable_param_name = defaultdict(list)  # 每种数据类型参与训练的参数名称

    # 步骤2: 遍历所有参数，按 dtype 分类统计
    for name, p in model.named_parameters():
        dtype = p.dtype
        dtype2param_num[dtype] += p.numel()
        dtype2param_name[dtype].append(name)
        if p.requires_grad:
            dtype2trainable_param_num[dtype] += p.numel()
            dtype2trainable_param_name[dtype].append(name)

    # 步骤3: 输出全部参数的各种类型分布
    total = 0
    print('verify all params of the model')
    for k, v in dtype2param_num.items():
        total += v
    for k, v in dtype2param_num.items():
        print(k, v, v / total)
    for k, v in dtype2trainable_param_name.items():
        print(k, v)

    print()

    # 步骤4: 输出可训练参数的各种类型分布
    print('verify trainable params the model')
    total_trainable = 0
    for k, v in dtype2trainable_param_num.items():
        total_trainable += v
    for k, v in dtype2trainable_param_num.items():
        print(k, v, v / total_trainable)
    for k, v in dtype2trainable_param_num.items():
        print(k, v)


class LLM_Operator():
    """
    LLM 微调算子核心类。

    封装了 QLoRA + SFT 的训练流程，包括:
        1. 加载 4-bit 量化的基础模型
        2. 添加 LoRA adapter
        3. 初始化数据集和整理器
        4. 初始化自定义训练器
        5. 提供 SFT/RL 更新的接口（待实现）

    设计思路:
        将 LLM 微调的训练管线封装为算子形式，可在 HMAP 框架中灵活调用。
    """

    def __init__(self) -> None:
        """
        初始化 LLM 微调管线。

        工作流程:
            1. 解析训练参数（QLoRAArguments + TrainingArguments）
            2. 加载 4-bit 量化的基础模型（Qwen-7B）
            3. 加载 tokenizer 并设置特殊 token
            4. 准备 k-bit 训练（prepare_model_for_kbit_training）
            5. 查找所有全连接层，添加 LoRA adapter
            6. 初始化损失函数（TargetLMLoss）
            7. 加载训练数据集
            8. 初始化数据整理器和训练器
        """
        # ---------- 步骤1: 解析训练参数 ----------
        parser = HfArgumentParser((QLoRAArguments, TrainingArguments))
        args, training_args = parser.parse_dict({
            k: v for k, v in LLM_Trainable_Config.__dict__.items()
            if not k.startswith('__')
        })

        # ---------- 步骤2: 加载 4-bit 量化的基础模型 ----------
        # 使用 BitsAndBytesConfig 进行 4-bit 量化（NF4 格式）
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            load_in_4bit=True,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,  # 计算精度
                bnb_4bit_use_double_quant=True,         # 双重量化
                bnb_4bit_quant_type="nf4",              # NF4 量化类型
                llm_int8_threshold=6.0,
                llm_int8_has_fp16_weight=False,
            ),
        )

        # ---------- 步骤3: 加载 tokenizer ----------
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path,
            trust_remote_code=True,
            # llama 不支持 fast tokenizer
            use_fast=False if model.config.model_type == 'llama' else True
        )

        # 步骤3.1: 特殊处理不同 tokenizer 的 pad/bos/eos 设置
        # QWenTokenizer: pad/bos/eos 都为 None，使用 eod_id
        if tokenizer.__class__.__name__ == 'QWenTokenizer':
            tokenizer.pad_token_id = tokenizer.eod_id
            tokenizer.bos_token_id = tokenizer.eod_id
            tokenizer.eos_token_id = tokenizer.eod_id
        # ChatGLMTokenizer: 不需要特殊设置
        elif tokenizer.__class__.__name__ != 'ChatGLMTokenizer':
            assert tokenizer.eos_token_id is not None
            assert tokenizer.bos_token_id is not None
            tokenizer.pad_token_id = tokenizer.eos_token_id if \
                tokenizer.pad_token_id is None else tokenizer.pad_token_id

        # ---------- 步骤4: 准备 k-bit 训练 ----------
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=training_args.gradient_checkpointing
        )
        print(f'memory footprint of model: {model.get_memory_footprint()/(1024*1024*1024)} GB')

        # ---------- 步骤5: 添加 LoRA adapter ----------
        target_modules = find_all_linear_names(model)
        config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            target_modules=target_modules,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, config)
        model.print_trainable_parameters()
        model.config.torch_dtype = torch.float32

        # 检查模型参数数据类型分布
        verify_model_dtype(model)

        # ---------- 步骤6: 初始化损失函数 ----------
        loss_func = TargetLMLoss(ignore_index=-100)

        # ---------- 步骤7: 加载训练数据集 ----------
        train_dataset = DynamicSFTDataset(args.train_file, tokenizer, args.max_seq_length)

        # ---------- 步骤8: 初始化数据整理器和训练器 ----------
        data_collator = SFTDataCollator(tokenizer, args.max_seq_length)
        trainer = LoRATrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=data_collator,
            compute_loss=loss_func
        )

    # ---------- 预留接口：后续实现 SFT/RL 数据更新 ----------
    def update_sft_dataset(self, new_qa):
        """更新 SFT 数据集（待实现）"""
        pass

    def update_rl_dataset(self, new_qa):
        """更新 RL 数据集（待实现）"""
        pass

    def run_sft_step(self):
        """运行一步 SFT 训练（待实现）"""
        pass

    def run_rl_step(self):
        """运行一步 RL 训练（待实现）"""
        pass
