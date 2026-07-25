"""
argument.py - LLM 微调参数配置

定义 LLM 微调训练的自定义参数和 QLoRA 参数类。
使用 dataclass 和 HuggingFace HfArgumentParser 解析。

核心类:
    1. CustomizedArguments: 基础自定义参数（模型路径、数据路径等）
    2. QLoRAArguments: QLoRA 训练参数（含 LoRA rank、alpha、dropout 等）
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CustomizedArguments:
    """
    基础自定义训练参数。

    使用 dataclass + field(metadata={"help": ...}) 定义，
    可通过 HfArgumentParser 解析为结构化对象。

    字段说明:
        max_seq_length: 输入序列的最大长度
        train_file: 训练数据集路径
        model_name_or_path: 预训练模型路径
        eval_file: 评估数据集路径（可选）
    """
    max_seq_length: int = field(
        metadata={"help": "输入最大长度"}
    )
    train_file: str = field(
        metadata={"help": "训练集"}
    )
    model_name_or_path: str = field(
        metadata={"help": "预训练权重路径"}
    )
    eval_file: Optional[str] = field(
        default="",
        metadata={"help": "the file of training data"}
    )


@dataclass
class QLoRAArguments:
    """
    QLoRA 微调专属参数。

    继承 CustomizedArguments 的核心字段，新增 QLoRA 特有参数:
        - task_type: 任务类型（sft/pretrain）
        - lora_rank: LoRA 低秩矩阵的维度（rank）
        - lora_alpha: LoRA 缩放因子
        - lora_dropout: LoRA 的 dropout 率

    LoRA 参数说明:
        r (rank): 低秩矩阵的维度。r 越大，adapter 参数量越大，表达能力越强。
        alpha: 缩放因子。LoRA 输出 = alpha/r * adapter_output。
               通常 alpha = 2*r。
        dropout: 防止过拟合的 dropout 率。
    """
    max_seq_length: int = field(
        metadata={"help": "输入最大长度"}
    )
    train_file: str = field(
        metadata={"help": "训练集"}
    )
    model_name_or_path: str = field(
        metadata={"help": "预训练权重路径"}
    )
    task_type: str = field(
        default="",
        metadata={"help": "预训练任务：[sft, pretrain]"}
    )
    eval_file: Optional[str] = field(
        default="",
        metadata={"help": "the file of training data"}
    )
    lora_rank: Optional[int] = field(
        default=64,
        metadata={"help": "lora rank"}
    )
    lora_alpha: Optional[int] = field(
        default=16,
        metadata={"help": "lora alpha"}
    )
    lora_dropout: Optional[float] = field(
        default=0.05,
        metadata={"help": "lora dropout"}
    )
