"""
trainer.py - LLM 微调训练器

实现自定义训练器，用于 LLM 的 SFT 微调。

核心功能:
    1. Trainer: 继承 transformers.Trainer，支持自定义 loss 计算
    2. LoRATrainer: 继承 Trainer，修改 checkpoint 保存逻辑，只保存 LoRA 权重

设计思路:
    标准 transformers.Trainer 的 loss 计算方式是固定的（通常为 CrossEntropyLoss），
    但 SFT 训练中需要只计算 target 部分的 loss（不计算 input 部分的 loss），
    因此通过构造函数传入自定义的 loss 函数来覆盖默认行为。

    LoRATrainer 进一步修改了 _save 方法，只保存 LoRA adapter 的权重
    （不保存完整模型），大大减少存储空间。
"""

import transformers
from transformers import (
    PreTrainedModel,
    TrainingArguments,
    DataCollator,
    PreTrainedTokenizerBase,
    EvalPrediction,
    TrainerCallback,
)
from typing import Callable, Dict, List, Optional, Tuple, Union, Any
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers.utils import logging
from typing import Optional
import os
import torch


logger = logging.get_logger(__name__)

# ---------- checkpoint 文件名常量 ----------
TRAINING_ARGS_NAME = "training_args.bin"
TRAINER_STATE_NAME = "trainer_state.json"
OPTIMIZER_NAME = "optimizer.pt"
SCHEDULER_NAME = "scheduler.pt"
SCALER_NAME = "scaler.pt"


class Trainer(transformers.Trainer):
    """
    自定义 Trainer（继承 HuggingFace Trainer）。

    主要修改: 支持通过构造函数传入自定义的 compute_loss 函数，
    从而灵活控制 loss 的计算方式。
    """

    def __init__(
            self,
            model: Union[PreTrainedModel, nn.Module] = None,
            args: TrainingArguments = None,
            data_collator: Optional[DataCollator] = None,
            train_dataset: Optional[Dataset] = None,
            eval_dataset: Optional[Dataset] = None,
            tokenizer: Optional[PreTrainedTokenizerBase] = None,
            model_init: Callable[[], PreTrainedModel] = None,
            compute_metrics: Optional[Callable[[EvalPrediction], Dict]] = None,
            callbacks: Optional[List[TrainerCallback]] = None,
            optimizers: Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None),
            preprocess_logits_for_metrics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = None,
            compute_loss=None,               # <-- 自定义 loss 函数
    ):
        """
        初始化自定义 Trainer。

        参数:
            compute_loss (callable, optional): 自定义 loss 计算函数
                签名: compute_loss(model, inputs, training_args, return_outputs) -> loss
        """
        # 调用父类 transformers.Trainer 的 __init__
        super(Trainer, self).__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            model_init=model_init,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        )

        # 保存自定义的 loss 函数
        self.loss_func = compute_loss

    def compute_loss(self, model, inputs, return_outputs=False):
        """
        重写 HuggingFace Trainer 的 loss 计算方式。

        默认 Trainer 从 model outputs 中取 loss，此版本委托给
        构造函数传入的 self.loss_func 来计算 loss。

        参数:
            model: 模型实例
            inputs: 模型输入（包含 input_ids, attention_mask, target_mask 等）
            return_outputs: 是否返回模型输出（用于验证集评估）

        返回值:
            loss: 标量 loss
            如 return_outputs=True，返回 (loss, outputs) 二元组
        """
        # 使用自定义的 loss 函数计算 loss
        return self.loss_func(model, inputs, self.args, return_outputs)


class LoRATrainer(Trainer):
    """
    支持 LoRA 的 Trainer（继承自 Trainer）。

    主要修改: checkpoint 保存逻辑，只保存 LoRA adapter 权重和配置，
    不保存完整的基础模型，从而大幅减少存储空间。
    """

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        """
        重写模型 checkpoint 保存方法。

        与父类的区别：
            - 只调用 model.save_pretrained() 保存 LoRA 权重
            - 不保存完整的 model.state_dict()（那会保存整个 7B 模型）
            - 额外保存 tokenizer 和训练参数

        参数:
            output_dir (str): 输出目录路径
            state_dict (dict, optional): 需要保存的 state dict
        """
        # 步骤1: 确定输出目录
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Saving model checkpoint to {output_dir}")

        # 步骤2: 保存 LoRA 权重和配置
        # save_pretrained 仅保存 adapter 层（LoRA 权重），
        # 而不是整个 7B 模型的参数
        self.model.save_pretrained(
            output_dir,
            state_dict=state_dict,
            safe_serialization=self.args.save_safetensors
        )

        # 步骤3: 保存 tokenizer
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(output_dir)

        # 步骤4: 保存训练参数（便于恢复训练）
        torch.save(self.args, os.path.join(output_dir, TRAINING_ARGS_NAME))
