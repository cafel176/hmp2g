"""
model.py - LLM 微调模型定义

继承 BloomForCausalLM，重写 forward 方法以支持 target 部分损失计算。

核心功能:
    通过 target_mask 控制哪些 token 参与 loss 计算（仅 target 部分计算 loss，
    input/prompt 部分不计算），这是 SFT 训练的标准做法。

设计思路:
    HuggingFace 原生的 BloomForCausalLM 不支持 target_mask，
    因此通过继承并重写 forward 方法，增加 target_mask 参数，
    使得只计算 assistant 回复部分的 loss。
"""

import transformers
from typing import Tuple, Union
import torch
from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions, CausalLMOutputWithPast
from component.loss import TargetLMLoss
from transformers.utils import logging


logger = logging.get_logger(__name__)


class BloomForCausalLM(transformers.BloomForCausalLM):
    """
    继承自 transformers.BloomForCausalLM。

    区别：重写 forward 方法，支持 target_mask 参数，
    使得可以只计算 target（assistant 回复）部分的 loss，
    不计算 input（human 输入）部分的 loss。
    """

    def forward(
        self,
        input_ids=None,        # token IDs, shape=(batch, seq_len)
        past_key_values=None,   # KV cache（用于增量推理）
        attention_mask=None,    # 注意力掩码，shape=(batch, seq_len)
        labels=None,            # 标签（原生 HuggingFace 的 loss 计算）
        target_mask=None,       # 目标掩码：1=计算loss, 0=忽略
        position_ids=None,      # 位置编码 ID
        head_mask=None,         # 头部掩码
        inputs_embeds=None,     # 直接输入 embedding（替代 input_ids）
        return_loss=False,      # 是否计算并返回 loss
        use_cache=None,         # 是否使用 KV cache
        output_attentions=None, # 是否输出注意力权重
        output_hidden_states=None,  # 是否输出隐状态
        return_dict=None,       # 是否返回 dict 格式
    ) -> Union[Tuple[torch.Tensor], CausalLMOutputWithCrossAttentions]:
        """
        前向传播（改写版）。

        与原始 BloomForCausalLM 的区别:
            当 return_loss=True 时，使用 TargetLMLoss 计算 loss，
            该 loss 只计算 target_mask=1 的位置的交叉熵。
            当 return_loss=False 时，行为与原始 forward 一致。
        """
        # 步骤1: 确定是否返回 dict
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # 步骤2: Bloom transformer 前向传播
        transformer_outputs = self.transformer(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = transformer_outputs[0]  # (batch, seq_len, hidden_dim)

        # 步骤3: lm_head 映射到词表 logits
        lm_logits = self.lm_head(hidden_states)  # (batch, seq_len, vocab_size)

        # 步骤4: 可选：使用 TargetLMLoss 计算 loss
        loss = None
        if return_loss:
            # 使用 TargetLMLoss 只计算 target_mask 部分的 loss
            loss_fn = TargetLMLoss(ignore_index=self.config.pad_token_id)
            loss = loss_fn(lm_logits, input_ids, target_mask)

        # 步骤5: 根据 return_dict 格式返回结果
        if not return_dict:
            output = (lm_logits,) + transformer_outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return CausalLMOutputWithCrossAttentions(
            loss=loss,
            logits=lm_logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )
