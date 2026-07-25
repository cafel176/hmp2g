"""
ChatGLM model configuration — 配置文件

继承 HuggingFace PretrainedConfig，定义 ChatGLM-6B 模型架构超参数。
此文件中定义的所有参数均可通过 from_pretrained() 加载时自动读取。

相对于官方 ChatGLM-6B 的改动（为了适应 RLHF 训练）:
    1. 增加了 pre_seq_len / prefix_projection 参数
       - 用于 P-Tuning v2 微调（Prefix Tuning）
       - pre_seq_len: P-Tuning 的前缀虚拟 token 数量
       - prefix_projection: 是否使用两层 MLP 编码前缀
    2. 增加了 quantization_bit 参数
       - 支持模型量化以减少显存占用
       - 在 RLHF 训练中多个模型并行时用于节省显存
    3. 设置 use_cache=False 作为默认值
       - RL 训练中通过 prepare_inputs_for_generation 手动控制缓存
"""

from transformers.configuration_utils import PretrainedConfig
from transformers.utils import logging

logger = logging.get_logger(__name__)


class ChatGLMConfig(PretrainedConfig):
    r"""
    ChatGLM-6B 模型配置类。

    用于存储 ChatGLMModel 的架构配置参数。使用默认参数可实例化
    与 THUDM/ChatGLM-6B (HuggingFace) 相同架构的模型。

    继承自 PretrainedConfig，支持 from_pretrained() / save_pretrained()。

    关键架构参数:
        - hidden_size=4096: 隐层维度
        - num_layers=28: Transformer 层数
        - num_attention_heads=32: 注意力头数
        - inner_hidden_size=16384: FFN 内部维度 (4x hidden_size)
        - vocab_size=150528: 词表大小 (包含 image token)
        - position_encoding_2d=True: 使用二维位置编码（位置编码+块内位置）
        - max_sequence_length=2048: 最大序列长度
    """
    model_type = "chatglm"

    def __init__(
            self,
            vocab_size=150528,              # 词表大小（包含 20000 个 image token）
            hidden_size=4096,                # Transformer 隐层维度
            num_layers=28,                   # Transformer 层数
            num_attention_heads=32,          # 注意力头数
            layernorm_epsilon=1e-5,          # LayerNorm epsilon
            use_cache=False,                 # 是否使用 KV cache（默认为 False）
            bos_token_id=150004,             # 序列开始 token ID
            eos_token_id=150005,             # 序列结束 token ID
            mask_token_id=150000,            # [MASK] token ID
            gmask_token_id=150001,           # [gMASK] token ID（全局 MASK）
            pad_token_id=0,                  # Padding token ID
            max_sequence_length=2048,        # 最大序列长度
            inner_hidden_size=16384,         # FFN 中间层维度（4x hidden_size）
            position_encoding_2d=True,       # 是否使用 2D 位置编码
            quantization_bit=0,              # 量化位数（0=不量化, 4=Int4, 8=Int8）
            pre_seq_len=None,                # P-Tuning v2 前缀序列长度
            prefix_projection=False,         # P-Tuning v2 是否使用 MLP 投影
            **kwargs
    ):
        # 保存模型架构参数（这些参数定义了网络结构）
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.max_sequence_length = max_sequence_length
        self.layernorm_epsilon = layernorm_epsilon
        self.inner_hidden_size = inner_hidden_size
        self.use_cache = use_cache

        # 特殊 token ID
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.mask_token_id = mask_token_id
        self.gmask_token_id = gmask_token_id

        # 位置编码与量化
        self.position_encoding_2d = position_encoding_2d
        self.quantization_bit = quantization_bit

        # P-Tuning v2 参数（RLHF 训练中未使用，保留兼容性）
        self.pre_seq_len = pre_seq_len
        self.prefix_projection = prefix_projection

        # 调用父类构造函数，传递特殊 token ID
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs
        )

