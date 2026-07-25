"""
Tokenization classes for ChatGLM — 分词器

实现 ChatGLM-6B 的分词器，基于 SentencePiece (Unigram) + 特殊 token。
支持以下特性和改造点：

核心组件:
    1. TextTokenizer: SentencePiece 底层分词器封装
    2. SPTokenizer: 上层分词器，处理特殊 token、空白/换行编码
    3. ChatGLMTokenizer: HuggingFace PreTrainedTokenizer 接口实现

RLHF 训练相关的关键改造:
    1. padding_side="left"（左侧填充）
       - 这是 RLHF 训练中的关键配置
       - 生成模型需要左侧 padding 而不是右侧 padding
       - 原因: 如果右侧填充 pad token，生成时会从 pad 位置开始
       - 左侧填充确保序列在右侧对齐，生成从有效 token 开始
    2. 自定义 _pad 方法
       - 同时 padding input_ids、attention_mask、position_ids
       - 处理 ChatGLM 特有的 2D position_ids（position_id + block_position_id）
    3. 返回 position_ids 作为模型输入的一部分
       - 这是 RLHF 训练计算 log_probs 所需的
       - 原版 GLM 在 forward 内部计算，修改版提前计算好传入
    4. model_input_names = ["input_ids", "attention_mask", "position_ids"]
       - 显式指定模型需要三个输入
"""

from typing import List, Optional, Union
import os

from transformers.tokenization_utils import PreTrainedTokenizer
from transformers.utils import logging, PaddingStrategy
from transformers.tokenization_utils_base import EncodedInput, BatchEncoding
from typing import Dict
import sentencepiece as spm
import numpy as np

logger = logging.get_logger(__name__)

PRETRAINED_POSITIONAL_EMBEDDINGS_SIZES = {
    "THUDM/chatglm-6b": 2048,
}


class TextTokenizer:
    """
    SentencePiece 基础分词器封装。

    提供对 SentencePiece 模型的直接调用接口:
        encode: 文本 → token ID 列表
        decode: token ID 列表 → 文本
        tokenize: 文本 → piece 列表（可读格式）

    词表大小: 130528 (原始文本 token)
    """

    def __init__(self, model_path):
        # 加载 SentencePiece 模型（Unigram 分词器）
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(model_path)
        self.num_tokens = self.sp.vocab_size()

    def encode(self, text):
        """将文本编码为 token ID 列表"""
        return self.sp.EncodeAsIds(text)

    def decode(self, ids: List[int]):
        """将 token ID 列表解码为文本"""
        return self.sp.DecodeIds(ids)

    def tokenize(self, text):
        """将文本切分为可读的 piece 列表"""
        return self.sp.EncodeAsPieces(text)

    def convert_tokens_to_ids(self, tokens):
        """将 token 列表转为 ID 列表"""
        return [self.sp.PieceToId(token) for token in tokens]

    def convert_token_to_id(self, token):
        """单个 token 转 ID"""
        return self.sp.PieceToId(token)

    def convert_id_to_token(self, idx):
        """单个 ID 转 token"""
        return self.sp.IdToPiece(idx)

    def __len__(self):
        return self.num_tokens


class SPTokenizer:
    """
    SentencePiece 上层分词器。

    在 TextTokenizer 基础上增加:
        1. 特殊 token 处理（[MASK], [gMASK], [sMASK], <sop>, <eop> 等）
        2. 空白/制表符编码（用于代码场景）
        3. 换行符编码
        4. Image token 支持（保留 20000 个 image token 位置）

    num_tokens = num_text_tokens + num_image_tokens
               = 130528 + 20000 = 150528
    """

    def __init__(
            self,
            vocab_file,
            num_image_tokens=20000,
            max_blank_length=80,
            byte_fallback=True,
    ):
        assert vocab_file is not None
        self.vocab_file = vocab_file
        self.num_image_tokens = num_image_tokens
        # 特殊 token 列表（这些 token 不会被 SentencePiece 切分）
        self.special_tokens = [
            "[MASK]", "[gMASK]", "[sMASK]", "<unused_0>",
            "<sop>", "<eop>", "<ENC>", "<dBLOCK>"
        ]
        self.max_blank_length = max_blank_length
        self.byte_fallback = byte_fallback
        self.text_tokenizer = TextTokenizer(vocab_file)

    def _get_text_tokenizer(self):
        return self.text_tokenizer

    @staticmethod
    def get_blank_token(length: int):
        """生成指定长度的空白占位 token"""
        assert length >= 2
        return f"<|blank_{length}|>"

    @staticmethod
    def get_tab_token():
        """制表符占位 token"""
        return f"<|tab|>"

    @property
    def num_text_tokens(self):
        """纯文本 token 数量（不含 image token）"""
        return self.text_tokenizer.num_tokens

    @property
    def num_tokens(self):
        """总 token 数量（文本 + image）"""
        return self.num_image_tokens + self.num_text_tokens

    @staticmethod
    def _encode_whitespaces(text: str, max_len: int = 80):
        """
        编码空白/制表符。

        将连续空格和制表符编码为特殊 token，避免分词器将其切碎。
        例如: "    "（4个空格）→ "<|blank_4|>"
        """
        text = text.replace("\t", SPTokenizer.get_tab_token())
        for i in range(max_len, 1, -1):
            text = text.replace(" " * i, SPTokenizer.get_blank_token(i))
        return text

    def _preprocess(self, text: str, linebreak=True, whitespaces=True):
        """预处理文本：编码换行符和空白"""
        if linebreak:
            text = text.replace("\n", "<n>")
        if whitespaces:
            text = self._encode_whitespaces(text, max_len=self.max_blank_length)
        return text

    def encode(
            self, text: str, linebreak=True, whitespaces=True, add_dummy_prefix=True
    ) -> List[int]:
        """
        RLHF 训练中使用的编码方法。

        编码流程: 预处理 → SentencePiece 编码 → token ID 偏移

        token ID 偏移:
            - image token:    0 ~ 19999
            - 文本 token: 20000 ~ 150527（原始 ID + num_image_tokens）
            偏移是为了给 image token 预留空间

        参数:
            text: 要编码的文本
            linebreak: 是否编码换行符
            whitespaces: 是否编码空白
            add_dummy_prefix: 是否添加虚拟前缀

        返回值:
            List[int]: token ID 列表
        """
        text = self._preprocess(text, linebreak, whitespaces)
        if not add_dummy_prefix:
            text = "<n>" + text  # 用换行符替代 dummy prefix
        tmp = self._get_text_tokenizer().encode(text)
        # 文本 token ID 偏移 num_image_tokens
        tokens = [x + self.num_image_tokens for x in tmp]
        return tokens if add_dummy_prefix else tokens[2:]

    def decode(self, text_ids: List[int]) -> str:
        """将 token ID 列表解码为文本"""
        ids = [int(_id) - self.num_image_tokens for _id in text_ids]
        ids = [_id for _id in ids if _id >= 0]
        text = self._get_text_tokenizer().decode(ids)
        text = text.replace("<n>", "\n")
        text = text.replace(SPTokenizer.get_tab_token(), "\t")
        for i in range(2, self.max_blank_length + 1):
            text = text.replace(self.get_blank_token(i), " " * i)
        return text

    def tokenize(
            self, text: str, linebreak=True, whitespaces=True, add_dummy_prefix=True
    ) -> List[str]:
        """
        将文本切分为 token 字符串列表（可读格式）。
        """
        text = self._preprocess(text, linebreak, whitespaces)
        if not add_dummy_prefix:
            text = "<n>" + text
        tokens = self._get_text_tokenizer().tokenize(text)
        return tokens if add_dummy_prefix else tokens[2:]

    def __getitem__(self, x: Union[int, str]):
        """
        双向映射: int → token_str 或 str → token_id
        """
        if isinstance(x, int):
            if x < self.num_image_tokens:
                return "<image_{}>".format(x)
            else:
                return self.text_tokenizer.convert_id_to_token(x - self.num_image_tokens)
        elif isinstance(x, str):
            if x.startswith("<image_") and x.endswith(">") and x[7:-1].isdigit():
                return int(x[7:-1])
            else:
                return self.text_tokenizer.convert_token_to_id(x) + self.num_image_tokens
        else:
            raise ValueError("The key should be str or int.")


class ChatGLMTokenizer(PreTrainedTokenizer):
    """
    HuggingFace 兼容的 ChatGLM 分词器。

    RLHF 关键配置:
        padding_side="left":
            - RLHF 训练中生成回答时需要左侧 padding
            - 原因: 左侧 padding 确保所有序列在右侧对齐
            - 模型自回归生成时从右侧最后一个有效 token 开始
            - 如果右侧 padding，模型会先生成 pad token → 无效输出
            - 这对于 batch generation 至关重要

    模型输入: input_ids, attention_mask, position_ids（三个都需要）
    """

    vocab_files_names = {"vocab_file": "ice_text.model"}
    max_model_input_sizes = PRETRAINED_POSITIONAL_EMBEDDINGS_SIZES
    # 模型期望的三个输入（注意包含 position_ids）
    model_input_names = ["input_ids", "attention_mask", "position_ids"]

    def __init__(
            self,
            vocab_file,
            do_lower_case=False,
            remove_space=False,
            bos_token='<sop>',          # 开始 token
            eos_token='<eop>',          # 结束 token
            end_token='</s>',           # 结束上下文标记
            mask_token='[MASK]',        # 标准 MASK
            gmask_token='[gMASK]',      # 全局 MASK（ChatGLM 特色）
            padding_side="left",        # ← RLHF 关键：左侧填充
            pad_token="<pad>",          # 填充 token
            unk_token="<unk>",          # 未知 token
            num_image_tokens=20000,     # image token 数量
            **kwargs
    ) -> None:
        # 保存配置
        self.do_lower_case = do_lower_case
        self.remove_space = remove_space
        self.vocab_file = vocab_file
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.end_token = end_token
        self.mask_token = mask_token
        self.gmask_token = gmask_token

        # 初始化底层 SPTokenizer
        self.sp_tokenizer = SPTokenizer(vocab_file, num_image_tokens=num_image_tokens)

        # 调用父类（传递特殊 token 映射）
        super().__init__(
            do_lower_case=do_lower_case,
            remove_space=remove_space,
            padding_side=padding_side,
            bos_token=bos_token,
            eos_token=eos_token,
            end_token=end_token,
            mask_token=mask_token,
            gmask_token=gmask_token,
            pad_token=pad_token,
            unk_token=unk_token,
            num_image_tokens=num_image_tokens,
            **kwargs
        )

    @property
    def gmask_token_id(self) -> Optional[int]:
        """[gMASK] token 的 ID"""
        if self.gmask_token is None:
            return None
        return self.convert_tokens_to_ids(self.gmask_token)

    @property
    def end_token_id(self) -> Optional[int]:
        """结束上下文 token 的 ID"""
        if self.end_token is None:
            return None
        return self.convert_tokens_to_ids(self.end_token)

    @property
    def vocab_size(self):
        """词表总大小（文本 token + image token）"""
        return self.sp_tokenizer.num_tokens

    def get_vocab(self):
        """以 dict 形式获取词表"""
        vocab = {self._convert_id_to_token(i): i for i in range(self.vocab_size)}
        vocab.update(self.added_tokens_encoder)
        return vocab

    def preprocess_text(self, inputs):
        """预处理输入文本（去空格/小写化）"""
        if self.remove_space:
            outputs = " ".join(inputs.strip().split())
        else:
            outputs = inputs
        if self.do_lower_case:
            outputs = outputs.lower()
        return outputs

    def _tokenize(self, text, **kwargs):
        """返回 tokenized 字符串列表"""
        text = self.preprocess_text(text)
        seq = self.sp_tokenizer.tokenize(text)
        return seq

    def _decode(
            self,
            token_ids: Union[int, List[int]],
            skip_special_tokens: bool = False,
            clean_up_tokenization_spaces: bool = True,
            **kwargs
    ) -> str:
        """将 token ID 解码为文本"""
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        if len(token_ids) == 0:
            return ""
        if self.pad_token_id in token_ids:
            token_ids = list(filter((self.pad_token_id).__ne__, token_ids))
        return self.sp_tokenizer.decode(token_ids)

    def _convert_token_to_id(self, token):
        """token → ID"""
        return self.sp_tokenizer[token]

    def _convert_id_to_token(self, index):
        """ID → token"""
        return self.sp_tokenizer[index]

    def save_vocabulary(self, save_directory, filename_prefix=None):
        """保存词表文件"""
        if os.path.isdir(save_directory):
            vocab_file = os.path.join(
                save_directory, self.vocab_files_names["vocab_file"]
            )
        else:
            vocab_file = save_directory
        with open(self.vocab_file, 'rb') as fin:
            proto_str = fin.read()
        with open(vocab_file, "wb") as writer:
            writer.write(proto_str)
        return (vocab_file,)

    def build_inputs_with_special_tokens(
            self, token_ids_0: List[int], token_ids_1: Optional[List[int]] = None
    ) -> List[int]:
        """
        构建带特殊 token 的输入序列。

        ChatGLM 格式: token_ids + [gMASK, <sop>]
        可选: + token_ids_1 + [<eop>]
        """
        gmask_id = self.sp_tokenizer[self.gmask_token]
        eos_id = self.sp_tokenizer[self.eos_token]
        token_ids_0 = token_ids_0 + [gmask_id, self.sp_tokenizer[self.bos_token]]
        if token_ids_1 is not None:
            token_ids_0 = token_ids_0 + token_ids_1 + [eos_id]
        return token_ids_0

    def _pad(
            self,
            encoded_inputs: Union[Dict[str, EncodedInput], BatchEncoding],
            max_length: Optional[int] = None,
            padding_strategy: PaddingStrategy = PaddingStrategy.DO_NOT_PAD,
            pad_to_multiple_of: Optional[int] = None,
            return_attention_mask: Optional[bool] = None,
    ) -> dict:
        """
        ⭐ RLHF 改造的关键方法：左侧填充 + 自动生成 position_ids。

        RLHF 训练中需要满足:
            1. 左侧填充: 确保有效 token 右对齐
            2. position_ids 与 input_ids 一起填充:
               - 2D position_ids 包含 (position_id, block_position_id)
               - 填充部分 position_id 和 block_position_id 都为 0
            3. attention_mask 左侧填充 True（pad 不参与注意力）

        填充流程:
            1. 计算 context_length（到 <sop> token 之前的长度）
            2. 构建 attention_mask（三角矩阵 + context 全可见）
            3. 构建 position_ids（2D: 位置编码 + 块内位置编码）
            4. 左侧填充 pad_token
        """
        # 加载特殊 token ID
        bos_token_id = self.sp_tokenizer[self.bos_token]
        mask_token_id = self.sp_tokenizer[self.mask_token]
        gmask_token_id = self.sp_tokenizer[self.gmask_token]

        # 强制左侧填充（RLHF 训练所必需）
        assert self.padding_side == "left"

        required_input = encoded_inputs[self.model_input_names[0]]
        seq_length = len(required_input)

        if padding_strategy == PaddingStrategy.LONGEST:
            max_length = len(required_input)

        # 计算 pad_to_multiple_of（Tensor Core 对齐）
        if max_length is not None and pad_to_multiple_of is not None and (max_length % pad_to_multiple_of != 0):
            max_length = ((max_length // pad_to_multiple_of) + 1) * pad_to_multiple_of

        needs_to_be_padded = padding_strategy != PaddingStrategy.DO_NOT_PAD and len(required_input) != max_length

        # 如果未提供 attention_mask，自动生成
        if max_length is not None:
            if "attention_mask" not in encoded_inputs:
                if bos_token_id in required_input:
                    context_length = required_input.index(bos_token_id)
                else:
                    context_length = seq_length
                # ChatGLM 的注意力掩码 (batch, 1, seq, seq)
                # - 下三角（auto-regressive mask）
                # - context 部分全 1（双向可见）
                attention_mask = np.ones((1, seq_length, seq_length))
                attention_mask = np.tril(attention_mask)
                attention_mask[:, :, :context_length] = 1
                attention_mask = np.bool_(attention_mask < 0.5)
                encoded_inputs["attention_mask"] = attention_mask

            # 如果未提供 position_ids，自动生成
            if "position_ids" not in encoded_inputs:
                if bos_token_id in required_input:
                    context_length = required_input.index(bos_token_id)
                else:
                    context_length = seq_length
                # 第1维: 位置编码 position_id
                position_ids = np.arange(seq_length, dtype=np.int64)
                mask_token = mask_token_id if mask_token_id in required_input else gmask_token_id
                if mask_token in required_input:
                    mask_position = required_input.index(mask_token)
                    position_ids[context_length:] = mask_position
                # 第2维: 块内位置 block_position_id
                block_position_ids = np.concatenate(
                    [np.zeros(context_length, dtype=np.int64),
                     np.arange(1, seq_length - context_length + 1, dtype=np.int64)]
                )
                # 拼接为 2D position_ids: (2, seq_length)
                encoded_inputs["position_ids"] = np.stack([position_ids, block_position_ids], axis=0)

        # 左侧填充（这是 RLHF 的关键配置）
        if needs_to_be_padded:
            difference = max_length - len(required_input)

            # attention_mask: 左侧填充 True（被 mask 掉）
            if "attention_mask" in encoded_inputs:
                encoded_inputs["attention_mask"] = np.pad(
                    encoded_inputs["attention_mask"],
                    pad_width=[(0, 0), (difference, 0), (difference, 0)],
                    mode='constant', constant_values=True
                )
            # token_type_ids: 左侧填充
            if "token_type_ids" in encoded_inputs:
                encoded_inputs["token_type_ids"] = [self.pad_token_type_id] * difference + \
                    encoded_inputs["token_type_ids"]
            # special_tokens_mask: 左侧填充
            if "special_tokens_mask" in encoded_inputs:
                encoded_inputs["special_tokens_mask"] = [1] * difference + \
                    encoded_inputs["special_tokens_mask"]
            # position_ids: 左侧填充 0
            if "position_ids" in encoded_inputs:
                encoded_inputs["position_ids"] = np.pad(
                    encoded_inputs["position_ids"],
                    pad_width=[(0, 0), (difference, 0)]
                )
            # input_ids: 左侧填充 pad_token_id
            encoded_inputs[self.model_input_names[0]] = \
                [self.pad_token_id] * difference + required_input

        return encoded_inputs
