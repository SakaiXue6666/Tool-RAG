import logging
from typing import List, Tuple
from dataclasses import dataclass
from transformers import PreTrainedTokenizer
from retriever.arguments import DataArguments

logger = logging.getLogger(__name__)


# 训练阶段
@dataclass
class TrainCollator:
    data_args: DataArguments
    tokenizer: PreTrainedTokenizer

    def __call__(self, features: List[Tuple[str, List[str]]]):
        """
        Collate function for training.
        :param features: list of (query, passages) tuples
        :return: tokenized query_ids, passage_ids
        """
        # (query1, [pos1, neg1, neg2])
        # (queryB, [posB, neg1, neg2])
        all_queries = [f[0] for f in features]  # [query1, queryB]
        all_passages = []  # [pos1, neg1, neg2, posB, neg1, neg2]
        for f in features:
            if not f[1]:  # 没有任何passage
                print(f"[WARN] Query has NO passages! Query text: {f[0]}")
            all_passages.extend(f[1])

        # tokenizer; 先不 pad、mask; 先减 1, 后补 EOS =========================================
        # Max len is -1 because we force an EOS token
        q_collated = self.tokenizer(
            all_queries,
            padding=False,
            truncation=True,
            max_length=self.data_args.query_max_len - 1,
            return_attention_mask=False,
            return_token_type_ids=False,
            add_special_tokens=True,
        )
        d_collated = self.tokenizer(
            all_passages,
            padding=False,
            truncation=True,
            max_length=self.data_args.passage_max_len - 1,
            return_attention_mask=False,
            return_token_type_ids=False,
            add_special_tokens=True,
        )

        # 末尾追加 EOS =================================================
        q_collated['input_ids'] = [q + [self.tokenizer.eos_token_id] for q in q_collated['input_ids']]
        d_collated['input_ids'] = [d + [self.tokenizer.eos_token_id] for d in d_collated['input_ids']]

        # pad, mask; 这些硬件/算子在底层矩阵运算中要求张量的维度是某个“对齐数”的倍数 ==============
        q_collated = self.tokenizer.pad(
            q_collated,
            padding=True,
            pad_to_multiple_of=self.data_args.pad_to_multiple_of,  # 16
            return_attention_mask=True,
            return_tensors='pt',
        )
        d_collated = self.tokenizer.pad(
            d_collated,
            padding=True,
            pad_to_multiple_of=self.data_args.pad_to_multiple_of,  # 16
            return_attention_mask=True,
            return_tensors='pt',
        )
        return q_collated, d_collated


# 推理 / 编码阶段
@dataclass
class EncodeCollator:
    data_args: DataArguments
    tokenizer: PreTrainedTokenizer

    def __call__(self, features: List[Tuple[str, str]]):
        # ("Q1": "Query: 我是奶龙")
        # ("P1", "Passage: 我才是奶龙")
        """
        Collate function for encoding.
        :param features: list of (id, text) tuples
        """
        text_ids = [x[0] for x in features]
        texts = [x[1] for x in features]
        max_length = self.data_args.query_max_len if self.data_args.encode_is_query else self.data_args.passage_max_len
        collated_texts = self.tokenizer(
            texts,
            padding=False,
            truncation=True,
            max_length=max_length - 1,
            return_attention_mask=False,
            return_token_type_ids=False,
            add_special_tokens=True,
        )

        collated_texts['input_ids'] = [x + [self.tokenizer.eos_token_id] for x in collated_texts['input_ids']]
        collated_texts = self.tokenizer.pad(
            collated_texts,
            padding=True,
            pad_to_multiple_of=self.data_args.pad_to_multiple_of,
            return_attention_mask=True,
            return_tensors='pt',
        )
        return text_ids, collated_texts