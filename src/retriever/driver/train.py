import logging
import os
import sys

from transformers import AutoTokenizer
from transformers import (
    HfArgumentParser,
    set_seed,
)

from retriever.arguments import ModelArguments, DataArguments, \
    TevatronTrainingArguments as TrainingArguments
from retriever.dataset import TrainDataset
from retriever.collator21 import TrainCollator
from retriever.modeling import EncoderModel as DenseModel
from retriever.trainer import TevatronTrainer as Trainer

logger = logging.getLogger(__name__)


# dataset, collator, model, trainer
def main():
    # 解析命令行参数 =================================================================
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))

    # model_args, data_args, training_args
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()
        model_args: ModelArguments
        data_args: DataArguments
        training_args: TrainingArguments

    # 防止你误覆盖已有训练结果, 除非加 --overwrite_output_dir
    if (
            os.path.exists(training_args.output_dir)
            and os.listdir(training_args.output_dir)
            and training_args.do_train
            and not training_args.overwrite_output_dir
    ):
        raise ValueError(
            f"Output directory ({training_args.output_dir}) already exists and is not empty. Use --overwrite_output_dir to overcome."
        )

    # Setup logging 初始化日志与随机种子 ======================================================
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )

    logger.info("Training/evaluation parameters %s", training_args)
    logger.info("MODEL parameters %s", model_args)

    set_seed(training_args.seed)

    # 加载 Tokenizer (right) ======================================================
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = 'right'

    # 构造模型 ======================================================
    model = DenseModel.build(
        model_args,
        training_args,
        cache_dir=model_args.cache_dir,
        attn_implementation="sdpa"
    )

    # 加载数据集与 collator ======================================================
    train_dataset = TrainDataset(data_args)  # dataset
    collator = TrainCollator(data_args, tokenizer)  # tokenizer

    # 构建 Trainer ======================================================
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator
    )
    train_dataset.trainer = trainer

    # 启动训练 ======================================================
    trainer.train()

    # 保存模型与 tokenizer ======================================================
    trainer.save_model()
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    main()