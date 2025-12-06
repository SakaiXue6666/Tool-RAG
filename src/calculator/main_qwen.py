import pandas as pd
import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import DataLoader
from peft import LoraConfig, get_peft_model, PeftModelForCausalLM
from calculator.utils import (
    load_asdiv,
    can_use_calculator,
    use_calculator,
    extract_label,
)
from tqdm.auto import tqdm
from datasets import Dataset

def get_device():
    """Get the best available device"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def get_lora_layers(model, bottom_ratio=0.25, top_ratio=0.25):
    num_layers = len(model.model.model.layers)
    bottom_n = int(num_layers * bottom_ratio)
    top_n = int(num_layers * top_ratio)

    low = list(range(0, bottom_n))
    high = list(range(num_layers - top_n, num_layers))
    layers = low + high

    print("Using LoRA layers:", layers)
    return layers

def mark_only_selected_layers_trainable(model, layers_to_train):
    for name, param in model.named_parameters():
        # 判断是否属于指定层
        is_target_layer = any(f".layers.{i}." in name for i in layers_to_train)

        # 判断是否注意力矩阵
        is_att_param = any(x in name for x in ["q_proj", "k_proj", "v_proj", "o_proj"])

        if is_target_layer and is_att_param:
            param.requires_grad = True
        else:
            param.requires_grad = False


def main():
    """Initialize the pre-trained Pythia model"""
    device = get_device()
    print(f"Using device: {device}")
    
    model = AutoModelForCausalLM.from_pretrained(
        "/root/autodl-tmp/starter_code/models/qwen2_5-1_5b",
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(
        "/root/autodl-tmp/starter_code/models/qwen2_5-1_5b",
        trust_remote_code=True,
    )

    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

    ########################################
    # ① LoRA 之前：冻结全部 base model 参数
    ########################################
    for name, param in model.named_parameters():
        param.requires_grad = False
    
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        layers_to_transform=[0, 1, 2, 3, 4, 5, 6, 21, 22, 23, 24, 25, 26, 27],
        bias="none",
        task_type="CAUSAL_LM",
    )

    """ Initialize a rank-16 LoRA module """
    model = get_peft_model(model, peft_config)

    # 冻结所有层，只让我们想要的层训练
    #layers_to_train = get_lora_layers(model)
    #mark_only_selected_layers_trainable(model, layers_to_train)

    dataset = load_asdiv()

    # train(model, tokenizer, dataset["train"])
    
    model1 = AutoModelForCausalLM.from_pretrained(
        "/root/autodl-tmp/starter_code/src/calculator/qwen2_5-1_5b-asdiv",
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    evaluate(model1, tokenizer, dataset["test"])

    print("Done!")


def evaluate(
    model: PeftModelForCausalLM, tokenizer: AutoTokenizer, test_dataset: Dataset
):
    device = get_device()  # ✅ 修复
    test_data = test_dataset.to_pandas()
    test_data["label"] = pd.to_numeric(test_data["label"])

    generations_calc = []
    labels_calc = []
    generations_no_calc = []
    labels_no_calc = []

    count = 0
    for prefix in tqdm(test_data["text"]):
        prefix = (
            "You are a calculator, please help to do calculation, "
            "the output is in a format: <<a@b>>c\n\n"
            f"{prefix}\n"
        )
        # with calculator access
        answer_calc = inference(model, tokenizer, prefix, calculator=True)

        if count < 3:
            print(answer_calc)
        count += 1
        
        # without calculator access
        answer_no_calc = inference(model, tokenizer, prefix, calculator=False)
        generations_calc.append(answer_calc)
        generations_no_calc.append(answer_no_calc)

        labels_calc.append(extract_label(answer_calc))
        labels_no_calc.append(extract_label(answer_no_calc))

    test_data["answer-calc"] = generations_calc
    test_data["answer-no-calc"] = generations_no_calc
    test_data["label-calc"] = labels_calc
    test_data["label-no-calc"] = labels_no_calc
    test_data.to_json("qwen2_5-1_5b-asdiv/eval.jsonl", lines=True, orient="records")

    acc_calc = np.isclose(test_data["label-calc"], test_data["label"]).mean()
    acc_no_calc = np.isclose(test_data["label-no-calc"], test_data["label"]).mean()
    print(
        f"test accuracy with calculator: {acc_calc:.1%}",
    )
    print(
        f"test accuracy without calculator: {acc_no_calc:.1%}",
    )
    print("Done!")


def train(
    model: PeftModelForCausalLM,
    tokenizer: AutoTokenizer,
    train_dataset: Dataset,
    grad_acc_steps: int = 1,
    batch_size: int = 4,
    epochs: int = 10,
) -> None:
    device = get_device()  # ✅ 修复

    # =========================
    # 正确的格式化函数
    # =========================
    def format_sample(x):
        prompt = (
            "You are a calculator, please help to do calculation, "
            "the output is in a format: <<a@b>>c\n\n"
            f"{x['text']}\n"
            f"{x['target']}"  # 直接接上答案
        )

        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        ids.append(tokenizer.eos_token_id)

        return {"input_ids": ids}
    
    tokenized_dataset = train_dataset.map(format_sample)

    # =========================
    # 移除所有非必要字段
    # =========================
    tokenized_dataset = tokenized_dataset.remove_columns(
        [c for c in tokenized_dataset.column_names if c != "input_ids"]
    )

    # =========================
    # 使用正确的 Seq2Seq collator
    # =========================
    from transformers import DataCollatorForLanguageModeling
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    dataloader = DataLoader(
        tokenized_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=4e-4)
    step = 0
    for epoch_num in range(epochs):
        for batch in (pbar := tqdm(dataloader, desc=f"epoch {epoch_num+1}/{epochs}")):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            outputs["loss"].backward()

            if (step + 1) % grad_acc_steps == 0:
                opt.step()
                opt.zero_grad()

            pbar.set_postfix({"loss": outputs["loss"].item()})
            step += 1

    model.save_pretrained("qwen2_5-1_5b-asdiv")

# def train(
#     model: PeftModelForCausalLM,
#     tokenizer: AutoTokenizer,
#     train_dataset: Dataset,
#     grad_acc_steps: int = 1,
#     batch_size: int = 8,
#     epochs: int = 5,
# ) -> None:

#     device = get_device()

#     # =========================
#     # 正确的格式化函数
#     # =========================
#     def format_sample(x):
#         prompt = (
#             "You are a calculator, please help to do calculation, "
#             "the output is in a format: <<a@b>>c\n\n"
#             f"{x['text']}\n"
#         )

#         prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
#         target_ids = tokenizer(x["target"], add_special_tokens=False)["input_ids"]

#         input_ids = prompt_ids + target_ids + [tokenizer.eos_token_id]
#         labels = [-100] * len(prompt_ids) + target_ids + [tokenizer.eos_token_id]

#         return {
#             "input_ids": input_ids,
#             "labels": labels
#         }

#     # Apply formatting
#     tokenized_dataset = train_dataset.map(format_sample)

#     # =========================
#     # 移除所有非必要字段
#     # =========================
#     columns_to_keep = ["input_ids", "labels"]
#     tokenized_dataset = tokenized_dataset.remove_columns(
#         [c for c in tokenized_dataset.column_names if c not in columns_to_keep]
#     )

#     # =========================
#     # 使用正确的 Seq2Seq collator
#     # =========================
#     from transformers import DataCollatorForSeq2Seq
#     collator = DataCollatorForSeq2Seq(
#         tokenizer,
#         padding=True,
#         max_length=256,
#         return_tensors="pt",
#     )

#     dataloader = DataLoader(
#         tokenized_dataset,
#         batch_size=batch_size,
#         collate_fn=collator,
#         shuffle=True,
#     )

#     opt = torch.optim.AdamW(model.parameters(), lr=4e-4)

#     step = 0
#     for epoch_num in range(epochs):
#         pbar = tqdm(dataloader, desc=f"epoch {epoch_num + 1}/{epochs}")
#         for batch in pbar:

#             batch = {k: v.to(device) for k, v in batch.items()}

#             outputs = model(**batch)
#             loss = outputs["loss"]
#             loss.backward()

#             if (step + 1) % grad_acc_steps == 0:
#                 opt.step()
#                 opt.zero_grad()

#             pbar.set_postfix({"loss": loss.item()})
#             step += 1

#     model.save_pretrained("qwen2_5-1_5b-asdiv")



# @torch.inference_mode(True)
# def inference(
#     model: PeftModelForCausalLM,
#     tokenizer: AutoTokenizer,
#     prefix: str,
#     calculator: bool = True,
#     max_tokens: int = 50,
# ) -> str:
#     device = get_device()  # ✅ 修复

#     original_prefix = prefix
#     generated = ""
    
#     # Target: The answer is <<8*2>>16 baby hahaha
#     for i in range(max_tokens):
#         if calculator and can_use_calculator(generated):  # The answer is <<8*2>>
#             generated = use_calculator(generated)
#             prefix = original_prefix + generated  # The answer is <<8*2>>16
#             continue

#         prefix = original_prefix + generated
        
#         inputs = tokenizer(prefix, return_tensors="pt").to(device)
        
#         outputs = model(**inputs)  # baby
#         next_token_id = outputs["logits"][0, -1].argmax().item()
#         if next_token_id == tokenizer.eos_token_id:
#             break

#         generated = generated + tokenizer.decode([next_token_id], skip_special_tokens=True)
        
#         # The answer is <<8*2>>16 baby
#     return generated

@torch.inference_mode(True)
def inference(
    model: PeftModelForCausalLM,
    tokenizer: AutoTokenizer,
    prefix: str,
    calculator: bool = True,
    max_tokens: int = 40,
) -> str:
    device = get_device()  # ✅ 修复
    # Target: The answer is <<8*2>>16 baby hahaha
    for i in range(max_tokens):
        if calculator and can_use_calculator(prefix):  # The answer is <<8*2>>
            prefix = use_calculator(prefix)  # The answer is <<8*2>>16

        input_ids = tokenizer(prefix)["input_ids"]
        outputs = model(
            input_ids=torch.tensor([input_ids], dtype=torch.int64, device=device)
        )  # baby
        next_token_id = outputs["logits"][0][-1].argmax().item()
        if next_token_id == tokenizer.eos_token_id:
            break
        prefix = tokenizer.decode(input_ids + [next_token_id])  # The answer is <<8*2>>16 baby
    return prefix



if __name__ == "__main__":
    main()
