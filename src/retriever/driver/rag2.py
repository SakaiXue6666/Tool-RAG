import argparse
import json
import os

import random

import torch
from tqdm import trange
from transformers import AutoTokenizer, AutoModelForCausalLM

from calculator.utils import can_use_calculator, use_calculator


def determine_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def enable_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# def initialize_pythia(
#         model_name: str,
#         device: str,
# ) -> tuple[AutoTokenizer, AutoModelForCausalLM]:
#     """Initialize pythia tokenizer and model

#     Args:
#         model_name: the name of the model to load
#         device: device to put the model on

#     Returns:
#         tokenizer: the tokenizer
#         model: the model

#     Note: you should implement this function and learn how to load tokenizer and model using the `transformers` library. For Pythia, use `eos_token` for `pad_token`, and set `padding_side` to "left" in the tokenizer.
#     """

#     # load the tokenizer and model
#     tokenizer = AutoTokenizer.from_pretrained(model_name)
#     tokenizer.pad_token = tokenizer.eos_token
#     tokenizer.padding_side = "left"

#     try:
#         model = AutoModelForCausalLM.from_pretrained(model_name, attn_implementation="flash_attention_2",
#                                                      torch_dtype=torch.bfloat16).to(device)
#     except Exception:  ###
#         model = AutoModelForCausalLM.from_pretrained(
#             model_name, torch_dtype=torch.bfloat16
#         ).to(device)

#     return tokenizer, model

def initialize_pythia(
        device: str,
) -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    """Initialize pythia tokenizer and model

    Args:
        model_name: the name of the model to load
        device: device to put the model on

    Returns:
        tokenizer: the tokenizer
        model: the model

    Note: you should implement this function and learn how to load tokenizer and model using the `transformers` library. For Pythia, use `eos_token` for `pad_token`, and set `padding_side` to "left" in the tokenizer.
    """

    # load the tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained("/root/autodl-tmp/qwen2_5-1_5b")
    
    # Qwen 默认 pad_token 就是 eos
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        "/root/autodl-tmp/starter_code/src/calculator/qwen2_5-1_5b-asdiv",
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    return tokenizer, model


# @torch.inference_mode()
# def generate_pythia(
#         model: AutoModelForCausalLM,
#         device: str,
#         tokenizer: AutoTokenizer,
#         prefixes: list[str],
#         batch_size: int,
#         max_new_tokens: int = 32,
#         temperature: float = 0.1,
# ) -> list[str]:
#     """Generates completions conditioned on prefixes

#     Args:
#         model: the language model
#         device: device to put the tensors on
#         tokenizer: the tokenizer
#         prefixes: a list of strings as prefixes for generation
#         batch_size: number of prefixes to batch together during generation
#         max_new_tokens: the number of tokens to generate for each prefix
#         temperature: temperature parameter of softmax; should be greater than 0 for sampling

#     Returns:
#         generations: a list of strings (continuations to prefixes)

#     Note: you should implement a batched version of this function by directly using the `model.generate` method.
#     """

#     generations = []

#     # do batched generation
#     for i in trange(0, len(prefixes), batch_size):
#         # tokenize the prefixes
#         batch_prefixes = prefixes[i: i + batch_size]
#         tokenized_prefixes = tokenizer(
#             batch_prefixes, return_tensors="pt", padding=True
#         ).to(device)

#         outputs = model.generate(
#             **tokenized_prefixes,
#             max_new_tokens=max_new_tokens,
#             temperature=temperature,
#             do_sample=True,
#             pad_token_id=tokenizer.eos_token_id,
#             eos_token_id=tokenizer.eos_token_id,
#         )
#         # 只取新增的 token
#         continuations = outputs[:, tokenized_prefixes["input_ids"].shape[1]:]

#         # decode the generated tokens
#         batch_generations = tokenizer.batch_decode(
#             continuations, skip_special_tokens=True
#         )
#         generations.extend(batch_generations)

#     return generations

@torch.inference_mode()
def calculator_inference(calc_model, calc_tokenizer, prefix: str, max_tokens=40):
    for _ in range(max_tokens):
        if can_use_calculator(prefix):
            prefix = use_calculator(prefix)

        inputs = calc_tokenizer(prefix, return_tensors="pt").to(calc_model.device)
        outputs = calc_model(**inputs)
        next_token = outputs["logits"][0, -1].argmax().item()

        if next_token == calc_tokenizer.eos_token_id:
            break

        prefix += calc_tokenizer.decode([next_token], skip_special_tokens=True)

    return prefix

@torch.inference_mode()
def generate_pythia(
        model,              # RAG/Chat model
        device,
        tokenizer,          # RAG/Chat tokenizer
        prefixes,
        batch_size,
        max_new_tokens=32,
        temperature=0.1,
) -> list[str]:

    generations = []

    normal_prefixes = []
    normal_indices = []

    # ==============================
    # 第一轮：分离 calculator / normal
    # ==============================
    for idx, prefix in enumerate(prefixes):

        if "calculator" in prefix.lower():  # calculator 模式
            result = calculator_inference(model, tokenizer, prefix)
            generations.append(result)
        else:
            # 记录普通 QA / RAG
            normal_indices.append(idx)
            normal_prefixes.append(prefix)

    # ==============================
    # 第二轮：对 normal 走 batch 生成
    # ==============================
    if normal_prefixes:
        for i in range(0, len(normal_prefixes), batch_size):
            batch = normal_prefixes[i:i + batch_size]

            inputs = tokenizer(
                batch, return_tensors="pt", padding=True
            ).to(device)

            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            # 取新增 token
            new_tokens = outputs[:, inputs["input_ids"].shape[1]:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

            # 放回对应位置
            for j, answer in zip(normal_indices[i:i + batch_size], decoded):
                generations.insert(j, answer)

    return generations


def get_rag(query_id, doc2text, query2docs, top_n, shuffle):
    """Returns the text of the top-documents associated with each query.

    Args:
        query_id (_type_): query identifier
        doc2text (dict): maps document identifier to text
        query2docs (dict): maps query identifier to top-N doc ids
        top_n (int): number of top-docs to return
        shuffle (bool): whether or not to shuffle the top-N


    Returns:
        str: white-space separeted text of top-N documents.
    """
    # 输入：qid，以及 qid → [docid...]、docid → 文本 的映射
    # 输出：把 top-N 文档的文本拼成一段 context
    doc_ids = query2docs.get(str(query_id), [])[:top_n]
    if shuffle:
        random.shuffle(doc_ids)

    # 拼接 top-n 文本，用两个换行隔开
    retrieved_texts = [doc2text[str(did)] for did in doc_ids if str(did) in doc2text]
    rag_text = "\n\n".join(retrieved_texts)
    return rag_text


def apply_prompt(prefixes, trec_run, doc2text, query2docs, tokenizer):
    new_prefixes = []

    for prefix, query_id in prefixes:
        if "rag" in prefix.lower() and trec_run is not None:
                rag = get_rag(query_id, doc2text, query2docs, top_n=1, shuffle=False)
                user_msg = f"Use the following retrieved document to answer.\n\n{rag}\n\nQuestion: {prefix}"
        else:
            user_msg = prefix

        chat = [
            {"role": "user", "content": user_msg}
        ]
        new_prefix = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

        new_prefixes.append(new_prefix)

    return new_prefixes


def main():
    enable_tf32()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prefixes",
        type=str,
        required=True,
        help="a json file with a list of strings as prefixes for generation",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=32,
        help="number of new tokens to generate",
    )
    parser.add_argument(
        "--temperature", type=float, default=1, help="temperature in sampling"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="number of prefixes to batch together during generation",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="directory to save the generated outputs",
    )
    parser.add_argument(
        "--augmentation_run",
        type=str,
        default=None,
        help="trec formatted run for RAG",
    )

    args = parser.parse_args()

    # If necessary, load passage corpus for RAG, and get top-N document for each question.
    if args.augmentation_run is not None:
        from datasets import load_dataset
    
        dataset = load_dataset('jmvcoelho/toy-corpus', split='train')
    
        docid_to_text = {}
    
        for item in dataset:
            d_id = str(item["docid"])               # 正确的 docid 字段
            text = item["text"]                     # 正确的 text 字段
            title = item.get("title", "")           # title 可能为空
    
            # 就这么存最稳妥
            if title:
                docid_to_text[d_id] = f"{title}\n{text}"
            else:
                docid_to_text[d_id] = text
    
        qid_to_topdocs = {}
    
        with open(args.augmentation_run, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                qid, _, docid = parts[:3]
                qid_to_topdocs.setdefault(qid, []).append(docid)

    else:  # this means that RAG won't be performed.
        docid_to_text = None
        qid_to_topdocs = None

    # with open(args.prefixes) as f:
    #     prefixes = [(json.loads(line)["prefix"], json.loads(line)["qid"]) for line in f]
    #     prefixes = apply_prompt(prefixes, args.augmentation_run, docid_to_text, qid_to_topdocs, tokenizer)

    max_new_tokens = args.max_new_tokens
    temperature = args.temperature
    batch_size = args.batch_size
    output_dir = args.output_dir
    device = determine_device()

    # initialize pythia tokenizer and model
    tokenizer, model = initialize_pythia(device)

    # with open(args.prefixes) as f:
    #     prefixes = [(json.loads(line)["prefix"], json.loads(line)["qid"]) for line in f]
    #     prefixes = apply_prompt(prefixes, args.augmentation_run, docid_to_text, qid_to_topdocs, tokenizer)

    prefixes1 = [
        "What notable award has Anara Yusifova won for her work?",
        "How does Nakamura's book 'A Piece of Me' differ from his other works?",
        "How did winning the Golden Nebula Award impact Albert Sidney Lane's career?",
        "What type of books does Ursula Schmidt write?",
    ]
    prefixes1 = [f"You are a Retrieval-Augmented Generation (rag), please help to do retriever\n\n{prefix}" for prefix in prefixes1]

    prefixes2 = [
        "Sam had eleven friends over for his birthday party. Later three of his friends had to go home. How many friends were left?",
        "The dance troupe used ribbob to form a rectangle. The rectangle was 20 feet long and 15 feet wide. How long was the piece of ribbon?"
    ]
    prefixes2 = [
            f"You are a calculator, please help to do calculation, the output is in a format: <<a@b>>c\n\n{prefix}\n" for prefix in prefixes2
    ]
    prefixes = prefixes1 + prefixes2
    
    prefixes = apply_prompt(prefixes, args.augmentation_run, docid_to_text, qid_to_topdocs, tokenizer)

    # generate and save outputs
    model.eval()
    generations = generate_pythia(
        model,
        device,
        tokenizer,
        prefixes,
        batch_size,
        max_new_tokens,
        temperature,
    )

    out_file_name = "generation_pythia.jsonl" if args.augmentation_run is None else "generation_pythia_with_RAG.jsonl"

    generation_path = os.path.join(output_dir, out_file_name)
    print(f"writing generations to {generation_path}")
    with open(generation_path, "w") as f:
        for prefix, generation in zip(prefixes, generations):
            json.dump({"prefix": prefix, "generation": generation}, f)
            f.write("\n")

    print("done!")


if __name__ == "__main__":
    main()