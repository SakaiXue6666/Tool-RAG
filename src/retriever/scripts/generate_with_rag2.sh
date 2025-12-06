#!/bin/bash

### CONFIG
trained_model_name=pythia-160m-1024-marco-docs-bow-contrastive-pretrain-marco-passage-sft
MODEL_DIR=./data/model/$trained_model_name
EMBEDDING_OUTPUT_DIR=./data/embeddings/$trained_model_name/rag

mkdir -p $EMBEDDING_OUTPUT_DIR

echo ">>> Using model: $MODEL_DIR"
echo ">>> Embedding output directory: $EMBEDDING_OUTPUT_DIR"
echo ""

########################################
# ENCODE QUERIES
########################################
QUERY_PKL=$EMBEDDING_OUTPUT_DIR/query-test.pkl

if [ -f "$QUERY_PKL" ]; then
    echo "[SKIP] Query embeddings already exist: $QUERY_PKL"
else
    echo "[RUN] Encoding queries..."
    python -m driver.encode \
      --output_dir=temp \
      --model_name_or_path $MODEL_DIR \
      --bf16 \
      --encode_is_query \
      --per_device_eval_batch_size 128 \
      --query_max_len 32 \
      --passage_max_len 128 \
      --dataset_name jmvcoelho/toy-queries \
      --encode_output_path $QUERY_PKL
fi

echo ""

########################################
# ENCODE CORPUS
########################################
CORPUS_PKL=$EMBEDDING_OUTPUT_DIR/corpus.pkl

if [ -f "$CORPUS_PKL" ]; then
    echo "[SKIP] Corpus embeddings already exist: $CORPUS_PKL"
else
    echo "[RUN] Encoding corpus..."
    python -m driver.encode \
      --output_dir=temp \
      --model_name_or_path $MODEL_DIR \
      --bf16 \
      --per_device_eval_batch_size 128 \
      --query_max_len 32 \
      --passage_max_len 128 \
      --dataset_name jmvcoelho/toy-corpus \
      --dataset_number_of_shards 1 \
      --encode_output_path $CORPUS_PKL
fi

echo ""

########################################
# SEARCH
########################################
RUN_FILE=$EMBEDDING_OUTPUT_DIR/run.test.txt

echo "[RUN] Running search..."
python -m driver.search \
  --query_reps $QUERY_PKL \
  --passage_reps $CORPUS_PKL \
  --depth 10 \
  --batch_size 64 \
  --save_ranking_to $RUN_FILE

echo ""

########################################
# RAG GENERATION
########################################
echo "[RUN] Running RAG generation..."

python -m driver.rag3 \
  --prefixes ./data/prefixes.jsonl \
  --output_dir ./data/ \
  --augmentation_run $RUN_FILE

echo ">>> DONE."