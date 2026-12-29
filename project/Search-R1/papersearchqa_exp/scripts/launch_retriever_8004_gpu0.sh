#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHON_BIN="${PYTHON_BIN:-/home/qianxiyu/miniforge3/envs/searchr1/bin/python}"
export SEARCH_R1_RETRIEVER_PORT="${SEARCH_R1_RETRIEVER_PORT:-8004}"
export SEARCH_R1_RETRIEVER_HOST="${SEARCH_R1_RETRIEVER_HOST:-127.0.0.1}"
export SEARCH_R1_RETRIEVER_DATA_DIR="${SEARCH_R1_RETRIEVER_DATA_DIR:-/ssd3/qianxiyu/data/pubmed}"
export SEARCH_R1_INDEX_FILE="${SEARCH_R1_INDEX_FILE:-$SEARCH_R1_RETRIEVER_DATA_DIR/e5_Flat.index}"
export SEARCH_R1_CORPUS_FILE="${SEARCH_R1_CORPUS_FILE:-$SEARCH_R1_RETRIEVER_DATA_DIR/pubmed.jsonl}"
export SEARCH_R1_RETRIEVER_MODEL="${SEARCH_R1_RETRIEVER_MODEL:-/ssd3/qianxiyu/hf_cache/hub/models--intfloat--e5-base-v2/snapshots/f52bf8ec8c7124536f0efb74aca902b2995e5bcd}"
export SEARCH_R1_RETRIEVER_NAME="${SEARCH_R1_RETRIEVER_NAME:-e5}"
export SEARCH_R1_RETRIEVER_TOPK="${SEARCH_R1_RETRIEVER_TOPK:-3}"
export SEARCH_R1_FAISS_GPU="${SEARCH_R1_FAISS_GPU:-1}"

faiss_gpu_args=()
if [[ "$SEARCH_R1_FAISS_GPU" == "1" ]]; then
  faiss_gpu_args+=(--faiss_gpu)
fi

exec "$PYTHON_BIN" search_r1/search/retrieval_server.py \
  --index_path "$SEARCH_R1_INDEX_FILE" \
  --corpus_path "$SEARCH_R1_CORPUS_FILE" \
  --topk "$SEARCH_R1_RETRIEVER_TOPK" \
  --retriever_name "$SEARCH_R1_RETRIEVER_NAME" \
  --retriever_model "$SEARCH_R1_RETRIEVER_MODEL" \
  --host "$SEARCH_R1_RETRIEVER_HOST" \
  --port "$SEARCH_R1_RETRIEVER_PORT" \
  "${faiss_gpu_args[@]}"
