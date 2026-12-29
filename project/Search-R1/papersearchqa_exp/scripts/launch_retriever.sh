#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PAPERSEARCHQA_CORPUS_DIR="${PAPERSEARCHQA_CORPUS_DIR:-/ssd3/qianxiyu/data/papersearchqa/corpus}"
INDEX_FILE="${SEARCH_R1_INDEX_FILE:-$PAPERSEARCHQA_CORPUS_DIR/e5_Flat.index}"
CORPUS_FILE="${SEARCH_R1_CORPUS_FILE:-$PAPERSEARCHQA_CORPUS_DIR/pubmed_16m.jsonl}"

if [[ ! -f "$INDEX_FILE" ]]; then
    echo "Missing PaperSearchQA index: $INDEX_FILE" >&2
    exit 1
fi

if [[ ! -f "$CORPUS_FILE" ]]; then
    echo "Missing PaperSearchQA corpus: $CORPUS_FILE" >&2
    exit 1
fi

export SEARCH_R1_RETRIEVER_DATA_DIR="$PAPERSEARCHQA_CORPUS_DIR"
export SEARCH_R1_INDEX_FILE="$INDEX_FILE"
export SEARCH_R1_CORPUS_FILE="$CORPUS_FILE"
export SEARCH_R1_RETRIEVER_NAME="${SEARCH_R1_RETRIEVER_NAME:-e5}"
export SEARCH_R1_RETRIEVER_MODEL="${SEARCH_R1_RETRIEVER_MODEL:-/ssd3/qianxiyu/hf_cache/hub/models--intfloat--e5-base-v2/snapshots/f52bf8ec8c7124536f0efb74aca902b2995e5bcd}"
export SEARCH_R1_RETRIEVER_TOPK="${SEARCH_R1_RETRIEVER_TOPK:-3}"
export SEARCH_R1_RETRIEVER_HOST="${SEARCH_R1_RETRIEVER_HOST:-127.0.0.1}"
export SEARCH_R1_RETRIEVER_PORT="${SEARCH_R1_RETRIEVER_PORT:-8004}"
export SEARCH_R1_FAISS_GPU="${SEARCH_R1_FAISS_GPU:-1}"

cd "$ROOT_DIR"
exec bash retrieval_launch.sh
