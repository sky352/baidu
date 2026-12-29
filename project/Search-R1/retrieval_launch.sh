#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
file_path="${SEARCH_R1_RETRIEVER_DATA_DIR:-$ROOT_DIR/data/wiki18}"
index_file="${SEARCH_R1_INDEX_FILE:-$file_path/e5_Flat.index}"
corpus_file="${SEARCH_R1_CORPUS_FILE:-$file_path/wiki-18.jsonl}"
retriever_name="${SEARCH_R1_RETRIEVER_NAME:-e5}"
retriever_path="${SEARCH_R1_RETRIEVER_MODEL:-intfloat/e5-base-v2}"
retriever_topk="${SEARCH_R1_RETRIEVER_TOPK:-3}"
use_faiss_gpu="${SEARCH_R1_FAISS_GPU:-1}"

if [[ ! -f "$index_file" ]]; then
    echo "Missing index file: $index_file" >&2
    echo "Set SEARCH_R1_RETRIEVER_DATA_DIR or SEARCH_R1_INDEX_FILE before launching." >&2
    exit 1
fi

if [[ ! -f "$corpus_file" ]]; then
    echo "Missing corpus file: $corpus_file" >&2
    echo "Set SEARCH_R1_RETRIEVER_DATA_DIR or SEARCH_R1_CORPUS_FILE before launching." >&2
    exit 1
fi

faiss_gpu_args=()
if [[ "$use_faiss_gpu" == "1" ]]; then
    faiss_gpu_args+=(--faiss_gpu)
fi

python search_r1/search/retrieval_server.py --index_path "$index_file" \
                                            --corpus_path "$corpus_file" \
                                            --topk "$retriever_topk" \
                                            --retriever_name "$retriever_name" \
                                            --retriever_model "$retriever_path" \
                                            "${faiss_gpu_args[@]}"
