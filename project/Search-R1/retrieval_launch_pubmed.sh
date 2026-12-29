#!/bin/bash
# Launch PubMed retrieval server using the same retrieval_server.py
# but pointing to PubMed corpus and index instead of Wiki-18

set -euo pipefail

PUBMED_DIR=${PUBMED_DIR:-"/ssd3/qianxiyu/data/pubmed"}

export SEARCH_R1_RETRIEVER_DATA_DIR="$PUBMED_DIR"
export SEARCH_R1_INDEX_FILE="$PUBMED_DIR/e5_Flat.index"
export SEARCH_R1_CORPUS_FILE="$PUBMED_DIR/pubmed.jsonl"
export SEARCH_R1_RETRIEVER_NAME="e5"
export SEARCH_R1_RETRIEVER_MODEL="/ssd3/qianxiyu/hf_cache/hub/models--intfloat--e5-base-v2/snapshots/f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
export SEARCH_R1_RETRIEVER_TOPK="${SEARCH_R1_RETRIEVER_TOPK:-3}"
export SEARCH_R1_FAISS_GPU="${SEARCH_R1_FAISS_GPU:-1}"

cd "$(dirname "$0")"
exec bash retrieval_launch.sh
