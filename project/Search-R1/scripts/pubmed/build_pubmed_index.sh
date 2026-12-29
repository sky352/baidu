#!/bin/bash
# Build PubMed e5 index using existing index_builder.py
# Run this after download_pubmed.py has created the JSONL corpus

set -euo pipefail

PUBMED_DIR=${PUBMED_DIR:-"/ssd1/qianxiyu/data/pubmed"}
corpus_file="$PUBMED_DIR/pubmed.jsonl"
save_dir="$PUBMED_DIR"
retriever_name=e5
retriever_model=intfloat/e5-base-v2

if [[ ! -f "$corpus_file" ]]; then
    echo "Error: Corpus file not found at $corpus_file"
    echo "Run download_pubmed.py first."
    exit 1
fi

echo "Building PubMed e5 index..."
echo "  Corpus: $corpus_file"
echo "  Save dir: $save_dir"

cd "$(dirname "$0")/../../"

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0,1,2,3"} python search_r1/search/index_builder.py \
    --retrieval_method $retriever_name \
    --model_path $retriever_model \
    --corpus_path $corpus_file \
    --save_dir $save_dir \
    --use_fp16 \
    --max_length 256 \
    --batch_size 512 \
    --pooling_method mean \
    --faiss_type Flat \
    --save_embedding

echo "Done. Index saved to $save_dir/e5_Flat.index"
