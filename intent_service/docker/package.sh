#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
prefix=${PYTHON_ENV_SOURCE:-/home/qianxiyu/miniforge3/envs/vllm}
tag=${IMAGE_TAG:-intent-service:20261208}
docker buildx build --load --build-context "pyenv=$prefix" --build-arg "SOURCE_PREFIX=$prefix" -t "$tag" .
mkdir -p dist
out=$(mktemp -d dist/image.XXXXXXXX)
cd "$out"
docker image inspect --format '{{.Id}}' "$tag" > image.id
docker save "$tag" | gzip -1 > image.tar.gz
sha256sum image.tar.gz > SHA256SUMS
cd ../..
bash docker/bundle.sh "$out"
