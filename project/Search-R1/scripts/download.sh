#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
save_path="${1:-$ROOT_DIR/../data/wiki18}"

python "$ROOT_DIR/download.py" --save_path "$save_path"
cat "$save_path"/part_* > "$save_path/e5_Flat.index"
