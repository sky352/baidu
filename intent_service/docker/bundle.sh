#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
archive=intent-service-external-model.tar
source_dir=${1:-dist/intent-docker}
(cd "$source_dir" && sha256sum -c SHA256SUMS)
source_dir=$(realpath "$source_dir")
set -C
tar -cf - --transform='s|^|intent-docker/|' \
    -C docker start.sh deploy.env.example README.md \
    -C "$source_dir" image.id image.tar.gz SHA256SUMS > "dist/$archive"
cd dist
sha256sum "$archive" > "$archive.sha256"
