#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
if [[ ! -f deploy.env ]]; then
    cp deploy.env.example deploy.env
    echo '请填写 deploy.env 中的 BOS 凭证和 bucket，再执行 bash start.sh。' >&2
    exit 1
fi
for key in BOS_INPUT_AK BOS_INPUT_SK BOS_IN_BUCKETS BOS_OUTPUT_AK BOS_OUTPUT_SK BOS_OUT_BUCKET; do
    grep -Eq "^${key}=[^[:space:]<>\"']+" deploy.env || {
        echo "请填写 deploy.env 中的 $key（不加引号）" >&2
        exit 1
    }
done
model=${MODEL_DIR:-/data/models/Qwen3-30B-A3B-Instruct-2507}
[[ $model = /* && -f "$model/config.json" ]] || {
    echo "请用 MODEL_DIR 指定包含 config.json 的外部模型绝对路径，当前为 $model" >&2
    exit 1
}
if ! compgen -G "$model/*.safetensors" >/dev/null && ! compgen -G "$model/pytorch_model*.bin" >/dev/null; then
    echo "未找到模型权重：$model" >&2
    exit 1
fi
gpu=${GPU_ID:-0}
port=${PORT:-8091}
[[ $gpu =~ ^[0-9]+$ && $port =~ ^[0-9]+$ ]] || exit 2
image=$(<image.id)
if ! docker image inspect "$image" >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
    docker load -i image.tar.gz
fi
mkdir -p data
name=intent-service
if docker container inspect "$name" >/dev/null 2>&1; then
    echo "已存在 $name，请先确认容器及配置，使用 docker start $name 启动已有容器。"
    exit 1
fi
docker run -d --name "$name" --init --restart unless-stopped --stop-timeout 120 \
    --gpus "device=$gpu" --shm-size 8g --env-file deploy.env \
    --mount "type=bind,src=$model,dst=/models,readonly" \
    --mount "type=bind,src=$PWD/data,dst=/data" \
    -p "127.0.0.1:$port:8091" "$image"
echo "正在加载模型，可用 docker logs -f $name 查看进度"
for ((i=0; i<240; i++)); do
    state=$(docker inspect -f '{{.State.Status}}:{{.State.Health.Status}}:{{.RestartCount}}' "$name")
    case "$state" in
        running:healthy:0) echo "已就绪：http://127.0.0.1:$port/health"; exit 0 ;;
        running:starting:0) sleep 5 ;;
        *) break ;;
    esac
done
echo "服务未就绪：$state，请检查 docker logs $name" >&2
exit 1
