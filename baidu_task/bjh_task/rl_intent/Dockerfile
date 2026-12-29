FROM modelscope-registry.cn-hangzhou.cr.aliyuncs.com/modelscope-repo/modelscope:ubuntu22.04-cuda12.9.1-py311-torch2.8.0-vllm0.11.0-modelscope1.32.0-swift3.11.3

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PROJECT_DIR=/workspace/rl_intent \
    MODEL_DIR=/models/Qwen3-30B-A3B-Instruct-2507 \
    RAW_DATA_PATH=/workspace/task_root/ys_dialog_filter_assist_0227_pos.json \
    OUTPUT_DIR=/workspace/rl_intent/checkpoints

WORKDIR /workspace/rl_intent

COPY requirements-docker.txt /tmp/requirements-docker.txt
RUN python -m pip install --upgrade pip setuptools wheel && \
    python -m pip install -r /tmp/requirements-docker.txt

CMD ["bash"]
