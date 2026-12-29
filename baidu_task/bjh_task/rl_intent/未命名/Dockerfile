FROM docker.1ms.run/vllm/vllm-openai:nightly

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=https://pypi.org/simple \
    PIP_TRUSTED_HOST=pypi.org \
    PIP_PROGRESS_BAR=on \
    PIP_DEFAULT_TIMEOUT=300 \
    PROJECT_DIR=/workspace/rl_intent \
    MODEL_DIR=/models/Qwen3-30B-A3B-Instruct-2507 \
    RAW_DATA_PATH=/workspace/task_root/ys_dialog_filter_assist_0227_pos.json \
    OUTPUT_DIR=/workspace/rl_intent/checkpoints \
    PYTHONPATH=/workspace/rl_intent

WORKDIR /workspace/rl_intent

COPY requirements-docker.txt /tmp/requirements-docker.txt
RUN python3 -m pip install --upgrade pip setuptools wheel -v && \
    grep -v '^vllm==' /tmp/requirements-docker.txt > /tmp/requirements-docker.runtime.txt && \
    python3 -m pip install -r /tmp/requirements-docker.runtime.txt -v

CMD ["bash"]
