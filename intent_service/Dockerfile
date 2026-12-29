# Intent service image: code + verified Python/vLLM runtime.
# Model weights and deploy.env (BOS credentials) are NOT baked in; they are
# mounted at run time. Build with docker/package.sh, which passes the
# verified Python environment as the named build context "pyenv".

FROM python:3.12-slim
# Keep the original prefix inside the image for Conda binaries and shebangs.
ARG SOURCE_PREFIX=/home/qianxiyu/miniforge3/envs/vllm
COPY --from=pyenv / ${SOURCE_PREFIX}/
ENV APP_DIR=/opt/intent-service \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV PYTHON_ENV_DIR=${APP_DIR}/python_env \
    PYTHON_BIN=${APP_DIR}/python_env/bin/python \
    PATH=${APP_DIR}/python_env/bin:${PATH} \
    PYTHONPATH=${APP_DIR} \
    CC=${APP_DIR}/python_env/bin/gcc

WORKDIR ${APP_DIR}
RUN ln -s "$SOURCE_PREFIX" python_env && python -c "import fastapi,uvicorn,baidubce,json_repair"
COPY app ./app
COPY scripts ./scripts
COPY deploy ./deploy
COPY docs ./docs
COPY docker/entrypoint.sh ./docker/
COPY car_intent_client.py README.md DEPLOYMENT.md deploy.env.example requirements.txt requirements.lock.txt ./
RUN chmod +x docker/*.sh scripts/*.sh \
    && mkdir -p /data /models && ln -s /data runtime

# Only the gateway is meant to be published; the backend stays container-internal.
EXPOSE 8091
HEALTHCHECK --interval=30s --timeout=10s --start-period=20m --retries=3 \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8090/health', timeout=8); u.urlopen('http://127.0.0.1:8091/health', timeout=8)" || exit 1

ENTRYPOINT ["/opt/intent-service/docker/entrypoint.sh"]
