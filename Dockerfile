FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime@sha256:831247999fbf7e08f61b3e39f6d77ee434f38f6f07f769d00db451e853878067

WORKDIR /app
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/tmp/huggingface OMP_NUM_THREADS=4

COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip --disable-pip-version-check uninstall --yes ninja \
    && python -m pip --disable-pip-version-check install -r requirements.txt \
    && python -m pip check

COPY src/ ./src/
COPY config/ ./config/
COPY models/mit-b2/ ./models/mit-b2/
COPY licenses/ ./licenses/

LABEL org.opencontainers.image.title="S2B-FieldNet"
ENTRYPOINT ["python", "-m", "src.infer"]
CMD ["--help"]
