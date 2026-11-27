ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.lock /app/requirements.lock
RUN --mount=type=bind,source=wheels,target=/wheelhouse \
    --mount=type=bind,source=debs,target=/debs \
    python -m pip install --no-index --require-hashes --find-links=/wheelhouse -r requirements.lock \
    && dpkg -i /debs/*.deb
ENV USER=p6 HOME=/tmp TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor
COPY model /app/model
COPY source /app/source
COPY container_check.py candidate.json /app/
ARG CANDIDATE_SHA256
ARG MODEL_NAME
ARG MODEL_VERSION
ARG PACKAGE_SHA256
LABEL p6.candidate_sha256=$CANDIDATE_SHA256 p6.model_name=$MODEL_NAME p6.model_version=$MODEL_VERSION p6.package_sha256=$PACKAGE_SHA256
USER 65532:65532
ENTRYPOINT ["python", "/app/container_check.py"]
