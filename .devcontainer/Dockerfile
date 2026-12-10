FROM python:3.11.14-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        git \
        graphviz \
        libgl1 \
        libglib2.0-0 \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && python -m venv "${VIRTUAL_ENV}"

ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

ARG ENABLE_GPU=false

COPY requirements.lock requirements-gpu.txt /tmp/
RUN python -m pip install --upgrade pip==25.3 setuptools==80.9.0 wheel==0.48.0 \
    && python -m pip install -r /tmp/requirements.lock \
    && if [ "${ENABLE_GPU}" = "true" ]; then python -m pip install -r /tmp/requirements-gpu.txt; fi \
    && python -c 'import urllib.request; import soundata; soundata.initialize("urbansound8k").download(partial_download=["index"])' \
    && rm /tmp/requirements.lock /tmp/requirements-gpu.txt

ARG USERNAME=vscode
ARG USER_UID=1000
ARG USER_GID=1000
RUN groupadd --gid "${USER_GID}" "${USERNAME}" \
    && useradd --uid "${USER_UID}" --gid "${USER_GID}" --create-home --shell /bin/bash "${USERNAME}"

USER ${USERNAME}
WORKDIR /workspace
