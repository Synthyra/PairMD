FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/pairmd
COPY pyproject.toml LICENSE README.md /workspace/pairmd/
COPY src /workspace/pairmd/src
RUN pip install --upgrade pip && pip install -e ".[dev,md]"
