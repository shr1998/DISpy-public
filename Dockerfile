# Reproducible Python 3.10 runtime image for DISpy (CLI / headless GUI / testing).
# Default base supports both CPU-only execution and headless verification;
# for CUDA 12.x GPU containers, build with:
#   docker build --build-arg BASE_IMAGE=nvidia/cuda:12.4.1-runtime-ubuntu22.04 -t dispy:cu12 .
# and run with `--gpus all` after installing requirements-gpu-cu12.txt + PyTorch cu12x.
ARG BASE_IMAGE=python:3.10-slim
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    QT_QPA_PLATFORM=offscreen

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libegl1 \
    libglib2.0-0 \
    libfontconfig1 \
    libfreetype6 \
    libx11-xcb1 \
    libxrender1 \
    libxext6 \
    libsm6 \
    libxkbcommon-x11-0 \
    libxcb-icccm4 \
    libxcb-image0 \
    libxcb-keysyms1 \
    libxcb-randr0 \
    libxcb-render-util0 \
    libxcb-shape0 \
    libxcb-xinerama0 \
    libxcb-xfixes0 \
    libdbus-1-3 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-cpu.txt /app/requirements-cpu.txt
RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /app/requirements-cpu.txt torch==2.7.1+cpu torchvision==0.22.1+cpu

COPY . /app

# Verify core imports and unit test suite at build time (headless Qt offscreen)
RUN python -m unittest discover -s /app/tests -v

CMD ["python", "main.py"]
