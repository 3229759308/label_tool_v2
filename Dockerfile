# syntax=docker/dockerfile:1.7
# Armor Labeler v2: Reproducible Debian 12 (bookworm, glibc 2.36) dev, test & Linux packaging image.
# Building Linux binaries on glibc 2.36 guarantees upward compatibility across
# Debian 12/13, Ubuntu 24.04 (glibc 2.39), Ubuntu 26.04, and modern rolling distros.

ARG BASE_IMAGE=python:3.11-slim-bookworm
FROM ${BASE_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive
ARG TZ=Asia/Shanghai
ARG USERNAME=dev
ARG USER_UID=1000
ARG USER_GID=1000
ARG ENABLE_CUDA=0

ENV TZ=${TZ} \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    QT_XKB_CONFIG_ROOT=/usr/share/X11/xkb

# System Qt6 / X11 / Wayland runtime, CJK fonts, and Linux packaging tools (PyInstaller / .deb / AppImage)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    tzdata \
    binutils \
    patchelf \
    dpkg-dev \
    fakeroot \
    file \
    desktop-file-utils \
    squashfs-tools \
    sudo \
    libgl1 \
    libegl1 \
    libglib2.0-0 \
    libgomp1 \
    libdbus-1-3 \
    libfontconfig1 \
    libxkbcommon0 \
    libxkbcommon-x11-0 \
    libxcb1 \
    libxcb-cursor0 \
    libxcb-icccm4 \
    libxcb-image0 \
    libxcb-keysyms1 \
    libxcb-randr0 \
    libxcb-render-util0 \
    libxcb-shape0 \
    libxcb-xfixes0 \
    libxcb-xinerama0 \
    libxcb-xkb1 \
    libxrender1 \
    libxi6 \
    libsm6 \
    libice6 \
    xkb-data \
    fonts-noto-cjk \
    xvfb \
    && ln -snf /usr/share/zoneinfo/${TZ} /etc/localtime \
    && echo ${TZ} > /etc/timezone \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Create non-root developer user matching host UID/GID
RUN groupadd --gid "${USER_GID}" "${USERNAME}" || true \
    && useradd --uid "${USER_UID}" --gid "${USER_GID}" -m -s /bin/bash "${USERNAME}" || true \
    && echo "${USERNAME} ALL=(ALL:ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME} \
    && mkdir -p /workspace /data /home/${USERNAME}/.config /home/${USERNAME}/.local/state \
    && chown -R "${USER_UID}:${USER_GID}" /workspace /home/${USERNAME}

WORKDIR /workspace

# Install locked Lite + Full (CPU default, or optional local NVIDIA CUDA via ENABLE_CUDA=1) + Build/Dev dependencies
COPY docker/requirements-lite.lock.txt /tmp/requirements-lite.lock.txt
COPY docker/requirements-full.lock.txt /tmp/requirements-full.lock.txt
COPY docker/requirements-cuda.lock.txt /tmp/requirements-cuda.lock.txt
COPY docker/requirements-dev.lock.txt /tmp/requirements-dev.lock.txt
RUN if [ "${ENABLE_CUDA}" = "1" ]; then \
        pip install --no-cache-dir \
            -r /tmp/requirements-lite.lock.txt \
            -r /tmp/requirements-cuda.lock.txt \
            -r /tmp/requirements-dev.lock.txt \
        && find /usr/local/lib/python3.11/site-packages/nvidia -type d -name lib 2>/dev/null \
            > /etc/ld.so.conf.d/nvidia-pip.conf \
        && ldconfig; \
    else \
        pip install --no-cache-dir \
            -r /tmp/requirements-lite.lock.txt \
            -r /tmp/requirements-full.lock.txt \
            -r /tmp/requirements-dev.lock.txt; \
    fi \
    && rm -f /tmp/requirements-*.lock.txt

# Register editable package entrypoints (`armor-labeler`)
COPY --chown=${USER_UID}:${USER_GID} pyproject.toml /workspace/pyproject.toml
COPY --chown=${USER_UID}:${USER_GID} src /workspace/src
RUN pip install --no-cache-dir --no-deps --no-build-isolation -e /workspace

USER ${USERNAME}
CMD ["bash"]
