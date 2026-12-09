# syntax=docker/dockerfile:1.7
#
# Controller image for an h2r-bench leaderboard submission: the bench starts one container per case with
#   controller --socket <path> --case <case_id> --method <name>
# no network, an arbitrary non-root user, a read-only root and only /tmp writable. The deployed artifacts of
# each case are mounted read-only at /artifacts/<name>/ (<name>: the case_id with / -> - and + -> _):
#   policy.safetensors, policy.initial_hand.json (the selected initial hand) and prepared/.
# Build from the repository root (uv's bytecode compilation needs more open files than some daemons allow):
#   docker build --ulimit nofile=65536:65536 -f docker/controller/Dockerfile -t flashchord-controller .
ARG UV_TAG=0.11.21
FROM ghcr.io/astral-sh/uv:${UV_TAG} AS uvbin

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
        libegl1 libgl1 libglvnd0 libopengl0 libgomp1 git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uvbin /uv /bin/
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    VIRTUAL_ENV=/opt/venv PATH="/opt/venv/bin:${PATH}"
RUN uv python install 3.11.15 && uv venv --python 3.11.15 "${VIRTUAL_ENV}"
WORKDIR /opt/flash_chord
COPY pyproject.toml uv.lock ./
# Runtime and the train extra (JAX, flax, safetensors), which the deployed policy needs; no dev tools.
RUN uv sync --active --frozen --extra train --no-install-project && rm -rf /root/.cache
COPY src ./src
COPY docker/controller/controller /usr/local/bin/controller
ENV PYTHONPATH=/opt/flash_chord/src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
