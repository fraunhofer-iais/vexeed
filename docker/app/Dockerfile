# syntax=docker/dockerfile:1
FROM python:3.10-slim-trixie

# Host identity, so the container runs as a normal user instead of root and
# everything it writes into the bind-mounted source tree stays owned by the host
# user. start.sh supplies the values from `id -u` / `id -un`.
ARG UID
ARG USERNAME
# PyTorch build (uv extra: cpu|cu126|cu129|cu130), chosen per machine by start.sh.
ARG TORCH_VARIANT=cpu

SHELL ["/bin/bash", "-c"]

RUN set -ex && \
    export DEBIAN_FRONTEND="noninteractive" && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        docker.io \
        git \
        tini \
    && \
    curl -fsSL https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Create the host user inside the image. Sharing an account with a base-image
# system user (e.g. uid 100 = '_apt') would fail in confusing ways later, so
# bail out with an actionable message instead.
RUN set -eux; \
    if getent passwd "${UID}" >/dev/null; then \
        echo "ERROR: uid ${UID} is taken by '$(getent passwd "${UID}" | cut -d: -f1)' in this base image." >&2; \
        echo "       Pick a free uid via FUZZ_UID in .env (host file ownership will then not match)." >&2; \
        exit 1; \
    fi; \
    if getent passwd "${USERNAME}" >/dev/null; then \
        echo "ERROR: user '${USERNAME}' already exists in this base image; set FUZZ_USER in .env." >&2; \
        exit 1; \
    fi; \
    adduser \
        --uid "${UID}" \
        --gecos "" \
        --home "/home/${USERNAME}" \
        --shell /bin/bash \
        --disabled-password \
        "${USERNAME}"; \
    mkdir -p /app /opt/venv; \
    chown "${USERNAME}:" /app /opt/venv

# Keep the venv outside /app: docker-compose bind-mounts the source over /app at
# runtime, which would otherwise shadow a venv living at /app/.venv.
ENV VIRTUAL_ENV=/opt/venv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV PATH="${VIRTUAL_ENV}/bin:$PATH"
ENV UV_LINK_MODE=copy
# Kept in the image so the runtime `uv sync` (CMD) installs the same PyTorch build.
ENV FUZZ_TORCH_VARIANT=${TORCH_VARIANT}
# Set explicitly so `docker exec` and VS Code terminals resolve the same
# ~/.cache/uv, ~/.streamlit and ~/.cache/huggingface as the CMD process.
ENV HOME="/home/${USERNAME}"

WORKDIR /app

# Build the venv *as* the target user: chowning it afterwards would copy the
# whole (multi-GB, torch) venv into an extra image layer.
USER ${USERNAME}

COPY --chown=${USERNAME} ./pyproject.toml ./uv.lock ./

RUN uv venv "$VIRTUAL_ENV" && uv sync --frozen --no-install-project --extra "$FUZZ_TORCH_VARIANT"

# `uv` on PATH becomes a wrapper around the real binary that adds
# `--extra "$FUZZ_TORCH_VARIANT"` to sync/run/add/remove, so a plain `uv sync`
# keeps the PyTorch build start.sh chose instead of swapping in PyPI torch.
# Placed after the venv layer so changing it never re-installs the venv.
USER root
RUN mkdir -p /usr/local/lib/uv && mv /usr/local/bin/uv /usr/local/lib/uv/uv
# Separate chmod instead of COPY --chmod, which only works with BuildKit.
COPY docker/app/bin/uv /usr/local/bin/uv
RUN chmod 755 /usr/local/bin/uv
USER ${USERNAME}

ENTRYPOINT ["/usr/bin/tini", "--"]
# The source tree is bind-mounted at runtime. Install the mounted project before
# starting Streamlit; otherwise pages importing the src-layout `vexeed` package
# can be opened before the container has installed the bind-mounted project.
CMD ["bash", "-lc", "uv sync --frozen --extra \"$FUZZ_TORCH_VARIANT\" && exec /opt/venv/bin/streamlit run streamlit_visualization/1_Overview.py --server.port 8501 --server.address 0.0.0.0"]
