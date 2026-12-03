#!/usr/bin/env bash
set -euo pipefail

if docker compose version &>/dev/null 2>&1; then
    COMPOSE_BIN="docker compose"
elif command -v docker-compose &>/dev/null; then
    COMPOSE_BIN="docker-compose"
else
    echo "Error: neither 'docker compose' (v2 plugin) nor 'docker-compose' (v1) found." >&2
    echo "Install Docker Compose: https://docs.docker.com/compose/install/" >&2
    exit 1
fi

if [[ "$(id -u)" -eq 0 ]]; then
    echo "Error: do not run start.sh as root — the images are built for your own user." >&2
    exit 1
fi

if ! docker info >/dev/null 2>&1; then
    echo "Error: cannot reach the Docker daemon (is Docker Desktop / colima running?)." >&2
    exit 1
fi

touch .env

# Add KEY=value to .env unless the key is already set there (never overwrites).
ensure_env() {
    grep -qE "^$1=" .env || printf '%s=%s\n' "$1" "$2" >> .env
}
random_secret() { head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n'; }

ensure_env POSTGRES_USER fuzz
ensure_env POSTGRES_DB fuzz
ensure_env POSTGRES_PASSWORD "$(random_secret)"
ensure_env S3_USERID fuzz
ensure_env S3_PASSWORD "$(random_secret)"
ensure_env S3_BUCKET artifacts

mkdir -p data/db data/artifacts

TEMPLATE="docker-compose.yml"
GENERATED="docker-compose.generated.yml"
READONLY_FILE="docker/readonly_volumes"
APP_IMAGE="fuzz-app:local"

# Read a KEY=value from .env (shell env wins), falling back to a default.
# '|| true' so a missing key does not trip 'set -o pipefail'.
env_value() {
    local key="$1" default="$2" value
    value="${!key:-}"
    if [[ -z "$value" ]]; then
        value="$(grep -E "^${key}=" .env 2>/dev/null | tail -n1 | cut -d= -f2- | tr -d '[:space:]' || true)"
    fi
    printf '%s' "${value:-$default}"
}

# ── Container identity (FUZZ_UID / FUZZ_USER) ───────────────────────────────
# Debian's adduser only accepts ^[a-z][-a-z0-9_]*$, but host logins may contain
# dots or capitals (e.g. 'Mueller.Max'), so squash them into something legal.
sanitize_username() {
    local name
    name="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9_-' '_')"
    [[ "$name" =~ ^[a-z] ]] || name="u${name}"
    printf '%s' "${name:-fuzz}"
}

# The containers run as the host user, so everything they write into the mounted
# source tree and into data/ stays ours.
#
# NOTE: bash makes $UID readonly, so `export UID=$(id -u)` would abort the
# script. Hence the FUZZ_* names here and in docker-compose.yml, which maps them
# onto the UID/USERNAME *build args* of docker/app/Dockerfile.
resolve_identity() {
    FUZZ_UID="$(env_value FUZZ_UID "$(id -u)")"
    FUZZ_USER="$(env_value FUZZ_USER "$(sanitize_username "$(id -un)")")"

    if [[ ! "$FUZZ_UID" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: FUZZ_UID must be a non-zero number (got '${FUZZ_UID}')." >&2
        exit 1
    fi
    if [[ ! "$FUZZ_USER" =~ ^[a-z][-a-z0-9_]*$ ]]; then
        echo "Error: FUZZ_USER '${FUZZ_USER}' is not a legal Debian user name." >&2
        exit 1
    fi

    export FUZZ_UID FUZZ_USER
}

# The docker socket is root-owned, so the non-root app user needs it as a
# supplementary group. The mount source in the compose file is resolved by the
# *daemon*, not by this shell: with colima or Docker Desktop on macOS,
# /var/run/docker.sock lives inside the Linux VM and does not exist on the host
# at all. So ask a throwaway container which gid owns it.
# Call at most once per run: it exports FUZZ_DOCKER_GID, which env_value would
# read back as a user override.
resolve_docker_socket_gid() {
    local gid=""
    if docker image inspect "$APP_IMAGE" >/dev/null 2>&1; then
        gid="$(docker run --rm -v /var/run/docker.sock:/var/run/docker.sock \
                 "$APP_IMAGE" stat -c '%g' /var/run/docker.sock 2>/dev/null \
                 | tr -dc '0-9' || true)"
    fi
    # Fallback: the VM-side socket is normally root:root 0660, so group 0 works.
    FUZZ_DOCKER_GID="$(env_value FUZZ_DOCKER_GID "${gid:-0}")"
    export FUZZ_DOCKER_GID
}

# ── GPU selection (FUZZ_GPU = auto|on|off) ──────────────────────────────────
# Precedence: shell env > .env > default (auto). Only NVIDIA GPUs are supported.
nvidia_available() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        return 0
    fi
    if docker info --format '{{range $r,$_ := .Runtimes}}{{$r}} {{end}}' 2>/dev/null \
        | grep -qw nvidia; then
        return 0
    fi
    return 1
}

# Sets GPU_ON (0/1), GPU_STATUS (message), GPU_RESERVATION (compose block or empty),
# and exports the resolved FUZZ_GPU (on/off) so the container and compose agree.
resolve_gpu() {
    local requested requested_lc
    requested="${FUZZ_GPU:-}"
    if [[ -z "$requested" ]]; then
        # '|| true' so a missing FUZZ_GPU line in .env does not trip 'set -o pipefail'.
        requested="$(grep -E '^FUZZ_GPU=' .env 2>/dev/null | tail -n1 | cut -d= -f2- | tr -d '[:space:]' || true)"
    fi
    requested="${requested:-auto}"
    requested_lc="$(printf '%s' "$requested" | tr '[:upper:]' '[:lower:]')"

    case "$requested_lc" in
        off)
            GPU_ON=0; GPU_STATUS="disabled (FUZZ_GPU=off) — running CPU-only" ;;
        on)
            if nvidia_available; then
                GPU_ON=1; GPU_STATUS="enabled (FUZZ_GPU=on, NVIDIA runtime detected)"
            else
                echo "Error: FUZZ_GPU=on but no NVIDIA runtime was found." >&2
                echo "Install the NVIDIA Container Toolkit, or set FUZZ_GPU=auto (or off)." >&2
                exit 1
            fi ;;
        auto)
            if nvidia_available; then
                GPU_ON=1; GPU_STATUS="enabled (auto-detected NVIDIA runtime)"
            else
                GPU_ON=0; GPU_STATUS="disabled (no NVIDIA runtime detected) — running CPU-only"
            fi ;;
        *)
            echo "Error: FUZZ_GPU must be 'auto', 'on' or 'off' (got '${requested}')." >&2
            exit 1 ;;
    esac

    if [[ "$GPU_ON" -eq 1 ]]; then
        export FUZZ_GPU=on
        GPU_RESERVATION=$'    deploy:\n      resources:\n        reservations:\n          devices:\n            - driver: nvidia\n              count: all\n              capabilities: [gpu]\n'
    else
        export FUZZ_GPU=off
        GPU_RESERVATION=""
    fi
}

# ── PyTorch build selection (FUZZ_TORCH_VARIANT = cpu|cu126|cu129|cu130) ────
# The single place where the CPU/CUDA PyTorch build is chosen. The app image
# installs it as a uv extra (see pyproject.toml); model images copy the app's
# torch version + wheel index (src/vexeed/infrastructure/torch_index.py).
# Picks the newest build that supports *every* GPU on this host and its driver:
#   sm >= 7.5 and driver >= 580  -> cu130  (Turing .. Blackwell)
#   sm >= 10.0 (driver < 580)    -> cu129  (Blackwell)
#   sm >= 5.0 and driver >= 525  -> cu126  (Maxwell .. Hopper)
#   anything else / no GPU       -> cpu
# Override with FUZZ_TORCH_VARIANT in .env or the shell.
resolve_torch_variant() {
    local requested sm driver
    requested="$(env_value FUZZ_TORCH_VARIANT "")"
    if [[ -n "$requested" ]]; then
        case "$requested" in
            cpu|cu126|cu129|cu130) TORCH_VARIANT="$requested" ;;
            *)
                echo "Error: FUZZ_TORCH_VARIANT must be cpu, cu126, cu129 or cu130 (got '${requested}')." >&2
                exit 1 ;;
        esac
        TORCH_STATUS="${TORCH_VARIANT} (set via FUZZ_TORCH_VARIANT)"
    else
        TORCH_VARIANT="cpu"
        if [[ "$GPU_ON" -eq 1 ]] && command -v nvidia-smi >/dev/null 2>&1; then
            # Lowest compute capability across all GPUs, e.g. "8.6" -> 86, "12.0" -> 120.
            sm="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
                  | tr -d ' .' | sort -n | head -n1 || true)"
            driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null \
                      | head -n1 | cut -d. -f1 || true)"
            if [[ "$sm" =~ ^[0-9]+$ && "$driver" =~ ^[0-9]+$ ]]; then
                if (( sm >= 75 && driver >= 580 )); then
                    TORCH_VARIANT="cu130"
                elif (( sm >= 100 )); then
                    TORCH_VARIANT="cu129"
                elif (( sm >= 50 && driver >= 525 )); then
                    TORCH_VARIANT="cu126"
                fi
            fi
        fi
        TORCH_STATUS="${TORCH_VARIANT} (auto-detected)"
        if [[ "$GPU_ON" -eq 1 && "$TORCH_VARIANT" == "cpu" ]]; then
            TORCH_STATUS+=" — no supported GPU/driver found via nvidia-smi"
        fi
    fi
    export FUZZ_TORCH_VARIANT="$TORCH_VARIANT"
}

# Expand docker/readonly_volumes into read-only bind mounts and inject them (plus the
# GPU reservation) into the ${READONLY_VOLUMES} / ${GPU_RESERVATION} placeholders of the
# compose template, writing the compose file we actually run. Each readonly line is either a host path
# (mounted at the identical path) or "host:container" (explicit target); all mounts are
# read-only. Blank lines and '#' comments are ignored. The generated file is regenerated
# on every run and kept on exit (cleanup's `down` needs it); it is gitignored.
create_service_config() {
    local indent volumes="" line src tgt tline
    # Leading whitespace of the placeholder line, so injected entries line up.
    indent="$(awk '/READONLY_VOLUMES/ { match($0, /^[[:space:]]*/); print substr($0, 1, RLENGTH); exit }' "$TEMPLATE")"

    if [[ -f "$READONLY_FILE" ]]; then
        while IFS= read -r line || [[ -n "$line" ]]; do
            line="${line%%#*}"                       # drop inline/whole-line comments
            line="${line#"${line%%[![:space:]]*}"}"  # trim leading whitespace
            line="${line%"${line##*[![:space:]]}"}"  # trim trailing whitespace
            [[ -z "$line" ]] && continue
            if [[ "$line" == *:* ]]; then
                src="${line%%:*}"; tgt="${line#*:}"
            else
                src="$line"; tgt="$line"
            fi
            volumes+="${indent}- ${src}:${tgt}:ro"$'\n'
        done < "$READONLY_FILE"
    fi

    # Replace the placeholder lines with the expanded blocks (or remove them when empty).
    # Done in pure bash so it is portable across BSD (macOS) and GNU tools.
    while IFS= read -r tline || [[ -n "$tline" ]]; do
        if [[ "$tline" == *READONLY_VOLUMES* ]]; then
            printf '%s' "$volumes"
        elif [[ "$tline" == *GPU_RESERVATION* ]]; then
            printf '%s' "$GPU_RESERVATION"
        else
            printf '%s\n' "$tline"
        fi
    done < "$TEMPLATE" > "$GENERATED"
}

# Model containers are started by the app via the Docker API, not by compose, so
# 'down' neither stops them nor can remove the network while they are attached.
stop_model_container() {
    local name="fuzz-model-${FUZZ_USER}"
    if [[ -n "$(docker ps -q -f "name=^${name}$")" ]]; then
        docker stop "$name" >/dev/null || true
    fi
}

cleanup() {
    echo ""
    echo "Stopping containers..."
    stop_model_container
    $COMPOSE down
}

resolve_identity
resolve_gpu
resolve_torch_variant
create_service_config
COMPOSE="$COMPOSE_BIN -f $GENERATED"

if [[ $# -gt 0 ]]; then
    # Probe here too, so forwarded 'up'/'run' invocations get a real gid instead
    # of the fallback (as long as the app image already exists).
    resolve_docker_socket_gid
    if [[ "$1" == "down" ]]; then
        stop_model_container
    fi
    if [[ "$1" == "up" ]]; then
        # POSTGRES_PASSWORD is generated above when missing. PostgreSQL only
        # consumes it during first initialization, so also align an existing
        # database before starting MLflow.
        db_user="$(env_value POSTGRES_USER fuzz)"
        db_password="$(env_value POSTGRES_PASSWORD "")"
        db_port="$(env_value POSTGRES_PORT 5444)"
        $COMPOSE up -d fuzz-db
        for attempt in {1..60}; do
            status="$(docker inspect --format '{{.State.Health.Status}}' fuzz-db 2>/dev/null || true)"
            [[ "$status" == "healthy" ]] && break
            sleep 1
        done
        [[ "$status" == "healthy" ]] || { echo "Error: fuzz-db did not become healthy." >&2; exit 1; }
        sql_password="${db_password//\'/\'\'}"
        $COMPOSE exec -T -u postgres fuzz-db \
            psql -p "$db_port" -U "$db_user" -d "$db_user" -v ON_ERROR_STOP=1 \
            -c "ALTER ROLE \"${db_user}\" PASSWORD '${sql_password}';" >/dev/null
    fi
    $COMPOSE "$@"
    exit
fi

# Build first: the probe needs the app image to exist.
$COMPOSE build
resolve_docker_socket_gid
# PostgreSQL only consumes POSTGRES_PASSWORD during first initialization.
# Align an existing database with the generated/preserved .env credential.
db_user="$(env_value POSTGRES_USER fuzz)"
db_password="$(env_value POSTGRES_PASSWORD "")"
db_port="$(env_value POSTGRES_PORT 5444)"
$COMPOSE up -d fuzz-db
for attempt in {1..60}; do
    status="$(docker inspect --format '{{.State.Health.Status}}' fuzz-db 2>/dev/null || true)"
    [[ "$status" == "healthy" ]] && break
    sleep 1
done
[[ "$status" == "healthy" ]] || { echo "Error: fuzz-db did not become healthy." >&2; exit 1; }
sql_password="${db_password//\'/\'\'}"
$COMPOSE exec -T -u postgres fuzz-db \
    psql -p "$db_port" -U "$db_user" -d "$db_user" -v ON_ERROR_STOP=1 \
    -c "ALTER ROLE \"${db_user}\" PASSWORD '${sql_password}';" >/dev/null
$COMPOSE up -d
trap cleanup EXIT

if ! $COMPOSE exec -T fuzz-app python -c 'import docker; docker.from_env().ping()' >/dev/null 2>&1; then
    echo ""
    echo "Warning: fuzz-app cannot talk to the Docker socket (gid ${FUZZ_DOCKER_GID})." >&2
    echo "         Model containers will fail to start. Pin the right group with" >&2
    echo "         FUZZ_DOCKER_GID=<gid> in .env." >&2
fi

GREEN=$'\033[0;32m'; NC=$'\033[0m'
echo ""
echo "${GREEN}Development containers are up.${NC}"
echo ""
echo "Running as ${FUZZ_USER} (uid ${FUZZ_UID}) — files the containers create are yours on the host."
echo ""
echo "GPU: ${GPU_STATUS}"
echo "PyTorch build: ${TORCH_STATUS}"
echo ""
echo "Services:"
echo "  Streamlit app : http://localhost:8501"
echo "  MLflow        : http://localhost:5005"
echo "  MinIO console : http://localhost:$(env_value MINIO_CONSOLE_HOST_PORT 9001)"
echo "  MinIO source  : $(env_value MINIO_VERSION RELEASE.2025-09-07T16-13-09Z)"
echo ""
echo "To develop and run campaigns:"
echo "  Command Palette → 'Dev Containers: Attach to Running Container' → fuzz-app"
echo "  Then run directly in the VS Code terminal, e.g.:"
echo "  \$> python3 src/app.py fuzzing config/IMDB_Distilbert.yml"
echo ""
echo "To mount datasets/extra files into fuzz-app, list host paths in"
echo "  docker/readonly_volumes  (one per line; see docker/readonly_volumes.example)"
echo ""
echo "GPU is controlled by FUZZ_GPU=auto|on|off (in .env, or inline e.g. 'FUZZ_GPU=off ./start.sh')."
echo "The PyTorch build can be forced with FUZZ_TORCH_VARIANT=cpu|cu126|cu129|cu130."
echo ""
echo "For a secondary read-only debug attach:"
echo "  Command Palette → 'Dev Containers: Attach to Running Container' → fuzz-debug"
echo ""
echo "${GREEN}Stop everything with <ctrl> + C.${NC}"
while true; do sleep 3600; done
