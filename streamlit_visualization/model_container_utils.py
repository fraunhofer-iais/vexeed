# ============================================================================
# File: streamlit_visualization/model_container_utils.py
# ============================================================================

"""Singleton container lifecycle manager for on-demand model serving.

This module maintains a process-level cache of `ContainerWrapper` objects
so that the Streamlit dashboard can serve predictions from containerized ML
models without rebuilding or restarting Docker containers on every request.
At most one container is *active* (running and accepting REST traffic) at any
time; switching models gracefully stops the current container before starting
the next.

## Import cost note

`vexeed.infrastructure.container.ContainerWrapper` and `vexeed.store.ModelStore`
pull in heavy transitive dependencies (the Docker SDK, storage backends, ...).
They are imported **lazily, inside `get_model_container`**, rather than at
module level. This means pages that only need `unload_all_containers` for its
`atexit` side effect (e.g. the Seed Visualizer page, which imports this module
purely to register cleanup) no longer pay that import cost just by loading -
the cost is deferred until a container is actually started.

## Global State

| Variable | Type | Description |
|---|---|---|
| `_CACHE` | `Dict[str, ContainerWrapper]` | All wrappers created during the interpreter lifetime (running or stopped) |
| `_ACTIVE_KEY` | `Optional[str]` | Cache key of the currently running container (`"name@hash"`) |
| `_RUN_ID_TO_CACHE_KEY` | `Dict[str, str]` | Fast lookup from MLflow run ID to cache key |

## Container Lifecycle

```text
get_model_container(run_id)
  │
  ├── Fast path: run_id → cache_key already known
  │     └── Container RUNNING  →  return wrapper
  │         Container STOPPED  →  restart → wait for REST → return wrapper
  │
  ├── Read model spec from MLflow artifacts  (_read_model_spec_from_run)
  │     └── download_artifacts → configuration/config.yml → cfg["model"]
  │
  ├── Derive cache_key  ("name@hash")
  │
  ├── Cache hit
  │     └── Container RUNNING  →  return wrapper
  │         Container STOPPED  →  container.start() → wait for REST → return wrapper
  │
  ├── Cache miss
  │     ├── _unload_active_container()   # stop current model if any
  │     ├── ModelStore.load() → temp dir  # materialise model files
  │     ├── ContainerWrapper(task="predict")  # build/load image, start container
  │     └── _wait_until_rest_is_up()     # block until port 6000 is reachable
  │
  └── Store in _CACHE, set _ACTIVE_KEY, return wrapper
```

## Cache Key Format

Cache keys follow the pattern `"<name>@<hash>"` derived from the `model`
section of the run's `configuration/config.yml`. When the hash is absent the
literal string `"nohash"` is used as a placeholder.

## REST Readiness

`_wait_until_rest_is_up()` performs a busy-wait TCP probe against
`fuzz-model-<username>:6000` with a configurable timeout (default 30 s).
It is called after every container start or restart to ensure the Flask
service is ready before the wrapper is returned to the caller.

## Cleanup

`unload_all_containers()` stops every container in the cache and clears all
global state. It is registered as an `atexit` handler in the Streamlit seed
visualizer page to ensure containers are stopped when the process exits.

## Quick Start

```python
from model_container_utils import get_model_container, unload_all_containers

### Get a running wrapper for a specific MLflow run

wrapper = get_model_container(run_id="abc123")
result = wrapper.predict(data=df, params={"threshold": 0.5})

### Stop all containers when done

unload_all_containers()
```
"""

from __future__ import annotations

import datetime
import os
import re
import socket
import tempfile
import time
from functools import lru_cache
from getpass import getuser
from typing import TYPE_CHECKING

import mlflow
import yaml

if TYPE_CHECKING:  # pragma: no cover - only used for type checkers, not at runtime.
    # Kept out of the real import path on purpose - see the module docstring's
    # "Import cost note". `from __future__ import annotations` (above) means
    # the `ContainerWrapper` reference in function signatures below is never
    # actually evaluated at runtime, so this import never needs to happen
    # just to define those functions.
    from vexeed.infrastructure.container import ContainerWrapper

# --------------------------------------------------------------------------- #
# GLOBAL STATE                                                                #
# --------------------------------------------------------------------------- #
# All ContainerWrapper objects that have been created during the lifetime of
# the interpreter.  A wrapper may refer to a RUNNING or a STOPPED container.
_CACHE: dict[str, ContainerWrapper] = {}

# The cache-key ("name@hash") of the container that is currently RUNNING.
_ACTIVE_KEY: str | None = None

# Fast lookup from run_id to cache_key to avoid repeated artifact downloads.
_RUN_ID_TO_CACHE_KEY: dict[str, str] = {}


# --------------------------------------------------------------------------- #
# HELPERS                                                                     #
# --------------------------------------------------------------------------- #
def _log(msg: str) -> None:
    """Print a timestamped log message."""
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] ModelCont :: {msg}")


@lru_cache(maxsize=64)
def _read_model_spec_from_run(run_id: str) -> dict:
    """Return the model-section of the configuration stored in an MLflow run.

    The helper downloads the *configuration* folder of the given run and
    reads the model specification from configuration/config.yaml.

    Args:
        run_id (str): The MLflow run ID whose artifacts should be inspected.

    Returns:
        Dict: The value of the ``model`` key taken from the YAML file.

    Raises:
        RuntimeError: If the YAML file was not present or did not contain
            a ``model`` section.
    """
    spec_dir = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="")  # type: ignore
    path = os.path.join(spec_dir, "configuration", "config.yml")

    try:
        with open(path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        if "model" in cfg:
            return cfg["model"]
    except Exception:
        pass

    raise RuntimeError("model_container_utils could not find a model spec in configuration.")


def _wait_until_rest_is_up(host: str, port: int, timeout: int = 30) -> None:
    """Block until a TCP endpoint becomes reachable.

    Performs a busy wait that repeatedly tries to open a socket to
    ``host:port``.  Returns as soon as the connection succeeds or raises
    after the timeout has expired.

    Args:
        host (str): Hostname or IP address to connect to.
        port (int): TCP port number to connect to.
        timeout (int, optional): Maximum number of **seconds** to wait
            before giving up. Defaults to 30 s.

    Raises:
        RuntimeError: If the port is still closed after ``timeout`` seconds.
    """
    start = time.time()
    while time.time() - start < timeout:
        try:
            with socket.create_connection((host, port), timeout=1):
                return
        except OSError:
            time.sleep(0.4)
    raise RuntimeError(f"Container did not open {host}:{port} within {timeout}s.")


def _cache_key_from_spec(model_spec: dict) -> str:
    """Build a unique cache key from a model specification.

    The key is ``"<name>@<hash>"`` where *name* and *hash* are taken from the
    YAML *model_spec* (missing values fall back to ``"unknown"`` /
    ``"nohash"``).

    Args:
        model_spec (Dict): Dict that was read from the *model* section of a
            configuration file.

    Returns:
        str: Deterministic cache key for this model.
    """
    name = str(model_spec.get("name", "unknown"))
    h = str(model_spec.get("hash", "nohash"))
    return f"{name}@{h}"


def _safe_fs(s: str) -> str:
    """Return a file-system-safe version of the given string.

    Replaces every character that is **not** a letter, digit, underscore,
    dot or hyphen with an underscore.  Useful for constructing directory
    or file names from arbitrary user input.

    Args:
        s (str): Arbitrary input string.

    Returns:
        str: Sanitised string that can be safely used in a file path.
    """
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))


# --------------------------------------------------------------------------- #
# CACHE / LIFECYCLE MANAGEMENT                                                #
# --------------------------------------------------------------------------- #
def _unload_active_container() -> None:
    """Stop the container that is currently marked as *active*.

    The function looks at the global variable ``_ACTIVE_KEY`` to identify the
    container that is still running.
    It issues ``docker stop`` via the corresponding `ContainerWrapper`, but it
    does **not** remove the wrapper from the in-memory cache.
    This allows the same wrapper (and its stopped container) to be restarted
    quickly later on.

    Side Effects:
        • The Docker container is stopped with a 30-second timeout.
        • ``_ACTIVE_KEY`` is reset to ``None``.
        • The wrapper object remains inside the ``_CACHE`` dictionary.

    Notes:
        Any exception raised while stopping the container is swallowed; the
        goal is best-effort shutdown without interrupting the caller.
    """
    global _ACTIVE_KEY
    if _ACTIVE_KEY is None:
        return

    wrapper = _CACHE.get(_ACTIVE_KEY)
    if wrapper is None:
        _ACTIVE_KEY = None
        return

    try:
        wrapper._container.stop(timeout=30)
    except Exception:
        # ignore any errors while stopping
        pass

    _ACTIVE_KEY = None


def get_model_container(run_id: str, *, debug: bool = False) -> ContainerWrapper:
    """Return a *running* ``ContainerWrapper`` for the given MLflow run.

    Workflow
    --------
    1. Read the model specification from the run's configuration artifacts.
    2. Derive a deterministic cache-key ``"<name>@<hash>"``.
    3. Cache handling:

       • If the key is already in ``_CACHE``
         – and the container is **running** → reuse it.
         – but the container is **stopped** → restart it and then return.

       • If the key is new
         – stop the currently active container (if any)
         – materialise the model to a temporary directory
         – build / load the Docker image, start the container, cache it.

    Args:
        run_id (str): MLflow run ID whose model should be served.
        debug (bool, optional): If ``True`` the container is started in debug
            mode (debugpy attached).  Defaults to ``False``.

    Returns:
        ContainerWrapper: A wrapper whose underlying Docker container is in
        **running** state and reachable via REST on port 6000.

    Raises:
        RuntimeError:
            • If the model specification cannot be found in the run.
            • If restarting a cached container fails.
            • If waiting for the container's REST endpoint times out.
            • Any errors that occur during first-time build/start of the
              container are propagated from ``ContainerWrapper``.
    """

    from vexeed.infrastructure.container import ContainerWrapper
    from vexeed.store.base import ModelStore

    global _ACTIVE_KEY

    # ------------------------------------------------------------------ #
    # 0. Fast path: check if we already know the cache key for this run  #
    # ------------------------------------------------------------------ #
    if run_id in _RUN_ID_TO_CACHE_KEY:
        cache_key = _RUN_ID_TO_CACHE_KEY[run_id]
        if cache_key in _CACHE:
            wrapper = _CACHE[cache_key]
            try:
                wrapper._ensure_container_is_running()
                _log(f"Re-using running container for run_id={run_id}")
                _ACTIVE_KEY = cache_key
                return wrapper
            except RuntimeError:
                _log(f"Restarting cached (stopped) container for model={cache_key}")
                try:
                    wrapper._container.start()
                except Exception as ex:
                    raise RuntimeError(
                        f"Could not restart cached container for model={cache_key}: {ex}"
                    ) from ex
                host_alias = f"fuzz-model-{getuser()}"
                _wait_until_rest_is_up(host_alias, 6000)
                _log("Container restarted and ready.")
                _ACTIVE_KEY = cache_key
                return wrapper

    _log(f"Preparing container for run_id={run_id}")
    model_spec = _read_model_spec_from_run(run_id)
    cache_key = _cache_key_from_spec(model_spec)

    # Store mapping for future fast lookups
    _RUN_ID_TO_CACHE_KEY[run_id] = cache_key

    # ------------------------------------------------------------------ #
    # 1. Re-use existing wrapper if present                              #
    # ------------------------------------------------------------------ #
    if cache_key in _CACHE:
        wrapper = _CACHE[cache_key]

        # Ensure its Docker container is RUNNING
        try:
            wrapper._ensure_container_is_running()
            _log(f"Re-using running container for model={cache_key}")
        except RuntimeError:
            _log(f"Restarting cached (stopped) container for model={cache_key}")
            try:
                wrapper._container.start()
            except Exception as ex:
                raise RuntimeError(
                    f"Could not restart cached container for model={cache_key}: {ex}"
                ) from ex
            host_alias = f"fuzz-model-{getuser()}"
            _wait_until_rest_is_up(host_alias, 6000)
            _log("Container restarted and ready.")

        _ACTIVE_KEY = cache_key
        return wrapper

    # ------------------------------------------------------------------ #
    # 2. Switch away from another active model                           #
    # ------------------------------------------------------------------ #
    if _ACTIVE_KEY and _ACTIVE_KEY != cache_key:
        _log(f"Stopping active model={_ACTIVE_KEY} before starting {cache_key}")
        _unload_active_container()

    # ------------------------------------------------------------------ #
    # 3. Materialise model files to temp dir                             #
    # ------------------------------------------------------------------ #
    name = str(model_spec["name"])
    hash_or_default = str(model_spec.get("hash", "nohash"))
    target_dir = os.path.join(
        tempfile.gettempdir(),
        f"model_{_safe_fs(name)}_{_safe_fs(hash_or_default)}",
    )
    os.makedirs(target_dir, exist_ok=True)

    store = ModelStore()
    store.load(
        name=model_spec["name"],
        dest=target_dir,
        hash=model_spec.get("hash"),
        domain=model_spec.get("domain"),
        tag=model_spec.get("tag"),
    )

    # ------------------------------------------------------------------ #
    # 4. Build / load image and start new container                      #
    # ------------------------------------------------------------------ #
    wrapper = ContainerWrapper(model_dir=target_dir, task="predict", debug=debug)

    # wait until REST service is reachable via the container name
    host_alias = f"fuzz-model-{getuser()}"
    _log(f"Waiting for REST endpoint http://{host_alias}:6000 …")
    _wait_until_rest_is_up(host_alias, 6000)
    _log("Container is ready.")

    # cache & mark active
    _CACHE[cache_key] = wrapper
    _ACTIVE_KEY = cache_key
    return wrapper


def unload_all_containers() -> None:
    """Stop **all** containers kept in the cache and reset global state.

    Iterates over every `ContainerWrapper` in ``_CACHE`` and issues
    ``container.stop(timeout=30)``.  Afterwards the cache dictionary is cleared
    and ``_ACTIVE_KEY`` is set to ``None``.

    The function is intended to be called when the Streamlit session ends or
    when the user explicitly wants to free all resources.

    Notes:
        Any exception raised while stopping an individual container is ignored
        so that the cleanup continues for the remaining entries.
    """
    for w in list(_CACHE.values()):
        try:
            w._container.stop(timeout=30)
        except Exception:
            pass
    _CACHE.clear()
    _RUN_ID_TO_CACHE_KEY.clear()
    global _ACTIVE_KEY
    _ACTIVE_KEY = None
