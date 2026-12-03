"""Docker container wrapper serving a model via REST + Arrow."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import socket
import threading
import time
import uuid
from getpass import getuser
from typing import Any, TypedDict

import docker
import docker.errors
import docker.types
import fsspec
import mlflow
import numpy as np
import pandas as pd
import pyarrow as pa
import requests
from docker.errors import APIError, BuildError, ContainerError, ImageNotFound
from tqdm import tqdm as _tqdm

from vexeed.interfaces.resource import Resource
from vexeed.store.base import OCIArtifact
from vexeed.store.sql.metadata import ContainerImageMD
from vexeed.utils.helper import get_file_hash, identifier_to_uuid, load_config
from vexeed.utils.logger import get_temp_log_dir_path
from vexeed.infrastructure.torch_index import resolve_torch_index, torch_build_args

logger = logging.getLogger(__name__)

# Matches the "- LEVEL -" segment produced by the container's own logging
# format (e.g. "2026-09-23 11:52:52,131 - INFO - __main__ - ..."), used to
# decide which lines from the model container are "important" enough to be
# echoed live to the host terminal (see ContainerWrapper._start_log_streaming).
_CONTAINER_LOG_LEVEL_RE = re.compile(r"-\s(DEBUG|INFO|WARNING|ERROR|CRITICAL)\s-")
# Bright magenta - visually distinct from the host's own colored log output,
# so it's obvious at a glance that a line originates from the model container.
_CONTAINER_LOG_COLOR = "\033[95m"
_CONTAINER_LOG_RESET = "\033[0m"


def _detect_gpu_with_most_free_memory() -> str | None:
    """Finds the GPU with the most free VRAM on this host, for the MODEL CONTAINER to use.

    Only a single GPU is ever selected: model containers always run on at
    most one GPU.

    Returns:
        str | None: The index string of the GPU with the most free VRAM
            (e.g. "0"), or None if NVML is unavailable or there are no
            GPUs on the host.
    """
    try:
        import pynvml

        pynvml.nvmlInit()
    except Exception as exc:
        logger.warning("NVML unavailable (%s); cannot auto-detect a GPU.", exc)
        return None

    try:
        device_count = pynvml.nvmlDeviceGetCount()
        logger.debug("NVML reports %d physical GPU(s) on host.", device_count)
        if device_count == 0:
            return None

        best_index: int | None = None
        best_free_bytes = -1
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            logger.debug(
                "GPU %d: free_memory=%.1fMB, total_memory=%.1fMB",
                i,
                mem_info.free / (1024**2),
                mem_info.total / (1024**2),
            )
            if mem_info.free > best_free_bytes:
                best_free_bytes = mem_info.free
                best_index = i

        if best_index is None:
            return None

        logger.debug(
            "_detect_gpu_with_most_free_memory() selected GPU %d (%.1fMB free).",
            best_index,
            best_free_bytes / (1024**2),
        )
        return str(best_index)
    finally:
        pynvml.nvmlShutdown()


def _resolve_gpu_device_id() -> str | None:
    """Decides which single GPU to give to the MODEL CONTAINER (not the main app).

    Priority order:
        1. ``VEXEED_GPU_DEVICE_ID`` env var (a single GPU index), for when
           you want to pick a specific GPU by hand, e.g.:
               export VEXEED_GPU_DEVICE_ID=0
        2. Otherwise, the GPU with the most free VRAM on the host, found
           automatically via NVML (see :func:`_detect_gpu_with_most_free_memory`).
        3. None -> the model container runs CPU-only.

    Returns:
        str | None: A single GPU index string to request via
            ``docker.types.DeviceRequest``. None if no GPU should/can be
            attached.
    """
    override = os.environ.get("VEXEED_GPU_DEVICE_ID")
    if override:
        override = override.strip()
        logger.info("Using explicit GPU device id from VEXEED_GPU_DEVICE_ID: %s", override)
        return override

    gpu_id = _detect_gpu_with_most_free_memory()
    if gpu_id is not None:
        logger.info("Auto-detected GPU for the model container (most free VRAM): %s", gpu_id)
    else:
        logger.info("No usable GPU detected; model container will run CPU-only.")
    return gpu_id


class PredictionResult(TypedDict):
    """Output schema for :meth:`ContainerWrapper.predict`.

    Attributes:
        predictions (List[str]): Predicted class labels.
        probabilities (List[float]): Confidence scores for each prediction.
        logits (Optional[List[List[float]]]): Raw model output logits, if available.
        activations (Optional[Any]): Intermediate layer activations, if available.
    """

    predictions: list[str]
    probabilities: list[float]
    logits: list[list[float] | None] | None
    activations: Any | None


class ContainerWrapper:
    """Wraps a model in a Docker container and exposes a predict() interface via REST + Arrow."""

    def __init__(
        self,
        model_dir: str,
        task: str = "predict",
        image_md: ContainerImageMD | None = None,
        debug: bool = False,
    ) -> None:
        """Initialises the ContainerWrapper.

        Args:
            model_dir (str): Directory containing the model files, including a Dockerfile.
            task (str): The name of the script (without ``.py``) to run inside the container.
            image_md (Optional[ContainerImageMD]): If provided, attempts to use this existing
                image metadata.
            debug (bool): Enables debug mode if True.
        """
        self._client = docker.from_env(timeout=3600)
        self._model_dir = model_dir
        self._task = task
        self._service_ready = False
        self._log_thread: threading.Thread | None = None

        model_config = load_config(os.path.join(model_dir, "MLmodel"))
        self._config = model_config["flavors"]["python_function"]
        self._debug = debug or self._config.get("debug", False)

        if not image_md and "docker_image" in self._config:
            md_dict = identifier_to_uuid(self._config["docker_image"])
            image_md = ContainerImageMD(**md_dict)

        self.image = self._load_or_build_image(image_md)
        self.image_md = self.image.metadata
        self._container = self._run_container()

    # ------------------------------------------------------------------
    # Image loading / building
    # ------------------------------------------------------------------

    def _load_or_build_image(self, image_md: ContainerImageMD | None) -> OCIArtifact:
        """Attempts to load a Docker image from metadata; builds from Dockerfile if not found.

        Args:
            image_md (Optional[ContainerImageMD]): Image metadata specifying name or hash.

        Returns:
            OCIArtifact: A wrapper around the loaded or newly built Docker image.

        Raises:
            RuntimeError: If loading the image by name fails due to a Docker API error.
        """
        if image_md and image_md.hash:
            full_hash = (
                image_md.hash if image_md.hash.startswith("sha256:") else f"sha256:{image_md.hash}"
            )
            try:
                return OCIArtifact(self._client.images.get(full_hash))
            except ImageNotFound:
                logger.info("Image %s not local; restoring from OCI store.", full_hash)

            from vexeed.store.base import OCIStore

            try:
                OCIStore().load(**image_md.uuid)
                return OCIArtifact(self._client.images.get(full_hash))
            except (RuntimeError, ImageNotFound) as ex:
                logger.warning("Could not restore image from store (%s); rebuilding.", ex)

        elif image_md and image_md.name:
            try:
                return OCIArtifact(self._client.images.get(image_md.name))
            except ImageNotFound:
                pass

        return self._build_image()

    def _build_image(self) -> OCIArtifact:
        """Builds a Docker image from the Dockerfile in ``self._model_dir``.

        Returns:
            OCIArtifact: Docker image artifact for the newly built image.

        Raises:
            RuntimeError: If no Dockerfile is found or if the build process fails.
        """
        dockerfile_path = os.path.join(self._model_dir, "Dockerfile")
        if not os.path.isfile(dockerfile_path):
            raise RuntimeError(f"No Dockerfile found at {dockerfile_path}; cannot build image.")

        try:
            file_hash = get_file_hash(dockerfile_path)[:12]
        except Exception:
            file_hash = "unknownhash"

        torch_args = torch_build_args()
        torch_tag = re.sub(
            r"[^A-Za-z0-9_.-]", "-", f"{resolve_torch_index()}-torch{torch_args['torch_version']}"
        )
        image_name = f"mlflow-model-{getuser()}:{file_hash}-{torch_tag}"

        try:
            logger.info("Starting creating image %s...", image_name)
            built_img, _ = self._client.images.build(
                path=self._model_dir,
                tag=image_name,
                forcerm=True,
                timeout=3600,
                buildargs={
                    "uid": str(os.getuid()),
                    "gid": str(os.getgid()),
                    **torch_args,
                },
            )
            logger.info("Image creation done.")
            return OCIArtifact(built_img)
        except BuildError as e:
            build_log = [
                item["stream"]
                for item in e.build_log
                if isinstance(item, dict) and "stream" in item
            ]
            raise RuntimeError(
                f"Failed to build container image.\nError: {e.msg}\nFull Log:\n{''.join(build_log)}"
            ) from e

    # ------------------------------------------------------------------
    # Readiness probes
    # ------------------------------------------------------------------

    def _wait_for_port(self, host: str, port: int, timeout: int = 60) -> None:
        """Waits until a TCP connection to ``host:port`` succeeds or the timeout elapses.

        Args:
            host (str): Hostname or IP address to connect to.
            port (int): TCP port number to connect to.
            timeout (int): Maximum seconds to wait. Defaults to 60.

        Raises:
            RuntimeError: If the service does not become reachable within the timeout.
        """
        deadline = time.time() + timeout
        last_err = None
        while time.time() < deadline:
            try:
                addr_info = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
                for family, socktype, proto, _, sockaddr in addr_info:
                    with socket.socket(family, socktype, proto) as sock:
                        sock.settimeout(2.0)
                        sock.connect(sockaddr)
                        return
            except OSError as e:
                last_err = e
                time.sleep(0.5)
        raise RuntimeError(f"Service {host}:{port} did not become ready in {timeout}s ({last_err})")

    def _wait_for_http_probe(self, host: str, port: int, timeout: int = 15) -> None:
        """Performs a lightweight HTTP probe after the TCP port is open.

        Tries ``GET /health`` first, then ``HEAD /`` if ``/health`` fails.
        Best-effort only; does not raise on failure.

        Args:
            host (str): Hostname or IP address of the service.
            port (int): Port number of the service.
            timeout (int): Seconds to wait for each HTTP request. Defaults to 15.
        """
        base = f"http://{host}:{port}"
        for method, url in [
            (requests.get, f"{base}/health"),
            (requests.head, base),
        ]:
            try:
                resp = method(url, timeout=5)
                if 200 <= resp.status_code < 500:
                    return
            except Exception:
                pass
        logger.debug("HTTP probe skipped or not available; continuing.")

    # ------------------------------------------------------------------
    # Container-log capture
    # ------------------------------------------------------------------

    def _start_log_streaming(self) -> None:
        """Streams this container's combined stdout/stderr into a local ``model.log`` file.

        Runs in a background daemon thread for the lifetime of the container, so
        that every log line the container ever prints - regular
        ``logging.info``/``.debug`` calls from ``tasks/predict.py`` /
        ``tasks/register.py``, Flask/werkzeug request logs, and uncaught
        tracebacks printed to stderr - ends up in a SINGLE combined ``model.log``
        file.

        Every line is also inspected for a ``"- LEVEL -"`` tag matching the
        container's own logging format. Lines tagged DEBUG (e.g. routine
        per-request access logs, downgraded via ``_QuietWSGIRequestHandler``
        in ``tasks/predict.py``/``tasks/register.py``) are written to
        ``model.log`` only. Everything else (INFO/WARNING/ERROR/CRITICAL, or
        untagged lines such as tracebacks) is additionally echoed live to the
        host terminal, colored distinctly, to make clear it originates from
        the model container rather than the host process itself.

        """
        log_dir = get_temp_log_dir_path()
        if log_dir is None:
            logger.warning(
                "No temp log directory available (configure_logging() has not run); "
                "container logs will not be persisted to model.log."
            )
            return

        log_path = os.path.join(log_dir, "model.log")
        container = self._container

        def _stream_logs() -> None:
            try:
                with open(log_path, "a", encoding="utf-8", errors="replace") as f:
                    for chunk in container.logs(stream=True, follow=True, timestamps=True):
                        line = (
                            chunk.decode("utf-8", errors="replace")
                            if isinstance(chunk, bytes)
                            else str(chunk)
                        )
                        f.write(line)
                        f.flush()  # write immediately so a crash loses as little as possible

                        match = _CONTAINER_LOG_LEVEL_RE.search(line)
                        if match is None or match.group(1) != "DEBUG":
                            _tqdm.write(
                                f"{_CONTAINER_LOG_COLOR}[MODEL] "
                                f"{line.rstrip()}{_CONTAINER_LOG_RESET}"
                            )
            except Exception as exc:  # noqa: BLE001 - never let log capture crash the host process
                try:
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(f"\n[container log streaming stopped: {exc}]\n")
                except Exception:
                    pass

        self._log_thread = threading.Thread(
            target=_stream_logs,
            name=f"container-log-stream-{getattr(container, 'name', 'model')}",
            daemon=True,
        )
        self._log_thread.start()

    def _stop_log_streaming(self, timeout: float = 5.0) -> None:
        """Waits briefly for the log-streaming thread to flush the container's final output.

        Args:
            timeout (float): Max seconds to wait after the container has been
                stopped (which causes the underlying Docker log stream to end on
                its own). Defaults to 5.0.
        """
        if self._log_thread is not None and self._log_thread.is_alive():
            self._log_thread.join(timeout=timeout)

    # ------------------------------------------------------------------
    # Container lifecycle
    # ------------------------------------------------------------------

    def _resolve_network_name(self) -> str:
        """Returns the first existing Docker network from the candidate list.

        Order of preference:
            1. ``vexeed_<user>_net`` (per-user network on hosts shared by several users)
            2. ``vexeed_net`` (shared network created by docker-compose)

        Raises:
            RuntimeError: If none of the candidate networks exist.
        """
        candidates = [f"vexeed_{getuser()}_net", "vexeed_net"]
        for name in candidates:
            try:
                self._client.networks.get(name)  # exact name/ID lookup
                logger.debug("Using Docker network '%s'.", name)
                return name
            except docker.errors.NotFound:
                logger.debug("Docker network '%s' not found; trying next.", name)

        raise RuntimeError(f"None of the expected Docker networks exist: {', '.join(candidates)}.")

    def _run_container(self):
        """Starts a Docker container from ``self.image``, attaching volumes and awaiting readiness.

        GPU device selection for THIS container (the one that will run your
        model) is resolved via :func:`_resolve_gpu_device_id`, which
        auto-detects the single GPU on the host with the most free VRAM (or
        honours an explicit override). At most one GPU is ever attached to
        the container. If no GPU is available/usable, or the ``nvidia``
        runtime itself is not installed on this host, the container falls
        back to running CPU-only rather than failing outright.

        Returns:
            Container: The Docker container object in a running state.

        Raises:
            RuntimeError: If no image is available, the task script is missing,
                or the container fails to start.
        """
        if not self.image:
            raise RuntimeError("No Docker image object is available to run.")

        code_dir = os.path.join(self._model_dir, "code")
        data_dir = os.path.join(self._model_dir, "data")
        runner_script = os.path.join(code_dir, f"{self._task}.py")

        if not os.path.isfile(runner_script):
            raise RuntimeError(f"Task script '{self._task}.py' not found in '{code_dir}'.")

        container_name = f"fuzz-model-{getuser()}"
        try:
            old = self._client.containers.get(container_name)
            logger.debug(
                "Found existing container '%s' with status '%s'; removing it.",
                container_name,
                old.status,
            )
            if old.status != "exited":
                old.stop()
            old.remove(force=True)
        except docker.errors.NotFound:
            logger.debug("No pre-existing container named '%s' to remove.", container_name)

        if self._debug:
            debug_dir = os.path.join(os.getcwd(), "debug")
            if os.path.isdir(debug_dir):
                shutil.rmtree(debug_dir)
            shutil.copytree(code_dir, debug_dir)
            debug_port = 5678
            command = (
                f"python -m debugpy --listen 0.0.0.0:{debug_port} --wait-for-client "
                f"{self._task}.py"
            )
            logger.warning(
                "\n*** Running the model container in DEBUG mode. ***\n"
                f"  The container waits for a debugpy client on {container_name}:{debug_port}.\n"
                f"  Set breakpoints in the model code copied to {debug_dir}."
            )
        else:
            command = f"python {self._task}.py"

        network_name = self._resolve_network_name()

        torch_index = resolve_torch_index()
        if torch_index == "cpu":
            logger.info("PyTorch index is 'cpu'; model container will run CPU-only.")
            gpu_id = None
        else:
            gpu_id = _resolve_gpu_device_id()

        run_kwargs: dict[str, Any] = dict(
            image=self.image.image.attrs["RepoTags"][0],
            name=container_name,
            command=command,
            remove=False,
            detach=True,
            network=network_name,
            volumes=[
                f"{code_dir}:/{self._config['docker_user']}:ro",
                f"{data_dir}:/data:ro",
                "/dev/shm:/dev/shm",
            ],
        )
        if gpu_id is not None:
            run_kwargs["device_requests"] = [
                docker.types.DeviceRequest(device_ids=[gpu_id], capabilities=[["gpu"]])
            ]
            # Explicitly override any image-baked NVIDIA_VISIBLE_DEVICES=all (common on
            # CUDA/PyTorch base images) - env vars set here always take precedence over
            # the base image's own ENV directives, unlike device_requests alone, which
            # some nvidia-container-toolkit versions don't fully honour when the image
            # already declares NVIDIA_VISIBLE_DEVICES.
            run_kwargs["environment"] = {
                "NVIDIA_VISIBLE_DEVICES": gpu_id,
                "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
            }
            logger.debug(
                "Requesting GPU device_id=%s via device_requests + NVIDIA_VISIBLE_DEVICES override.",
                gpu_id,
            )
        else:
            logger.debug("No GPU device id resolved; container will run CPU-only.")

        try:
            try:
                logger.debug(
                    "Starting container '%s' with image=%s", container_name, run_kwargs["image"]
                )
                container = self._client.containers.run(**run_kwargs)
            except (APIError, ContainerError) as e:
                # If the nvidia runtime itself isn't installed on this host,
                # retry once without GPU support instead of failing outright.
                msg = getattr(e, "explanation", None) or str(e)
                if gpu_id and "nvidia" in msg.lower():
                    logger.warning("GPU container start failed (%s); retrying CPU-only.", msg)
                    run_kwargs.pop("device_requests", None)
                    run_kwargs.pop("environment", None)
                    container = self._client.containers.run(**run_kwargs)
                else:
                    raise

            # Start capturing stdout/stderr into model.log as early as possible,
            # so startup failures (e.g. crashes before the service ever becomes
            # reachable) are captured too.
            self._container = container
            self._start_log_streaming()

            host, port = (f"fuzz-model-{getuser()}", 6000)
            timeout = 10**100 if self._debug else 90
            self._wait_for_port(host, port, timeout=timeout)
            self._wait_for_http_probe(host, port, timeout=15)

            return container
        except (APIError, ContainerError) as e:
            msg = getattr(e, "explanation", None) or str(e)
            raise RuntimeError(f"Failed to start container.\n\t{msg}") from e

    @property
    def image_uuid(self) -> dict[str, str]:
        """UUID of the container image used for this model."""
        return self.image_md.uuid

    def _ensure_container_is_running(self) -> None:
        """Reloads the container state and verifies it is running.

        Raises:
            RuntimeError: If the container is not in the ``running`` state.
        """
        self._container.reload()
        if self._container.status != "running":
            raise RuntimeError(
                f"Container '{self._container.name}' is in state"
                f" '{self._container.status}', not 'running'."
            )

    def _ensure_service_ready(self) -> None:
        """Ensures the container is running and the Flask service is ready.

        Performs the readiness check only once; subsequent calls return immediately.

        Raises:
            RuntimeError: If the container is not running or the service does not
                become ready within the allotted timeout.
        """
        self._ensure_container_is_running()
        if not self._service_ready:
            host, port = (f"fuzz-model-{getuser()}", 6000)
            logger.info("Checking service readiness (first request)...")
            self._wait_for_port(host, port, timeout=60)
            self._wait_for_http_probe(host, port, timeout=15)
            self._service_ready = True
            logger.info("Service is ready!")

    def unload(self) -> None:
        """Stops the container and removes the model directory.

        Raises:
            RuntimeError: If stopping the container fails due to a Docker API error.
        """
        try:
            self._container.stop()
        except APIError as e:
            raise RuntimeError(f"Failed to stop container.\n\t{e.explanation}") from e
        finally:
            self._stop_log_streaming()
        if os.path.exists(self._model_dir):
            shutil.rmtree(self._model_dir)

    # ------------------------------------------------------------------
    # Input normalisation (modality-agnostic)
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_rows(data: Any) -> list[dict[str, Any]]:
        """Normalizes arbitrary PyFuncInput-shaped data into a uniform list of dict rows.

        Regardless of how prediction input arrives - a bare list of scalars (e.g. the
        standalone prediction campaign passing ``List[str]`` directly), a list of
        row-dicts already produced by ``Resource.to_model_input()`` (fuzzing / Best-of-N,
        for any modality: text, images, lists thereof, or combinations), a single
        ``dict`` of column -> list-of-values, or a ``pandas.DataFrame`` - this always
        returns a uniform ``List[Dict[str, Any]]`` so :meth:`predict` has a single code
        path for building the Arrow table sent to the model container.

        Args:
            data (Any): Raw prediction input, in any of mlflow's ``PyFuncInput`` shapes,
                or a list of pre-built ``Resource.to_model_input()`` rows.

        Returns:
            List[Dict[str, Any]]: One (not-yet-encoded) dict per row.
        """
        if isinstance(data, pd.DataFrame):
            records = data.to_dict(orient="records")
            # MLflow's schema enforcement can wrap unnamed single-column inputs into a
            # DataFrame via Series.to_frame(), which defaults to the *integer* column
            # label 0. pyarrow.Table.from_pylist requires string field names, so any
            # non-string key must be normalized here before it reaches Arrow.
            return [{str(k): v for k, v in row.items()} for row in records]

        if isinstance(data, dict):
            length = len(next(iter(data.values()))) if data else 0
            return [{str(col): values[i] for col, values in data.items()} for i in range(length)]

        if isinstance(data, (list, tuple)):
            return [
                {str(k): v for k, v in row.items()} if isinstance(row, dict) else {"value": row}
                for row in data
            ]

        # Single scalar input
        return [{"value": data}]

    # ------------------------------------------------------------------
    # REST endpoints
    # ------------------------------------------------------------------

    def predict(
        self,
        data: mlflow.pyfunc.PyFuncInput,  # type: ignore
        params: dict,
    ) -> PredictionResult:
        """Serialises input data, calls the container's /predict endpoint, and returns results.

        Accepts input in any ``PyFuncInput`` shape (a bare list of scalars, a list of
        row-dicts already produced by ``Resource.to_model_input()`` - covering text,
        images, lists thereof, or a combination of named fields - a dict of
        column -> list-of-values, or a ``pandas.DataFrame``). Input is normalised via
        :meth:`_normalize_rows` and every cell is passed through
        ``Resource.encode_for_transport`` so that modality-specific in-memory objects
        (e.g. ``PIL.Image.Image``, ``numpy.ndarray``) are always turned into Arrow-safe
        primitives before being written to the shared-memory Arrow file - regardless of
        which campaign produced the input.

        Args:
            data (mlflow.pyfunc.PyFuncInput): Input data to pass to the model.
            params (dict): Additional parameters forwarded with the prediction request.

        Returns:
            PredictionResult: Predicted labels, probabilities, and optional logits/activations.

        Raises:
            RuntimeError: If the container is not running or the prediction request fails.
            TypeError: If a value cannot be encoded for transport (see
                ``Resource.encode_for_transport``).
        """
        import pickle

        self._ensure_service_ready()

        request_id = str(uuid.uuid4())
        in_path = f"/dev/shm/request-{request_id}.arrow"
        out_path = f"/dev/shm/request-{request_id}-out.arrow"

        rows = self._normalize_rows(data)
        logger.debug("predict(): request_id=%s, row_count=%d", request_id, len(rows))
        encoded_rows = [
            {col: Resource.encode_for_transport(val) for col, val in row.items()} for row in rows
        ]

        try:
            arrow_table = pa.Table.from_pylist(encoded_rows)

        except Exception as exc:
            # Print the exact values/types received in the failing request.
            logger.error(
                "Arrow serialization failed. request_id=%s, input_type=%s, "
                "row_count=%d, error=%s: %s",
                request_id,
                type(data).__name__,
                len(encoded_rows),
                type(exc).__name__,
                exc,
            )

            for row_index, row in enumerate(encoded_rows):
                for column, value in row.items():
                    logger.error(
                        "Arrow input diagnostic: row=%d column=%r type=%s value=%r",
                        row_index,
                        column,
                        type(value).__name__,
                        value if not isinstance(value, str) else value[:250],
                    )

            raise RuntimeError(
                "Failed to create Arrow input table. "
                "See preceding 'Arrow input diagnostic' log entries."
            ) from exc
        with (
            fsspec.open(f"file://{in_path}", "wb") as sink,
            pa.RecordBatchFileWriter(sink, arrow_table.schema) as writer,
        ):
            writer.write_table(arrow_table)

        host, port = (f"fuzz-model-{getuser()}", 6000)
        self._wait_for_port(host, port, timeout=30)
        self._wait_for_http_probe(host, port, timeout=10)

        logger.debug("predict(): POSTing request_id=%s with params=%s", request_id, params)
        response = requests.post(
            f"http://fuzz-model-{getuser()}:6000/predict",
            params={"request_id": request_id},
            json=params,
        )
        if not response.ok:
            logger.error(
                "predict(): container /predict returned non-OK status %s for request_id=%s",
                response.status_code,
                request_id,
            )
            raise RuntimeError(self._extract_error(response))

        with fsspec.open(f"file://{out_path}", "rb") as src:
            reader = pa.RecordBatchFileReader(src)
            batches = [reader.get_record_batch(i) for i in range(reader.num_record_batches)]
        df = pa.Table.from_batches(batches).to_pandas()

        logits = None
        activations = None

        if "logits" in df.columns and not df["logits"].isna().all():
            logits = [list(row) if row is not None else None for row in df["logits"].tolist()]

        if "activations" in df.columns and not df["activations"].isna().all():
            first_cell = df["activations"].iloc[0]
            activations = (
                pickle.loads(first_cell)
                if isinstance(first_cell, (bytes, bytearray))
                else df["activations"].tolist()
            )

        for fp in (in_path, out_path):
            with contextlib.suppress(FileNotFoundError):
                os.remove(fp)

        logger.debug("predict(): request_id=%s completed successfully.", request_id)
        return {
            "predictions": df["predictions"].tolist(),
            "probabilities": df["probabilities"].tolist(),
            "logits": logits,
            "activations": activations,
        }

    def register(
        self,
        additional_parameters: dict[str, Any],
        datasets: dict[str, dict[str, dict[str, np.ndarray]]] | None = None,  # ← updated type
    ):
        """Registers the model via the container's /register endpoint.

        Args:
            additional_parameters (Dict[str, Any]): All parameters passed for registration.
            datasets (Optional[Dict[str, Dict[str, Dict[str, np.ndarray]]]]): Optional dict
                with keys ``train_data``, ``validation_data``, and ``test_data``, each
                containing ``{'input': {col: ndarray, ...}, 'labels': {col: ndarray, ...}}``.
                Columns may hold arbitrary values (text, image bytes, ``PIL.Image``,
                ``numpy.ndarray``, ...); every value is passed through
                ``Resource.encode_for_transport`` before being written to Arrow, using the
                exact same encoding rules applied on the prediction path in :meth:`predict`.

        Returns:
            tuple: ``(metrics, artifacts_path)`` returned by the container.

        Raises:
            RuntimeError: If the container is not running or the registration request fails.
            ValueError: If input and labels lengths do not match for any split.
        """
        self._ensure_container_is_running()

        request_id = str(uuid.uuid4())
        additional_parameters["request_id"] = request_id

        if datasets:
            for dataset_type in ["train_data", "validation_data", "test_data"]:
                if dataset_type not in datasets:
                    continue

                input_dict: dict[str, np.ndarray] = datasets[dataset_type]["input"]
                labels_dict: dict[str, np.ndarray] = datasets[dataset_type].get("labels", {})

                # Validate row counts across input and label columns
                input_len = len(next(iter(input_dict.values())))
                if labels_dict:
                    labels_len = len(next(iter(labels_dict.values())))
                    if input_len != labels_len:
                        raise ValueError(
                            f"{dataset_type}: input length {input_len} "
                            f"does not match labels length {labels_len}"
                        )

                # Build Arrow table preserving all column names. Every value is passed
                # through Resource.encode_for_transport so columns holding non-primitive
                # objects (e.g. PIL images, numpy pixel arrays) are turned into
                # Arrow-safe primitives first - the exact same rule applied on the
                # prediction path in predict(), keeping both container.py endpoints
                # consistent regardless of data modality.
                schema_fields, arrays_list = [], []
                for col, arr in input_dict.items():
                    encoded = [Resource.encode_for_transport(v) for v in arr.tolist()]
                    pa_arr = pa.array(encoded)
                    schema_fields.append(pa.field(col, pa_arr.type))
                    arrays_list.append(pa_arr)
                for col, arr in labels_dict.items():
                    encoded = [Resource.encode_for_transport(v) for v in arr.tolist()]
                    pa_arr = pa.array(encoded)
                    schema_fields.append(pa.field(col, pa_arr.type))
                    arrays_list.append(pa_arr)

                schema = pa.schema(
                    schema_fields,
                    metadata={
                        b"input_cols": json.dumps(list(input_dict.keys())).encode(),
                        b"label_cols": json.dumps(list(labels_dict.keys())).encode(),
                    },
                )
                table = pa.Table.from_arrays(arrays_list, schema=schema)
                split_path = f"/dev/shm/request-{request_id}-{dataset_type}.arrow"
                with (
                    fsspec.open(f"file://{split_path}", "wb") as sink,
                    pa.RecordBatchFileWriter(sink, table.schema) as writer,
                ):
                    writer.write_table(table)

        host, port = (f"fuzz-model-{getuser()}", 6000)
        timeout = 360 if self._debug else 30
        self._wait_for_port(host, port, timeout=timeout)
        self._wait_for_http_probe(host, port, timeout=timeout)

        logger.debug(
            "register(): POSTing request_id=%s with params=%s", request_id, additional_parameters
        )
        response = requests.post(
            f"http://fuzz-model-{getuser()}:6000/register",
            params=additional_parameters,
        )
        if not response.ok:
            logger.error(
                "register(): container /register returned non-OK status %s for request_id=%s",
                response.status_code,
                request_id,
            )
            raise RuntimeError(self._extract_error(response))

        reply = response.json()
        for dataset_type in ["train_data", "validation_data", "test_data"]:
            split_path = f"/dev/shm/request-{request_id}-{dataset_type}.arrow"
            with contextlib.suppress(FileNotFoundError):
                os.remove(split_path)

        logger.debug("register(): request_id=%s completed successfully.", request_id)
        return reply["metrics"], reply["artifact_path"]

    def tokenize(self, texts, return_offsets_mapping: bool = True):
        """Passes texts through the running container's /tokenize endpoint.

        Args:
            texts (str | list[str]): A single string or a batch of strings to tokenise.
            return_offsets_mapping (bool): Whether to include ``offset_mapping`` in the
                response. Defaults to True.

        Returns:
            dict: Tokeniser output containing at least ``input_ids`` and, when requested,
                ``offset_mapping``.

        Raises:
            RuntimeError: If the container is not running.
            requests.HTTPError: If the tokenise request returns a non-2xx status code.
        """
        self._ensure_container_is_running()
        if isinstance(texts, str):
            texts = [texts]
        resp = requests.post(
            f"http://fuzz-model-{getuser()}:6000/tokenize",
            json={"texts": texts, "return_offsets_mapping": return_offsets_mapping},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_error(response: requests.Response) -> str:
        """Extracts a formatted error string from a failed HTTP response.

        Args:
            response (requests.Response): The failed response object.

        Returns:
            str: Human-readable error message, including the container traceback if present.
        """
        try:
            error_data = response.json()
            traceback_str = error_data.get("traceback", "")
            if traceback_str:
                return (
                    f"\n{'=' * 70}\n"
                    f"ERROR FROM MODEL CONTAINER:\n"
                    f"{'=' * 70}\n"
                    f"{traceback_str}\n"
                    f"{'=' * 70}\n"
                )
            return error_data.get("error", response.text)
        except Exception:
            return response.text
