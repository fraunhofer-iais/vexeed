"""Logging setup, tqdm-aware console output, MLflow log upload and shutdown cleanup."""

import atexit
import logging
import os
import signal
import sys
import tempfile
import threading
import warnings
from typing import Literal

import docker
import mlflow
from colorlog import ColoredFormatter
from docker.errors import APIError, NotFound
from pydantic import ValidationError
from tqdm import TqdmWarning
from tqdm import tqdm as OriginalTqdm

# ------------------------------------------------------------------------
# 1) Progress bar management
# ------------------------------------------------------------------------

# Suppress tqdm's clamping fraction warnings
warnings.filterwarnings("ignore", category=TqdmWarning)

# Global registry of active progress bars
active_progress_bars = []


class ManagedTqdm(OriginalTqdm):
    """A custom tqdm class that automatically registers itself in a global list.

    This helps ensure that we can cleanly close or clear progress bars upon
    normal program exit or signal interruption.
    """

    def __init__(self, *args, **kwargs):
        """Initialises the ManagedTqdm instance and registers it in the global registry.

        Args:
            *args: Positional arguments forwarded to ``tqdm.__init__``.
            **kwargs: Keyword arguments forwarded to ``tqdm.__init__``.
        """
        super().__init__(*args, **kwargs)
        active_progress_bars.append(self)

    def close(self):
        """Closes the progress bar and removes it from the active registry."""
        self.clear()  # Clear from terminal
        if self in active_progress_bars:
            active_progress_bars.remove(self)
        super().close()


# Override `tqdm` in this module scope with `ManagedTqdm`.
tqdm = ManagedTqdm


# ------------------------------------------------------------------------
# 2) Custom log handler for console output (integrated with tqdm)
# ------------------------------------------------------------------------


class TqdmLoggingHandler(logging.Handler):
    """A logging handler that plays nicely with tqdm progress bars.

    Instead of printing logs in-between the bars, it uses ``tqdm.write`` to write
    messages in a way that does not break the progress bar formatting.
    """

    def __init__(self, level=logging.NOTSET):
        """Initialises the TqdmLoggingHandler.

        Args:
            level (int): The logging level threshold for this handler.
                Defaults to ``logging.NOTSET``.
        """
        super().__init__(level)

    def emit(self, record):
        """Emits a log record by writing it via ``tqdm.write``.

        Args:
            record (logging.LogRecord): The log record to emit.
        """
        from tqdm import tqdm  # Delayed import to avoid any startup issues

        try:
            msg = self.format(record)
            tqdm.write(msg)
            self.flush()
        except Exception:
            self.handleError(record)


class ExcludeLoggersFilter(logging.Filter):
    """Filters out log records from specified loggers."""

    def __init__(self, excluded_loggers):
        """Initialises the filter.

        Args:
            excluded_loggers (list[str]): A list of logger names to exclude.
        """
        super().__init__()
        self.excluded_loggers = excluded_loggers

    def filter(self, record):
        """Decides if the specified record is to be logged.

        Args:
            record (logging.LogRecord): The log record to evaluate.

        Returns:
            bool: False if the record is from one of the excluded loggers;
                True otherwise.
        """
        # Exclude any log record whose logger name starts with any of the excluded names.
        return not any(record.name.startswith(logger) for logger in self.excluded_loggers)


# ------------------------------------------------------------------------
# 3) Single-level filter factory
# ------------------------------------------------------------------------


def single_level_filter_factory(level: int):
    """Creates a filter function that only allows log records at the given numeric level.

    Args:
        level (int): The numeric log level (e.g., ``logging.WARNING``).

    Returns:
        callable: A function that returns True if the record level matches exactly
            the given level.
    """

    def filter_func(record: logging.LogRecord) -> bool:
        return record.levelno == level

    return filter_func


# ------------------------------------------------------------------------
# 4) Main logging configuration
# ------------------------------------------------------------------------

_temp_log_dir = None


def configure_logging(
    output_dir: str | None = None,
    console_level: Literal["INFO", "ERROR", "WARNING", "DEBUG"] = "INFO",
    use_different_file_levels: bool = True,
) -> None:
    """Configures logging with colorized console output and optional multi-level file logging.

    Logs are written to a temporary directory and can later be uploaded to MLflow
    using ``upload_logs_to_mlflow()``, after which the temporary directory will be
    deleted.

    Args:
        output_dir (Optional[str]): Directory for log files. If None, a temporary
            directory is created automatically. Defaults to None.
        console_level (Literal["INFO", "ERROR", "WARNING", "DEBUG"]): The log level
            for console output. Defaults to ``"INFO"``.
        use_different_file_levels (bool): If True, separate log files are created for
            DEBUG, WARNING, and ERROR levels. If False, a single debug-level log file
            is used. Defaults to True.
    """

    global _temp_log_dir
    _temp_log_dir = tempfile.TemporaryDirectory()
    output_dir = _temp_log_dir.name

    # Adjust log levels for certain external libraries if desired
    logging.getLogger("httpx").setLevel(logging.DEBUG)
    logging.getLogger("sentence_transformers").setLevel(logging.DEBUG)

    # Colored formatter for console
    colored_formatter = ColoredFormatter(
        "%(log_color)s%(asctime)s - %(levelname)s - %(name)s.%(funcName)s:%(lineno)d - %(message)s%(reset)s",
        datefmt="%Y/%m/%d %H:%M:%S",
        log_colors={
            "DEBUG": "cyan",
            "INFO": "green",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "red,bg_white",
        },
    )

    # Plain formatter for files
    plain_formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s.%(funcName)s:%(lineno)d - %(message)s",
    )

    # Get the root logger and clear old handlers
    root_logger = logging.getLogger()
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    # Set root logger to DEBUG so all messages are collected
    root_logger.setLevel(logging.DEBUG)

    # (1) Console handler
    console_handler = TqdmLoggingHandler()
    console_handler.setLevel(getattr(logging, console_level.upper(), logging.INFO))
    console_handler.setFormatter(colored_formatter)
    # Use the external ExcludeLoggersFilter to remove messages from "httpx" and "sentence_transformers"
    console_handler.addFilter(ExcludeLoggersFilter(["httpx", "sentence_transformers"]))
    root_logger.addHandler(console_handler)

    # If no output_dir is given, only log to console
    if output_dir is None:
        return

    # (2) File handlers
    if use_different_file_levels:
        file_levels = {"DEBUG": "debug.log", "WARNING": "warning.log", "ERROR": "error.log"}
        for level_str, filename in file_levels.items():
            numeric_level = getattr(logging, level_str.upper(), logging.DEBUG)
            file_path = os.path.join(output_dir, filename)
            file_handler = logging.FileHandler(file_path)
            file_handler.setLevel(numeric_level)
            file_handler.setFormatter(plain_formatter)

            # Force single-level filter (so each file only contains its assigned level)
            filter_func = single_level_filter_factory(numeric_level)
            file_handler.addFilter(filter_func)

            root_logger.addHandler(file_handler)
    else:
        # Fallback: single debug-level file if file_levels is not provided
        fallback_log_path = os.path.join(output_dir, "log.log")
        fallback_handler = logging.FileHandler(fallback_log_path)
        fallback_handler.setLevel(logging.DEBUG)
        fallback_handler.setFormatter(plain_formatter)

        # Also apply single-level filter for DEBUG, so only debug messages go here
        filter_func = single_level_filter_factory(logging.DEBUG)
        fallback_handler.addFilter(filter_func)

        root_logger.addHandler(fallback_handler)


def get_temp_log_dir_path() -> str | None:
    """Returns the path of the current temporary log directory, or None.

    Other modules (e.g. ``infrastructure/container.py``) use this to know where
    to write files that should be uploaded to MLflow alongside the host
    process's own ``debug.log``/``warning.log``/``error.log`` files (via
    ``upload_logs_to_mlflow()``), without needing to import/duplicate the
    logging setup itself.

    Returns:
        str | None: The temp log directory path if ``configure_logging()`` has
            already run in this process, otherwise None.
    """
    global _temp_log_dir
    return _temp_log_dir.name if _temp_log_dir is not None else None


def upload_logs_to_mlflow() -> None:
    """Uploads all log files from the temporary directory to MLflow, then cleans up.

    Iterates over all files in the temporary log directory, logs each as an MLflow
    artifact under ``"logs"``, and then removes the temporary directory.
    """
    global _temp_log_dir
    logger = logging.getLogger(__name__)

    if _temp_log_dir is None:
        logger.warning("No temporary log directory found.")
        return

    log_dir = _temp_log_dir.name
    logger.info(f"Uploading logs from temporary directory: {log_dir}")

    for file in os.listdir(log_dir):
        file_path = os.path.join(log_dir, file)
        if os.path.isfile(file_path):
            try:
                mlflow.log_artifact(file_path, artifact_path="logs")
                logger.info(f"Uploaded log file to MLflow: {file_path}")
            except Exception as e:
                logger.error(f"Failed to upload {file_path} to MLflow: {e}")

    logger.info("Cleaning up temporary log directory.")
    _temp_log_dir.cleanup()
    _temp_log_dir = None


logger = logging.getLogger(__name__)


def log_validation_error(exc: ValidationError, config_name: str = "config") -> None:
    """Logs each pydantic validation error with a human-readable fix hint.

    Args:
        exc (ValidationError): The validation error to report.
        config_name (str): Name of the validated config used in the log header.
    """
    RED = "\033[31m"
    RESET = "\033[0m"

    logger.error(
        "%sInvalid %s — %d problem(s) found:%s",
        RED,
        config_name,
        exc.error_count(),
        RESET,
    )
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "(root)"
        etype = err["type"]
        msg = err["msg"]

        if etype == "missing":
            hint = f"Required field '{loc}' is missing. Add it to your config."
        elif etype == "extra_forbidden":
            hint = f"Unknown field '{loc}'. Remove it or check for a typo."
        elif "type" in etype:
            hint = f"Field '{loc}': {msg} (got: {err.get('input')!r})."
        else:
            hint = f"Field '{loc}': {msg}."

        logger.error("%s  • %s%s", RED, hint, RESET)


# ------------------------------------------------------------------------
# 5) Cleanup / resource teardown
# ------------------------------------------------------------------------

USERNAME = os.getenv("USERNAME", "default")
CONTAINER_NAME = f"fuzz-model-{USERNAME}"


def cleanup() -> None:
    """Closes progress bars and stops the managed Docker container.

    Registered with ``atexit`` and called upon normal program termination.
    Attempts to stop the Docker container named ``fuzz-model-<USERNAME>``.
    """
    close_all_progress_bars()
    logger.info(f"stopping container {CONTAINER_NAME}...")
    try:
        client = docker.from_env(version="auto", timeout=60)
        try:
            c = client.containers.get(CONTAINER_NAME)
            c.stop()
        except NotFound:
            pass
    except APIError as e:
        logger.error(f"Error stopping container: {e}")


atexit.register(cleanup)


def signal_handler(sig: int, frame, exit_code: int = 0) -> None:
    """Handles OS signals by closing progress bars and exiting the process.

    Args:
        sig (int): The signal number received.
        frame: The current stack frame at the time the signal was received.
        exit_code (int): Process exit code. Defaults to 0 for clean shutdowns;
            pass a non-zero value (e.g. 1) to signal a failure such as invalid config.
    """
    close_all_progress_bars()
    sys.stdout.write("\n")
    sys.stdout.flush()
    logger.info("Signal received, shutting down...")
    sys.exit(exit_code)


if threading.current_thread() is threading.main_thread():
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
else:
    logger.debug(
        "Skipping SIGINT/SIGTERM handler registration: vexeed.utils.logger was "
        "imported from a non-main thread (signal.signal() only works in the "
        "main thread of the main interpreter)."
    )


def close_all_progress_bars():
    """Closes all active ManagedTqdm progress bars."""
    for bar in active_progress_bars[:]:
        bar.close()
