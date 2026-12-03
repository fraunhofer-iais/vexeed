"""CLI entrypoint dispatching vexeed sub-commands to their campaigns."""

from __future__ import annotations

import argparse
import cProfile
import logging
import os
import signal
import sys
from typing import Any, TypeVar

import yaml
from dotenv import dotenv_values
from pydantic import ValidationError

from vexeed.utils.strict_model import StrictSpec


# ---------------------------------------------------------------------------
# Bootstrap: resolve --env-file *before* any other project import touches
# os.environ, so a custom env file (e.g. staging vs. production) is honoured
# everywhere downstream (utils.env_reader, GenAIClient, MLflow, ...).
# This is cheap (just reads a text file) - safe to always run.
# ---------------------------------------------------------------------------
def _bootstrap_env_file() -> str:
    """Parses only ``--env-file`` from argv, ignoring every other argument."""
    boot = argparse.ArgumentParser(add_help=False)
    boot.add_argument("--env-file", default=".env")
    known, _ = boot.parse_known_args()
    return known.env_file


_env_file = _bootstrap_env_file()
_env_values = dotenv_values(_env_file)
# Real environment variables always win over the file (same as before).
os.environ.update({k: v for k, v in _env_values.items() if k not in os.environ and v is not None})

config: dict = {
    **_env_values,
    **os.environ,
}

# NOTE: `discovery.discover_all()` and every `campaigns.*` import are done
# lazily, inside the command functions that actually need them (not here at
# module import time). They pull in the full ML stack (torch, transformers,
# sentence-transformers, spacy, umap-learn, opentsne, mlflow, docker, ...),
# which would otherwise make even `vexeed --help` slow, since it would run
# before argparse had a chance to handle --help/--version and exit.
#
# No manual caching is needed for this: Python's own `sys.modules` cache
# already makes a second `from campaigns.fuzzing import ModelFuzzing` free,
# and `discovery.discover_all()` has its own internal one-shot guard.

from vexeed.cli import argument, command, parser  # noqa: E402  (cli.py itself is lightweight)

logger = logging.getLogger(__name__)

SpecT = TypeVar("SpecT", bound=StrictSpec)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _expand_env_vars(obj: Any) -> Any:
    """Recursively expand ${VAR} and $VAR references in all string values."""
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    elif isinstance(obj, dict):
        return {k: _expand_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_expand_env_vars(i) for i in obj]
    return obj


def _load_spec(path: str) -> dict:
    """Load a YAML configuration file and expand environment variables."""
    if not os.path.isfile(path):
        print(f"Config file not found: {path}")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return _expand_env_vars(raw)  # type: ignore[return-value]


def _extract_configs(raw: dict, key: str) -> list[dict]:
    """Extract a campaign section from the YAML and always return a list of dicts."""
    section = raw.get(key)

    if section is None:
        return [raw] if isinstance(raw, dict) else raw

    if isinstance(section, list):
        return section

    return [section]


def _build_spec(spec_cls: type[SpecT], campaign_cfg: dict, config_name: str) -> SpecT:
    """Build a campaign Spec, logging a clean error and exiting on validation failure."""
    from vexeed.utils.logger import log_validation_error, signal_handler

    try:
        return spec_cls(**campaign_cfg)
    except ValidationError as e:
        log_validation_error(e, config_name)
        signal_handler(signal.SIGTERM, None, exit_code=1)  # graceful teardown + exit
        raise  # unreachable; satisfies type checker that this path never returns None


def _apply_log_level_override(campaign_cfg: dict, args: argparse.Namespace) -> None:
    """Applies the global ``--log-level`` override to a single campaign config, in place."""
    if getattr(args, "log_level", None):
        campaign_cfg.setdefault("logging", {})
        campaign_cfg["logging"]["console_level"] = args.log_level


def _discover() -> None:
    """Runs strategy discovery (idempotent - discover_all() no-ops on repeat calls)."""
    from vexeed.discovery import discover_all

    discover_all()


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------


@command(
    [
        argument("path", help="Path of the YAML configuration for the campaign."),
        argument("-m", "--message", help="Commit message."),
    ],
    epilog="Examples:\n  vexeed parse configs/IMDB_Distilbert.yml\n",
)
def parse(args) -> None:
    """Parse and register datasets defined in the campaign configuration."""
    _discover()
    from vexeed.campaigns.parsing import DataParsing

    raw = _load_spec(args.path)
    configs = _extract_configs(raw, "parsing")

    for campaign_cfg in configs:
        _apply_log_level_override(campaign_cfg, args)
        spec = _build_spec(DataParsing.Spec, campaign_cfg, "parsing config")
        campaign = DataParsing(spec)
        campaign.run()


@command(
    [
        argument("path", help="Path of the YAML configuration for the campaign."),
        argument(
            "-d",
            "--debug",
            default=False,
            action="store_true",
            help="Debug the task running inside the model container.",
        ),
    ],
    epilog="Examples:\n  vexeed register configs/IMDB_Distilbert.yml\n",
)
def register(args) -> None:
    """Register one or more models as defined in the campaign configuration."""
    _discover()
    from vexeed.campaigns.registration import ModelRegistration

    raw = _load_spec(args.path)
    configs = _extract_configs(raw, "registration")

    for campaign_cfg in configs:
        _apply_log_level_override(campaign_cfg, args)
        spec = _build_spec(ModelRegistration.Spec, campaign_cfg, "registration config")
        campaign = ModelRegistration(spec)
        campaign.run(debug=args.debug)


@command(
    [
        argument("path", help="Path of the YAML configuration for the campaign."),
        argument(
            "-d",
            "--debug",
            default=False,
            action="store_true",
            help="Debug the task running inside the model container.",
        ),
    ],
    epilog="Examples:\n  vexeed predict configs/IMDB_Distilbert.yml\n",
)
def predict(args) -> None:
    """Run inference and collect model predictions."""
    _discover()
    from vexeed.campaigns.prediction import ModelPrediction

    raw = _load_spec(args.path)
    configs = _extract_configs(raw, "prediction")

    for campaign_cfg in configs:
        _apply_log_level_override(campaign_cfg, args)
        spec = _build_spec(ModelPrediction.Spec, campaign_cfg, "prediction config")
        campaign = ModelPrediction(spec)
        campaign.run(debug=args.debug)


@command(
    [
        argument("path", help="Path of the YAML configuration for the campaign."),
        argument(
            "-d",
            "--debug",
            default=False,
            action="store_true",
            help="Debug the task running inside the model container.",
        ),
        argument(
            "-n",
            "--names",
            default=None,
            nargs="+",
            type=str,
            help="Run names displayed for each fuzzing campaign.",
        ),
    ],
    epilog="Examples:\n  vexeed fuzzing configs/IMDB_Distilbert.yml -n my_run\n",
)
def fuzzing(args) -> None:
    """Execute fuzzing campaigns against the configured models."""
    _discover()
    from vexeed.campaigns.fuzzing import ModelFuzzing

    raw = _load_spec(args.path)
    configs = _extract_configs(raw, "fuzzing")

    for idx, campaign_cfg in enumerate(configs):
        if args.names and idx < len(args.names):
            campaign_cfg["run_name"] = args.names[idx]
        _apply_log_level_override(campaign_cfg, args)
        spec = _build_spec(ModelFuzzing.Spec, campaign_cfg, "fuzzing config")
        campaign = ModelFuzzing(spec)

        profile = cProfile.Profile() if spec.profile_code else None
        if profile is not None:
            profile.enable()

        campaign.run(debug=args.debug, profile=profile)


@command(
    [
        argument("path", help="Path of the YAML configuration for the campaign."),
        argument(
            "-d",
            "--debug",
            default=False,
            action="store_true",
            help="Debug the task running inside the model container.",
        ),
        argument(
            "-n",
            "--names",
            default=None,
            nargs="+",
            type=str,
            help="Run names displayed for each Best-of-N campaign.",
        ),
    ],
    aliases=["best_of_n"],
    epilog="Examples:\n  vexeed best-of-n configs/IMDB_Distilbert.yml -n my_run\n",
)
def best_of_n(args) -> None:
    """Apply the Best-of-N jailbreaking strategy against the configured models."""
    _discover()
    from vexeed.campaigns.best_of_n import ModelBestOfNJailbreaking

    raw = _load_spec(args.path)
    configs = _extract_configs(raw, "bestOfN")

    for idx, campaign_cfg in enumerate(configs):
        if args.names and idx < len(args.names):
            campaign_cfg["run_name"] = args.names[idx]
        _apply_log_level_override(campaign_cfg, args)
        spec = _build_spec(ModelBestOfNJailbreaking.Spec, campaign_cfg, "bestOfN config")
        campaign = ModelBestOfNJailbreaking(spec)

        profile = cProfile.Profile() if spec.profile_code else None
        if profile is not None:
            profile.enable()

        campaign.run(debug=args.debug, profile=profile)


@command(
    [argument("path", help="Path of the YAML configuration file to validate.")],
    epilog="Examples:\n  vexeed validate configs/IMDB_Distilbert.yml\n",
)
def validate(args) -> None:
    """Validate a campaign YAML file without running anything (no Docker/MLflow needed)."""
    _discover()
    from vexeed.campaigns.best_of_n import ModelBestOfNJailbreaking
    from vexeed.campaigns.fuzzing import ModelFuzzing
    from vexeed.campaigns.parsing import DataParsing
    from vexeed.campaigns.prediction import ModelPrediction
    from vexeed.campaigns.registration import ModelRegistration

    spec_by_section = {
        "prediction": ModelPrediction.Spec,
        "bestOfN": ModelBestOfNJailbreaking.Spec,
        "fuzzing": ModelFuzzing.Spec,
        "registration": ModelRegistration.Spec,
        "parsing": DataParsing.Spec,
    }

    raw = _load_spec(args.path)
    if not isinstance(raw, dict):
        print("Top-level YAML content must be a mapping of campaign sections.")
        sys.exit(1)

    sections = [s for s in spec_by_section if s in raw]
    if not sections:
        print(f"No known campaign section found in '{args.path}'.")
        print(f"Expected one or more of: {', '.join(spec_by_section)}")
        sys.exit(1)

    any_error = False
    for section in sections:
        spec_cls = spec_by_section[section]
        for idx, campaign_cfg in enumerate(_extract_configs(raw, section)):
            label = f"{section}[{idx}]"
            try:
                spec_cls(**campaign_cfg)
                print(f"  [ OK ]  {label}")
            except ValidationError as e:
                any_error = True
                print(f"  [FAIL]  {label}")
                for err in e.errors():
                    loc = ".".join(str(p) for p in err["loc"])
                    print(f"           {loc}: {err['msg']}")

    print()
    print("All sections valid." if not any_error else "Validation failed - see above.")
    sys.exit(1 if any_error else 0)


@command(
    [
        argument(
            "registry_name",
            nargs="?",
            default=None,
            help=(
                "Only list this registry (e.g. mutation, oracle, coverage, "
                "fitness, termination, seed_selection)."
            ),
        ),
    ],
    epilog="Examples:\n  vexeed strategies\n  vexeed strategies mutation\n",
)
def strategies(args) -> None:
    """List every strategy key available for use in YAML configs."""
    _discover()
    import vexeed.registry as _registry

    targets = list(_registry._ALL)
    if args.registry_name:
        targets = [r for r in targets if r.name == args.registry_name]
        if not targets:
            available = ", ".join(sorted(r.name for r in _registry._ALL))
            print(f"Unknown registry '{args.registry_name}'. Available: {available}")
            sys.exit(1)

    for r in targets:
        print(f"\n{r.name}  (discriminator: '{r.discriminator}')")
        for key in r.keys():
            print(f"  - {key}")


@command(epilog="Examples:\n  vexeed doctor\n")
def doctor(args) -> None:
    """Check that the local environment (.env, Docker, MLflow) is ready to run campaigns."""
    print(f"Checking environment (env file: {_env_file})...\n")

    checks: list[tuple[str, bool, bool]] = []  # (label, ok, required)

    for var in ["USERNAME"]:
        checks.append((f"env var {var}", bool(config.get(var)), True))
    for var in ["API_KEY", "SEED", "MLFLOW_HOST", "MLFLOW_PORT", "DOMAIN", "DEFAULT_DOMAIN"]:
        checks.append((f"env var {var}", bool(config.get(var)), False))

    try:
        import docker

        docker.from_env(timeout=5).ping()
        checks.append(("Docker daemon reachable", True, True))
    except Exception as exc:
        checks.append((f"Docker daemon reachable ({exc})", False, True))

    try:
        import mlflow

        checks.append((f"MLflow tracking URI ({mlflow.get_tracking_uri()})", True, False))
    except Exception as exc:
        checks.append((f"MLflow tracking URI ({exc})", False, False))

    width = max(len(label) for label, _, _ in checks)
    hard_failure = False
    for label, ok, required in checks:
        status = "OK" if ok else ("MISSING" if required else "SKIPPED")
        if not ok and required:
            hard_failure = True
        print(f"  [{status:^8}] {label:<{width}}")

    print()
    if hard_failure:
        print("Environment is missing required settings. Fix these before running campaigns.")
        sys.exit(1)
    print("Environment looks good.")


@command(epilog="Examples:\n  vexeed schema\n")
def schema(args) -> None:
    """Generate the JSON Schema used for editor-side YAML validation/autocomplete."""
    _discover()
    from vexeed.schema_export import export_schema

    export_schema()
    print("Schema written to schema/vexeed-config.schema.json")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def app() -> None:
    """Parses CLI arguments and dispatches to the appropriate sub-command handler."""
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if getattr(args, "mlflow_uri", None):
        import mlflow

        mlflow.set_tracking_uri(args.mlflow_uri)

    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(130)
    except SystemExit:
        raise
    except Exception:
        logger.debug("'%s' failed", args.command, exc_info=True)
        print(
            f"\n'{args.command}' failed. See the log above (or the MLflow run's "
            f"'error.log' artifact) for full details."
        )
        sys.exit(1)


if __name__ == "__main__":
    app()
