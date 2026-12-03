"""
Command-line argument/sub-command helpers for the ML Fuzzing Tool.

Builds the top-level `ArgumentParser` and exposes two small decorators
(`argument`, `command`) used by `app.py` to declare sub-commands declaratively.
"""

from __future__ import annotations

from argparse import ArgumentParser, RawDescriptionHelpFormatter

__version__ = "0.1.0"

EPILOG = """\
Global options must be given BEFORE the sub-command name, e.g.:
  vexeed --log-level DEBUG fuzzing configs/IMDB_Distilbert.yml

Examples:
  vexeed doctor
  vexeed strategies
  vexeed strategies mutation
  vexeed validate  configs/IMDB_Distilbert.yml
  vexeed parse     configs/IMDB_Distilbert.yml
  vexeed register  configs/IMDB_Distilbert.yml
  vexeed predict   configs/IMDB_Distilbert.yml
  vexeed fuzzing   configs/IMDB_Distilbert.yml -n my_run
  vexeed best-of-n configs/IMDB_Distilbert.yml -n my_run

Run 'vexeed <command> --help' for options specific to that command.
"""

parser = ArgumentParser(
    prog="vexeed",
    description=(
        "vexeed - coverage-guided fuzzing, Best-of-N jailbreaking, "
        "model registration and dataset parsing, all driven by a single YAML config."
    ),
    formatter_class=RawDescriptionHelpFormatter,
    epilog=EPILOG,
)
parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
parser.add_argument(
    "--env-file",
    default=".env",
    metavar="PATH",
    help=(
        "Path to the .env file with secrets/settings (API_KEY, USERNAME, "
        "MLFLOW_HOST, ...). Defaults to '.env' in the current directory. "
        "Useful when running the same config against different environments."
    ),
)
parser.add_argument(
    "--log-level",
    default=None,
    choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    help=(
        "Override the console log level for every campaign in this run. "
        "If omitted, each campaign uses its own 'logging.console_level' from the YAML."
    ),
)
parser.add_argument(
    "--mlflow-uri",
    default=None,
    metavar="URI",
    help=(
        "Override the MLflow tracking URI for this run (e.g. http://localhost:5000), "
        "instead of deriving it from MLFLOW_HOST/MLFLOW_PORT in the env file."
    ),
)

subparsers = parser.add_subparsers(
    dest="command",
    title="commands",
    metavar="<command>",
)


def argument(*name_or_flags, **kwargs):
    """Wraps arguments for subcommand parsers.

    Args:
        *name_or_flags: Flag strings (e.g. '-f', '--foo') or a positional name.
        **kwargs: Keyword arguments passed directly to `add_argument`.

    Returns:
        tuple: (list of name/flag strings, dict of keyword arguments).
    """
    return ([*name_or_flags], kwargs)


def command(args=None, parent=subparsers, *, aliases=None, epilog=None, name=None):
    """Decorator that registers the decorated function as a CLI sub-command.

    Args:
        args: List of `argument(...)` tuples defining this command's options.
        parent: The subparsers object to attach the command to.
        aliases: Optional list of alternative names for this command (useful
            to keep backward-compatible command names when renaming).
        epilog: Optional multi-line usage examples shown in `--help`.
        name: Optional explicit command name. Defaults to the function name
            with underscores replaced by hyphens (e.g. `best_of_n` -> `best-of-n`).

    Returns:
        Callable: A decorator that registers the function and returns it unchanged.
    """
    args = args or []
    aliases = aliases or []

    def decorator(func):
        doc = (func.__doc__ or "").strip()
        cmd_name = name or func.__name__.replace("_", "-")
        subparser = parent.add_parser(
            cmd_name,
            aliases=aliases,
            description=doc,
            help=doc,
            formatter_class=RawDescriptionHelpFormatter,
            epilog=epilog,
        )
        for flags, kwargs in args:
            subparser.add_argument(*flags, **kwargs)
        subparser.set_defaults(func=func)
        return func

    return decorator
