"""
This module provides helper functions that are used across several tasks.
"""

from __future__ import annotations

import datetime
import hashlib
import logging
import os
import re
import sys
from datetime import timezone
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import IOBase, StringIO
from tempfile import _TemporaryFileWrapper as TempFile
from types import ModuleType
from typing import TYPE_CHECKING

import mlflow
import numpy as np
import pandas as pd
import pyarrow as pa
import yaml

from vexeed.utils.env_reader import config

if TYPE_CHECKING:
    from vexeed.infrastructure.model import Model

logger = logging.getLogger(__name__)


def get_bool(arg: str | bool) -> bool:
    """Returns a boolean value from the input string or boolean.

    Args:
        arg (Union[str, bool]): The input string or boolean to be converted to boolean.

    Returns:
        bool: The boolean value of the input string or boolean.
    """
    if isinstance(arg, bool):
        return arg
    mtc = re.match(r"^(true|false)$", arg.lower())
    assert mtc is not None, "failed to parse boolean value from string"
    return mtc.group(1) == "true"


def insert_env(buffer: str, key: str) -> str:
    """Inserts the value of the referenced environment variable into the buffer.

    Args:
        buffer (str): The string in which the environment variable will be inserted.
        key (str): The key of the environment variable to be inserted.

    Returns:
        str: The modified string with the environment variable inserted.
    """
    rgx = re.compile(r"\$\{" + key + r"\}")
    return rgx.sub(os.environ[key], buffer)


def load_config(path):
    """Reads the given campaign configuration file.

    Args:
        path: The path to the configuration file.

    Returns:
        The configuration read from the file.
    """
    with open(path, "r", encoding="utf-8") as file:
        contents = file.read()
        for env in os.environ:
            try:
                contents = insert_env(contents, env)
            except re.error:
                continue
        buffer = StringIO()
        buffer.write(contents)
        buffer.seek(0)
        config = yaml.safe_load(buffer)
        buffer.close()
        return config


def find_matching(columns, patterns: str | list[str], level=None):
    """Returns all instances from ``columns`` that match ``patterns``.

    Args:
        columns: The list of columns to search in.
        patterns (Union[str, List[str]]): The pattern or list of patterns to match.
        level: The level to match in case of multi-index columns.

    Returns:
        list: The list of matching instances.
    """
    if len(columns) == 0:
        return []
    rng = range(len(columns))
    all_indices = [False for x in rng]
    if isinstance(patterns, str):
        patterns = [patterns]
    for pattern in patterns:
        if isinstance(columns[0], tuple):  # multi-index
            rgx = re.compile(pattern)
            if level is None:
                indices = [bool(rgx.match("/".join(c))) for c in columns]
            else:
                assert level <= len(columns[0]), f'invalid level="{level}" for multi-index'
                indices = [bool(rgx.match(c[level])) for c in columns]
        else:
            assert level is None or level == 0, f'invalid level="{level}" for single-index'
            rgx = re.compile(pattern)
            indices = [bool(rgx.match(c)) for c in columns]
        all_indices = np.logical_or(all_indices, indices)

    if isinstance(columns, list):
        return list(np.array(columns)[all_indices])
    return columns[all_indices]


def replace_matching(columns, patterns):
    """Returns a dictionary of all instances from ``columns`` that match ``patterns``,
    with each matched entry replaced by the given expression.

    Args:
        columns: The list of columns to search in.
        patterns: The patterns to match and replace, as a dict mapping pattern to replacement.

    Returns:
        dict: A dictionary of replaced entries.
    """
    if not columns:
        return {}

    def repl(name, rgx, sub):
        if not bool(rgx.match(name)):
            return None
        return (name, rgx.sub(sub, name))

    spec = []
    for pat in patterns:
        rgx = re.compile(pat)
        spec += filter(None, [repl(c, rgx, patterns[pat]) for c in columns])
    return dict(set(spec))


def get_module(module_path: str) -> ModuleType:
    """Loads the module from the given Python file.

    Args:
        module_path (str): The path to the Python file.

    Returns:
        ModuleType: The loaded module.

    Raises:
        RuntimeError: If a different module with the same name has already been imported.
    """
    module_path = os.path.abspath(module_path)
    module_name, _ = os.path.splitext(os.path.basename(module_path))
    if module_name in sys.modules:
        module = sys.modules[module_name]
        module_hash = getattr(module, "__SHA256SUM__", "")
        if module_hash == get_file_hash(module_path):
            print(f"get_module - module '{module_name}' has already been imported.")
            return module
        msg = "\n".join(
            [
                f"get_module - different module '{module_name}' has already been imported.",
                f"\timported module path: {module.__file__}",
                f"\tpath of module to import: {module_path}",
            ]
        )
        raise RuntimeError(msg)

    module_spec = spec_from_file_location(module_name, module_path)
    module = module_from_spec(module_spec)
    sys.modules[module_name] = module
    module_spec.loader.exec_module(module)
    module.__SHA256SUM__ = get_file_hash(module_path)
    return module


def get_file_hash(file: IOBase | TempFile | str) -> str:
    """Calculates the SHA256 hash sum for a given file.

    Args:
        file (Union[IOBase, TempFile, str]): The file to calculate the hash for.
            Can be a file path string, an open file object, or a temporary file wrapper.

    Returns:
        str: The SHA256 hash sum of the file.

    Raises:
        RuntimeError: If the argument is not a string, IOBase, or TempFile.
    """
    if isinstance(file, str):
        with open(file, "rb") as f:
            return get_file_hash(f)
    if not isinstance(file, IOBase) and not isinstance(file, TempFile):
        raise RuntimeError("get_file_hash - expected string or IOBase argument")
    block_size = 2**24  # 16 MB
    file.seek(0)
    hasher = sha256()
    buf = file.read(block_size)
    while len(buf) > 0:
        hasher.update(buf)
        buf = file.read(block_size)
    return hasher.hexdigest()


def get_seed_from_time() -> int:
    """Returns an integer value derived from the current time to use as a seed.

    Returns:
        int: The seed value derived from the current UTC timestamp.
    """
    return int(datetime.datetime.now(timezone.utc).timestamp() * 10**6)


def is_sha256_hashval(val: str | None) -> bool:
    """Checks if the given value is a SHA256 hash value.

    Args:
        val (Optional[str]): The value to check.

    Returns:
        bool: True if the value is a SHA256 hash value, False otherwise.
    """
    if val is None:
        return False
    return re.match(r"^(sha256:)?[0-9a-f]{64}$", val) is not None


def get_s3_config(
    host: str | None = None,
    port: str | None = None,
    userid: str | None = None,
    password: str | None = None,
    secure: bool | None = None,
) -> dict:
    """Returns an S3 configuration dictionary.

    Falls back to application config values for any parameter that is not explicitly provided.

    Args:
        host (Optional[str]): The S3 host. Defaults to None.
        port (Optional[str]): The S3 port. Defaults to None.
        userid (Optional[str]): The S3 user ID. Defaults to None.
        password (Optional[str]): The S3 password. Defaults to None.
        secure (Optional[bool]): Whether the connection should be secure. Defaults to None.

    Returns:
        dict: The S3 configuration dictionary.

    Raises:
        RuntimeError: If any of ``host``, ``userid``, or ``password`` are missing.
    """
    s3conf = {}
    s3conf["host"] = config.get("S3_HOST") if host is None else host
    s3conf["port"] = config.get("S3_PORT") if port is None else port
    s3conf["userid"] = config.get("S3_USERID") if userid is None else userid
    s3conf["password"] = config.get("S3_PASSWORD") if password is None else password
    s3conf["secure"] = get_bool(config.get("S3_SECURE", True)) if secure is None else secure
    for p in ["host", "userid", "password"]:
        if s3conf[p] is None:
            raise RuntimeError(f"Missing parameter '{p}' for connection to s3 endpoint.")
    s3conf["host"] = s3conf["host"] + ("" if s3conf["port"] is None else f":{s3conf['port']}")
    s3conf.pop("port")
    return s3conf


PATTERNS = {
    "domain": r"\w[\w.-]*(?<=\w)",
    "hash": r"sha256:[0-9a-f]{64}",
    "name": r"\w[-\w]*",
    "prefix": r"\w[\w/-]*(?<!/)",
    "tag": r"\w[\w.-]*",
}


def identifier_to_uuid(identifier: str) -> dict[str, str]:
    """Converts the identifier of an object to a dict containing its components.

    The returned dict contains either ``(domain, name, hash)`` or ``(domain, name, tag)``
    depending on whether the identifier specifies a digest or a tag.

    Args:
        identifier (str): The identifier to convert.

    Returns:
        Dict[str, str]: A dictionary containing the ``domain``, ``name``, and either
            ``hash`` or ``tag``.

    Raises:
        AssertionError: If the identifier does not match the expected format.
        ValueError: If the prefix, domain, or tag extracted from the identifier is invalid.
    """
    rgx = (
        f"^(({PATTERNS['domain']}/)?({PATTERNS['prefix']})/)?({PATTERNS['name']})"
        f"(:{PATTERNS['tag']}|@{PATTERNS['hash']})?$"
    )
    rgx_dom_name = (
        f"^(({PATTERNS['domain']}/)())({PATTERNS['name']})"
        f"(:{PATTERNS['tag']}|@{PATTERNS['hash']})?$"
    )
    mtc = re.match(rgx, identifier)
    if mtc is None:
        mtc = re.match(rgx_dom_name, identifier)
    assert mtc is not None, f"Invalid object name '{identifier}'"
    uuid = {}
    uuid["name"] = mtc.group(4)
    prefix = mtc.group(3) if mtc.group(3) is not None else ""
    if not is_valid_prefix(prefix):
        raise ValueError(f"Invalid path prefix for '{identifier}'")
    uuid["domain"] = config.get("DOMAIN", "localhost")
    if mtc.group(2) is not None:
        dom = mtc.group(2)[:-1]
        if dom == "localhost" or dom.find(".") > 0:
            uuid["domain"] = dom
        else:
            prefix = f"{dom}/{prefix}"
    if not is_valid_domain(uuid["domain"]):
        raise ValueError(f"Invalid domain for '{identifier}'")
    tag_or_hash = mtc.group(5)[1:] if mtc.group(5) is not None else "latest"
    if is_sha256_hashval(tag_or_hash):
        uuid["hash"] = tag_or_hash[7:]
    elif is_valid_tag(tag_or_hash):
        uuid["tag"] = tag_or_hash
    else:
        raise ValueError(f"Invalid tag for '{identifier}'")
    if len(prefix) > 0:
        uuid["name"] = f"{prefix}/{uuid['name']}"
    return uuid


def is_valid_domain(domain: str) -> bool:
    """Checks if the given domain is valid.

    Args:
        domain (str): The domain to check.

    Returns:
        bool: True if the domain is valid, False otherwise.
    """
    if len(domain) > 0:
        if re.match(f"^{PATTERNS['domain']}$", domain) is None or [
            s for s in domain.split(".") if s == ""
        ]:  # the second test rules out multiple consecutive dots
            return False
    return True


def is_valid_prefix(prefix: str) -> bool:
    """Checks if the given prefix is valid.

    Args:
        prefix (str): The prefix to check.

    Returns:
        bool: True if the prefix is valid, False otherwise.
    """
    if len(prefix) > 0:
        if re.match(f"^{PATTERNS['prefix']}$", prefix) is None or [
            s for s in prefix.split("/") if s == ""
        ]:  # the second test rules out multiple consecutive slashes
            return False
    return True


def is_valid_tag(tag: str) -> bool:
    """Checks if the given tag is valid.

    Args:
        tag (str): The tag to check.

    Returns:
        bool: True if the tag is valid, False otherwise.
    """
    return re.match(f"^{PATTERNS['tag']}$", tag) is not None


def set_uuid(
    spec: dict,
    domain: str | None = None,
    prefix: str | None = None,
    hash: str | None = None,
    tag: str | None = None,
):
    """Sets the UUID for the given specification.

    Parses the ``name`` field of ``spec`` to extract and validate domain, prefix, name,
    hash, and tag components, then updates ``spec`` in place.

    Args:
        spec (dict): The specification dictionary to update.
        domain (str | None): The domain to set if not already present in ``spec``.
            Defaults to None.
        prefix (str | None): The prefix to set if not already present in the name.
            Defaults to None.
        hash (str | None): The hash to set if not already present in ``spec``.
            Defaults to None.
        tag (str | None): The tag to set if not already present in ``spec``.
            Defaults to None.
    """
    name = spec["name"]
    rgx = (
        f"^(({PATTERNS['domain']}/)?({PATTERNS['prefix']})/)?"
        f"({PATTERNS['name']})"
        f"(:{PATTERNS['tag']}|@{PATTERNS['hash']})?$"
    )
    mtc = re.match(rgx, name)
    assert mtc is not None, f"Invalid object name '{name}'"

    spec["name"] = mtc.group(4)
    if mtc.group(2) is not None:
        spec["domain"] = mtc.group(2)[:-1]
    elif "domain" not in spec:
        spec["domain"] = domain
    assert is_valid_domain(spec["domain"]), f"Invalid domain for '{name}'"

    prefix = mtc.group(3) if mtc.group(3) is not None else prefix
    assert is_valid_prefix(prefix), f"Invalid path prefix for '{name}'"
    if len(prefix) > 0:
        spec["name"] = f"{prefix}/{spec['name']}"

    if mtc.group(5) is not None:
        val = mtc.group(5)
        if val[0] == "@":
            spec["hash"] = val[8:]
        else:
            spec["tag"] = val[1:]

    if "hash" not in spec and hash is not None:
        spec["hash"] = hash
    if "tag" not in spec and tag is not None:
        spec["tag"] = tag

    if spec.get("hash") is not None:
        assert is_sha256_hashval(spec["hash"]), f"Invalid hash for '{name}'"
    if spec.get("tag") is not None:
        assert is_valid_tag(spec["tag"]), f"Invalid tag for '{name}'"


def uuid(spec: Model.Spec) -> dict:
    """Returns a dictionary containing the name, domain, hash, and tag from the specification.

    Args:
        spec (Union[ModelSpec, RegistrationModelSpec]): The model or registration model
            specification.

    Returns:
        dict: A dictionary containing the ``name``, ``domain``, ``hash``, and ``tag``
            fields that are present in the specification.
    """
    spec_dict = spec.model_dump(exclude_none=True)
    return {n: spec_dict[n] for n in ["name", "domain", "hash", "tag"] if n in spec_dict}


def set_default_uuid(spec: dict):
    """Sets the default UUID for the given specification.

    Calls ``set_uuid`` using values already present in ``spec``, falling back to
    application config defaults for domain and an empty string for prefix.

    Args:
        spec (dict): The specification dictionary to update in place.

    Returns:
        dict: The specification dictionary with the default UUID set.
    """
    set_uuid(
        spec,
        domain=spec.get("domain", config.get("DOMAIN", "localhost")),
        prefix=spec.get("prefix", ""),
        hash=spec.get("hash"),
        tag=spec.get("tag"),
    )
    return spec


def full_name(name: str, domain: str, hash: str):
    """Returns the full name of an object.

    Args:
        name (str): The name of the object.
        domain (str): The domain of the object.
        hash (str): The hash of the object.

    Returns:
        str: The full name of the object in the format ``domain/name@sha256:hash``.
    """
    return f"{domain}/{name}@sha256:{hash}"


def get_spec_hash(spec: dict) -> str:
    """Returns a SHA256 hash of the dictionary.

    Args:
        spec (dict): The dictionary to hash.

    Returns:
        str: The SHA256 hex digest of the dictionary's string representation.
    """
    return hashlib.sha256(str(spec).encode("utf-8")).hexdigest()



def pyfunc_to_pa_table(data: mlflow.pyfunc.PyFuncInput) -> pa.Table:  # type: ignore
    """Converts an ``mlflow.pyfunc.PyFuncInput`` into a ``pyarrow.Table``.

    Supports pandas DataFrame/Series, numpy arrays, dicts, lists, and
    ``pyarrow.Table`` inputs.

    Args:
        data (mlflow.pyfunc.PyFuncInput): The input data to convert. Accepted types are:

            - ``pyarrow.Table``: returned as-is.
            - ``pandas.DataFrame``: converted via ``pa.Table.from_pandas``.
            - ``pandas.Series``: converted to a single-column DataFrame first.
            - ``numpy.ndarray``: 1-D, 2-D, structured, and higher-dimensional arrays

              are each handled appropriately.
            - ``dict``: each key becomes a column.
            - ``list``: lists of dicts, sequences, or scalars are each handled.

    Returns:
        pa.Table: The input data as a PyArrow Table.

    Raises:
        TypeError: If the input type is not supported.
    """
    # Already a pyarrow Table
    if isinstance(data, pa.Table):
        return data

    # Pandas DataFrame / Series
    if pd is not None:
        if isinstance(data, pd.DataFrame):
            return pa.Table.from_pandas(data)
        if isinstance(data, pd.Series):
            return pa.Table.from_pandas(
                data.to_frame(name=data.name or "value"), preserve_index=False
            )

    # NumPy array
    if isinstance(data, np.ndarray):
        if data.dtype.names:  # structured array
            cols = {name: pa.array(data[name]) for name in data.dtype.names}
            return pa.table(cols)
        if data.ndim == 1:
            return pa.table({"value": pa.array(data)})
        if data.ndim == 2:
            cols = {f"c{i}": pa.array(data[:, i]) for i in range(data.shape[1])}
            return pa.table(cols)
        # Higher-dim: store rows as lists
        return pa.table({"value": pa.array([data[i].tolist() for i in range(data.shape[0])])})

    # Dict -> columns
    if isinstance(data, dict):
        # Determine length from the first sequence-like value
        length = None
        for v in data.values():
            if isinstance(v, np.ndarray):
                length = v.shape[0]
                break
            if hasattr(v, "__len__") and not isinstance(v, (str, bytes)):
                length = len(v)
                break
        if length is None:
            length = 1

        cols = {}
        for k, v in data.items():
            if isinstance(v, np.ndarray):
                if v.ndim == 1:
                    cols[k] = pa.array(v)
                elif v.ndim == 2 and v.shape[1] == 1:
                    cols[k] = pa.array(v[:, 0])
                else:
                    cols[k] = pa.array([v[i].tolist() for i in range(v.shape[0])])
            elif hasattr(v, "__len__") and not isinstance(v, (str, bytes)):
                cols[k] = pa.array(v)
            else:
                cols[k] = pa.array([v] * length)
        return pa.table(cols)

    # List
    if isinstance(data, list):
        if not data:
            return pa.table({})
        first = data[0]
        if isinstance(first, dict):
            return pa.Table.from_pylist(data)
        if isinstance(first, (list, tuple, np.ndarray)):
            arr = np.asarray(data)
            if arr.ndim == 1:
                return pa.table({"value": pa.array(arr)})
            if arr.ndim == 2:
                cols = {f"c{i}": pa.array(arr[:, i]) for i in range(arr.shape[1])}
                return pa.table(cols)
        # List of scalars
        return pa.table({"value": pa.array(data)})

    raise TypeError(f"Unsupported input type for pyfunc_to_pa_table: {type(data)}")


###### nlpaug mutation helpers #######
TAG = r"<\s*/?\s*[A-Za-z][A-Za-z0-9:\-]*(?:\s+[A-Za-z_:][A-Za-z0-9_.:\-]*(?:\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s'\">=]+))?)*\s*/?\s*>"
WORD = r"\w+(?:[-'']\w+)*"
PUNCT = r"[^\w\s]"
TOKENIZER_REGEX = rf"{TAG}|{WORD}|{PUNCT}"
STOP_TAG_REGEX = r"^<[^>]+>$"


def custom_tokenizer(s: str):
    """Splits text into HTML tags, words and punctuation tokens."""
    return re.findall(TOKENIZER_REGEX, s)


def custom_reverse_tokenizer(tokens):
    """Joins tokens from ``custom_tokenizer`` back into text with natural spacing."""
    out = []
    for i, t in enumerate(tokens):
        if i > 0:
            prev = tokens[i - 1]
            # keep two tags adjacent (e.g., <br /><br />)
            if (
                prev.endswith(">")
                and t.startswith("<")
                or re.match(r"^[^\w\s]$", t)
                and t not in ["#", "$"]
                or prev in ["(", "[", "{", "$", "#"]
            ):
                pass
            else:
                out.append(" ")
        out.append(t)
    return "".join(out)
