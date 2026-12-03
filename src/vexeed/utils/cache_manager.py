"""Disk-backed bundle cache with automatic format detection and quota management.

This module provides a lightweight, file-system-based caching layer for
arbitrary Python objects. It is designed for data-science pipelines where
intermediate results (DataFrames, NumPy arrays, JSON-safe structures, or
arbitrary pickled objects) need to be persisted, validated, and evicted
automatically.

### Key Concepts

| Concept         | Description                                                               |
|-----------------|---------------------------------------------------------------------------|
| **Bundle**      | A single cached item: a payload file + `meta.json` + `stats.json`.       |
| **Namespace**   | A logical subdirectory that groups related bundles under the root.        |
| **CacheKey**    | An immutable `(namespace, key)` pair; `key` is typically a SHA-256 hash. |
| **Quota**       | Maximum number of bundles allowed per namespace before pruning kicks in.  |
| **Pinned bundle** | A bundle marked as immune to pruning.                                   |

### Format Auto-Detection

Payloads are serialized using the first matching rule:


1. `pandas.DataFrame` → **Parquet** (via PyArrow, index preserved)
2. `np.ndarray` / list-of-arrays / `dict[str, ndarray]` → **NPZ**

3. JSON-safe primitives / lists / dicts → **JSON**
4. Everything else → **Pickle**

A preferred format can be requested via `CacheManager.save(prefer=...)`.

### Bundle Layout

```text
root_dir/
└── namespace/
    └── key/
        ├── meta.json    # metadata dict used for validity checks
        ├── data.<fmt>   # serialized payload (parquet | npz | json | pkl)
        └── stats.json   # access_count, last_access, created_at, pinned
```

### Quick Start

```python
from cache_manager import CacheManager, CacheKey

cm = CacheManager(root_dir=".cache", default_quota=50)

meta = {"dataset": "sales", "version": 3}
key  = cm.make_key("dataframes", meta)

if not cm.is_valid(key, meta):
    df = expensive_computation()
    cm.save(key, df, meta)

df = cm.load(key, meta)
```
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CacheKey:
    """A typed key representation for bundles stored in the cache.

    Attributes:
        namespace: Logical subfolder under the root directory to group bundles.
        key: Stable identifier (typically a sha256 hex string) of the bundle.
    """

    namespace: str
    key: str

    def subpath(self) -> str:
        """Builds the namespace/key relative subpath.

        Returns:
            Subpath that identifies the bundle directory under the cache root.
        """
        return os.path.join(self.namespace, self.key)


def _json_hash(obj: dict[str, Any]) -> str:
    """Computes a stable SHA256 hash for a dict using a canonical JSON form.

    Args:
        obj: Dictionary to hash.

    Returns:
        Hex-encoded SHA256 hash string.
    """
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class CacheManager:
    """Centralized cache manager with auto-detection of data formats.

    Automatically selects the most suitable on-disk format:


      - parquet for pandas.DataFrame (uses pyarrow)
      - npz for numpy arrays or collections of arrays


      - json for JSON-safe primitive containers
      - pkl as universal fallback

    Bundle layout: root_dir/namespace/key/{meta.json, data.<fmt>}


      - meta.json: exact metadata used for validity checks (must match expected_meta)
      - data.<fmt>: serialized payload chosen by auto-detection

    """

    # Search order for loading (first match wins)
    _FORMAT_ORDER = ["parquet", "npz", "json", "pkl"]

    def __init__(self, root_dir: str, default_quota: int | None = 10) -> None:
        """Initializes the cache manager.

        Args:
            root_dir: Root directory for all cached bundles.
            default_quota: Optional global max bundles per namespace; if set, pruning
                is triggered after each save to keep at most this many bundles.
        """
        self.root_dir = os.path.abspath(root_dir)
        os.makedirs(self.root_dir, exist_ok=True)

        # Quota configuration
        self._default_quota: int | None = default_quota
        self._namespace_quota: dict[str, int] = {}

    @staticmethod
    def hash_dict(d: dict[str, Any]) -> str:
        """Computes a stable hash for a dict via canonical JSON.

        Args:
            d: The dictionary to hash.

        Returns:
            Hex-encoded SHA256 hash string.
        """
        return _json_hash(d)

    # ---------------- Paths & existence ----------------
    def _bundle_dir(self, key: CacheKey) -> str:
        """Builds the directory path of a bundle."""
        return os.path.join(self.root_dir, key.subpath())

    def _meta_path(self, key: CacheKey) -> str:
        """Builds the path for the bundle's meta.json."""
        return os.path.join(self._bundle_dir(key), "meta.json")

    def _data_path(self, key: CacheKey, fmt: str) -> str:
        """Builds the path for the payload file using fmt as the extension."""
        assert fmt in self._FORMAT_ORDER, f"Unsupported format: {fmt}"
        return os.path.join(self._bundle_dir(key), f"data.{fmt}")

    def _stats_path(self, key: CacheKey) -> str:
        """Builds the path for the usage statistics file."""
        return os.path.join(self._bundle_dir(key), "stats.json")

    def _find_existing(self, key: CacheKey) -> tuple[str, str] | None:
        """Returns ``(fmt, path)`` of the first existing payload file, or None."""
        for fmt in self._FORMAT_ORDER:
            path = self._data_path(key, fmt)
            if os.path.exists(path):
                return fmt, path
        return None

    def exists(self, key: CacheKey) -> bool:
        """Checks whether a bundle exists.

        Args:
            key: Cache key for the bundle.

        Returns:
            True if both meta.json and a payload file exist, otherwise False.
        """
        return os.path.exists(self._meta_path(key)) and self._find_existing(key) is not None

    def is_valid(self, key: CacheKey, expected_meta: dict[str, Any]) -> bool:
        """Checks if a bundle exists and its meta is an exact match.

        Args:
            key: Cache key for the bundle.
            expected_meta: Metadata dict that must match the stored meta.json exactly.

        Returns:
            True if the bundle exists and the metadata matches, otherwise False.
        """
        if not self.exists(key):
            return False
        with open(self._meta_path(key), "r", encoding="utf-8") as f:
            saved_meta = json.load(f)
        return saved_meta == expected_meta

    # ---------------- Save/Load (auto-detect) ----------------
    def load(self, key: CacheKey, expected_meta: dict[str, Any]) -> Any | None:
        """Loads a cached payload if metadata matches; otherwise returns None.

        Args:
            key: Cache key for the bundle.
            expected_meta: Metadata dict that must match the stored meta.json exactly.

        Returns:
            Deserialized payload object or None if not valid or missing.
        """
        if not self.is_valid(key, expected_meta):
            return None
        found = self._find_existing(key)
        if found is None:
            return None
        fmt, path = found
        obj = self._read(path, fmt)

        # Record successful access for usage-based pruning
        self._record_access(key)
        return obj

    def save(
        self, key: CacheKey, data: Any, meta: dict[str, Any], prefer: str | None = None
    ) -> None:
        """Saves a bundle using the best on-disk format for the payload.

        Format selection:


        - If 'prefer' is provided, the method tries to use that format when compatible:
            * 'parquet' requires a pandas.DataFrame.


            * 'npz' requires a NumPy-array payload: np.ndarray, list/tuple of ndarrays,

            or dict[str, np.ndarray].


            * 'json' requires a JSON-safe structure (primitives, lists/tuples, dicts with

            string keys).


            * 'pkl' is always allowed.
        - Otherwise, automatic detection applies (first match wins):

            1) pandas.DataFrame -> 'parquet' (pyarrow), index preserved.
            2) NumPy-array payload -> 'npz' (np.savez).
            3) JSON-safe structure -> 'json' (json.dump with sort_keys=True).
            4) Fallback -> 'pkl' (pickle.dump).

        Storage layout:


        - Writes the bundle to root_dir/namespace/key/
            * meta.json: the provided 'meta' dict (used for validity checks).


            * data.<fmt>: the serialized payload using the chosen format.
        - Any existing payload files for other formats in the same bundle directory

            are removed to avoid ambiguity.

        Args:
            key: Cache key for the bundle.
            data: Payload object to cache.
            meta: Metadata dict saved as meta.json; used for validity checks.
            prefer: Optional format to force ('parquet'|'npz'|'json'|'pkl') if compatible.

        Returns:
            None
        """
        fmt = self._detect_format(data, prefer)
        bdir = self._bundle_dir(key)
        os.makedirs(bdir, exist_ok=True)

        with open(self._meta_path(key), "w", encoding="utf-8") as f:
            json.dump(meta, f, sort_keys=True)

        # Remove other payloads to avoid ambiguity
        for fm in self._FORMAT_ORDER:
            p = self._data_path(key, fm)
            if os.path.exists(p):
                os.remove(p)

        self._write(self._data_path(key, fmt), fmt, data)

        # Initialize usage stats for new bundle (treat new bundle as recently accessed)
        self._init_stats(key)

        # Enforce per-namespace quota (usage-based pruning)
        quota = self.get_quota(key.namespace)
        if quota is not None:
            self.prune_namespace(key.namespace, quota, protect_keys={key.key})

    def invalidate(self, key: CacheKey) -> None:
        """Removes a bundle directory and its contents.

        Args:
            key: Cache key for the bundle.

        Returns:
            None
        """
        bdir = self._bundle_dir(key)
        if os.path.isdir(bdir):
            shutil.rmtree(bdir)

    def make_key(self, namespace: str, meta: dict[str, Any]) -> CacheKey:
        """Creates a cache key using a stable hash of the provided meta.

        Args:
            namespace: Logical group for the bundle under the root directory.
            meta: Metadata dict that uniquely identifies the bundle content.

        Returns:
            CacheKey whose key is a stable hash of the meta dict.
        """
        key = self.hash_dict(meta)
        return CacheKey(namespace=namespace, key=key)

    # ---------------- Quotas & pinning ----------------
    def set_quota(self, namespace: str, limit: int) -> None:
        """Sets a per-namespace quota (maximum number of bundles kept).

        Args:
            namespace: Namespace to apply the quota to.
            limit: Maximum number of bundles to keep (unpinned bundles are pruned first).
        """
        self._namespace_quota[namespace] = int(limit)

    def get_quota(self, namespace: str) -> int | None:
        """Gets the quota for a namespace; falls back to default_quota if configured.

        Args:
            namespace: Namespace to query.

        Returns:
            Integer limit or None if no quota applies.
        """
        return self._namespace_quota.get(namespace, self._default_quota)

    def pin(self, key: CacheKey, pinned: bool = True) -> None:
        """Marks or unmarks a bundle as pinned (excluded from pruning).

        Args:
            key: Cache key for the bundle to (un)pin.
            pinned: True to pin; False to unpin.
        """
        stats = self._read_stats(key)
        if not isinstance(pinned, bool):
            raise ValueError("Pinned flag must be a boolean.")
        stats["pinned"] = pinned
        self._write_stats(key, stats)

    # ---------------- Usage stats ----------------
    @staticmethod
    def _now_iso() -> str:
        """Returns current UTC time in ISO-8601 with microsecond precision."""
        return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")

    @staticmethod
    def _iso_to_epoch(ts: str) -> float:
        """Converts an ISO-8601 UTC string (with 'Z' or offset) to epoch seconds."""
        if not isinstance(ts, str):
            raise ValueError("Timestamp must be an ISO-8601 string.")
        s = ts.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            return datetime.fromisoformat(s).timestamp()
        except Exception as e:
            raise ValueError(f"Invalid ISO-8601 timestamp: {ts}") from e

    def _read_stats(self, key: CacheKey) -> dict[str, Any]:
        """Reads stats.json; raises if missing or invalid."""
        path = self._stats_path(key)
        if not os.path.exists(path):
            raise FileNotFoundError(f"stats.json not found for bundle: {key.subpath()}")

        with open(path, "r", encoding="utf-8") as f:
            stats = json.load(f)

        required = ["access_count", "last_access", "created_at", "pinned"]
        for k in required:
            if k not in stats:
                raise KeyError(f"Missing '{k}' in stats.json for bundle: {key.subpath()}")

        if not isinstance(stats["access_count"], int):
            raise ValueError(
                f"'access_count' must be int in stats.json for bundle: {key.subpath()}"
            )
        if not isinstance(stats["last_access"], str):
            raise ValueError(
                f"'last_access' must be ISO-8601 string in stats.json for bundle: {key.subpath()}"
            )
        if not isinstance(stats["created_at"], str):
            raise ValueError(
                f"'created_at' must be ISO-8601 string in stats.json for bundle: {key.subpath()}"
            )
        if not isinstance(stats["pinned"], bool):
            raise ValueError(f"'pinned' must be bool in stats.json for bundle: {key.subpath()}")

        # Validate timestamps parse
        _ = self._iso_to_epoch(stats["created_at"])
        _ = self._iso_to_epoch(stats["last_access"])
        return stats

    def _write_stats(self, key: CacheKey, stats: dict[str, Any]) -> None:
        """Writes stats.json for a bundle."""
        with open(self._stats_path(key), "w", encoding="utf-8") as f:
            json.dump(stats, f, sort_keys=True)

    def _init_stats(self, key: CacheKey) -> None:
        """Ensures stats.json exists for a bundle."""
        path = self._stats_path(key)
        if not os.path.exists(path):
            # Initialize last_access to created_at to prevent brand-new bundles
            # from being considered "oldest" when pruning immediately after save.
            now_iso = self._now_iso()
            self._write_stats(
                key,
                {
                    "access_count": 1,
                    "last_access": now_iso,
                    "created_at": now_iso,
                    "pinned": False,
                },
            )

    def _record_access(self, key: CacheKey) -> None:
        """Increments access_count and updates last_access."""
        if not os.path.exists(self._stats_path(key)):
            self._init_stats(key)
        stats = self._read_stats(key)
        stats["access_count"] = stats["access_count"] + 1
        stats["last_access"] = self._now_iso()
        self._write_stats(key, stats)

    # ---------------- Enumeration & pruning ----------------
    def _list_bundles_with_stats(self, namespace: str) -> list[tuple[CacheKey, dict[str, Any]]]:
        """Enumerates valid bundles in a namespace with their usage stats."""
        ns_dir = os.path.join(self.root_dir, namespace)
        if not os.path.isdir(ns_dir):
            return []
        bundles: list[tuple[CacheKey, dict[str, Any]]] = []
        for key_dir in os.listdir(ns_dir):
            bdir = os.path.join(ns_dir, key_dir)
            if not os.path.isdir(bdir):
                continue
            key = CacheKey(namespace=namespace, key=key_dir)
            if not self.exists(key):
                continue
            stats = self._read_stats(key)
            bundles.append((key, stats))
        return bundles

    def prune_namespace(
        self, namespace: str, limit: int, protect_keys: set[str] | None = None
    ) -> int:
        """Removes least-used bundles until namespace is within limit.

        Keeps pinned bundles; among unpinned, deletes those with oldest last_access.
        Ties are resolved by lowest access_count and then oldest created_at.

        Args:
            namespace: Namespace to prune.
            limit: Maximum number of bundles to keep (pinned bundles excluded from deletion).
            protect_keys: Bundle keys treated as pinned for this call.

        Returns:
            Number of deleted bundles.
        """
        limit = int(limit)
        protect_keys = protect_keys or set()
        pairs = self._list_bundles_with_stats(namespace)
        total = len(pairs)
        if total <= limit:
            return 0

        pinned = [(k, s) for (k, s) in pairs if s.get("pinned", False) or k.key in protect_keys]
        unpinned = [
            (k, s) for (k, s) in pairs if not s.get("pinned", False) and k.key not in protect_keys
        ]

        room_for_unpinned = max(0, limit - len(pinned))
        # We may have to delete all unpinned if pins exceed quota
        n_delete = max(0, len(unpinned) - room_for_unpinned)

        def sort_key(item):
            _, st = item
            acc = int(st.get("access_count", 0))
            last_epoch = self._iso_to_epoch(st["last_access"])
            created_epoch = self._iso_to_epoch(st["created_at"])
            return (last_epoch, acc, created_epoch)

        unpinned_sorted = sorted(unpinned, key=sort_key)
        to_delete = unpinned_sorted[:n_delete]

        deleted = 0
        for k, _ in to_delete:
            self.invalidate(k)
            deleted += 1
        return deleted

    # ---------------- Format detection ----------------
    def _is_jsonable(self, x: Any) -> bool:
        """Checks whether ``x`` consists only of JSON-safe primitives, lists and dicts."""
        if isinstance(x, (str, int, float, bool, type(None))):
            return True
        if isinstance(x, (list, tuple)):
            return all(self._is_jsonable(v) for v in x)
        if isinstance(x, dict):
            return all(isinstance(k, str) and self._is_jsonable(v) for k, v in x.items())
        return False

    def _is_npz_payload(self, data: Any) -> bool:
        """Checks whether ``data`` is an array, a sequence of arrays or a dict of arrays."""
        if isinstance(data, np.ndarray):
            return True
        # checks if data is a list or tuple of np.arrays
        if isinstance(data, (list, tuple)) and all(isinstance(a, np.ndarray) for a in data):
            return True
        if isinstance(data, dict) and all(
            isinstance(k, str) and isinstance(v, np.ndarray) for k, v in data.items()
        ):
            return True
        return False

    def _detect_format(self, data: Any, prefer: str | None) -> str:
        """Picks the storage format, honouring ``prefer`` if compatible with ``data``."""
        if prefer == "parquet" and isinstance(data, pd.DataFrame):
            return "parquet"
        if prefer == "npz" and self._is_npz_payload(data):
            return "npz"
        if prefer == "json" and self._is_jsonable(data):
            return "json"
        if prefer == "pkl":
            return "pkl"

        if isinstance(data, pd.DataFrame):
            return "parquet"
        if self._is_npz_payload(data):
            return "npz"
        if self._is_jsonable(data):
            return "json"
        return "pkl"

    # ---------------- Low-level I/O ----------------
    def _write(self, path: str, fmt: str, data: Any) -> None:
        """Serialises ``data`` to ``path`` in the given format."""
        if fmt == "parquet":
            assert isinstance(data, pd.DataFrame)
            data.to_parquet(path, engine="pyarrow", index=True)
            return
        if fmt == "npz":
            if isinstance(data, np.ndarray):
                arrays = {"arr": data}
            elif isinstance(data, (list, tuple)):
                arrays = {f"arr_{i}": a for i, a in enumerate(data)}
            else:
                arrays = data  # dict[str, np.ndarray]
            np.savez(path, **arrays)
            return
        if fmt == "json":
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, sort_keys=True)
            return
        if fmt == "pkl":
            with open(path, "wb") as f:
                pickle.dump(data, f)
            return
        raise ValueError(f"Unsupported format {fmt}")

    def _read(self, path: str, fmt: str) -> Any:
        """Deserialises the payload at ``path`` in the given format."""
        if fmt == "parquet":
            return pd.read_parquet(path, engine="pyarrow")
        if fmt == "npz":
            with np.load(path, allow_pickle=False) as npz_f:
                return {name: npz_f[name] for name in npz_f.files}
        if fmt == "json":
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        if fmt == "pkl":
            with open(path, "rb") as f:
                return pickle.load(f)
        raise ValueError(f"Unsupported format {fmt}")
