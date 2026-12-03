"""
Derives the PyTorch build for model containers from the app's own PyTorch install.

The CPU/CUDA decision is made exactly once, before the app is installed:
``start.sh`` inspects the host GPU and driver and selects one of the uv extras
``cpu | cu126 | cu129 | cu130`` (see ``[project.optional-dependencies]`` in
``pyproject.toml``). Model images then install the *same* torch version from the
*same* wheel index, so the app and the model containers always agree and no second
GPU detection is needed here.

Resolution order:
  1. FUZZ_GPU=off                       -> 'cpu'
  2. local version tag of installed torch (e.g. '2.14.1+cu126' -> 'cu126')
  3. CUDA version of a plain PyPI wheel  (e.g. CUDA '12.8'     -> 'cu128')
  4. otherwise                           -> 'cpu'
"""

from __future__ import annotations

import os
from functools import lru_cache

TORCH_INDEX_BASE = "https://download.pytorch.org/whl"


@lru_cache(maxsize=1)
def installed_torch() -> tuple[str, str]:
    """Returns ``(version, index)`` of the PyTorch build installed in this environment.

    ``version`` is the public version without local tag (e.g. ``"2.14.1"``) and
    ``index`` the matching wheel index name on download.pytorch.org (``"cpu"``,
    ``"cu126"``, ...).
    """
    import torch

    version, _, local_tag = torch.__version__.partition("+")
    if local_tag:
        index = local_tag
    elif torch.version.cuda:
        index = "cu" + torch.version.cuda.replace(".", "")
    else:
        index = "cpu"
    return version, index


def resolve_torch_index() -> str:
    """Returns the PyTorch wheel index name to use for model containers."""
    if os.getenv("FUZZ_GPU", "auto").strip().lower() == "off":
        return "cpu"
    return installed_torch()[1]


def torch_build_args() -> dict[str, str]:
    """Build args for the model Dockerfile (see templates.DOCKERFILE)."""
    version, _ = installed_torch()
    return {
        "torch_index_url": f"{TORCH_INDEX_BASE}/{resolve_torch_index()}",
        "torch_version": version,
    }


if __name__ == "__main__":
    print(resolve_torch_index(), installed_torch()[0])
