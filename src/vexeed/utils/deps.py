# DEPRECATED
"""
This module provides functions for automatic dependency management of the module
files that are provided for model registration and fuzzing.
"""

import re
from itertools import chain

from pydeps.py2depgraph import py2dep
from pydeps.target import Target

REPLACEMENTS = {"sklearn": "scikit-learn"}


def detect_dependencies(source_fname: str, local_only: bool = False) -> dict[str, list[str]]:
    """Returns a dictionary of all external and local dependencies for a given source file.

    Args:
        source_fname (str): Path to the source file to analyse.
        local_only (bool): If True, only local dependencies are returned and the
            ``"external"`` list will be empty. Defaults to False.

    Returns:
        Dict[str, List[str]]: A dictionary with two keys:

            - **local** (List[str]): Paths to local dependency files.
            - **external** (List[str]): Top-level names of external package dependencies.

    """
    args = {
        "exclude_exact": [],
        "max_bacon": 2**65,
        "noise_level": 2 * 65,
        "show_cycles": False,
        "show_deps": True,
        "show_raw_deps": False,
    }
    inp = Target(source_fname)
    with inp.chdir_work():
        args["fname"] = inp.fname
        args["isdir"] = inp.is_dir
        graph = py2dep(inp, **args)
    sources = graph.sources

    rgx = re.compile(r"^" + inp.dirname)
    locals = sorted(
        {
            v.path
            for _, v in sources.items()
            if v.path is not None and rgx.search(v.path) is not None
        }
    )

    if local_only:
        return {"local": locals, "external": []}

    rgx = re.compile(r"^([^.]+)\.")

    def cut_tail(name: str) -> str:
        mtc = rgx.search(name)
        return name if mtc is None else mtc.group(1)

    # get all imports made by local files that are not themselves local and only keep the top level:
    externals = [
        [cut_tail(s) for s in v.imports if sources[s].path not in locals]
        for _, v in sources.items()
        if v.path in locals
    ]
    # flatten list, make it unique and sort:
    externals = sorted(set(chain(*externals)))
    externals = [REPLACEMENTS.get(e, e) for e in externals]
    return {"local": locals, "external": externals}
