"""Load the pack as the `whisker_nodes` package, the way ComfyUI loads it.

The nodes use package-relative imports, and a top-level `nodes` module would
clash with ComfyUI's own, so tests import from `whisker_nodes` instead.
"""
import importlib.util
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent

spec = importlib.util.spec_from_file_location(
    "whisker_nodes", REPO / "__init__.py", submodule_search_locations=[str(REPO)]
)
module = importlib.util.module_from_spec(spec)
sys.modules["whisker_nodes"] = module
spec.loader.exec_module(module)
