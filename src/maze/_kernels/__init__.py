"""Load the shared kernels without importing the tqdm-dependent sampler entry points."""

from importlib.util import find_spec

__path__ = find_spec("src.algorithms").submodule_search_locations
