"""Scope the SDAR and TraDo compatibility imports to model loading."""

from contextlib import contextmanager, nullcontext
from importlib import import_module
from pathlib import Path
import sys
from typing import TypedDict
from unittest.mock import patch


class _LossKwargs(TypedDict, total=False):
    num_items_in_batch: int | None


@contextmanager
def sdar_runtime():
    from transformers import utils

    # Transformers 4.57.0 removed this export; SDAR uses it as a TypedDict base.
    loss_compat = (nullcontext() if hasattr(utils, "LossKwargs")
                   else patch.object(utils, "LossKwargs", _LossKwargs, create=True))
    with loss_compat:
        try:
            import_module("flash_attn")
        except (ImportError, OSError, RuntimeError):
            pass
        else:
            yield "flash_attn"
            return

        def flash_module(name):
            return name == "flash_attn" or name.startswith("flash_attn.")

        # A failed native import may have left partially loaded submodules.
        previous = {name: sys.modules.pop(name) for name in tuple(sys.modules) if flash_module(name)}
        directory = str(Path(__file__).resolve().parent)
        sys.path.insert(0, directory)
        try:
            import_module("flash_attn")
            yield "shim"
        finally:
            sys.path.remove(directory)
            for name in tuple(sys.modules):
                if flash_module(name):
                    sys.modules.pop(name)
            sys.modules.update(previous)
