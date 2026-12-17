"""Pure-MLX runtime for DKFZ nnInteractive v1.0 3D interactive segmentation."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nninteractive_mlx.medmlx import MODEL as MODEL
    from nninteractive_mlx.medmlx import NNInteractiveModel as NNInteractiveModel
    from nninteractive_mlx.medmlx import load_model as load_model
    from nninteractive_mlx.medmlx import run as run
    from nninteractive_mlx.network import (
        NNInteractiveResEncUNet as NNInteractiveResEncUNet,
    )
    from nninteractive_mlx.precision import Precision as Precision
    from nninteractive_mlx.session import NNInteractiveSession as NNInteractiveSession

__all__ = [
    "MODEL",
    "NNInteractiveModel",
    "NNInteractiveResEncUNet",
    "NNInteractiveSession",
    "Precision",
    "load_model",
    "run",
]

_EXPORT_MODULES = {
    "MODEL": "nninteractive_mlx.medmlx",
    "NNInteractiveModel": "nninteractive_mlx.medmlx",
    "NNInteractiveResEncUNet": "nninteractive_mlx.network",
    "NNInteractiveSession": "nninteractive_mlx.session",
    "Precision": "nninteractive_mlx.precision",
    "load_model": "nninteractive_mlx.medmlx",
    "run": "nninteractive_mlx.medmlx",
}


def __getattr__(name: str) -> object:
    """Resolve package exports lazily so importing nninteractive_mlx avoids eager MLX init."""
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
