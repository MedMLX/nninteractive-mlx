"""Precision tiers and MLX buffer-cache helpers for nnInteractive."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

type Precision = Literal["source-fp32", "fast-fp16"]

PRECISION_TIERS: Final[tuple[Precision, ...]] = ("source-fp32", "fast-fp16")
_CACHE_LIMIT_ENV: Final = "MEDMLX_MLX_CACHE_LIMIT_MB"
_MIB: Final = 1024 * 1024
_GIB: Final = 1024 * 1024 * 1024


def parse_precision(value: str) -> Precision:
    """Validate and normalize a precision tier name."""
    if value == "source-fp32":
        return "source-fp32"
    if value == "fast-fp16":
        return "fast-fp16"
    from medmlx_core.errors import InvalidInputError

    allowed = ", ".join(PRECISION_TIERS)
    raise InvalidInputError(f"precision must be one of ({allowed}), got {value!r}")


def apply_cache_limit(mx: MlxRuntime, *, limit_bytes: int | None = None) -> int | None:
    """Apply ``medmlx_core``'s RAM-adaptive cache cap (or ``MEDMLX_MLX_CACHE_LIMIT_MB``)."""
    from medmlx_core.runtime import apply_default_cache_limit

    return apply_default_cache_limit(mx, limit_bytes=limit_bytes)
