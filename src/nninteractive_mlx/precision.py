"""Precision tiers for nnInteractive."""

from __future__ import annotations

from typing import Final, Literal

type Precision = Literal["source-fp32", "fast-fp16"]

PRECISION_TIERS: Final[tuple[Precision, ...]] = ("source-fp32", "fast-fp16")
