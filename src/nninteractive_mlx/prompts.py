"""Admit ordered voxel-space point, box, scribble, and lasso prompts for nnInteractive."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, NamedTuple, TypedDict, cast

import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.files import PathLike, input_file
from numpy.typing import NDArray

type Point = tuple[int, int, int]
type MaskKind = Literal["scribble", "lasso"]


class SliceBox(NamedTuple):
    """Single-slice half-open voxel box ``([x0, x1), [y0, y1), [z0, z1))``."""

    x: tuple[int, int]
    y: tuple[int, int]
    z: tuple[int, int]


class MaskPrompt(NamedTuple):
    """Validated 3D scribble or lasso mask file path."""

    kind: MaskKind
    path: Path


class ArrayMaskPrompt(NamedTuple):
    """Validated in-memory 3D scribble or lasso mask array."""

    kind: MaskKind
    mask: NDArray[np.generic]


class PointPrompt(TypedDict):
    """One positive (1) or negative (0) 3D voxel point prompt."""

    point: list[int]
    label: int


class BoxPrompt(TypedDict):
    """One positive (1) or negative (0) single-slice 2D box prompt in 3D voxel coordinates."""

    box: list[list[int]]
    label: int


class ScribbleMaskPrompt(TypedDict):
    """One positive (1) or negative (0) 3D scribble NIfTI mask prompt."""

    scribble_path: str
    label: int


class LassoPrompt(TypedDict):
    """One positive (1) or negative (0) 3D filled lasso NIfTI mask prompt."""

    lasso_path: str
    label: int


type Prompt = PointPrompt | BoxPrompt | ScribbleMaskPrompt | LassoPrompt
type AdmittedPrompt = Point | SliceBox | MaskPrompt
type SingleAdmittedPrompt = Point | SliceBox | MaskPrompt | ArrayMaskPrompt


def _validate_label(label: object) -> int:
    if type(label) is not int or label not in (0, 1):
        raise InvalidInputError("Each prompt needs label 1 (include) or 0 (exclude)")
    return label


def _parse_point(values: list[int], shape: tuple[int, int, int] | None) -> Point:
    if (
        type(values) is not list
        or len(values) != 3
        or any(
            type(v) is not int or v < 0 or (shape is not None and v >= shape[i])
            for i, v in enumerate(values)
        )
    ):
        raise InvalidInputError(
            "Point prompts must be integer [x, y, z] voxel indices inside the image"
        )
    return values[0], values[1], values[2]


def _parse_box(bounds: list[list[int]], shape: tuple[int, int, int] | None) -> SliceBox:
    if (
        type(bounds) is not list
        or len(bounds) != 3
        or any(
            type(pair) is not list
            or len(pair) != 2
            or any(type(v) is not int for v in pair)
            or not 0 <= pair[0] < pair[1]
            or (shape is not None and pair[1] > shape[i])
            for i, pair in enumerate(bounds)
        )
    ):
        raise InvalidInputError(
            "Box prompts need three [start, stop) voxel ranges inside the image"
        )
    if all(hi - lo > 1 for lo, hi in bounds):
        raise InvalidInputError(
            "The released nnInteractive v1.0 checkpoint supports single-slice boxes only"
        )
    x, y, z = bounds
    return SliceBox((x[0], x[1]), (y[0], y[1]), (z[0], z[1]))


def _parse_mask_path(kind: MaskKind, raw_path: PathLike, *, resolve: bool = True) -> MaskPrompt:
    field = f"{kind}_path"
    if not isinstance(cast(object, raw_path), str | Path):
        raise InvalidInputError(f"{field} must be a path to a .nii or .nii.gz mask")
    if "\x00" in str(raw_path):
        raise InvalidInputError(f"{field} contains a null character")
    path = input_file(field, raw_path) if resolve else Path(raw_path)
    if not path.name.lower().endswith((".nii", ".nii.gz")):
        raise InvalidInputError(f"{field} must be a .nii or .nii.gz file: {path}")
    return MaskPrompt(kind=kind, path=path)


def checked_mask(mask: NDArray[np.generic]) -> NDArray[np.generic]:
    """Reject non-real or nonfinite values before nonzero voxels become foreground."""
    arr = np.asarray(mask)
    if arr.dtype.kind not in "biuf" or (arr.dtype.kind == "f" and not np.isfinite(arr).all()):
        raise InvalidInputError("Mask prompts must contain finite real values")
    return arr


def _parse_mask_array(
    kind: MaskKind, mask: NDArray[np.generic], shape: tuple[int, int, int]
) -> ArrayMaskPrompt:
    arr = checked_mask(mask)
    if arr.shape != shape:
        raise InvalidInputError(f"{kind}_mask shape {arr.shape} must match image shape {shape}")
    return ArrayMaskPrompt(kind=kind, mask=arr)


def admit_single_prompt(
    *,
    point: list[int] | None = None,
    box: list[list[int]] | None = None,
    scribble_path: PathLike | None = None,
    lasso_path: PathLike | None = None,
    scribble_mask: NDArray[np.generic] | None = None,
    lasso_mask: NDArray[np.generic] | None = None,
    label: int = 1,
    shape: tuple[int, int, int],
) -> tuple[SingleAdmittedPrompt, int]:
    """Validate exactly one point, box, scribble, or lasso prompt on ``shape``."""
    admitted_label = _validate_label(label)
    supplied = sum(
        value is not None
        for value in (point, box, scribble_path, lasso_path, scribble_mask, lasso_mask)
    )
    if supplied != 1:
        raise InvalidInputError(
            "Supply exactly one of point, box, scribble_path, lasso_path, "
            "scribble_mask, or lasso_mask"
        )
    if point is not None:
        return _parse_point(point, shape), admitted_label
    if box is not None:
        return _parse_box(box, shape), admitted_label
    if scribble_path is not None:
        return _parse_mask_path("scribble", scribble_path), admitted_label
    if lasso_path is not None:
        return _parse_mask_path("lasso", lasso_path), admitted_label
    if scribble_mask is not None:
        return _parse_mask_array("scribble", scribble_mask, shape), admitted_label
    assert lasso_mask is not None
    return _parse_mask_array("lasso", lasso_mask, shape), admitted_label


def admit_prompts(
    points: list[list[int]] | None,
    labels: list[int] | None,
    prompts: list[Prompt] | None,
    shape: tuple[int, int, int] | None,
) -> tuple[list[AdmittedPrompt], list[int]]:
    """Validate ordered prompts. A missing grid defers file access and upper bounds to run time."""
    if prompts is None:
        if type(points) is not list or not points or type(labels) is not list:
            raise InvalidInputError("points_voxels and point_labels must be nonempty lists")
        if len(points) != len(labels):
            raise InvalidInputError("Each point needs a matching point_labels entry")
        prompts = [
            PointPrompt(point=point, label=label)
            for point, label in zip(points, labels, strict=True)
        ]
    elif points is not None or labels is not None:
        raise InvalidInputError("Supply either prompts or points_voxels with point_labels")
    if type(prompts) is not list or not prompts:
        raise InvalidInputError("prompts must be a nonempty list")

    admitted: list[AdmittedPrompt] = []
    admitted_labels: list[int] = []
    for item in prompts:
        if not isinstance(cast(object, item), dict) or "label" not in item:
            raise InvalidInputError("Each prompt needs label 1 (include) or 0 (exclude)")
        lbl = _validate_label(item["label"])
        keys = set(item)
        if "point" in item and keys == {"point", "label"}:
            admitted.append(_parse_point(item["point"], shape))
        elif "box" in item and keys == {"box", "label"}:
            admitted.append(_parse_box(item["box"], shape))
        elif "scribble_path" in item and keys == {"scribble_path", "label"}:
            admitted.append(
                _parse_mask_path("scribble", item["scribble_path"], resolve=shape is not None)
            )
        elif "lasso_path" in item and keys == {"lasso_path", "label"}:
            admitted.append(
                _parse_mask_path("lasso", item["lasso_path"], resolve=shape is not None)
            )
        else:
            raise InvalidInputError(
                "Each prompt must contain one point, box, scribble_path, or lasso_path "
                "and its label"
            )
        admitted_labels.append(lbl)
    return admitted, admitted_labels
