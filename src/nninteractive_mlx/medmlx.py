"""MedMLX runner, reusable stateful model, and declaration for nnInteractive v2.0.

The NIfTI data array is passed to the session in its native ``(X, Y, Z)`` order with no
reorientation, as upstream callers pass it; prompts are zero-based indices into that array, and
the mask is written on the source grid with the source header.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

import numpy as np
from medmlx_core.declarations import EstimateImage, ModelDeclaration
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.files import PathLike, input_file, output_targets, publish
from medmlx_core.geometry import same_grid
from medmlx_core.loaded_model import LoadedModel
from medmlx_core.outputs import Artifact, artifact
from medmlx_core.outputs import RunResult as _RunResult
from medmlx_core.precision_tiers import parse_precision
from medmlx_core.runtime import import_mlx
from medmlx_core.timing import measure_stage
from medmlx_core.volumes import StoredScalar, Volume, read_volume, write_like
from medmlx_core.weights import model_folder, weights_revision
from numpy.typing import NDArray

from nninteractive_mlx.precision import PRECISION_TIERS, Precision
from nninteractive_mlx.prompts import (
    ArrayMaskPrompt,
    MaskPrompt,
    Prompt,
    SingleAdmittedPrompt,
    SliceBox,
    admit_prompts,
    admit_single_prompt,
)

if TYPE_CHECKING:
    from nninteractive_mlx.session import NNInteractiveSession

WEIGHTS_FILE = "model.safetensors"
# Releases up to 0.2.0 download v1.0 from the core entry "nninteractive", which must not change.
WEIGHTS_ID = "nninteractive-v2"
# Float32 convolutions peaked up to 2.4 GB above fast-fp16 on the same CT and prompts.
_SOURCE_FP32_EXTRA_BYTES = 2_400_000_000

MODEL: ModelDeclaration = {
    "id": "nninteractive",
    "label": "nnInteractive 3D interactive segmentation",
    "task": "segmentation",
    "run": "nninteractive_mlx.medmlx:run",
    "validate_arguments": "nninteractive_mlx.medmlx:validate_arguments",
    "estimate_peak_bytes": "nninteractive_mlx.medmlx:estimate_peak_bytes",
    "cohort": "nninteractive_mlx.medmlx:load_model",
    "weights_from": {"weights_path": WEIGHTS_ID},
    "peak_memory_gb": 3.93,
    "summary": (
        "Promptable 3D medical image segmentation across CT, MRI, PET and 3D microscopy "
        "using 3D points, 2D slice boxes, scribbles, and lassos."
    ),
    "example_arguments": {
        "image_path": "scan.nii.gz",
        "output_dir": "nninteractive_out",
        "points_voxels": [[128, 128, 48]],
        "point_labels": [1],
    },
}

type _ImageKey = tuple[Path, int, int, int, int, int]
type _ResolvedItem = tuple[SingleAdmittedPrompt, int]


@dataclass(slots=True)
class _Image:
    path: Path
    key: _ImageKey
    vol: Volume[StoredScalar]

    @property
    def shape(self) -> tuple[int, int, int]:
        x, y, z = self.vol.data.shape
        return x, y, z

    def activate(self, session: NNInteractiveSession) -> None:
        session.set_image(self.vol.data)
        # The session owns the normalized scan. write_like only needs the original
        # header, affine and shape, so keep a scalar broadcast over that grid.
        self.vol = replace(self.vol, data=np.broadcast_to(np.uint8(0), self.shape))


@dataclass(frozen=True, slots=True)
class _PreparedRun:
    image: _Image
    resolved: list[_ResolvedItem]
    targets: dict[str, Path] | None
    init_mask: NDArray[np.bool_] | None = None


class Details(TypedDict):
    """Run metadata returned in ``RunResult["details"]``."""

    weights_revision: str | None
    backend: Literal["metal"]
    precision: Precision
    prompt_count: int
    autozoom: bool
    foreground_voxels: int
    shape: list[int]
    cached_image: bool


class SessionDetails(TypedDict):
    """Session-state metadata returned by ``set_image`` and ``reset``."""

    weights_revision: str | None
    backend: Literal["metal"]
    precision: Precision
    has_image: bool
    cached_image: bool
    prompt_count: int
    shape: NotRequired[list[int]]
    image_path: NotRequired[str]


type RunResult = _RunResult[Details]
type SessionResult = _RunResult[SessionDetails]


def _image_key(path: Path) -> _ImageKey:
    resolved = path.resolve()
    st = resolved.stat()
    return (resolved, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _check_nifti_suffix(role: str, path: object) -> None:
    """Require a ``.nii`` or ``.nii.gz`` file name without touching the filesystem."""
    if not isinstance(path, str | Path):
        raise InvalidInputError(f"{role} must be a path")
    file_path = Path(path)
    if not file_path.name.lower().endswith((".nii", ".nii.gz")):
        raise InvalidInputError(f"{role} must be a .nii or .nii.gz file: {file_path}")


def validate_arguments(
    *,
    points_voxels: list[list[int]] | None = None,
    point_labels: list[int] | None = None,
    prompts: list[Prompt] | None = None,
    initial_mask_path: PathLike | None = None,
    do_autozoom: object = True,
    precision: Precision = "fast-fp16",
    **_: object,
) -> None:
    """Check prompt structure before the worker loads the input image."""
    parse_precision(precision, PRECISION_TIERS)
    if not isinstance(do_autozoom, bool):
        raise InvalidInputError("do_autozoom must be true or false")
    if initial_mask_path is not None:
        _check_nifti_suffix("initial_mask_path", initial_mask_path)
    admit_prompts(points_voxels, point_labels, prompts, None)


def estimate_peak_bytes(
    *,
    arguments: Mapping[str, object],
    images: Sequence[EstimateImage],
    device: Mapping[str, object] | None = None,
    reference_peak_bytes: int | None = None,
) -> int | None:
    """Estimate the measured MLX peak plus full-size host session buffers."""
    _ = device
    if (
        reference_peak_bytes is None
        or type(reference_peak_bytes) is not int
        or reference_peak_bytes < 1
    ):
        return None
    if arguments.get("weights_path") is not None:
        return None
    matching = [item for item in images if item["parameter"] == "image_path"]
    if len(matching) != 1:
        return None
    shape = matching[0]["shape"]
    if len(shape) != 3 or any(type(dim) is not int or dim < 1 for dim in shape):
        return None
    # Float32 normalized image, seven float16 prompt channels, uint8 target.
    volume_bytes = (4 + 7 * 2 + 1) * math.prod(shape)
    fp32 = arguments.get("precision") == "source-fp32"
    return reference_peak_bytes + volume_bytes + (_SOURCE_FP32_EXTRA_BYTES if fp32 else 0)


def _require_nifti_input(role: str, path: PathLike) -> Path:
    file_path = input_file(role, path)
    _check_nifti_suffix(role, file_path)
    return file_path


def _load_aligned_mask(
    mask_file: Path, role: str, ref_vol: Volume[StoredScalar]
) -> NDArray[np.bool_]:
    mask_vol = read_volume(mask_file, role=role, dtype=None)
    if not same_grid(
        mask_vol.data.shape, mask_vol.affine, ref_vol.data.shape, ref_vol.affine, atol_mm=1e-5
    ):
        raise InvalidInputError(f"{role} must match image_path voxel shape and affine")
    # A nonzero float64 prompt can round to zero in float32.
    return mask_vol.data != 0


def _resolve_items(
    items: list[SingleAdmittedPrompt],
    labels: list[int],
    ref_vol: Volume[StoredScalar],
) -> list[_ResolvedItem]:
    resolved: list[_ResolvedItem] = []
    for item, lbl in zip(items, labels, strict=True):
        if isinstance(item, MaskPrompt):
            mask = _load_aligned_mask(item.path, f"{item.kind}_path", ref_vol)
            resolved.append((ArrayMaskPrompt(kind=item.kind, mask=mask), lbl))
        else:
            resolved.append((item, lbl))
    return resolved


def _read_image(image_path: PathLike, active: _Image | None = None) -> _Image:
    path = _require_nifti_input("image_path", image_path)
    key = _image_key(path)
    if active is not None and active.key == key:
        return _Image(path, key, active.vol)
    return _Image(path, key, read_volume(path, role="image_path", dtype=None))


def _prepare_run_inputs(
    *,
    image: _Image,
    output_dir: PathLike,
    points_voxels: list[list[int]] | None,
    point_labels: list[int] | None,
    prompts: list[Prompt] | None,
    initial_mask_path: PathLike | None,
    overwrite: bool,
) -> _PreparedRun:
    init_file = (
        _require_nifti_input("initial_mask_path", initial_mask_path)
        if initial_mask_path is not None
        else None
    )
    admitted, labels = admit_prompts(points_voxels, point_labels, prompts, image.shape)
    mask_files = [item.path for item in admitted if isinstance(item, MaskPrompt)]
    inputs = (
        [image.path]
        + ([init_file] if init_file is not None else [])
        + mask_files
    )
    targets = output_targets(
        output_dir, {"mask": "mask.nii.gz"}, overwrite=overwrite, inputs=inputs
    )
    init_mask = (
        _load_aligned_mask(init_file, "initial_mask_path", image.vol)
        if init_file is not None
        else None
    )
    resolved = _resolve_items(list(admitted), labels, image.vol)
    return _PreparedRun(image, resolved, targets, init_mask)


def _open_session(
    *,
    weights_path: PathLike | None,
    do_autozoom: bool,
    precision: Precision,
) -> tuple[str | None, NNInteractiveSession]:
    if weights_path is None:
        import_mlx()
    folder = model_folder(WEIGHTS_ID, weights_path)
    revision = weights_revision(folder)
    weights_file = folder / WEIGHTS_FILE
    if not weights_file.is_file():
        raise AssetNotReadyError(f"nnInteractive weights file is missing: {weights_file}")
    with measure_stage("loading"):
        from nninteractive_mlx.session import NNInteractiveSession

        session = NNInteractiveSession(
            weights_file, do_autozoom=do_autozoom, precision=precision
        )
    return revision, session


def _apply_resolved_items(
    session: NNInteractiveSession,
    items: list[_ResolvedItem],
    *,
    run_prediction: bool,
) -> NDArray[np.uint8]:
    for item, lbl in items:
        include = lbl == 1
        if isinstance(item, SliceBox):
            session.add_bbox_interaction(
                item, include_interaction=include, run_prediction=run_prediction
            )
        elif isinstance(item, ArrayMaskPrompt):
            if item.kind == "scribble":
                session.add_scribble_interaction(
                    item.mask, include_interaction=include, run_prediction=run_prediction
                )
            else:
                session.add_lasso_interaction(
                    item.mask, include_interaction=include, run_prediction=run_prediction
                )
        else:
            assert not isinstance(item, MaskPrompt)
            session.add_point_interaction(
                item, include_interaction=include, run_prediction=run_prediction
            )
    return session.prediction


def _publish_mask(
    *,
    revision: str | None,
    precision: Precision,
    prompt_count: int,
    mask_xyz: NDArray[np.uint8],
    vol: Volume[StoredScalar],
    targets: dict[str, Path] | None,
    autozoom: bool,
    cached_image: bool,
) -> RunResult:
    shape_xyz = [vol.data.shape[0], vol.data.shape[1], vol.data.shape[2]]
    details: Details = {
        "weights_revision": revision,
        "backend": "metal",
        "precision": precision,
        "prompt_count": prompt_count,
        "autozoom": autozoom,
        "foreground_voxels": int(np.count_nonzero(mask_xyz)),
        "shape": shape_xyz,
        "cached_image": cached_image,
    }
    if targets is None:
        return {"outputs": {}, "artifacts": {}, "details": details}

    def _write_mask(path: Path) -> None:
        write_like(path, mask_xyz, vol, dtype=np.uint8)

    writes: dict[Path, Callable[[Path], None]] = {targets["mask"]: _write_mask}
    artifacts: dict[str, Artifact] = {
        "mask": artifact(
            kind="label_map",
            coordinate_space="image_physical",
            grid_of="image_path",
            labels=[{"value": 1, "name": "target"}],
        )
    }
    with measure_stage("writing"):
        publish(writes)
    return {
        "outputs": {role: path.as_posix() for role, path in targets.items()},
        "artifacts": artifacts,
        "details": details,
    }


class NNInteractiveModel(LoadedModel["NNInteractiveSession"]):
    """Reusable stateful nnInteractive v2.0 model keeping ResEnc-L weights resident on Metal.

    Caches the normalized 3D volume across repeated calls on the same ``image_path`` and
    exposes ``set_image``, ``add_prompt``, ``refine``, and ``reset`` for multi-turn
    interactive segmentation sessions (compatible with MedMLX's ``ModelSession``).
    """

    label = "nnInteractive model"

    def __init__(
        self,
        *,
        weights_path: PathLike | None = None,
        do_autozoom: bool = True,
        precision: Precision = "fast-fp16",
    ) -> None:
        self._precision: Precision = parse_precision(precision, PRECISION_TIERS)
        self._revision, session = _open_session(
            weights_path=weights_path, do_autozoom=do_autozoom, precision=self._precision
        )
        super().__init__(session, import_mlx())
        self._active_image: _Image | None = None
        self._prompt_count: int = 0

    @property
    def precision(self) -> Precision:
        """Active precision tier (``'source-fp32'`` or ``'fast-fp16'``)."""
        return self._precision

    @property
    def prompt_count(self) -> int:
        """Number of prompts accumulated on the active image since the last reset."""
        return self._prompt_count

    @property
    def session(self) -> NNInteractiveSession:
        """Underlying interactive session holding the normalized image and prompt buffers."""
        return self.network

    def _resolve_image(self, image_path: PathLike | None, caller: str) -> _Image:
        if image_path is not None:
            return _read_image(image_path, self._active_image)
        if self._active_image is None:
            raise InvalidInputError(f"Call set_image() or pass image_path before {caller}()")
        return self._active_image

    def _activate_image(
        self, session: NNInteractiveSession, image: _Image, *, reset: bool
    ) -> bool:
        cached = self._active_image is not None and image.key == self._active_image.key
        if not cached:
            image.activate(session)
            self._active_image = image
            self._prompt_count = 0
        elif reset:
            session.reset_interactions()
            self._prompt_count = 0
        return cached

    def set_image(
        self,
        *,
        image_path: PathLike,
        initial_mask_path: PathLike | None = None,
        reset: bool = True,
    ) -> SessionResult:
        """Load and cache the normalized 3D volume for subsequent ``add_prompt``/``refine`` calls.

        Repeated calls on the same ``image_path`` reuse the cached normalized volume without
        re-reading disk or re-running z-score normalization; ``reset=True`` clears accumulated
        prompts in-place.
        """
        session = self.network
        init_file = (
            _require_nifti_input("initial_mask_path", initial_mask_path)
            if initial_mask_path is not None
            else None
        )
        with measure_stage("preprocessing"):
            image = _read_image(image_path, self._active_image)
            init_mask = (
                _load_aligned_mask(init_file, "initial_mask_path", image.vol)
                if init_file is not None
                else None
            )
            cached = self._activate_image(session, image, reset=reset)
            if init_mask is not None:
                session.add_initial_seg_interaction(init_mask, run_prediction=False)
                self._prompt_count = 0

        return {
            "outputs": {},
            "artifacts": {},
            "details": {
                "weights_revision": self._revision,
                "backend": "metal",
                "precision": self._precision,
                "has_image": True,
                "cached_image": cached,
                "prompt_count": self._prompt_count,
                "shape": list(image.shape),
                "image_path": image.path.as_posix(),
            },
        }

    def reset(self) -> SessionResult:
        """Clear accumulated prompts and prediction while keeping the normalized image cached."""
        session = self.network
        session.reset_interactions()
        self._prompt_count = 0
        details: SessionDetails = {
            "weights_revision": self._revision,
            "backend": "metal",
            "precision": self._precision,
            "has_image": self._active_image is not None,
            "cached_image": self._active_image is not None,
            "prompt_count": 0,
        }
        if self._active_image is not None:
            details["shape"] = list(self._active_image.shape)
            details["image_path"] = self._active_image.path.as_posix()
        return {"outputs": {}, "artifacts": {}, "details": details}

    def add_prompt(
        self,
        *,
        point: list[int] | None = None,
        box: list[list[int]] | None = None,
        scribble_path: PathLike | None = None,
        lasso_path: PathLike | None = None,
        scribble_mask: NDArray[np.generic] | None = None,
        lasso_mask: NDArray[np.generic] | None = None,
        label: int = 1,
        image_path: PathLike | None = None,
        output_dir: PathLike | None = None,
        run_prediction: bool = True,
        do_autozoom: bool | None = None,
        overwrite: bool = False,
    ) -> RunResult:
        """Add one point, box, scribble, or lasso prompt to the active image without resetting."""
        session = self.network
        with measure_stage("preprocessing"):
            image = self._resolve_image(image_path, "add_prompt")
            admitted, admitted_label = admit_single_prompt(
                point=point,
                box=box,
                scribble_path=scribble_path,
                lasso_path=lasso_path,
                scribble_mask=scribble_mask,
                lasso_mask=lasso_mask,
                label=label,
                shape=image.shape,
            )
            inputs = [image.path] + ([admitted.path] if isinstance(admitted, MaskPrompt) else [])
            targets = (
                output_targets(
                    output_dir, {"mask": "mask.nii.gz"}, overwrite=overwrite, inputs=inputs
                )
                if output_dir is not None
                else None
            )
            resolved = _resolve_items([admitted], [admitted_label], image.vol)
        return self._predict(
            session, _PreparedRun(image, resolved, targets),
            do_autozoom=do_autozoom, reset_interactions=False, run_prediction=run_prediction,
        )

    def refine(
        self,
        *,
        output_dir: PathLike,
        image_path: PathLike | None = None,
        points_voxels: list[list[int]] | None = None,
        point_labels: list[int] | None = None,
        prompts: list[Prompt] | None = None,
        do_autozoom: bool | None = None,
        overwrite: bool = False,
    ) -> RunResult:
        """Apply one or more refinement prompts onto the current session without wiping state."""
        session = self.network
        with measure_stage("preprocessing"):
            prepared = _prepare_run_inputs(
                image=self._resolve_image(image_path, "refine"),
                output_dir=output_dir,
                points_voxels=points_voxels,
                point_labels=point_labels,
                prompts=prompts,
                initial_mask_path=None,
                overwrite=overwrite,
            )
        return self._predict(
            session, prepared, do_autozoom=do_autozoom, reset_interactions=False,
        )

    def run(
        self,
        *,
        image_path: PathLike,
        output_dir: PathLike,
        points_voxels: list[list[int]] | None = None,
        point_labels: list[int] | None = None,
        prompts: list[Prompt] | None = None,
        initial_mask_path: PathLike | None = None,
        do_autozoom: bool | None = None,
        overwrite: bool = False,
        reset_interactions: bool = True,
    ) -> RunResult:
        """Segment one 3D NIfTI volume using ordered point, box, scribble, and/or lasso prompts.

        Repeated calls on the same ``image_path`` reuse the cached normalized volume instead of
        re-reading and re-normalizing the scan. Set ``reset_interactions=False`` (or call
        ``add_prompt`` / ``refine``) to accumulate prompts onto the previous segmentation.
        """
        session = self.network
        with measure_stage("preprocessing"):
            prepared = _prepare_run_inputs(
                image=_read_image(image_path, self._active_image),
                output_dir=output_dir,
                points_voxels=points_voxels,
                point_labels=point_labels,
                prompts=prompts,
                initial_mask_path=initial_mask_path,
                overwrite=overwrite,
            )
        return self._predict(
            session,
            prepared,
            do_autozoom=do_autozoom,
            reset_interactions=reset_interactions,
        )

    def _predict(
        self,
        session: NNInteractiveSession,
        prepared: _PreparedRun,
        *,
        do_autozoom: bool | None,
        reset_interactions: bool,
        run_prediction: bool = True,
    ) -> RunResult:
        prev_autozoom = session.do_autozoom
        if do_autozoom is not None:
            session.do_autozoom = do_autozoom
        try:
            with measure_stage("inference"):
                cached = self._activate_image(session, prepared.image, reset=reset_interactions)
                if prepared.init_mask is not None:
                    session.add_initial_seg_interaction(
                        prepared.init_mask, run_prediction=False
                    )
                    self._prompt_count = 0
                mask_xyz = _apply_resolved_items(
                    session, prepared.resolved, run_prediction=run_prediction
                )
                self._prompt_count += len(prepared.resolved)
        finally:
            session.do_autozoom = prev_autozoom

        return _publish_mask(
            revision=self._revision,
            precision=self._precision,
            prompt_count=self._prompt_count,
            mask_xyz=mask_xyz,
            vol=prepared.image.vol,
            targets=prepared.targets,
            autozoom=prev_autozoom if do_autozoom is None else do_autozoom,
            cached_image=cached,
        )

    def close(self) -> None:
        """Release model weights, cached image state, and clear the MLX cache."""
        self._active_image = None
        self._prompt_count = 0
        if self._network is not None:
            self._network.close()
        super().close()


def load_model(
    *,
    weights_path: PathLike | None = None,
    do_autozoom: bool = True,
    precision: Precision = "fast-fp16",
) -> NNInteractiveModel:
    """Load nnInteractive v2.0 once for stateful interactive sessions or cohorts."""
    return NNInteractiveModel(
        weights_path=weights_path, do_autozoom=do_autozoom, precision=precision
    )


def run(
    *,
    image_path: PathLike,
    output_dir: PathLike,
    points_voxels: list[list[int]] | None = None,
    point_labels: list[int] | None = None,
    prompts: list[Prompt] | None = None,
    initial_mask_path: PathLike | None = None,
    do_autozoom: bool = True,
    weights_path: PathLike | None = None,
    precision: Precision = "fast-fp16",
    overwrite: bool = False,
) -> RunResult:
    """Segment a 3D NIfTI scan interactively on Metal using point/box/scribble/lasso prompts.

    Args:
        image_path: Finite 3D NIfTI-1 or NIfTI-2 scan (``.nii`` or ``.nii.gz``).
        output_dir: Directory for the binary mask on the input grid.
        points_voxels: Zero-based [x, y, z] indices in stored NIfTI axis order.
        point_labels: One label per point, 1 to include or 0 to exclude.
        prompts: Ordered alternatives to the two point lists. Each entry has a
            label and one point, half-open single-slice box, scribble_path or lasso_path.
        do_autozoom: Expand the field of view up to fourfold for large objects.
        weights_path: Folder containing the v2.0 model.safetensors. Omit to download it.
        precision: fast-fp16 uses float16 convolutions and float32 normalization
            and segmentation head. source-fp32 uses float32 throughout.
        overwrite: Allow replacement of an existing mask.
        initial_mask_path: Mask to start from, in the same file types and on
            ``image_path``'s voxel grid; nonzero voxels are the object.
    """
    parsed_precision: Precision = parse_precision(precision, PRECISION_TIERS)
    with measure_stage("preprocessing"):
        prepared = _prepare_run_inputs(
            image=_read_image(image_path),
            output_dir=output_dir,
            points_voxels=points_voxels,
            point_labels=point_labels,
            prompts=prompts,
            initial_mask_path=initial_mask_path,
            overwrite=overwrite,
        )
    revision, session = _open_session(
        weights_path=weights_path, do_autozoom=do_autozoom, precision=parsed_precision
    )
    try:
        with measure_stage("inference"):
            prepared.image.activate(session)
            if prepared.init_mask is not None:
                session.add_initial_seg_interaction(
                    prepared.init_mask, run_prediction=False
                )
            mask_xyz = _apply_resolved_items(
                session, prepared.resolved, run_prediction=True
            )
        return _publish_mask(
            revision=revision,
            precision=parsed_precision,
            prompt_count=len(prepared.resolved),
            mask_xyz=mask_xyz,
            vol=prepared.image.vol,
            targets=prepared.targets,
            autozoom=do_autozoom,
            cached_image=False,
        )
    finally:
        session.close()
