"""MedMLX runner, reusable stateful model, and declaration for nnInteractive v2.0.

The NIfTI data array is passed to the session in its native ``(X, Y, Z)`` order with no
reorientation, as upstream callers pass it; prompts are zero-based indices into that array, and
the mask is written on the source grid with the source header.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

import numpy as np
from medmlx_core.declarations import EstimateImage, ModelDeclaration
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.files import PathLike, input_file, output_targets, publish
from medmlx_core.geometry import same_grid
from medmlx_core.outputs import Artifact, artifact
from medmlx_core.outputs import RunResult as _RunResult
from medmlx_core.runtime import import_mlx
from medmlx_core.timing import measure_stage
from medmlx_core.volumes import StoredScalar, Volume, read_volume, write_like
from medmlx_core.weights import model_folder, weights_revision
from numpy.typing import NDArray

from nninteractive_mlx.precision import Precision, parse_precision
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


@dataclass(frozen=True, slots=True)
class _PreparedRun:
    image_file: Path
    key: _ImageKey
    vol: Volume[StoredScalar]
    cached: bool
    resolved: list[_ResolvedItem]
    init_mask: NDArray[np.bool_] | None
    targets: dict[str, Path]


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


def _valid_3d_shape(shape: Sequence[int]) -> tuple[int, int, int] | None:
    """Return a positive 3D shape tuple or ``None`` if invalid."""
    if len(shape) != 3:
        return None
    dims = tuple(shape)
    if any(type(dim) is not int or dim < 1 for dim in dims):
        return None
    return (dims[0], dims[1], dims[2])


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
    parse_precision(precision)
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
    """Estimate MLX peak bytes from the measured working set plus 3D volume buffers."""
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
    shape = _valid_3d_shape(matching[0]["shape"])
    if shape is None:
        return None
    # Session holds the normalized float32 volume and prompt/prediction working buffer.
    volume_bytes = 2 * 4 * math.prod(shape)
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


def _prepare_run_inputs(
    *,
    image_path: PathLike,
    output_dir: PathLike,
    points_voxels: list[list[int]] | None,
    point_labels: list[int] | None,
    prompts: list[Prompt] | None,
    initial_mask_path: PathLike | None,
    overwrite: bool,
    cached_image: tuple[_ImageKey, Volume[StoredScalar]] | None = None,
) -> _PreparedRun:
    init_file = (
        _require_nifti_input("initial_mask_path", initial_mask_path)
        if initial_mask_path is not None
        else None
    )
    image_file = _require_nifti_input("image_path", image_path)
    key = _image_key(image_file)
    if cached_image is not None and cached_image[0] == key:
        vol = cached_image[1]
        cached = True
    else:
        vol = read_volume(image_file, role="image_path", dtype=None)
        cached = False
    shape_xyz = (vol.data.shape[0], vol.data.shape[1], vol.data.shape[2])
    admitted, labels = admit_prompts(points_voxels, point_labels, prompts, shape_xyz)
    mask_files = [item.path for item in admitted if isinstance(item, MaskPrompt)]
    inputs = (
        [image_file]
        + ([init_file] if init_file is not None else [])
        + mask_files
    )
    targets = output_targets(
        output_dir, {"mask": "mask.nii.gz"}, overwrite=overwrite, inputs=inputs
    )
    init_mask = (
        _load_aligned_mask(init_file, "initial_mask_path", vol)
        if init_file is not None
        else None
    )
    resolved = _resolve_items(list(admitted), labels, vol)
    return _PreparedRun(
        image_file=image_file,
        key=key,
        vol=vol,
        cached=cached,
        resolved=resolved,
        init_mask=init_mask,
        targets=targets,
    )


def _open_session(
    *,
    weights_path: PathLike | None,
    do_autozoom: bool,
    precision: Precision,
) -> tuple[Path, str | None, NNInteractiveSession]:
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
    return folder, revision, session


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


class NNInteractiveModel:
    """Reusable stateful nnInteractive v2.0 model keeping ResEnc-L weights resident on Metal.

    Caches the normalized 3D volume across repeated calls on the same ``image_path`` and
    exposes ``set_image``, ``add_prompt``, ``refine``, and ``reset`` for multi-turn
    interactive segmentation sessions (compatible with MedMLX's ``ModelSession``).
    """

    def __init__(
        self,
        *,
        weights_path: PathLike | None = None,
        do_autozoom: bool = True,
        precision: Precision = "fast-fp16",
    ) -> None:
        self._precision: Precision = parse_precision(precision)
        self._folder, self._revision, session = _open_session(
            weights_path=weights_path, do_autozoom=do_autozoom, precision=self._precision
        )
        self._session: NNInteractiveSession | None = session
        self._active_image_key: _ImageKey | None = None
        self._active_volume: Volume[StoredScalar] | None = None
        self._active_image_path: Path | None = None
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
        return self._require_session()

    def _require_session(self) -> NNInteractiveSession:
        session = self._session
        if session is None:
            raise RuntimeError("nnInteractive model is closed")
        return session

    def _prepare_image(
        self, image_path: PathLike
    ) -> tuple[Path, _ImageKey, Volume[StoredScalar], bool]:
        image_file = _require_nifti_input("image_path", image_path)
        key = _image_key(image_file)
        if self._active_image_key == key and self._active_volume is not None:
            return image_file, key, self._active_volume, True
        vol = read_volume(image_file, role="image_path", dtype=None)
        return image_file, key, vol, False

    def _activate_image(
        self,
        session: NNInteractiveSession,
        image_file: Path,
        key: _ImageKey,
        vol: Volume[StoredScalar],
        cached: bool,
        *,
        reset_if_cached: bool,
    ) -> None:
        if cached:
            if reset_if_cached:
                session.reset_interactions()
                self._prompt_count = 0
            return
        session.set_image(vol.data)
        self._active_image_key = key
        self._active_volume = vol
        self._active_image_path = image_file
        self._prompt_count = 0

    def _apply_items(
        self,
        session: NNInteractiveSession,
        items: list[_ResolvedItem],
        *,
        run_prediction: bool,
    ) -> NDArray[np.uint8]:
        mask_xyz = _apply_resolved_items(session, items, run_prediction=run_prediction)
        self._prompt_count += len(items)
        return mask_xyz

    def _publish_mask(
        self,
        *,
        mask_xyz: NDArray[np.uint8],
        vol: Volume[StoredScalar],
        targets: dict[str, Path] | None,
        autozoom: bool,
        cached_image: bool,
    ) -> RunResult:
        return _publish_mask(
            revision=self._revision,
            precision=self._precision,
            prompt_count=self._prompt_count,
            mask_xyz=mask_xyz,
            vol=vol,
            targets=targets,
            autozoom=autozoom,
            cached_image=cached_image,
        )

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
        session = self._require_session()
        init_file = (
            _require_nifti_input("initial_mask_path", initial_mask_path)
            if initial_mask_path is not None
            else None
        )
        with measure_stage("preprocessing"):
            image_file, key, vol, cached = self._prepare_image(image_path)
            init_mask = (
                _load_aligned_mask(init_file, "initial_mask_path", vol)
                if init_file is not None
                else None
            )
            self._activate_image(session, image_file, key, vol, cached, reset_if_cached=reset)
            if init_mask is not None:
                session.add_initial_seg_interaction(init_mask, run_prediction=False)
                self._prompt_count = 0

        shape_xyz = [vol.data.shape[0], vol.data.shape[1], vol.data.shape[2]]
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
                "shape": shape_xyz,
                "image_path": image_file.as_posix(),
            },
        }

    def reset(self) -> SessionResult:
        """Clear accumulated prompts and prediction while keeping the normalized image cached."""
        session = self._require_session()
        session.reset_interactions()
        self._prompt_count = 0
        details: SessionDetails = {
            "weights_revision": self._revision,
            "backend": "metal",
            "precision": self._precision,
            "has_image": self._active_volume is not None,
            "cached_image": self._active_volume is not None,
            "prompt_count": 0,
        }
        if self._active_volume is not None:
            details["shape"] = [
                self._active_volume.data.shape[0],
                self._active_volume.data.shape[1],
                self._active_volume.data.shape[2],
            ]
        if self._active_image_path is not None:
            details["image_path"] = self._active_image_path.as_posix()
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
        session = self._require_session()
        with measure_stage("preprocessing"):
            if image_path is not None:
                image_file, key, vol, cached = self._prepare_image(image_path)
            else:
                if (
                    self._active_volume is None
                    or self._active_image_path is None
                    or self._active_image_key is None
                ):
                    raise InvalidInputError(
                        "Call set_image() or pass image_path before add_prompt()"
                    )
                image_file = self._active_image_path
                key = self._active_image_key
                vol = self._active_volume
                cached = True

            shape_xyz = (vol.data.shape[0], vol.data.shape[1], vol.data.shape[2])
            admitted, admitted_label = admit_single_prompt(
                point=point,
                box=box,
                scribble_path=scribble_path,
                lasso_path=lasso_path,
                scribble_mask=scribble_mask,
                lasso_mask=lasso_mask,
                label=label,
                shape=shape_xyz,
            )
            inputs = [image_file] + ([admitted.path] if isinstance(admitted, MaskPrompt) else [])
            targets = (
                output_targets(
                    output_dir, {"mask": "mask.nii.gz"}, overwrite=overwrite, inputs=inputs
                )
                if output_dir is not None
                else None
            )
            resolved = _resolve_items([admitted], [admitted_label], vol)

        prev_autozoom = session.do_autozoom
        if do_autozoom is not None:
            session.do_autozoom = do_autozoom
        try:
            with measure_stage("inference"):
                self._activate_image(session, image_file, key, vol, cached, reset_if_cached=False)
                mask_xyz = self._apply_items(session, resolved, run_prediction=run_prediction)
        finally:
            session.do_autozoom = prev_autozoom

        return self._publish_mask(
            mask_xyz=mask_xyz,
            vol=vol,
            targets=targets,
            autozoom=prev_autozoom if do_autozoom is None else do_autozoom,
            cached_image=cached,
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
        session = self._require_session()
        with measure_stage("preprocessing"):
            if image_path is not None:
                image_file, key, vol, cached = self._prepare_image(image_path)
            else:
                if (
                    self._active_volume is None
                    or self._active_image_path is None
                    or self._active_image_key is None
                ):
                    raise InvalidInputError("Call set_image() or pass image_path before refine()")
                image_file = self._active_image_path
                key = self._active_image_key
                vol = self._active_volume
                cached = True

            shape_xyz = (vol.data.shape[0], vol.data.shape[1], vol.data.shape[2])
            admitted, labels = admit_prompts(points_voxels, point_labels, prompts, shape_xyz)
            mask_files = [item.path for item in admitted if isinstance(item, MaskPrompt)]
            targets = output_targets(
                output_dir,
                {"mask": "mask.nii.gz"},
                overwrite=overwrite,
                inputs=[image_file, *mask_files],
            )
            resolved = _resolve_items(list(admitted), labels, vol)

        prev_autozoom = session.do_autozoom
        if do_autozoom is not None:
            session.do_autozoom = do_autozoom
        try:
            with measure_stage("inference"):
                self._activate_image(session, image_file, key, vol, cached, reset_if_cached=False)
                mask_xyz = self._apply_items(session, resolved, run_prediction=True)
        finally:
            session.do_autozoom = prev_autozoom

        return self._publish_mask(
            mask_xyz=mask_xyz,
            vol=vol,
            targets=targets,
            autozoom=prev_autozoom if do_autozoom is None else do_autozoom,
            cached_image=cached,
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
        session = self._require_session()
        cached_image = (
            (self._active_image_key, self._active_volume)
            if self._active_image_key is not None and self._active_volume is not None
            else None
        )
        with measure_stage("preprocessing"):
            prepared = _prepare_run_inputs(
                image_path=image_path,
                output_dir=output_dir,
                points_voxels=points_voxels,
                point_labels=point_labels,
                prompts=prompts,
                initial_mask_path=initial_mask_path,
                overwrite=overwrite,
                cached_image=cached_image,
            )
        return self._execute_prepared(
            session,
            prepared,
            do_autozoom=do_autozoom,
            reset_interactions=reset_interactions,
        )

    def _execute_prepared(
        self,
        session: NNInteractiveSession,
        prepared: _PreparedRun,
        *,
        do_autozoom: bool | None,
        reset_interactions: bool,
    ) -> RunResult:
        prev_autozoom = session.do_autozoom
        if do_autozoom is not None:
            session.do_autozoom = do_autozoom
        try:
            with measure_stage("inference"):
                self._activate_image(
                    session,
                    prepared.image_file,
                    prepared.key,
                    prepared.vol,
                    prepared.cached,
                    reset_if_cached=reset_interactions,
                )
                if prepared.init_mask is not None:
                    session.add_initial_seg_interaction(
                        prepared.init_mask, run_prediction=False
                    )
                    self._prompt_count = 0
                mask_xyz = self._apply_items(session, prepared.resolved, run_prediction=True)
        finally:
            session.do_autozoom = prev_autozoom

        return self._publish_mask(
            mask_xyz=mask_xyz,
            vol=prepared.vol,
            targets=prepared.targets,
            autozoom=prev_autozoom if do_autozoom is None else do_autozoom,
            cached_image=prepared.cached,
        )

    def close(self) -> None:
        """Release model weights, cached image state, and clear the MLX cache."""
        self._active_image_key = None
        self._active_volume = None
        self._active_image_path = None
        self._prompt_count = 0
        if self._session is not None:
            self._session.close()
            self._session = None

    def __enter__(self) -> NNInteractiveModel:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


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
        initial_mask_path: Mask to start from, in the same file types and on
            ``image_path``'s voxel grid; nonzero voxels are the object.
    """
    parsed_precision = parse_precision(precision)
    with measure_stage("preprocessing"):
        prepared = _prepare_run_inputs(
            image_path=image_path,
            output_dir=output_dir,
            points_voxels=points_voxels,
            point_labels=point_labels,
            prompts=prompts,
            initial_mask_path=initial_mask_path,
            overwrite=overwrite,
        )
    _, revision, session = _open_session(
        weights_path=weights_path, do_autozoom=do_autozoom, precision=parsed_precision
    )
    try:
        with measure_stage("inference"):
            session.set_image(prepared.vol.data)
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
            vol=prepared.vol,
            targets=prepared.targets,
            autozoom=do_autozoom,
            cached_image=False,
        )
    finally:
        session.close()
