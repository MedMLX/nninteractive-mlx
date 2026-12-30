"""Interactive 3D segmentation session for nnInteractive v2.0 on Apple Silicon MLX.

The session works in the caller's array order, like the upstream ``nnInteractiveInferenceSession``:
no reorientation, no resampling. For a NIfTI volume that is the native ``(X, Y, Z)`` voxel order
of the file's data array, and every prompt coordinate indexes that same array.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.runtime import import_mlx
from medmlx_core.volumes import StoredScalar
from numpy.typing import NDArray

from nninteractive_mlx.network import PATCH_SIZE, NNInteractiveResEncUNet, load_weights
from nninteractive_mlx.ops import (
    area_resize_crop,
    build_point_strel,
    generate_bounding_boxes,
    iterative_3x3_same_padding_pool3d,
    nearest_resize_crop,
    nonzero_bbox,
    round_to_nearest_odd,
    trilinear_interpolate_3d,
    trilinear_resize_crop,
)
from nninteractive_mlx.precision import Precision, parse_precision
from nninteractive_mlx.prompts import checked_mask

if TYPE_CHECKING:
    from mlx.core import array

mx = import_mlx()

# nnInteractive v2.0 channel indices inside the 7-channel interaction volume (upstream's
# ``inference_info.json``). Points and scribbles share a pair.
PREV_SEG_CH = 0
BBOX_POS_CH = 1
BBOX_NEG_CH = 2
LASSO_POS_CH = 3
LASSO_NEG_CH = 4
POINT_SCRIBBLE_POS_CH = 5
POINT_SCRIBBLE_NEG_CH = 6
NUM_INTERACTION_CHANNELS = 7
# Thin prompts are dilated before a zoomed-out crop is averaged down, or they would fade away.
DILATION_CHANNELS: frozenset[int] = frozenset({POINT_SCRIBBLE_POS_CH, POINT_SCRIBBLE_NEG_CH})

MAX_AUTOZOOM_FACTOR = 4.0
AUTOZOOM_GROWTH_FACTOR = 1.5
INTERACTION_DECAY = 0.98
POINT_RADIUS = 4
# Refinement patches count as covering only their interior: the patch shrunk by this margin, the
# context the network needs around a voxel.
REFINEMENT_MARGIN: tuple[int, int, int] = (24, 24, 24)
# Stored prompts are pre-multiplied by a growing intensity. Past float16's maximum, the stored
# channels are rescaled so the intensity returns to a tenth of it (upstream's renormalization).
_FP16_MAX = float(np.finfo(np.float16).max)
_FP16_RENORM_TARGET = _FP16_MAX / 10


def _clip_bbox(bbox: list[list[int]], shape: tuple[int, int, int]) -> list[list[int]] | None:
    clipped = [[max(0, lb), min(ub, s)] for (lb, ub), s in zip(bbox, shape, strict=True)]
    if any(ub <= lb for lb, ub in clipped):
        return None
    return clipped


def _bbox_to_slices(bbox: list[list[int]]) -> tuple[slice, slice, slice]:
    return (
        slice(bbox[0][0], bbox[0][1]),
        slice(bbox[1][0], bbox[1][1]),
        slice(bbox[2][0], bbox[2][1]),
    )


def _normalized_image(image: NDArray[StoredScalar]) -> NDArray[np.float32]:
    """Normalize on the nonzero crop, retaining the caller's full grid and array."""
    nz = nonzero_bbox(image)
    if nz is None:
        raise InvalidInputError("Input image is entirely zero")
    region = _bbox_to_slices(nz)
    crop = image[region]
    lo, hi = crop.min(), crop.max()
    peak = max(abs(float(lo)), abs(float(hi)))
    limits = np.finfo(np.float32)
    if peak > float(limits.max):
        raise InvalidInputError("Input image exceeds the float32 range")
    if lo == hi:
        # A constant crop uses a divisor of one, including for a single voxel.
        return np.subtract(image, lo, dtype=np.float64).astype(np.float32)

    # The source applies FP32 mean and sample deviation to its FP32 grid.
    # Accumulate in double precision so cancellation and squaring retain contrast.
    if np.can_cast(image.dtype, np.float32) and lo <= 0 <= hi and peak <= float(limits.max) / 2:
        arr = np.array(image, dtype=np.float32, copy=True)
        sample = arr[region]
        std = sample.std(dtype=np.float64, ddof=1)
        if std >= float(limits.tiny):
            arr -= np.float32(sample.mean(dtype=np.float64))
            arr /= np.float32(std)
            return arr

    # Remove large offsets before averaging. Shift narrow integer ranges
    # before conversion, since adjacent int64 values can round to one float.
    wide = np.subtract(image, lo, dtype=np.float64)
    sample64 = wide[region]
    if image.dtype.kind in "iu" and int(hi) - int(lo) <= np.iinfo(image.dtype.str).max:
        sample64[:] = crop - lo
    wide /= sample64.max()
    mean64, std64 = sample64.mean(), sample64.std(ddof=1)
    wide -= mean64
    wide /= std64
    return wide.astype(np.float32)


def _union_bboxes(
    bboxes: Sequence[list[list[int]] | None],
) -> list[list[int]] | None:
    valid = [b for b in bboxes if b is not None]
    if not valid:
        return None
    return [[min(b[d][0] for b in valid), max(b[d][1] for b in valid)] for d in range(3)]


def _bbox_to_local(bbox: list[list[int]], frame: list[list[int]]) -> list[list[int]]:
    return [[lb - f[0], ub - f[0]] for (lb, ub), f in zip(bbox, frame, strict=True)]


def _crop_and_pad_3d(
    vol: NDArray[np.float32] | NDArray[np.float16], bbox: list[list[int]]
) -> NDArray[np.float32]:
    """Crop ``vol`` to ``bbox`` with zero-padding outside image bounds."""
    out_shape = (bbox[0][1] - bbox[0][0], bbox[1][1] - bbox[1][0], bbox[2][1] - bbox[2][0])
    out = np.zeros(out_shape, dtype=np.float32)
    shape = (vol.shape[0], vol.shape[1], vol.shape[2])
    clipped = _clip_bbox(bbox, shape)
    if clipped is None:
        return out
    src = _bbox_to_slices(clipped)
    dst = _bbox_to_slices(_bbox_to_local(clipped, bbox))
    out[dst] = vol[src].astype(np.float32, copy=False)
    return out


def _paste_3d(
    dst: NDArray[np.float16] | NDArray[np.uint8],
    patch: NDArray[np.float32] | NDArray[np.uint8],
    bbox: list[list[int]],
) -> None:
    """Paste ``patch`` at ``bbox`` into ``dst``, clipping safely to ``dst`` bounds."""
    shape = (dst.shape[0], dst.shape[1], dst.shape[2])
    clipped = _clip_bbox(bbox, shape)
    if clipped is None:
        return
    dst_sl = _bbox_to_slices(clipped)
    src_sl = _bbox_to_slices(_bbox_to_local(clipped, bbox))
    dst[dst_sl] = patch[src_sl].astype(dst.dtype, copy=False)


def _patch_zoom(bbox: list[list[int]]) -> tuple[list[int], float]:
    """Center and initial zoom-out factor that show ``bbox`` with a third of a patch as context."""
    center = [round((b[0] + b[1]) / 2) for b in bbox]
    requested = [b[1] - b[0] + ps // 3 for b, ps in zip(bbox, PATCH_SIZE, strict=True)]
    return center, max(1.0, max(req / ps for req, ps in zip(requested, PATCH_SIZE, strict=True)))


def uncovered_prompt_box(center: list[int], boxes: list[list[list[int]]]) -> list[list[int]] | None:
    """Return a refinement patch for the prompt at ``center`` if no planned patch holds it.

    Patches go where the coarse prediction changed. A small correction can change it by less than
    the opening of the difference map removes, so the prompt would show no effect while changes
    elsewhere are refined. The patch keeps ``center`` in its interior and otherwise shifts towards
    the hull of ``boxes``, which the working copy spans. Upstream's
    ``_interaction_patch_if_uncovered``.
    """
    for box in boxes:
        if all(
            lb + m <= c < ub - m
            for (lb, ub), c, m in zip(box, center, REFINEMENT_MARGIN, strict=True)
        ):
            return None
    hull = _union_bboxes(boxes)
    if hull is None:
        return None
    patch: list[list[int]] = []
    for c, p, m, (hull_lb, hull_ub) in zip(
        center, PATCH_SIZE, REFINEMENT_MARGIN, hull, strict=True
    ):
        lo, hi = sorted((hull_lb, hull_ub - p))
        lb = min(max(c - p // 2, lo), hi)
        lb = min(max(lb, c - p + m + 1), c - m)
        patch.append([lb, lb + p])
    return patch


def _refinement_fade_weights() -> list[array]:
    """Per-axis patch weights: 1 in the interior, falling linearly to 0 at the border."""
    weights: list[array] = []
    for axis, (p, m) in enumerate(zip(PATCH_SIZE, REFINEMENT_MARGIN, strict=True)):
        centers = np.arange(p, dtype=np.float32) + 0.5
        beyond = np.maximum(np.maximum(m - centers, centers - (p - m)), 0)
        shape = [1, 1, 1]
        shape[axis] = p
        weights.append(mx.array((1 - beyond / m).astype(np.float32).reshape(shape)))
    return weights


class NNInteractiveSession:
    """Stateful 3D interactive segmentation session matching DKFZ ``nnInteractive`` 2.9.0.

    Workflow:
      1. ``session = NNInteractiveSession(weights_file)``
      2. ``session.set_image(volume)``: a 3D array, or 4D with one leading channel, in the order
         prompts will use (the native ``(X, Y, Z)`` data array for NIfTI).
      3. Call ``add_point_interaction``, ``add_bbox_interaction``, ``add_scribble_interaction``,
         ``add_lasso_interaction``, or ``add_initial_seg_interaction``.
      4. Read ``session.prediction`` (uint8 binary mask on the input volume grid).
    """

    def __init__(
        self,
        weights_file: Path,
        *,
        do_autozoom: bool = True,
        point_radius: int = POINT_RADIUS,
        interaction_decay: float = INTERACTION_DECAY,
        precision: Precision = "fast-fp16",
    ) -> None:
        if not 0.0 < interaction_decay <= 1.0:
            raise InvalidInputError(f"interaction_decay must be in (0, 1], got {interaction_decay}")
        self._precision: Precision = parse_precision(precision)
        self._net: NNInteractiveResEncUNet | None = load_weights(
            weights_file, precision=self._precision
        )
        self.do_autozoom = do_autozoom
        self.point_radius = point_radius
        self.interaction_decay = interaction_decay
        self._point_strel = build_point_strel(point_radius, use_distance_transform=True)

        self._image: NDArray[np.float32] | None = None
        self._interactions: NDArray[np.float16] | None = None
        self._target: NDArray[np.uint8] | None = None
        self._intensity: float = 1.0
        self._queued_centers: list[list[int]] = []
        self._queued_zooms: list[float] = []

    @property
    def precision(self) -> Precision:
        """Active precision tier (``'source-fp32'`` or ``'fast-fp16'``)."""
        return self._precision

    @property
    def has_image(self) -> bool:
        """Whether a normalized volume is currently loaded in the session."""
        return self._image is not None

    @property
    def prediction(self) -> NDArray[np.uint8]:
        """Current binary uint8 segmentation mask on the image grid."""
        if self._target is None:
            raise RuntimeError("Call set_image() before accessing prediction")
        return self._target

    @property
    def interactions(self) -> NDArray[np.float16]:
        """Current 7-channel float16 interaction buffer ``(7, X, Y, Z)``."""
        if self._interactions is None:
            raise RuntimeError("Call set_image() before accessing interactions")
        return self._interactions

    def set_image(self, image: NDArray[StoredScalar]) -> None:
        """Normalize a 3D volume (or 4D with one leading channel) and reset prompts.

        The array keeps its axis order; prompts and ``prediction`` index the same axes. The
        z-score uses the mean and sample standard deviation of the bounding box of nonzero voxels.
        """
        if image.dtype.kind not in "iuf":
            raise InvalidInputError("Input image must contain real numeric values")
        arr = np.asarray(image)
        if arr.ndim == 4:
            if arr.shape[0] != 1:
                raise InvalidInputError(f"Expected single-channel 4D image, got shape {arr.shape}")
            arr = arr[0]
        elif arr.ndim != 3:
            raise InvalidInputError(f"Expected 3D or (1, X, Y, Z) image, got ndim={arr.ndim}")
        if not np.all(np.isfinite(arr)):
            raise InvalidInputError("Input image contains NaN or Inf values")

        self._image = _normalized_image(arr)
        shape = (arr.shape[0], arr.shape[1], arr.shape[2])
        self._interactions = np.zeros((NUM_INTERACTION_CHANNELS, *shape), dtype=np.float16)
        self._target = np.zeros(shape, dtype=np.uint8)
        self._intensity = 1.0
        self._queued_centers = []
        self._queued_zooms = []

    def reset_interactions(self) -> None:
        """Clear all accumulated prompts and the current segmentation for the loaded image."""
        if self._interactions is not None:
            self._interactions.fill(0)
        if self._target is not None:
            self._target.fill(0)
        self._intensity = 1.0
        self._queued_centers = []
        self._queued_zooms = []

    def _require_ready(
        self,
    ) -> tuple[
        NNInteractiveResEncUNet, NDArray[np.float32], NDArray[np.float16], NDArray[np.uint8]
    ]:
        if self._net is None:
            raise RuntimeError("NNInteractiveSession is closed")
        if self._image is None or self._interactions is None or self._target is None:
            raise RuntimeError("Call set_image() before adding interactions")
        return self._net, self._image, self._interactions, self._target

    def _bump_intensity(self) -> None:
        """Raise the intensity new prompts are stored at by ``1 / interaction_decay``.

        Equivalent to decaying every older prompt, as upstream's
        ``_prepare_new_interaction_intensity``; the network input divides it back out.
        """
        if self.interaction_decay == 1.0:
            return
        self._intensity *= 1.0 / self.interaction_decay
        if self._intensity > _FP16_MAX and self._interactions is not None:
            scale = np.float32(_FP16_RENORM_TARGET / self._intensity)
            for ch in range(NUM_INTERACTION_CHANNELS):
                if ch != PREV_SEG_CH:
                    self._interactions[ch] = (
                        self._interactions[ch].astype(np.float32) * scale
                    ).astype(np.float16)
            self._intensity = _FP16_RENORM_TARGET

    def add_point_interaction(
        self,
        coordinates: Sequence[int],
        *,
        include_interaction: bool = True,
        run_prediction: bool = True,
    ) -> NDArray[np.uint8] | None:
        """Add one 3D point prompt at voxel index ``(x, y, z)`` and optionally predict."""
        _, img, inter, target = self._require_ready()
        if len(coordinates) != 3:
            raise InvalidInputError(f"Point coordinates must have length 3, got {len(coordinates)}")
        coords = [round(c) for c in coordinates]
        shape = (img.shape[0], img.shape[1], img.shape[2])
        if any(not 0 <= c < s for c, s in zip(coords, shape, strict=True)):
            raise InvalidInputError(f"Point {coords} lies outside image shape {shape}")

        self._queued_centers.append(coords)
        self._queued_zooms.append(1.0)
        self._bump_intensity()

        ch = POINT_SCRIBBLE_POS_CH if include_interaction else POINT_SCRIBBLE_NEG_CH
        r = self.point_radius
        dst_lo = [max(0, c - r) for c in coords]
        dst_hi = [min(s, c + r + 1) for c, s in zip(coords, shape, strict=True)]
        src_lo = [lo - (c - r) for lo, c in zip(dst_lo, coords, strict=True)]
        src_hi = [hi - (c - r) for hi, c in zip(dst_hi, coords, strict=True)]
        dst_sl = (
            slice(dst_lo[0], dst_hi[0]),
            slice(dst_lo[1], dst_hi[1]),
            slice(dst_lo[2], dst_hi[2]),
        )
        src_sl = (
            slice(src_lo[0], src_hi[0]),
            slice(src_lo[1], src_hi[1]),
            slice(src_lo[2], src_hi[2]),
        )
        stamped = (self._point_strel[src_sl] * np.float32(self._intensity)).astype(np.float16)
        np.maximum(inter[ch][dst_sl], stamped, out=inter[ch][dst_sl])

        if run_prediction:
            self._predict()
            return target
        return None

    def add_bbox_interaction(
        self,
        bbox_coords: Sequence[Sequence[int]],
        *,
        include_interaction: bool = True,
        run_prediction: bool = True,
    ) -> NDArray[np.uint8] | None:
        """Add one single-slice 2D box prompt ``[[x0, x1], [y0, y1], [z0, z1]]`` (half-open)."""
        _, img, inter, target = self._require_ready()
        if len(bbox_coords) != 3 or any(len(pair) != 2 for pair in bbox_coords):
            raise InvalidInputError("bbox_coords must be three [start, end) ranges")
        raw_sizes = [int(p[1]) - int(p[0]) for p in bbox_coords]
        if any(sz <= 0 for sz in raw_sizes):
            raise InvalidInputError(f"Bounding box has non-positive size: {bbox_coords}")
        if sum(sz == 1 for sz in raw_sizes) == 0:
            raise InvalidInputError(
                "nnInteractive v2.0 supports single-slice 2D bounding boxes only"
            )

        shape = (img.shape[0], img.shape[1], img.shape[2])
        clipped = _clip_bbox([[round(lo), round(hi)] for lo, hi in bbox_coords], shape)
        if clipped is None:
            raise InvalidInputError(f"Bounding box lies outside image shape {shape}")

        center, zoom = _patch_zoom(clipped)
        self._queued_centers.append(center)
        self._queued_zooms.append(zoom)
        self._bump_intensity()

        ch = BBOX_POS_CH if include_interaction else BBOX_NEG_CH
        inter[ch][_bbox_to_slices(clipped)] = np.float16(self._intensity)

        if run_prediction:
            self._predict()
            return target
        return None

    def _add_mask_interaction(
        self,
        mask: NDArray[np.generic],
        channel: int,
        *,
        run_prediction: bool,
    ) -> NDArray[np.uint8] | None:
        """Add a binarized (nonzero = 1) mask prompt, as upstream's ``_add_image_interaction``.

        An empty mask queues no patch and writes nothing, but still counts as an interaction: the
        intensity rises and, if asked, any patch queued earlier is predicted.
        """
        _, img, inter, target = self._require_ready()
        arr = checked_mask(mask)
        if arr.shape != img.shape:
            raise InvalidInputError(f"Mask shape {arr.shape} must match image shape {img.shape}")
        nz = nonzero_bbox(arr)
        if nz is not None:
            center, zoom = _patch_zoom(nz)
            self._queued_centers.append(center)
            self._queued_zooms.append(zoom)
        self._bump_intensity()

        if nz is not None:
            sl = _bbox_to_slices(nz)
            vals = (arr[sl] != 0).astype(np.float32) * np.float32(self._intensity)
            np.maximum(inter[channel][sl], vals.astype(np.float16), out=inter[channel][sl])

        if run_prediction:
            self._predict()
            return target
        return None

    def add_scribble_interaction(
        self,
        scribble_mask: NDArray[np.generic],
        *,
        include_interaction: bool = True,
        run_prediction: bool = True,
    ) -> NDArray[np.uint8] | None:
        """Add a 3D scribble mask prompt; nonzero voxels count as scribbled."""
        ch = POINT_SCRIBBLE_POS_CH if include_interaction else POINT_SCRIBBLE_NEG_CH
        return self._add_mask_interaction(scribble_mask, ch, run_prediction=run_prediction)

    def add_lasso_interaction(
        self,
        lasso_mask: NDArray[np.generic],
        *,
        include_interaction: bool = True,
        run_prediction: bool = True,
    ) -> NDArray[np.uint8] | None:
        """Add a 3D filled lasso mask prompt; nonzero voxels count as inside."""
        ch = LASSO_POS_CH if include_interaction else LASSO_NEG_CH
        return self._add_mask_interaction(lasso_mask, ch, run_prediction=run_prediction)

    def add_initial_seg_interaction(
        self,
        initial_seg: NDArray[np.generic],
        *,
        run_prediction: bool = False,
    ) -> NDArray[np.uint8] | None:
        """Reset prompts and seed the previous segmentation with ``initial_seg`` (nonzero = 1)."""
        _, img, inter, target = self._require_ready()
        arr = (checked_mask(initial_seg) != 0).astype(np.uint8)
        if arr.shape != img.shape:
            raise InvalidInputError(
                f"Initial seg shape {arr.shape} must match image shape {img.shape}"
            )
        self.reset_interactions()
        target[:] = arr
        inter[PREV_SEG_CH][:] = arr.astype(np.float16)
        if run_prediction:
            nz = nonzero_bbox(arr)
            if nz is not None:
                center, zoom = _patch_zoom(nz)
                self._queued_centers.append(center)
                self._queued_zooms.append(zoom)
                self._predict(force_full_refine=True)
            return target
        return None

    def _normalize_prompt(self, crop: array) -> array:
        """Undo the intensity scaling of a float16 prompt crop, rounding as upstream does.

        Upstream divides the float16 crop in place by the intensity: each value is divided in
        float32 and rounded back to float16. The network then sees that float16 value.
        """
        if self._intensity == 1.0:
            return crop
        divisor = float(np.float32(self._intensity))
        return (crop.astype(mx.float32) / divisor).astype(mx.float16)

    def _build_network_input(
        self, center: list[int], zoom_out_factor: float
    ) -> tuple[array, tuple[int, int, int], list[list[int]], array]:
        """Build the 8-channel patch for ``center`` at ``zoom_out_factor``.

        At a zoom above one, the crop of ``PATCH_SIZE * zoom`` voxels is reduced to the patch
        without materializing it: the image by trilinear resizing of the voxels the kernel reads,
        each prompt channel by dilation (points, scribbles) and area averaging around its nonzero
        voxels, and the previous segmentation also by nearest sampling for the border check.
        """
        _, img, inter, _ = self._require_ready()
        scaled_size = (
            round(PATCH_SIZE[0] * zoom_out_factor),
            round(PATCH_SIZE[1] * zoom_out_factor),
            round(PATCH_SIZE[2] * zoom_out_factor),
        )
        scaled_bbox = [
            [c - p // 2, c + p // 2 + p % 2] for c, p in zip(center, scaled_size, strict=True)
        ]
        zoomed = scaled_size != PATCH_SIZE

        channels: list[array] = []
        if zoomed:
            max_pool_ks = round_to_nearest_odd(zoom_out_factor * 2.0 - 1.0)
            channels.append(trilinear_resize_crop(img, scaled_bbox, PATCH_SIZE))
            previous_prediction = nearest_resize_crop(inter[PREV_SEG_CH], scaled_bbox, PATCH_SIZE)
            for ch in range(NUM_INTERACTION_CHANNELS):
                kernel = max_pool_ks if ch in DILATION_CHANNELS else 1
                # Upstream writes the resized prompt channels into a float16 buffer.
                c_arr = area_resize_crop(inter[ch], scaled_bbox, PATCH_SIZE, kernel)
                c_arr = c_arr.astype(mx.float16)
                if ch != PREV_SEG_CH:
                    c_arr = self._normalize_prompt(c_arr)
                mx.eval(c_arr)
                channels.append(c_arr)
        else:
            channels.append(mx.array(_crop_and_pad_3d(img, scaled_bbox)))
            previous_prediction = mx.array(_crop_and_pad_3d(inter[PREV_SEG_CH], scaled_bbox))
            for ch in range(NUM_INTERACTION_CHANNELS):
                c_arr = (
                    previous_prediction
                    if ch == PREV_SEG_CH
                    else self._normalize_prompt(mx.array(_crop_and_pad_3d(inter[ch], scaled_bbox)))
                )
                channels.append(c_arr)

        stacked = mx.stack(channels, axis=-1)[None, ...]
        return stacked, scaled_size, scaled_bbox, previous_prediction

    def _run_network(self, patch_nhwdc: array) -> array:
        """Foreground logit minus background logit per voxel; positive where the object is."""
        net, _, _, _ = self._require_ready()
        logits = net(patch_nhwdc)[0]
        margin = logits[..., 1] - logits[..., 0]
        mx.eval(margin)
        return margin

    def _run_network_binary(self, patch_nhwdc: array) -> array:
        pred = (self._run_network(patch_nhwdc) > 0).astype(mx.float32)
        mx.eval(pred)
        return pred

    @staticmethod
    def _detect_change_at_border(
        pred: array,
        prev_pred: array,
        *,
        abs_threshold: float = 1500.0,
        rel_threshold: float = 0.2,
        min_threshold: float = 100.0,
    ) -> bool:
        faces: list[tuple[array, array]] = [
            (prev_pred[0, :, :], pred[0, :, :]),
            (prev_pred[-1, :, :], pred[-1, :, :]),
            (prev_pred[:, 0, :], pred[:, 0, :]),
            (prev_pred[:, -1, :], pred[:, -1, :]),
            (prev_pred[:, :, 0], pred[:, :, 0]),
            (prev_pred[:, :, -1], pred[:, :, -1]),
        ]
        scalars: list[array] = []
        for s_prev, s_curr in faces:
            scalars.append(mx.sum(s_prev))
            scalars.append(mx.sum(s_curr))
            scalars.append(mx.sum((s_prev != s_curr).astype(mx.float32)))
        stacked = mx.stack(scalars)
        mx.eval(stacked)
        vals = np.asarray(stacked, dtype=np.float32).tolist()
        for i in range(0, len(vals), 3):
            p_prev, p_curr, p_diff = vals[i], vals[i + 1], vals[i + 2]
            rel = max(p_prev, p_curr) / max(min(p_prev, p_curr), 1e-5) - 1.0
            if p_diff > abs_threshold:
                return True
            if p_diff > min_threshold and rel > rel_threshold:
                return True
        return False

    def _predict(self, *, force_full_refine: bool = False) -> None:
        _, img, inter, target = self._require_ready()
        if not self._queued_centers:
            return
        center = self._queued_centers[-1]
        zoom = min(MAX_AUTOZOOM_FACTOR, self._queued_zooms[-1])

        net_in, scaled_size, scaled_bbox, prev_pred = self._build_network_input(center, zoom)
        pred = self._run_network_binary(net_in)
        has_change = self._detect_change_at_border(pred, prev_pred)

        while has_change and self.do_autozoom:
            if zoom >= MAX_AUTOZOOM_FACTOR:
                break
            zoom = min(MAX_AUTOZOOM_FACTOR, zoom * AUTOZOOM_GROWTH_FACTOR)
            net_in, scaled_size, scaled_bbox, prev_pred = self._build_network_input(center, zoom)
            pred = self._run_network_binary(net_in)
            has_change = self._detect_change_at_border(pred, prev_pred)

        if zoom == 1.0:
            pred_np = np.asarray(pred, dtype=np.uint8)
            _paste_3d(inter[PREV_SEG_CH], pred_np, scaled_bbox)
            _paste_3d(target, pred_np, scaled_bbox)
        else:
            # Only the in-image part of the coarse prediction is ever read (diff map and refinement
            # context), so only that part is upsampled.
            seen = _clip_bbox(scaled_bbox, (img.shape[0], img.shape[1], img.shape[2]))
            assert seen is not None, "the prediction center lies inside the image"
            region = _bbox_to_local(seen, scaled_bbox)
            if pred.shape != scaled_size:
                coarse_mx = trilinear_interpolate_3d(pred, scaled_size, region) >= 0.5
            else:
                coarse_mx = pred[_bbox_to_slices(region)]
            mx.eval(coarse_mx)
            coarse_np = np.asarray(coarse_mx, dtype=np.uint8)
            bboxes = self._plan_refinement_bboxes(coarse_np, seen, center, force_full_refine)
            self._refine_coarse(bboxes, coarse_np, seen)

        self._queued_centers = []
        self._queued_zooms = []
        mx.clear_cache()

    def _plan_refinement_bboxes(
        self,
        coarse_seen: NDArray[np.uint8],
        seen: list[list[int]],
        center: list[int],
        force_full_refine: bool,
    ) -> list[list[list[int]]]:
        """Plan refinement patches over where the coarse prediction changed the segmentation.

        ``coarse_seen`` is the upsampled coarse prediction on ``seen``, the in-image part of the
        zoomed crop.
        """
        _, _, inter, _ = self._require_ready()
        fallback = [[[c - p // 2, c - p // 2 + p] for c, p in zip(center, PATCH_SIZE, strict=True)]]
        planning = seen
        if force_full_refine:
            planning = _union_bboxes([seen, nonzero_bbox(inter[PREV_SEG_CH])])
        if planning is None:
            return fallback

        plan_shape = (
            planning[0][1] - planning[0][0],
            planning[1][1] - planning[1][0],
            planning[2][1] - planning[2][0],
        )
        diff_u8 = np.zeros(plan_shape, dtype=np.uint8)
        seen_in_plan = _bbox_to_slices(_bbox_to_local(seen, planning))
        diff_seen = diff_u8[seen_in_plan]
        np.not_equal(coarse_seen, inter[PREV_SEG_CH][_bbox_to_slices(seen)], out=diff_seen)

        # Morphological opening (erosion then dilation with a 5x5x5 cube) as upstream. Only the
        # nonzero bbox grown by the radius can change: elsewhere every window holds zeros, and the
        # zero margin reproduces the replicated border of the whole region.
        nz = nonzero_bbox(diff_seen)
        if nz is not None:
            grown = _bbox_to_slices(
                [
                    [max(0, lb - 2), min(s, ub + 2)]
                    for (lb, ub), s in zip(nz, diff_seen.shape, strict=True)
                ]
            )
            diff_mx = mx.array(diff_seen[grown])
            diff_mx = iterative_3x3_same_padding_pool3d(diff_mx, 5, use_min_pool=True)
            diff_mx = iterative_3x3_same_padding_pool3d(diff_mx, 5, use_min_pool=False)
            mx.eval(diff_mx)
            diff_seen[grown] = np.asarray(diff_mx, dtype=np.uint8)

        if force_full_refine:
            diff_u8[inter[PREV_SEG_CH][_bbox_to_slices(planning)] > 0.5] = 1

        local_boxes = generate_bounding_boxes(
            diff_u8, bbox_size=PATCH_SIZE, stride="auto", margin=REFINEMENT_MARGIN, max_depth=3
        )
        if not local_boxes:
            return fallback
        boxes = [
            [[lb + p[0], ub + p[0]] for (lb, ub), p in zip(box, planning, strict=True)]
            for box in local_boxes
        ]
        if not force_full_refine:
            prompt_box = uncovered_prompt_box(center, boxes)
            if prompt_box is not None:
                # Last, so its prediction wins where patches overlap.
                boxes.append(prompt_box)
        return boxes

    def _refine_coarse(
        self,
        bboxes: list[list[list[int]]],
        coarse_seen: NDArray[np.uint8],
        seen: list[list[int]],
    ) -> None:
        """Refine each planned patch at full resolution, in order, and commit only those patches.

        A working copy of the previous segmentation over the patches' hull starts from the stored
        channel with the coarse prediction injected on ``seen``. Each patch's foreground
        probability ``p`` is blended into it as ``w * p + (1 - w) * value``, where ``w`` is 1 in
        the patch interior and falls to 0 at its border, so patches leave no seams. The next
        patch's input and the committed mask use the copy thresholded at 0.5; it is float16, as
        upstream's. The image and the other prompt channels are read per patch.
        """
        _, img, inter, target = self._require_ready()
        shape = (img.shape[0], img.shape[1], img.shape[2])
        hull = _union_bboxes(bboxes)
        if hull is None:
            return
        hull_shape = (hull[0][1] - hull[0][0], hull[1][1] - hull[1][0], hull[2][1] - hull[2][0])
        work = np.zeros(hull_shape, dtype=np.float16)
        valid = _clip_bbox(hull, shape)
        if valid is not None:
            work[_bbox_to_slices(_bbox_to_local(valid, hull))] = inter[PREV_SEG_CH][
                _bbox_to_slices(valid)
            ]
        _paste_3d(work, coarse_seen, _bbox_to_local(seen, hull))

        fade = _refinement_fade_weights()
        for box in bboxes:
            sl = _bbox_to_slices(_bbox_to_local(box, hull))
            old = mx.array(work[sl]).astype(mx.float32)
            channels: list[array] = [mx.array(_crop_and_pad_3d(img, box))]
            for ch in range(NUM_INTERACTION_CHANNELS):
                if ch == PREV_SEG_CH:
                    channels.append((old > 0.5).astype(mx.float32))
                    continue
                channels.append(self._normalize_prompt(mx.array(_crop_and_pad_3d(inter[ch], box))))
            patch = mx.stack(channels, axis=-1)[None, ...]
            delta = mx.sigmoid(self._run_network(patch)) - old
            for weight in fade:
                delta = delta * weight
            blended = (delta + old).astype(mx.float16)
            mx.eval(blended)
            work[sl] = np.asarray(blended)

        for box in bboxes:
            refined_u8 = (work[_bbox_to_slices(_bbox_to_local(box, hull))] > 0.5).astype(np.uint8)
            _paste_3d(inter[PREV_SEG_CH], refined_u8, box)
            _paste_3d(target, refined_u8, box)

    def close(self) -> None:
        """Release model weights and clear the MLX cache."""
        self._image = None
        self._interactions = None
        self._target = None
        if self._net is not None:
            self._net = None
            mx.clear_cache()

    def __enter__(self) -> NNInteractiveSession:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
