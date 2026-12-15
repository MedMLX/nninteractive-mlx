"""MLX and NumPy geometric, interpolation, and morphological ops for nnInteractive.

The zoomed (AutoZoom) network input is defined on a zero-padded crop of up to 768^3 voxels, but
the crop is never materialized: ``trilinear_resize_crop`` and ``nearest_resize_crop`` gather only
the voxels their kernels read, and ``area_resize_crop`` dilates and averages only the
neighborhood of a channel's nonzero voxels. Each equals its dense definition on the padded crop.
"""

from __future__ import annotations

from functools import lru_cache
from math import ceil, floor
from typing import TYPE_CHECKING

import numpy as np
from medmlx_core.runtime import import_mlx
from numpy.typing import NDArray

if TYPE_CHECKING:
    from mlx.core import array

mx = import_mlx()

type Box = list[list[int]]
type IndexArray = NDArray[np.int64]


def round_to_nearest_odd(number: float) -> int:
    """Round a positive scalar to an odd integer exactly as nnInteractive's ``rounding.py``."""
    cl = ceil(number)
    fl = floor(number)
    if cl % 2 == 1:
        return cl
    if fl % 2 == 1:
        return fl
    return round(number) + 1


@lru_cache(maxsize=8)
def build_point_strel(radius: int, use_distance_transform: bool = True) -> NDArray[np.float32]:
    """Build a 3D spherical point prompt kernel matching nnInteractive's ``build_point``."""
    r = int(radius)
    coords = np.arange(-r, r + 1, dtype=np.int32)
    zz, yy, xx = np.meshgrid(coords, coords, coords, indexing="ij")
    sphere = (zz * zz + yy * yy + xx * xx) <= (r * r)
    if not use_distance_transform:
        return sphere.astype(np.float32)
    pad = np.pad(sphere, 1, mode="constant", constant_values=False)
    inside = np.argwhere(pad)
    outside = np.argwhere(~pad)
    d2 = np.sum((inside[:, None, :] - outside[None, :, :]) ** 2, axis=-1)
    edt_pad = np.zeros(pad.shape, dtype=np.float64)
    edt_pad[inside[:, 0], inside[:, 1], inside[:, 2]] = np.sqrt(np.min(d2, axis=1))
    edt = edt_pad[1:-1, 1:-1, 1:-1]
    peak = float(edt.max())
    if peak > 0.0:
        edt /= peak
    return edt.astype(np.float32)


def _replicate_pad_1d(x: array, axis: int, before: int, after: int) -> array:
    if before == 0 and after == 0:
        return x
    pad_width = [(0, 0)] * x.ndim
    pad_width[axis] = (before, after)
    return mx.pad(x, pad_width, mode="edge")


def _window_extreme_1d(acc: array, axis: int, kernel_size: int, *, use_min: bool) -> array:
    """Valid 1D sliding max/min of width ``kernel_size`` via doubling shifts."""
    width = 1
    while width < kernel_size:
        step = min(width, kernel_size - width)
        n = acc.shape[axis] - step
        left_slice = [slice(None)] * acc.ndim
        right_slice = [slice(None)] * acc.ndim
        left_slice[axis] = slice(0, n)
        right_slice[axis] = slice(step, step + n)
        a = acc[tuple(left_slice)]
        b = acc[tuple(right_slice)]
        acc = mx.minimum(a, b) if use_min else mx.maximum(a, b)
        width += step
    return acc


def iterative_3x3_same_padding_pool3d(
    x: array, kernel_size: int, *, use_min_pool: bool = False
) -> array:
    """Exact separable 3D max/min pooling with border replication matching nnInteractive.

    Accepts a 3D array ``(D, H, W)``.
    """
    if kernel_size % 2 != 1 or kernel_size < 1:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
    if kernel_size == 1:
        return x
    r = (kernel_size - 1) // 2
    acc = x
    for axis in (0, 1, 2):
        acc = _replicate_pad_1d(acc, axis, r, r)
        acc = _window_extreme_1d(acc, axis, kernel_size, use_min=use_min_pool)
    return acc


def _ceil_div(a: int, b: int) -> int:
    return -((-a) // b)


def _bbox_shape(bbox: Box) -> tuple[int, int, int]:
    return bbox[0][1] - bbox[0][0], bbox[1][1] - bbox[1][0], bbox[2][1] - bbox[2][0]


def _gather_padded(
    volume: NDArray[np.generic], bbox: Box, indices: tuple[IndexArray, IndexArray, IndexArray]
) -> NDArray[np.generic]:
    """Return ``crop[np.ix_(*indices)]`` of the zero-padded crop ``bbox`` without building the crop.

    ``indices`` are crop-relative per-axis indices; those that fall outside ``volume`` read zero.
    """
    out = np.zeros((len(indices[0]), len(indices[1]), len(indices[2])), dtype=volume.dtype)
    glob = [ix + b[0] for ix, b in zip(indices, bbox, strict=True)]
    keep = [(g >= 0) & (g < s) for g, s in zip(glob, volume.shape, strict=True)]
    if all(bool(k.any()) for k in keep):
        src = volume[np.ix_(glob[0][keep[0]], glob[1][keep[1]], glob[2][keep[2]])]
        out[np.ix_(keep[0], keep[1], keep[2])] = src
    return out


def _linear_plan(in_size: int, out_size: int) -> tuple[IndexArray, IndexArray, NDArray[np.float32]]:
    """Source indices and weights of 1D linear resizing with PyTorch ``align_corners=False``.

    Float32 host arithmetic, operation for operation the same as the device formula it replaced:
    ``clip((o + 0.5) * float32(in / out) - 0.5, 0, in - 1)``.
    """
    scale = np.float32(in_size / out_size)
    coords = (np.arange(out_size, dtype=np.float32) + np.float32(0.5)) * scale - np.float32(0.5)
    coords = np.clip(coords, np.float32(0.0), np.float32(in_size - 1))
    i0 = np.floor(coords).astype(np.int64)
    i1 = np.minimum(i0 + 1, in_size - 1)
    w = coords - i0.astype(np.float32)
    return i0, i1, w


def _blend_axis(
    x: array, i0: IndexArray, i1: IndexArray, w: NDArray[np.float32], axis: int
) -> array:
    w_shape = [1] * x.ndim
    w_shape[axis] = len(w)
    wv = mx.reshape(mx.array(w), tuple(w_shape))
    v0 = mx.take(x, mx.array(i0.astype(np.int32)), axis=axis)
    v1 = mx.take(x, mx.array(i1.astype(np.int32)), axis=axis)
    return v0 * (1.0 - wv) + v1 * wv


def trilinear_interpolate_3d(
    x: array, target_shape: tuple[int, int, int], region: Box | None = None
) -> array:
    """3D trilinear resize matching ``F.interpolate(..., mode='trilinear', align_corners=False)``.

    Separable in float32, axis 0 first. ``region`` (half-open output ranges per axis) computes only
    that part of the output, with the same values the full resize has there.
    """
    out = x.astype(mx.float32)
    for axis, size in enumerate(target_shape):
        lo, hi = (0, size) if region is None else (region[axis][0], region[axis][1])
        in_size = out.shape[axis]
        if in_size == size:
            if (lo, hi) != (0, size):
                sl = [slice(None)] * 3
                sl[axis] = slice(lo, hi)
                out = out[tuple(sl)]
            continue
        i0, i1, w = _linear_plan(in_size, size)
        out = _blend_axis(out, i0[lo:hi], i1[lo:hi], w[lo:hi], axis)
    return out


def trilinear_resize_crop(
    volume: NDArray[np.float32], bbox: Box, target_shape: tuple[int, int, int]
) -> array:
    """Trilinear resize of the zero-padded crop ``bbox`` of ``volume`` to ``target_shape``.

    Equals ``trilinear_interpolate_3d`` on the padded crop, bit for bit, but transfers only the
    voxels the kernel reads (at most two per output index and axis).
    """
    in_shape = _bbox_shape(bbox)
    needed: list[IndexArray] = []
    plans: list[tuple[IndexArray, IndexArray, NDArray[np.float32]] | None] = []
    for in_size, out_size in zip(in_shape, target_shape, strict=True):
        if in_size == out_size:
            needed.append(np.arange(in_size, dtype=np.int64))
            plans.append(None)
            continue
        i0, i1, w = _linear_plan(in_size, out_size)
        used = np.union1d(i0, i1)
        needed.append(used)
        plans.append((np.searchsorted(used, i0), np.searchsorted(used, i1), w))
    compact = _gather_padded(volume, bbox, (needed[0], needed[1], needed[2]))
    out = mx.array(compact.astype(np.float32, copy=False))
    for axis, plan in enumerate(plans):
        if plan is not None:
            out = _blend_axis(out, plan[0], plan[1], plan[2], axis)
    return out


def _nearest_indices(in_size: int, out_size: int) -> IndexArray:
    """Source indices of ``F.interpolate(mode='nearest')``: ``floor(o * float32(in / out))``."""
    if in_size == out_size:
        return np.arange(in_size, dtype=np.int64)
    scale = np.float32(in_size / out_size)
    idx = np.floor(np.arange(out_size, dtype=np.float32) * scale).astype(np.int64)
    return np.minimum(idx, in_size - 1)


def nearest_resize_crop(
    volume: NDArray[np.generic], bbox: Box, target_shape: tuple[int, int, int]
) -> array:
    """Nearest-neighbor resize of the zero-padded crop ``bbox`` of ``volume`` as float32."""
    in_shape = _bbox_shape(bbox)
    idx = [_nearest_indices(s, p) for s, p in zip(in_shape, target_shape, strict=True)]
    gathered = _gather_padded(volume, bbox, (idx[0], idx[1], idx[2]))
    return mx.array(gathered.astype(np.float32))


def _area_windows(in_size: int, out_size: int) -> tuple[IndexArray, IndexArray]:
    """Starts and lengths of the area windows ``[floor(o * S / P), ceil((o + 1) * S / P))``."""
    o = np.arange(out_size, dtype=np.int64)
    start = (o * in_size) // out_size
    end = -((-(o + 1) * in_size) // out_size)
    return start, end - start


def _area_sum(x: array, windows: list[tuple[IndexArray, IndexArray]]) -> array:
    """Average ``x`` over one 3D window per output voxel, with PyTorch's CPU arithmetic.

    ``windows`` gives per axis the window starts (indices into ``x``) and lengths. Like
    ``adaptive_avg_pool3d`` on CPU, each window is summed in float32 in (depth, height, width)
    order and then divided by its depth, height and width in turn. The result depends only on the
    window's values, not on where ``x`` was cropped.
    """
    plans: list[tuple[list[array], list[array]]] = []
    lengths: list[array] = []
    for axis, (start, length) in enumerate(windows):
        shape = [1, 1, 1]
        shape[axis] = len(start)
        size = x.shape[axis]
        idx = [
            mx.array(np.minimum(start + t, size - 1).astype(np.int32))
            for t in range(int(length.max()))
        ]
        masks = [mx.reshape(mx.array(length > t), tuple(shape)) for t in range(int(length.max()))]
        plans.append((idx, masks))
        lengths.append(mx.reshape(mx.array(length.astype(np.float32)), tuple(shape)))
    (idx_d, mask_d), (idx_h, mask_h), (idx_w, mask_w) = plans
    acc = mx.zeros((len(windows[0][0]), len(windows[1][0]), len(windows[2][0])), dtype=mx.float32)
    for td, md in zip(idx_d, mask_d, strict=True):
        plane = mx.take(x, td, axis=0)
        for th, mh in zip(idx_h, mask_h, strict=True):
            row = mx.take(plane, th, axis=1)
            for tw, mw in zip(idx_w, mask_w, strict=True):
                vals = mx.take(row, tw, axis=2).astype(mx.float32)
                acc = acc + mx.where(md & mh & mw, vals, 0.0)
        mx.eval(acc)
    return acc / lengths[0] / lengths[1] / lengths[2]


def area_interpolate_3d(x: array, target_shape: tuple[int, int, int]) -> array:
    """3D area resize matching ``F.interpolate(..., mode='area')`` on CPU in float32."""
    windows = [
        _area_windows(s, p)
        for s, p in zip((x.shape[0], x.shape[1], x.shape[2]), target_shape, strict=True)
    ]
    return _area_sum(x, windows)


def area_resize_crop(
    volume: NDArray[np.float16],
    bbox: Box,
    target_shape: tuple[int, int, int],
    kernel_size: int = 1,
) -> array:
    """Area resize of the zero-padded crop ``bbox`` of a nonnegative ``volume``, dilated first.

    Equals ``area_interpolate_3d(iterative_3x3_same_padding_pool3d(crop, kernel_size))`` on the
    padded crop, bit for bit, while touching only the neighborhood of the nonzero voxels, as in
    nnInteractive's ``utils/sparse_resample.py``:

    * ``B`` is the bounding box of the nonzero voxels and ``D`` is ``B`` grown by the dilation
      radius and clipped to the crop. Outside ``D`` the dilated crop is zero; inside, dilating
      ``D`` alone with replicated borders gives the same values, because ``D``'s edges are either
      the crop's edges or zero voxels next to zero voxels.
    * Only outputs whose window meets ``D`` can be nonzero. Their windows lie in ``W``, the only
      region materialized; every other output is zero.
    """
    in_shape = _bbox_shape(bbox)
    out = mx.zeros(target_shape, dtype=mx.float32)
    valid = [[max(0, lb), min(ub, s)] for (lb, ub), s in zip(bbox, volume.shape, strict=True)]
    if any(ub <= lb for lb, ub in valid):
        return out
    nz = nonzero_bbox(volume[tuple(slice(lb, ub) for lb, ub in valid)])
    if nz is None:
        return out
    # Nonzero box in crop coordinates.
    b = [
        [lb + v[0] - c[0], ub + v[0] - c[0]] for (lb, ub), v, c in zip(nz, valid, bbox, strict=True)
    ]
    radius = (kernel_size - 1) // 2
    dil = [
        [max(0, lb - radius), min(s, ub + radius)] for (lb, ub), s in zip(b, in_shape, strict=True)
    ]
    fp: Box = []
    win: Box = []
    for (d0, d1), s, p in zip(dil, in_shape, target_shape, strict=True):
        o0, o1 = (d0 * p) // s, _ceil_div(d1 * p, s)
        fp.append([o0, o1])
        win.append([(o0 * s) // p, _ceil_div(o1 * s, p)])
    tmp = np.zeros(_bbox_shape(win), dtype=volume.dtype)
    src = tuple(slice(lb + c[0], ub + c[0]) for (lb, ub), c in zip(b, bbox, strict=True))
    dst = tuple(slice(lb - w[0], ub - w[0]) for (lb, ub), w in zip(b, win, strict=True))
    tmp[dst] = volume[src]
    x = mx.array(tmp)
    if radius:
        dl = tuple(slice(lb - w[0], ub - w[0]) for (lb, ub), w in zip(dil, win, strict=True))
        x[dl] = iterative_3x3_same_padding_pool3d(x[dl], kernel_size)
    windows: list[tuple[IndexArray, IndexArray]] = []
    for (o0, o1), (w0, _), s, p in zip(fp, win, in_shape, target_shape, strict=True):
        start, length = _area_windows(s, p)
        windows.append((start[o0:o1] - w0, length[o0:o1]))
    region = _area_sum(x, windows)
    pad = [(o0, p - o1) for (o0, o1), p in zip(fp, target_shape, strict=True)]
    return mx.pad(region, pad)


def nonzero_bbox(arr: NDArray[np.generic]) -> Box | None:
    """Return half-open ``[[x0, x1], [y0, y1], [z0, z1]]`` of nonzero voxels, or ``None``."""
    yz = np.any(arr != 0, axis=0)
    if not np.any(yz):
        return None
    px = np.flatnonzero(np.any(arr != 0, axis=(1, 2)))
    py = np.flatnonzero(np.any(yz, axis=1))
    pz = np.flatnonzero(np.any(yz, axis=0))
    return [
        [int(px[0]), int(px[-1]) + 1],
        [int(py[0]), int(py[-1]) + 1],
        [int(pz[0]), int(pz[-1]) + 1],
    ]


def generate_bounding_boxes(
    mask: NDArray[np.uint8],
    bbox_size: tuple[int, int, int] = (192, 192, 192),
    stride: tuple[int, int, int] | str = "auto",
    margin: tuple[int, int, int] = (24, 24, 24),
    max_depth: int = 3,
    current_depth: int = 0,
) -> list[Box]:
    """Greedy set-cover of nonzero voxels in ``mask`` with overlapping ``bbox_size`` boxes.

    Port of nnInteractive's ``utils/bboxes.py``: candidate centers on a stride grid inside the
    mask, greedy best-coverage selection, and ``random_sampling_fallback`` for what remains
    (25 samples per box past the recursion limit, 10 after the greedy pass).
    """
    if not np.any(mask):
        return []
    if current_depth > max_depth:
        return random_sampling_fallback(mask, bbox_size, margin, 25)

    half = [bs // 2 for bs in bbox_size]
    end_off = [bs - hs for bs, hs in zip(bbox_size, half, strict=True)]

    bb = nonzero_bbox(mask)
    if bb is None:
        return []
    min_c = [b[0] for b in bb]
    max_c = [b[1] - 1 for b in bb]

    if isinstance(stride, str):
        if stride != "auto":
            raise ValueError(f"stride must be 'auto' or three integers, got {stride!r}")
        stride_vals = [max(1, round((hi - lo) / 4)) for lo, hi in zip(min_c, max_c, strict=True)]
    else:
        stride_vals = [int(s) for s in stride]

    ranges = [
        np.arange(
            max(0, min_c[d]), min(mask.shape[d], max_c[d] + 1), stride_vals[d], dtype=np.int64
        )
        for d in range(3)
    ]
    gx, gy, gz = np.meshgrid(ranges[0], ranges[1], ranges[2], indexing="ij")
    coords = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    potential = coords[mask[coords[:, 0], coords[:, 1], coords[:, 2]] != 0]

    if len(potential) == 0:
        next_stride = (
            max(1, stride_vals[0] // 2),
            max(1, stride_vals[1] // 2),
            max(1, stride_vals[2] // 2),
        )
        return generate_bounding_boxes(
            mask, bbox_size, next_stride, margin, max_depth, current_depth + 1
        )

    uncovered = (mask != 0).astype(np.uint8, copy=True)
    bboxes: list[Box] = []
    sx, sy, sz = mask.shape

    while len(potential) > 0 and np.any(uncovered):
        best_idx = -1
        best_cov = 0
        best_bounds = (0, 0, 0, 0, 0, 0)
        for idx in range(len(potential)):
            cx, cy, cz = int(potential[idx, 0]), int(potential[idx, 1]), int(potential[idx, 2])
            x0 = max(0, cx - half[0] + margin[0])
            x1 = min(sx, cx + end_off[0] - margin[0])
            y0 = max(0, cy - half[1] + margin[1])
            y1 = min(sy, cy + end_off[1] - margin[1])
            z0 = max(0, cz - half[2] + margin[2])
            z1 = min(sz, cz + end_off[2] - margin[2])
            cov = int(uncovered[x0:x1, y0:y1, z0:z1].sum())
            if cov > best_cov:
                best_cov = cov
                best_idx = idx
                best_bounds = (x0, x1, y0, y1, z0, z1)
        if best_cov == 0:
            break
        cx, cy, cz = (
            int(potential[best_idx, 0]),
            int(potential[best_idx, 1]),
            int(potential[best_idx, 2]),
        )
        bboxes.append(
            [
                [cx - half[0], cx + end_off[0]],
                [cy - half[1], cy + end_off[1]],
                [cz - half[2], cz + end_off[2]],
            ]
        )
        x0, x1, y0, y1, z0, z1 = best_bounds
        uncovered[x0:x1, y0:y1, z0:z1] = 0
        keep = uncovered[potential[:, 0], potential[:, 1], potential[:, 2]] > 0
        potential = potential[keep]

    if np.any(uncovered):
        bboxes.extend(random_sampling_fallback(uncovered, bbox_size, margin, 10))
    return bboxes


def random_sampling_fallback(
    mask: NDArray[np.uint8],
    bbox_size: tuple[int, int, int] = (192, 192, 192),
    margin: tuple[int, int, int] = (10, 10, 10),
    n_samples: int = 25,
    seed: int = 0,
) -> list[Box]:
    """Cover the nonzero voxels of ``mask`` with boxes centered on sampled nonzero voxels.

    Port of nnInteractive's ``random_sampling_fallback``: a generator seeded with ``seed`` on
    every call draws ``n_samples`` voxel indices (``rng.integers``, with replacement) per box and
    keeps the first sample with the largest coverage. ``mask`` is not modified.
    """
    rng = np.random.default_rng(seed)
    half = [bs // 2 for bs in bbox_size]
    end_off = [bs - hs for bs, hs in zip(bbox_size, half, strict=True)]
    rem = (mask != 0).astype(np.uint8, copy=True)
    bboxes: list[Box] = []
    sx, sy, sz = rem.shape

    while np.any(rem):
        indices = np.argwhere(rem)
        best: tuple[int, int, int] | None = None
        best_cov = 0
        best_bounds = (0, 0, 0, 0, 0, 0)
        for _ in range(n_samples):
            idx = int(rng.integers(len(indices)))
            cx, cy, cz = int(indices[idx, 0]), int(indices[idx, 1]), int(indices[idx, 2])
            x0 = max(0, cx - half[0] + margin[0])
            x1 = min(sx, cx + end_off[0] - margin[0])
            y0 = max(0, cy - half[1] + margin[1])
            y1 = min(sy, cy + end_off[1] - margin[1])
            z0 = max(0, cz - half[2] + margin[2])
            z1 = min(sz, cz + end_off[2] - margin[2])
            cov = int(rem[x0:x1, y0:y1, z0:z1].sum())
            if cov > best_cov:
                best_cov = cov
                best = (cx, cy, cz)
                best_bounds = (x0, x1, y0, y1, z0, z1)
        if best is None:
            raise ValueError(f"margin {margin} leaves boxes of size {bbox_size} covering nothing")
        cx, cy, cz = best
        bboxes.append(
            [
                [cx - half[0], cx + end_off[0]],
                [cy - half[1], cy + end_off[1]],
                [cz - half[2], cz + end_off[2]],
            ]
        )
        x0, x1, y0, y1, z0, z1 = best_bounds
        rem[x0:x1, y0:y1, z0:z1] = 0
    return bboxes
