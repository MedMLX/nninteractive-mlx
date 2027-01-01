"""Contract, geometry, and numerical tests for nnInteractive v2.0 MLX."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import mlx.nn as nn
import numpy as np
import pytest
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.runtime import import_mlx
from medmlx_core.volumes import write_volume

from nninteractive_mlx.medmlx import run
from nninteractive_mlx.network import fast_up2x
from nninteractive_mlx.ops import (
    area_resize_crop,
    build_point_strel,
    generate_bounding_boxes,
    iterative_3x3_same_padding_pool3d,
    nearest_resize_crop,
    nonzero_bbox,
    random_sampling_fallback,
    round_to_nearest_odd,
    trilinear_interpolate_3d,
    trilinear_resize_crop,
)
from nninteractive_mlx.prompts import MaskPrompt, SliceBox, admit_prompts

mx = import_mlx()


def _np(x: object) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
    return np.asarray(x, dtype=np.float32)


def _padded_crop(volume: np.ndarray, bbox: list[list[int]]) -> np.ndarray:
    crop = np.zeros([ub - lb for lb, ub in bbox], dtype=volume.dtype)
    valid = [[max(0, lb), min(ub, s)] for (lb, ub), s in zip(bbox, volume.shape, strict=True)]
    dst = tuple(slice(lb - b[0], ub - b[0]) for (lb, ub), b in zip(valid, bbox, strict=True))
    crop[dst] = volume[tuple(slice(lb, ub) for lb, ub in valid)]
    return crop


def _dense_area_3d(
    x: np.ndarray, target_shape: tuple[int, int, int]
) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
    arr = x.astype(np.float32)
    starts: list[np.ndarray] = []
    lengths: list[np.ndarray] = []
    for s, p in zip(arr.shape, target_shape, strict=True):
        o = np.arange(p)
        lo = (o * s) // p
        hi = ((o + 1) * s + p - 1) // p
        starts.append(lo)
        lengths.append(hi - lo)
    acc = np.zeros(target_shape, dtype=np.float32)
    for td in range(int(lengths[0].max())):
        id_ = np.minimum(starts[0] + td, arr.shape[0] - 1)
        md = (td < lengths[0])[:, None, None]
        for th in range(int(lengths[1].max())):
            ih = np.minimum(starts[1] + th, arr.shape[1] - 1)
            mh = (th < lengths[1])[None, :, None]
            for tw in range(int(lengths[2].max())):
                iw = np.minimum(starts[2] + tw, arr.shape[2] - 1)
                mw = (tw < lengths[2])[None, None, :]
                vals = arr[np.ix_(id_, ih, iw)]
                acc = acc + np.where(md & mh & mw, vals, np.float32(0.0))
    return (
        acc
        / lengths[0].astype(np.float32)[:, None, None]
        / lengths[1].astype(np.float32)[None, :, None]
        / lengths[2].astype(np.float32)[None, None, :]
    )


def test_point_strel_and_round_odd() -> None:
    """Point structuring element is symmetric, normalized to 1.0 at center, and matches radius."""
    strel = build_point_strel(4)
    assert strel.shape == (9, 9, 9)
    assert float(strel[4, 4, 4]) == pytest.approx(1.0, abs=1e-6)
    assert float(strel[0, 0, 0]) == 0.0
    np.testing.assert_allclose(strel, strel[::-1, ::-1, ::-1], atol=1e-6)

    assert round_to_nearest_odd(0.5) == 1
    assert round_to_nearest_odd(2.0) == 3
    assert round_to_nearest_odd(1.9) == 1
    assert round_to_nearest_odd(3.5) == 3
    assert round_to_nearest_odd(5.0) == 5


def test_morphological_pool() -> None:
    """3D max pooling dilates a voxel to a cube and min pooling erodes it back exactly."""
    arr = np.zeros((9, 9, 9), dtype=np.float32)
    arr[4, 4, 4] = 1.0
    dil = iterative_3x3_same_padding_pool3d(mx.array(arr), 3, use_min_pool=False)
    ero = iterative_3x3_same_padding_pool3d(dil, 3, use_min_pool=True)
    mx.eval(dil, ero)
    assert int(np.count_nonzero(_np(dil) > 0.5)) == 27
    np.testing.assert_allclose(_np(ero), arr, atol=1e-6)


def test_resizers_hand_computed() -> None:
    """Trilinear, area and nearest resizers give PyTorch's values on non-constant inputs."""
    # Trilinear (align_corners=False) reproduces a linear ramp at the clamped source coordinates.
    d, h, w = np.meshgrid(np.arange(4), np.arange(6), np.arange(5), indexing="ij")
    ramp = (100.0 * d + 10.0 * h + w).astype(np.float32)
    tri = _np(trilinear_interpolate_3d(mx.array(ramp), (2, 3, 4)))
    src_d = np.array([0.5, 2.5])
    src_h = np.array([0.5, 2.5, 4.5])
    src_w = np.array([0.125, 1.375, 2.625, 3.875])
    expected = 100.0 * src_d[:, None, None] + 10.0 * src_h[None, :, None] + src_w[None, None, :]
    np.testing.assert_allclose(tri, expected, rtol=0, atol=1e-4)
    # Upsampling clamps below 0 and above in - 1: [0, 4] -> [0, 1, 3, 4].
    up = _np(
        trilinear_interpolate_3d(
            mx.array(np.array([0.0, 4.0], np.float32)[:, None, None]), (4, 1, 1)
        )
    )
    np.testing.assert_array_equal(up.ravel(), [0.0, 1.0, 3.0, 4.0])

    # Area: windows [floor(o*S/P), ceil((o+1)*S/P)) overlap when S/P is not an integer.
    x = (10.0 * np.arange(4)[:, None, None] + np.arange(3)[None, None, :]).astype(np.float16)
    area = _np(area_resize_crop(x, [[0, 4], [0, 1], [0, 3]], (2, 1, 2)))
    np.testing.assert_array_equal(area[:, 0, :], [[5.5, 6.5], [25.5, 26.5]])

    # Nearest: source floor(o * 1.5); the crop starts one voxel before the volume (zero there).
    vol = np.array([10, 11, 12, 13, 14], dtype=np.float16)[:, None, None]
    near = _np(nearest_resize_crop(vol, [[-1, 5], [0, 1], [0, 1]], (4, 1, 1)))
    np.testing.assert_array_equal(near.ravel(), [0.0, 10.0, 12.0, 13.0])


@pytest.mark.parametrize("scale", [1.5, 2.25, 2.583, 3.0, 4.0])
def test_crop_resizers_match_dense_definition(scale: float) -> None:
    """Sparse/compact zoomed resizers equal the dense resize of the zero-padded crop bit for bit."""
    rng = np.random.default_rng(3)
    shape = (37, 41, 19)
    out = (24, 20, 22)
    size = [round(p * scale) for p in out]
    center = [int(rng.integers(0, s)) for s in shape]
    bbox = [[c - s // 2, c + s // 2 + s % 2] for c, s in zip(center, size, strict=True)]

    image = rng.standard_normal(shape).astype(np.float32)
    dense = _np(trilinear_interpolate_3d(mx.array(_padded_crop(image, bbox)), out))
    np.testing.assert_array_equal(_np(trilinear_resize_crop(image, bbox, out)), dense)

    channel = np.zeros(shape, dtype=np.float16)
    lo = [max(0, c - 3) for c in center]
    channel[lo[0] : lo[0] + 4, lo[1] : lo[1] + 3, lo[2] : lo[2] + 5] = rng.random((4, 3, 5)) + 0.5
    crop = mx.array(_padded_crop(channel, bbox))
    for kernel in (1, 3, 7):
        dilated = _np(iterative_3x3_same_padding_pool3d(crop, kernel))
        expected = _dense_area_3d(dilated, out)
        np.testing.assert_array_equal(_np(area_resize_crop(channel, bbox, out, kernel)), expected)


def test_fast_up2x_matches_conv_transpose() -> None:
    """The matmul + voxel-shuffle upsampler equals ConvTranspose3d(k=2, s=2) on random input."""
    rng = np.random.default_rng(0)
    layer = nn.ConvTranspose3d(6, 4, kernel_size=2, stride=2, padding=0, bias=True)
    layer.weight = mx.array(rng.standard_normal((4, 2, 2, 2, 6)).astype(np.float32))
    layer.bias = mx.array(rng.standard_normal(4).astype(np.float32))
    x = mx.array(rng.standard_normal((1, 3, 4, 5, 6)).astype(np.float32))
    np.testing.assert_allclose(_np(fast_up2x(layer, x)), _np(layer(x)), rtol=1e-5, atol=1e-5)


def _cover_mask() -> np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]:
    m = np.zeros((40, 36, 30), dtype=np.uint8)
    m[3:9, 4:12, 2:7] = 1
    m[20:33, 5:9, 10:28] = 1
    m[30:38, 25:34, 1:5] = 1
    m[12, 30, 25] = 1
    return m


def test_refinement_boxes_match_upstream() -> None:
    """Greedy cover and seeded fallback sampling reproduce nnInteractive's ``bboxes.py``.

    Expected boxes were produced once by upstream nnInteractive 2.8.1 on the same mask.
    """
    mask = _cover_mask()
    assert nonzero_bbox(mask) == [[3, 38], [4, 34], [1, 28]]
    size, margin = (16, 16, 16), (2, 2, 2)
    assert random_sampling_fallback(mask, size, margin, 25, 0) == [
        [[18, 34], [0, 16], [12, 28]],
        [[26, 42], [21, 37], [-6, 10]],
        [[0, 16], [2, 18], [-6, 10]],
        [[19, 35], [-1, 15], [3, 19]],
        [[21, 37], [-3, 13], [18, 34]],
        [[14, 30], [-3, 13], [18, 34]],
        [[12, 28], [-3, 13], [2, 18]],
        [[24, 40], [0, 16], [11, 27]],
        [[4, 20], [22, 38], [17, 33]],
    ]
    assert random_sampling_fallback(mask, size, margin, 10, 0) == [
        [[21, 37], [-1, 15], [10, 26]],
        [[27, 43], [22, 38], [-5, 11]],
        [[-1, 15], [2, 18], [-3, 13]],
        [[14, 30], [-1, 15], [14, 30]],
        [[17, 33], [-1, 15], [2, 18]],
        [[22, 38], [-2, 14], [16, 32]],
        [[24, 40], [-1, 15], [3, 19]],
        [[4, 20], [22, 38], [17, 33]],
    ]
    assert generate_bounding_boxes(mask, size, stride="auto", margin=margin, max_depth=3) == [
        [[27, 43], [24, 40], [-7, 9]],
        [[27, 43], [17, 33], [-7, 9]],
        [[19, 35], [-3, 13], [6, 22]],
        [[19, 35], [-3, 13], [15, 31]],
        [[-1, 15], [-2, 14], [-3, 13]],
        [[12, 28], [0, 16], [8, 24]],
        [[12, 28], [-2, 14], [17, 33]],
        [[4, 20], [22, 38], [17, 33]],
    ]


def test_admit_prompts_contract(tmp_path: Path) -> None:
    """Admits points, 2D boxes, scribbles and lassos; rejects 3D boxes and out-of-bounds coords."""
    coords, labels = admit_prompts([[1, 2, 3]], [1], None, (10, 10, 10))
    assert coords == [(1, 2, 3)]
    assert labels == [1]

    scribble = tmp_path / "scribble.nii.gz"
    lasso = tmp_path / "lasso.nii.gz"
    scribble.touch()
    lasso.touch()
    coords2, labels2 = admit_prompts(
        None,
        None,
        [
            {"point": [2, 3, 4], "label": 1},
            {"box": [[1, 5], [2, 6], [4, 5]], "label": 0},
            {"scribble_path": str(scribble), "label": 1},
            {"lasso_path": str(lasso), "label": 0},
        ],
        (10, 10, 10),
    )
    assert len(coords2) == 4
    assert isinstance(coords2[1], SliceBox)
    assert isinstance(coords2[2], MaskPrompt) and coords2[2].kind == "scribble"
    assert isinstance(coords2[3], MaskPrompt) and coords2[3].kind == "lasso"
    assert labels2 == [1, 0, 1, 0]

    with pytest.raises(InvalidInputError, match="single-slice"):
        admit_prompts(None, None, [{"box": [[1, 5], [2, 6], [3, 7]], "label": 1}], (10, 10, 10))
    with pytest.raises(InvalidInputError):
        admit_prompts([[10, 0, 0]], [1], None, (10, 10, 10))


def test_runner_requires_weights(tmp_path: Path) -> None:
    """The runner raises AssetNotReadyError when the weights folder lacks model.safetensors."""
    scan = tmp_path / "scan.nii.gz"
    write_volume(
        scan, np.ones((8, 8, 8), dtype=np.float32), np.eye(4, dtype=np.float64), dtype=np.float32
    )
    with pytest.raises(AssetNotReadyError):
        run(
            image_path=scan,
            output_dir=tmp_path / "out",
            points_voxels=[[4, 4, 4]],
            point_labels=[1],
            weights_path=tmp_path,
        )


def test_discovery_import_defers_mlx() -> None:
    """Importing the MedMLX plugin declaration never imports MLX or initializes Metal."""
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, nninteractive_mlx, nninteractive_mlx.medmlx as m; "
            "assert m.MODEL['id'] == 'nninteractive'; "
            "assert 'mlx' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr


def test_run_validates_inputs_before_weight_lookup(tmp_path: Path) -> None:
    """One-shot run() rejects bad inputs before it looks for weights."""
    absent_weights = tmp_path / "no_weights"

    scan = tmp_path / "scan.nii.gz"
    write_volume(
        scan, np.ones((8, 8, 8), dtype=np.float32), np.eye(4, dtype=np.float64), dtype=np.float32
    )
    bad_mask = tmp_path / "bad_mask.nii.gz"
    write_volume(
        bad_mask, np.zeros((4, 4, 4), dtype=np.uint8), np.eye(4, dtype=np.float64), dtype=np.uint8
    )
    existing_out = tmp_path / "existing_out"
    existing_out.mkdir()
    (existing_out / "mask.nii.gz").touch()

    with pytest.raises(InvalidInputError, match="image_path"):
        run(
            image_path=tmp_path / "missing.nii.gz",
            output_dir=tmp_path / "out_missing",
            points_voxels=[[0, 0, 0]],
            point_labels=[1],
            weights_path=absent_weights,
        )
    with pytest.raises(InvalidInputError, match=r"prompts|nonempty"):
        run(
            image_path=scan,
            output_dir=tmp_path / "out_prompts",
            prompts=[],
            weights_path=absent_weights,
        )
    with pytest.raises(InvalidInputError, match="initial_mask_path"):
        run(
            image_path=scan,
            output_dir=tmp_path / "out_mask",
            points_voxels=[[4, 4, 4]],
            point_labels=[1],
            initial_mask_path=bad_mask,
            weights_path=absent_weights,
        )
    with pytest.raises(InvalidInputError, match="overwrite"):
        run(
            image_path=scan,
            output_dir=existing_out,
            points_voxels=[[4, 4, 4]],
            point_labels=[1],
            weights_path=absent_weights,
        )
