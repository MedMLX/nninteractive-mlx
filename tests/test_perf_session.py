"""Parity, precision-tier, and stateful session tests for nnInteractive MLX."""

from __future__ import annotations

import weakref
from pathlib import Path
from typing import TYPE_CHECKING, cast

import mlx.nn as nn
import numpy as np
import pytest
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.outputs import validate_outputs
from medmlx_core.runtime import import_mlx
from medmlx_core.volumes import StoredScalar, write_volume
from mlx.utils import tree_flatten

import nninteractive_mlx.network as net_mod
import nninteractive_mlx.session as session_mod
from nninteractive_mlx.medmlx import MODEL, NNInteractiveModel, estimate_peak_bytes
from nninteractive_mlx.network import (
    CHECKPOINT,
    PATCH_SIZE,
    ConvNormAct,
    InstanceNorm3d,
    NNInteractiveResEncUNet,
    load_weights,
)
from nninteractive_mlx.precision import Precision
from nninteractive_mlx.prompts import MaskPrompt, admit_prompts
from nninteractive_mlx.session import (
    BBOX_NEG_CH,
    BBOX_POS_CH,
    LASSO_NEG_CH,
    LASSO_POS_CH,
    POINT_SCRIBBLE_NEG_CH,
    POINT_SCRIBBLE_POS_CH,
    NNInteractiveSession,
    uncovered_prompt_box,
)

if TYPE_CHECKING:
    from medmlx_core.declarations import EstimateImage
    from mlx.core import array

mx = import_mlx()


def _max_abs_diff(a: array, b: array) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))


def _ref_instance_norm(
    x: array,
    weight: array,
    bias: array,
    *,
    eps: float = 1e-5,
    residual: array | None = None,
    leaky_slope: float | None = None,
) -> array:
    x_f32 = x.astype(mx.float32)
    mean = mx.mean(x_f32, axis=(1, 2, 3), keepdims=True)
    diff = x_f32 - mean
    var = mx.mean(diff * diff, axis=(1, 2, 3), keepdims=True)
    y = diff * mx.rsqrt(var + eps) * weight + bias
    if residual is not None:
        y = y + residual.astype(mx.float32)
    if leaky_slope is not None:
        y = nn.leaky_relu(y, negative_slope=leaky_slope)
    return y


def test_instance_norm_metal_matches_reference() -> None:
    """Native NDHWC affine InstanceNorm + fused residual/LeakyReLU matches reference FP32."""
    rng = np.random.default_rng(7)
    norm = InstanceNorm3d(32, eps=1e-5)
    norm.weight = mx.array(rng.uniform(0.5, 2.0, size=(32,)).astype(np.float32))
    norm.bias = mx.array(rng.uniform(-0.5, 0.5, size=(32,)).astype(np.float32))
    x = mx.array(rng.standard_normal((1, 16, 20, 24, 32)).astype(np.float32))
    res = mx.array(rng.standard_normal((1, 16, 20, 24, 32)).astype(np.float32))
    mx.eval(norm.parameters(), x, res)

    for use_res, slope in [(False, None), (False, 0.01), (True, 0.01)]:
        r = res if use_res else None
        expected = _ref_instance_norm(
            x, norm.weight, norm.bias, eps=1e-5, residual=r, leaky_slope=slope
        )
        actual = norm(x, residual=r, leaky_slope=slope, out_dtype=mx.float32)
        mx.eval(expected, actual)
        assert _max_abs_diff(actual, expected) < 1e-5

        actual_fp16 = norm(
            x.astype(mx.float16),
            residual=r.astype(mx.float16) if r is not None else None,
            leaky_slope=slope,
            out_dtype=mx.float16,
        )
        mx.eval(actual_fp16)
        assert actual_fp16.dtype == mx.float16
        assert np.all(np.isfinite(np.asarray(actual_fp16, dtype=np.float32)))


def test_resenc_nax_and_split_decoder_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """NAX + fused InstanceNorm and split decoder conv match stock FP32 mx.conv3d."""
    mx.random.seed(13)
    rng = np.random.default_rng(14)
    net = NNInteractiveResEncUNet(precision="source-fp32")
    net.eval()
    # Give affine InstanceNorms non-identity weights so affine fusion is exercised thoroughly.
    net.stem.norm.weight = mx.array(rng.uniform(0.6, 1.5, size=(32,)).astype(np.float32))
    net.stem.norm.bias = mx.array(rng.uniform(-0.3, 0.3, size=(32,)).astype(np.float32))
    net.encoder_stages[0].blocks[0].conv1.norm.weight = mx.array(
        rng.uniform(0.6, 1.5, size=(32,)).astype(np.float32)
    )
    net.encoder_stages[0].blocks[0].conv1.norm.bias = mx.array(
        rng.uniform(-0.3, 0.3, size=(32,)).astype(np.float32)
    )
    x = mx.array(rng.standard_normal((1, 32, 32, 32, 8)).astype(np.float32))
    mx.eval(net.parameters(), x)

    monkeypatch.setenv("MEDMLX_NAX_CONV", "0")
    y_stock = net(x)
    mx.eval(y_stock)

    monkeypatch.setenv("MEDMLX_NAX_CONV", "1")
    y_nax = net(x)
    mx.eval(y_nax)

    assert _max_abs_diff(y_nax, y_stock) < 1e-4

    # Exercise split-decoder conv path directly against concatenated ConvNormAct.
    cna = ConvNormAct(64, 32, kernel_size=3, stride=1, padding=1, with_act=True)
    left = mx.array(rng.standard_normal((1, 8, 8, 8, 32)).astype(np.float32))
    right = mx.array(rng.standard_normal((1, 8, 8, 8, 32)).astype(np.float32))
    mx.eval(cna.parameters(), left, right)

    y_concat = cna(mx.concatenate([left, right], axis=-1))
    monkeypatch.setattr(net_mod, "_SPLIT_DECODER_MIN_VOXELS", 1)
    y_split = cna.call_concat_pair(left, right)
    mx.eval(y_concat, y_split)
    assert _max_abs_diff(y_split, y_concat) < 1e-4


def test_fast_fp16_forward_and_precision_validation() -> None:
    """fast-fp16 casts internal conv/up weights to FP16 while returning finite FP32 logits."""
    mx.random.seed(21)
    rng = np.random.default_rng(22)
    net_fp32 = NNInteractiveResEncUNet(precision="source-fp32")
    net_fp32.eval()
    net_fp16 = NNInteractiveResEncUNet(precision="fast-fp16")
    net_fp16.eval()
    items = [(k, v.astype(mx.float32)) for k, v in tree_flatten(net_fp32.parameters())]
    net_fp16.load_weights(items, strict=True)
    net_fp16.cast_compute_weights_fp16()

    assert net_fp16.stem.conv.weight.dtype == mx.float16
    assert net_fp16.stem.conv.bias.dtype == mx.float32
    assert net_fp16.stem.norm.weight.dtype == mx.float32
    assert net_fp16.transpconvs[0].weight.dtype == mx.float16
    assert net_fp16.seg_head.weight.dtype == mx.float32

    x = mx.array(rng.standard_normal((1, 32, 32, 32, 8)).astype(np.float32))
    mx.eval(net_fp32.parameters(), net_fp16.parameters(), x)
    y32 = net_fp32(x)
    y16 = net_fp16(x)
    mx.eval(y32, y16)
    assert y16.shape == (1, 32, 32, 32, 2)
    assert y16.dtype == mx.float32
    assert np.all(np.isfinite(np.asarray(y16, dtype=np.float32)))
    # Verify logits correlate tightly with FP32 reference.
    arr32 = np.asarray(y32, dtype=np.float32).ravel()
    arr16 = np.asarray(y16, dtype=np.float32).ravel()
    corr = float(np.corrcoef(arr32, arr16)[0, 1])
    assert corr > 0.99

    with pytest.raises(InvalidInputError, match="precision"):
        NNInteractiveResEncUNet(precision=cast(Precision, "bf16"))


def test_load_weights_preserves_precision_contract(tmp_path: Path) -> None:
    """load_weights applies the precision tier and refuses weights not labeled v2.0."""
    mx.random.seed(29)
    net = NNInteractiveResEncUNet(precision="source-fp32")
    tensors: dict[str, array] = {
        k: v.astype(mx.float32) for k, v in tree_flatten(net.parameters())
    }
    ckpt = tmp_path / "model.safetensors"
    # v1.0 weights have the same shapes and no label; they would load and give wrong masks.
    mx.save_safetensors(str(ckpt), tensors)
    with pytest.raises(AssetNotReadyError, match=CHECKPOINT):
        load_weights(ckpt)
    mx.save_safetensors(str(ckpt), tensors, metadata={"checkpoint": CHECKPOINT})

    loaded_fp16 = load_weights(ckpt)
    assert loaded_fp16.precision == "fast-fp16"
    assert loaded_fp16.stem.conv.weight.dtype == mx.float16
    assert loaded_fp16.seg_head.weight.dtype == mx.float32


def test_memory_estimate_covers_source_fp32() -> None:
    """The declared peak is for the default precision; float32 needs more."""
    peak_gb = MODEL.get("peak_memory_gb")
    assert peak_gb is not None
    declared = round(peak_gb * 1e9)
    image: EstimateImage = {
        "parameter": "image_path", "shape": [512, 512, 99], "spacing_mm": [0.8, 0.8, 2.5]
    }
    default = estimate_peak_bytes(
        arguments={}, images=[image], reference_peak_bytes=declared
    )
    fp32 = estimate_peak_bytes(
        arguments={"precision": "source-fp32"}, images=[image], reference_peak_bytes=declared
    )
    # Full-size host buffers: image, seven prompt channels and binary target.
    assert default == declared + 512 * 512 * 99 * (4 + 7 * 2 + 1)
    assert fp32 is not None and fp32 >= 6_205_000_000


def test_admit_prompts_supports_scribble_and_lasso(tmp_path: Path) -> None:
    """admit_prompts admits scribble_path and lasso_path alongside points and 2D boxes."""
    scribble = tmp_path / "scribble.nii.gz"
    lasso = tmp_path / "lasso.nii.gz"
    mask = np.zeros((10, 10, 10), dtype=np.uint8)
    mask[2:5, 2:5, 5] = 1
    write_volume(scribble, mask, np.eye(4, dtype=np.float64), dtype=np.uint8)
    write_volume(lasso, mask, np.eye(4, dtype=np.float64), dtype=np.uint8)

    items, labels = admit_prompts(
        None,
        None,
        [
            {"point": [1, 2, 3], "label": 1},
            {"box": [[1, 5], [2, 6], [4, 5]], "label": 0},
            {"scribble_path": str(scribble), "label": 1},
            {"lasso_path": str(lasso), "label": 0},
        ],
        (10, 10, 10),
    )
    assert labels == [1, 0, 1, 0]
    assert isinstance(items[2], MaskPrompt) and items[2].kind == "scribble"
    assert isinstance(items[3], MaskPrompt) and items[3].kind == "lasso"


def test_stateful_model_caches_image_across_prompts_and_refine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NNInteractiveModel caches normalized image across set_image/add_prompt/refine/reset/run."""
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    (weights_dir / "model.safetensors").write_bytes(b"placeholder")

    # Avoid loading 400 MB weights or running 192^3 inference in a session-state unit test.
    dummy_net = NNInteractiveResEncUNet(precision="source-fp32")

    def _fake_load_weights(
        _weights_file: Path, *, precision: str = "source-fp32"
    ) -> NNInteractiveResEncUNet:
        assert precision in ("source-fp32", "fast-fp16")
        return dummy_net

    def _fake_run_binary(self: NNInteractiveSession, patch_nhwdc: array) -> array:
        # Mark foreground wherever any prompt channel (channels 2..7) is positive.
        prompts_any = mx.max(patch_nhwdc[0, ..., 2:], axis=-1) > 0.0
        return prompts_any.astype(mx.float32)

    monkeypatch.setattr(session_mod, "load_weights", _fake_load_weights)
    monkeypatch.setattr(NNInteractiveSession, "_run_network_binary", _fake_run_binary)

    scan_a = tmp_path / "scan_a.nii.gz"
    scan_b = tmp_path / "scan_b.nii.gz"
    scribble_file = tmp_path / "scribble.nii.gz"
    lasso_file = tmp_path / "lasso.nii.gz"
    affine = np.eye(4, dtype=np.float64)
    affine[0, 3] = 1024.0
    shape = (12, 12, 12)
    rng = np.random.default_rng(99)
    write_volume(
        scan_a, rng.uniform(10.0, 200.0, size=shape).astype(np.float32), affine, dtype=np.float32
    )
    write_volume(
        scan_b, rng.uniform(5.0, 150.0, size=shape).astype(np.float32), affine, dtype=np.float32
    )
    scribble = np.zeros(shape, dtype=np.uint8)
    scribble[3:6, 4, 5] = 1
    write_volume(scribble_file, scribble, affine, dtype=np.uint8)
    lasso = np.zeros(shape, dtype=np.uint8)
    lasso[6:9, 6:9, 5] = 1
    write_volume(lasso_file, lasso, affine, dtype=np.uint8)

    sources: list[weakref.ReferenceType[np.ndarray[tuple[int, ...], np.dtype[StoredScalar]]]] = []
    set_image_calls = 0
    orig_set_image = NNInteractiveSession.set_image

    def _counting_set_image(
        self: NNInteractiveSession, image: np.ndarray[tuple[int, ...], np.dtype[StoredScalar]]
    ) -> None:
        nonlocal set_image_calls
        sources.append(weakref.ref(image))
        set_image_calls += 1
        orig_set_image(self, image)

    monkeypatch.setattr(NNInteractiveSession, "set_image", _counting_set_image)

    with NNInteractiveModel(
        weights_path=weights_dir, do_autozoom=False, precision="fast-fp16"
    ) as model:
        # 1. Initial set_image loads and normalizes once.
        s1 = model.set_image(image_path=scan_a)
        validate_outputs(s1)
        assert sources[0]() is None
        assert set_image_calls == 1
        assert s1["details"]["cached_image"] is False
        assert s1["details"]["precision"] == "fast-fp16"
        assert model.prompt_count == 0

        # 2. First point prompt reuses cached volume and writes mask.
        r1 = model.add_prompt(point=[4, 4, 4], label=1, output_dir=tmp_path / "step1")
        validate_outputs(r1)
        assert set_image_calls == 1
        assert r1["details"]["cached_image"] is True
        assert r1["details"]["prompt_count"] == 1
        assert Path(r1["outputs"]["mask"]).is_file()

        # 3. Second prompt (negative 2D box) accumulates without wiping point channel.
        r2 = model.add_prompt(
            box=[[1, 4], [1, 4], [2, 3]], label=0, output_dir=tmp_path / "step2"
        )
        validate_outputs(r2)
        assert set_image_calls == 1
        assert r2["details"]["prompt_count"] == 2
        session = model.session
        assert float(session.interactions[POINT_SCRIBBLE_POS_CH].max()) > 0.0
        assert float(session.interactions[BBOX_NEG_CH].max()) > 0.0

        # 4. Scribble prompt without writing output accumulates cleanly.
        r3 = model.add_prompt(scribble_path=scribble_file, label=1, run_prediction=False)
        validate_outputs(r3)
        assert r3["outputs"] == {}
        assert r3["details"]["prompt_count"] == 3
        assert float(session.interactions[POINT_SCRIBBLE_POS_CH, 3, 4, 5]) > 0.0

        # 5. refine() adds lasso + negative point while keeping cached volume and prior prompts.
        r4 = model.refine(
            prompts=[
                {"lasso_path": str(lasso_file), "label": 1},
                {"point": [9, 9, 9], "label": 0},
            ],
            output_dir=tmp_path / "step4",
        )
        validate_outputs(r4)
        assert set_image_calls == 1
        assert r4["details"]["cached_image"] is True
        assert r4["details"]["prompt_count"] == 5
        assert float(session.interactions[LASSO_POS_CH].max()) > 0.0
        assert float(session.interactions[POINT_SCRIBBLE_NEG_CH].max()) > 0.0
        # Lassos have their own channels in v2.0; none leaks into the box pair.
        assert float(session.interactions[BBOX_POS_CH].max()) == 0.0
        assert float(session.interactions[LASSO_NEG_CH].max()) == 0.0

        # 6. Invalid prompt fails cleanly without corrupting session state.
        with pytest.raises(InvalidInputError):
            model.add_prompt(point=[99, 0, 0], label=1)
        shifted = affine.copy()
        shifted[0, 3] += 0.0078125
        write_volume(scribble_file, scribble, shifted, dtype=np.uint8)
        with pytest.raises(InvalidInputError, match="affine"):
            model.add_prompt(scribble_path=scribble_file, run_prediction=False)
        assert model.prompt_count == 5

        # 7. reset() wipes prompts in-place while keeping normalized volume cached.
        rst = model.reset()
        validate_outputs(rst)
        assert rst["details"]["has_image"] is True
        assert rst["details"]["prompt_count"] == 0
        assert float(session.interactions.max()) == 0.0
        assert session.has_image

        # 8. run() on the same scan reuses cached volume without calling session.set_image again.
        r5 = model.run(
            image_path=scan_a,
            output_dir=tmp_path / "step5",
            points_voxels=[[5, 5, 5]],
            point_labels=[1],
        )
        validate_outputs(r5)
        assert set_image_calls == 1
        assert r5["details"]["cached_image"] is True
        assert r5["details"]["prompt_count"] == 1

        # 9. Switching to a different scan invalidates the cache and normalizes scan_b.
        r6 = model.run(
            image_path=scan_b,
            output_dir=tmp_path / "step6",
            points_voxels=[[3, 3, 3]],
            point_labels=[1],
        )
        validate_outputs(r6)
        assert set_image_calls == 2
        assert r6["details"]["cached_image"] is False


def test_scan_normalization_preserves_extreme_contrast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The image channel must carry sample z-scores even when FP32 squares lose range."""
    def load(_path: Path, *, precision: str) -> NNInteractiveResEncUNet:
        return NNInteractiveResEncUNet()

    threshold = 0.5

    def positive_contrast(self: NNInteractiveSession, patch: array) -> array:
        return (patch[0, ..., 0] > threshold).astype(mx.float32)

    monkeypatch.setattr(session_mod, "load_weights", load)
    monkeypatch.setattr(NNInteractiveSession, "_run_network_binary", positive_contrast)
    with NNInteractiveSession(tmp_path / "model.safetensors", do_autozoom=False) as session:
        for scale in (1e20, 1e-28, float(np.finfo(np.float32).max)):
            image = np.array([[[-scale, scale]]], dtype=np.float32)
            session.set_image(image)
            session.add_point_interaction([0, 0, 1])
            np.testing.assert_array_equal(session.prediction, [[[0, 1]]])
        # Two adjacent float32 levels have distinct z-scores despite the large offset.
        session.set_image(np.array([[[16777203, 16777204, 16777204]]], dtype=np.float32))
        session.add_point_interaction([0, 0, 1])
        np.testing.assert_array_equal(session.prediction, [[[0, 1, 1]]])
        session.set_image(np.array([[[16777216, 16777217]]], dtype=np.int32))
        session.add_point_interaction([0, 0, 1])
        np.testing.assert_array_equal(session.prediction, [[[0, 1]]])
        # Summing in FP32 drops the 2 and reverses the last voxel's sign.
        threshold = 0.0
        session.set_image(np.array([[[2**26, 2, -(2**26), 0.5]]], dtype=np.float32))
        session.add_point_interaction([0, 0, 1])
        np.testing.assert_array_equal(session.prediction, [[[1, 1, 0, 0]]])
        # A constant crop has zero contrast even if summing its values rounds the mean.
        session.set_image(np.full((2, 3, 5), 0.1, dtype=np.float32))
        session.add_point_interaction([1, 1, 1])
        assert not session.prediction.any()


def test_bad_prompts_preserve_the_previous_segmentation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bad prompt must not become foreground, change intensity or reset the mask."""
    def load(_path: Path, *, precision: str) -> NNInteractiveResEncUNet:
        return NNInteractiveResEncUNet()

    monkeypatch.setattr(session_mod, "load_weights", load)
    with NNInteractiveSession(tmp_path / "model.safetensors") as session:
        image = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
        session.set_image(image)
        seed = image == 1
        session.add_initial_seg_interaction(seed)
        before = session.interactions.copy()
        invalid = seed.astype(np.float32)
        invalid[2, 3, 4] = np.nan
        with pytest.raises(InvalidInputError):
            session.add_initial_seg_interaction(invalid)
        with pytest.raises(InvalidInputError):
            session.add_scribble_interaction(invalid, run_prediction=False)
        with pytest.raises(InvalidInputError):
            session.add_bbox_interaction([[3, 4], [0, 2], [0, 2]], run_prediction=False)
        np.testing.assert_array_equal(session.prediction, seed)
        np.testing.assert_array_equal(session.interactions, before)


def test_refinement_adds_a_patch_for_an_uncovered_prompt() -> None:
    """A prompt no planned patch holds in its interior gets its own patch, as upstream 2.9.0."""
    planned = [[[100, 292], [200, 392], [200, 392]], [[420, 612], [420, 612], [420, 612]]]
    for center in ([124, 300, 300], [267, 300, 300], [500, 500, 500]):
        assert uncovered_prompt_box(center, planned) is None
    # Expected boxes were produced once by upstream nnInteractive 2.9.0.
    for center, expected in (
        ([123, 300, 300], [[99, 291], [200, 392], [200, 392]]),
        ([268, 300, 300], [[101, 293], [200, 392], [200, 392]]),
        ([300, 10, 300], [[133, 325], [-14, 178], [200, 392]]),
        ([-20, 640, 215], [[-44, 148], [473, 665], [191, 383]]),
    ):
        assert uncovered_prompt_box(center, planned[:1]) == expected
    # Inside a large hull the patch stays centered on the prompt.
    apart = [[[0, 192]] * 3, [[400, 592]] * 3]
    assert uncovered_prompt_box([296, 296, 296], apart) == [[200, 392]] * 3


def test_refinement_fades_patch_borders_into_the_coarse_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Foreground predicted only near a patch border is dropped; interior predictions are kept."""

    def load(_path: Path, *, precision: str) -> NNInteractiveResEncUNet:
        return NNInteractiveResEncUNet()

    background = np.full(PATCH_SIZE, -10.0, dtype=np.float32)
    rim_only = background.copy()
    for axis in range(3):
        faces = np.moveaxis(rim_only, axis, 0)
        faces[:3] = faces[-3:] = 10.0
    # Each lasso spans the volume, so it runs one zoomed-out pass and then refines one patch.
    outputs = iter([background, -background, background, rim_only])

    def next_output(_self: NNInteractiveSession, _patch: array) -> array:
        return mx.array(next(outputs))

    monkeypatch.setattr(session_mod, "load_weights", load)
    monkeypatch.setattr(NNInteractiveSession, "_run_network", next_output)
    lasso = np.zeros(PATCH_SIZE, dtype=np.uint8)
    lasso[:, :, 96] = 1
    with NNInteractiveSession(tmp_path / "model.safetensors") as session:
        session.set_image(np.random.default_rng(0).normal(size=PATCH_SIZE).astype(np.float32))
        session.add_lasso_interaction(lasso)
        kept = np.flatnonzero(session.prediction[:, 96, 96])
        # The weight passes one half between voxels 11 and 12 of the 24-voxel margin.
        assert (int(kept[0]), int(kept[-1])) == (12, 179)
        assert session.prediction[12, 12, 96] == 0

        session.reset_interactions()
        session.add_lasso_interaction(lasso)
        assert not session.prediction.any()
    assert next(outputs, None) is None
