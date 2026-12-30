"""Pure-MLX ResidualEncoderUNet (ResEnc-L) backbone for nnInteractive v2.0."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, cast

import mlx.nn as nn
from medmlx_core.errors import AssetNotReadyError
from medmlx_core.instance_norm import group_norm_affine_ndhwc, instance_norm_ndhwc_eligible
from medmlx_core.nax_conv import (
    PackedWeightCache,
    nax_available,
    nax_conv3d,
    nax_conv3d_beneficial,
    nax_eligible,
    nax_group_norm_conv3d,
)
from medmlx_core.runtime import import_mlx

from nninteractive_mlx.precision import Precision, apply_cache_limit, parse_precision

if TYPE_CHECKING:
    from medmlx_core.typing import MetalKernel, MlxRuntime
    from mlx.core import Dtype, array

mx = import_mlx()

FEATURES_PER_STAGE: tuple[int, ...] = (32, 64, 128, 256, 320, 320)
N_BLOCKS_PER_STAGE: tuple[int, ...] = (1, 3, 4, 6, 6, 6)
PATCH_SIZE: tuple[int, int, int] = (192, 192, 192)
IN_CHANNELS = 8
NUM_CLASSES = 2
CHECKPOINT = "nnInteractive_v2.0"

_APPLY_THREADS = 256
# Split huge decoder skip concatenations (e.g. 192^3 x 64) into two half-width convs + residual
# add to avoid materializing a 0.9-1.8 GB concatenated input buffer.
_SPLIT_DECODER_MIN_VOXELS = 2_000_000

_APPLY_AFFINE_NDHWC = r"""
const ulong TOTAL = ulong(dims[0]) * ulong(dims[1]) * ulong(dims[2]);
const uint S = dims[1], C = dims[2];
const ulong i = ulong(thread_position_in_grid.x);
if (i >= TOTAL) return;
const uint c = uint(i % C);
const uint b = uint(i / (ulong(S) * C));
const uint bc = b * C + c;
float y = float(x[i]) * affine[bc * 2] + affine[bc * 2 + 1];
if (HAS_RES) y += float(res[i]);
if (ACT) y = y >= 0.0f ? y : y * slope[0];
out[i] = OT(y);
"""


@lru_cache(maxsize=4)
def _apply_affine_kernel(runtime: MlxRuntime) -> MetalKernel:
    return runtime.fast.metal_kernel(
        name="nninteractive_apply_affine_ndhwc",
        input_names=["x", "affine", "res", "slope", "dims"],
        output_names=["out"],
        source=_APPLY_AFFINE_NDHWC,
    )


@lru_cache(maxsize=8)
def _scalar(value: float) -> array:
    return mx.array([value], dtype=mx.float32)


@lru_cache(maxsize=16)
def _zero_bias(channels: int) -> array:
    return mx.zeros((channels,), dtype=mx.float32)


class _SplitWeights:
    """Cached contiguous half-width conv weights held outside ``nn.Module.parameters()``."""

    __slots__ = ("left", "right", "source")

    def __init__(self, source: array, left: array, right: array) -> None:
        self.source = source
        self.left = left
        self.right = right


def _conv3d_weight_nax_or_mlx(
    weight_param: array,
    bias_param: array | None,
    x: array,
    *,
    kernel_size: int,
    stride: int,
    padding: int,
    packed_cache: PackedWeightCache,
    residual: array | None = None,
) -> array:
    """Run 3D conv via M5 NAX when eligible and beneficial, else ``mx.conv3d``."""
    dtype = x.dtype
    weight = weight_param if weight_param.dtype == dtype else weight_param.astype(dtype)
    out_ch = int(weight.shape[0])
    if (
        kernel_size == 3
        and padding == 1
        and nax_available(mx)
        and nax_eligible(weight, layout="ndhwc")
    ):
        spatial = (int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
        in_ch = int(x.shape[-1])
        bits = 16 if dtype == mx.float16 else 32
        if nax_conv3d_beneficial(
            spatial,
            in_ch,
            out_ch,
            stride=stride,
            fused=residual is not None,
            dtype_bits=bits,
        ):
            packed = packed_cache.get(weight, layout="ndhwc", dtype=dtype, mx=mx)
            bias_fp32 = (
                _zero_bias(out_ch)
                if bias_param is None
                else (
                    bias_param if bias_param.dtype == mx.float32 else bias_param.astype(mx.float32)
                )
            )
            res_in = (
                None
                if residual is None
                else (residual if residual.dtype == dtype else residual.astype(dtype))
            )
            return nax_conv3d(
                x,
                packed,
                bias_fp32,
                layout="ndhwc",
                stride=stride,
                residual=res_in,
                mx=mx,
            )
    y = mx.conv3d(x, weight, stride=stride, padding=padding)
    if bias_param is not None:
        bias = bias_param if bias_param.dtype == dtype else bias_param.astype(dtype)
        y = y + bias
    if residual is not None:
        res_in = residual if residual.dtype == dtype else residual.astype(dtype)
        y = y + res_in
    return y


class InstanceNorm3d(nn.Module):
    """Exact float32-statistics 3D affine InstanceNorm on channels-last ``(N, D, H, W, C)``."""

    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = mx.ones((num_features,), dtype=mx.float32)
        self.bias = mx.zeros((num_features,), dtype=mx.float32)
        self._eps = eps

    @property
    def eps(self) -> float:
        """Variance epsilon."""
        return self._eps

    def __call__(
        self,
        x: array,
        *,
        residual: array | None = None,
        leaky_slope: float | None = None,
        out_dtype: Dtype | None = None,
    ) -> array:
        target_dtype = x.dtype if out_dtype is None else out_dtype
        if instance_norm_ndhwc_eligible(x) and target_dtype in (mx.float16, mx.float32):
            x_c = mx.contiguous(x)
            batch, d, h, w, channels = (int(n) for n in x_c.shape)
            affine = group_norm_affine_ndhwc(
                x_c,
                self.weight,
                self.bias,
                groups=channels,
                eps=self._eps,
                mx=mx,
            )
            spatial = d * h * w
            total = batch * spatial * channels
            grid_x = -(-total // _APPLY_THREADS) * _APPLY_THREADS
            dims = mx.array([batch, spatial, channels], dtype=mx.uint32)
            has_res = residual is not None
            res_in = (
                mx.contiguous(residual)
                if residual is not None
                else mx.zeros((1,), dtype=x_c.dtype)
            )
            slope_in = _scalar(0.0 if leaky_slope is None else float(leaky_slope))
            return _apply_affine_kernel(mx)(
                inputs=[x_c, affine, res_in, slope_in, dims],
                template=[
                    ("T", x_c.dtype),
                    ("RT", res_in.dtype),
                    ("OT", target_dtype),
                    ("HAS_RES", has_res),
                    ("ACT", leaky_slope is not None),
                ],
                grid=(grid_x, 1, 1),
                threadgroup=(_APPLY_THREADS, 1, 1),
                output_shapes=[(batch, d, h, w, channels)],
                output_dtypes=[target_dtype],
            )[0]

        x_f32 = x if x.dtype == mx.float32 else x.astype(mx.float32)
        mean = mx.mean(x_f32, axis=(1, 2, 3), keepdims=True)
        diff = x_f32 - mean
        var = mx.mean(diff * diff, axis=(1, 2, 3), keepdims=True)
        y = diff * mx.rsqrt(var + self._eps) * self.weight + self.bias
        if residual is not None:
            res_f32 = residual if residual.dtype == mx.float32 else residual.astype(mx.float32)
            y = y + res_f32
        if leaky_slope is not None:
            y = nn.leaky_relu(y, negative_slope=leaky_slope)
        return y if y.dtype == target_dtype else y.astype(target_dtype)


class ConvNormAct(nn.Module):
    """3D convolution + affine InstanceNorm3d + optional LeakyReLU(0.01)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = True,
        with_act: bool = True,
        packed_cache: PackedWeightCache | None = None,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )
        self.norm = InstanceNorm3d(out_channels, eps=1e-5)
        self._kernel_size = kernel_size
        self._stride = stride
        self._padding = padding
        self._has_bias = bias
        self._with_act = with_act
        self._packed_cache = PackedWeightCache() if packed_cache is None else packed_cache
        self._split_weights: _SplitWeights | None = None

    def _get_split_weights(self, split_at: int) -> tuple[array, array]:
        """Cache contiguous ``(w_left, w_right)`` slices keyed to ``self.conv.weight``."""
        cached = self._split_weights
        if cached is not None and cached.source is self.conv.weight:
            return cached.left, cached.right
        w_left = mx.contiguous(self.conv.weight[..., :split_at])
        w_right = mx.contiguous(self.conv.weight[..., split_at:])
        self._split_weights = _SplitWeights(self.conv.weight, w_left, w_right)
        return w_left, w_right

    def cast_weight_fp16(self) -> array:
        """Cast conv weight to FP16 and clear split cache, returning the previous weight."""
        previous = self.conv.weight
        self.conv.weight = previous.astype(mx.float16)
        self._split_weights = None
        return previous

    def conv_only(self, x: array) -> array:
        """Execute only the 3D convolution without normalization or activation."""
        return _conv3d_weight_nax_or_mlx(
            self.conv.weight,
            self.conv.bias if self._has_bias else None,
            x,
            kernel_size=self._kernel_size,
            stride=self._stride,
            padding=self._padding,
            packed_cache=self._packed_cache,
        )

    def call_concat_pair(self, left: array, right: array) -> array:
        """Run on ``concat([left, right], axis=-1)`` without materializing huge concat buffers."""
        voxels = int(left.shape[1]) * int(left.shape[2]) * int(left.shape[3])
        if (
            voxels >= _SPLIT_DECODER_MIN_VOXELS
            and self._kernel_size == 3
            and self._stride == 1
            and self._padding == 1
        ):
            w_left, w_right = self._get_split_weights(int(left.shape[-1]))
            y_left = _conv3d_weight_nax_or_mlx(
                w_left,
                None,
                left,
                kernel_size=3,
                stride=1,
                padding=1,
                packed_cache=self._packed_cache,
            )
            mx.eval(y_left)
            y = _conv3d_weight_nax_or_mlx(
                w_right,
                self.conv.bias if self._has_bias else None,
                right,
                kernel_size=3,
                stride=1,
                padding=1,
                packed_cache=self._packed_cache,
                residual=y_left,
            )
            del y_left
            return self.norm(
                y,
                leaky_slope=0.01 if self._with_act else None,
                out_dtype=left.dtype,
            )
        merged = mx.concatenate([left, right], axis=-1)
        return self(merged)

    def __call__(self, x: array) -> array:
        y = self.conv_only(x)
        return self.norm(
            y,
            leaky_slope=0.01 if self._with_act else None,
            out_dtype=x.dtype,
        )


def _avg_pool3d_stride2(x: array) -> array:
    """Exact 2x2x2 stride-2 3D average pooling on even-sized ``(N, D, H, W, C)``."""
    n, d, h, w, c = x.shape
    return mx.mean(mx.reshape(x, (n, d // 2, 2, h // 2, 2, w // 2, 2, c)), axis=(2, 4, 6))


class BasicBlockD(nn.Module):
    """Residual block matching ``dynamic_network_architectures`` ``BasicBlockD``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        *,
        packed_cache: PackedWeightCache | None = None,
    ) -> None:
        super().__init__()
        cache = PackedWeightCache() if packed_cache is None else packed_cache
        self._packed_cache = cache
        self.conv1 = ConvNormAct(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            with_act=True,
            packed_cache=cache,
        )
        self.conv2 = ConvNormAct(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            with_act=False,
            packed_cache=cache,
        )
        self._downsample = stride == 2
        self._has_proj = in_channels != out_channels
        if self._has_proj:
            self.skip_proj = ConvNormAct(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
                with_act=False,
                packed_cache=cache,
            )

    def cast_weights_fp16(self) -> list[array]:
        """Cast block conv weights to FP16, returning replaced weights for cache eviction."""
        replaced = [self.conv1.cast_weight_fp16(), self.conv2.cast_weight_fp16()]
        if self._has_proj:
            replaced.append(self.skip_proj.cast_weight_fp16())
        return replaced

    def __call__(self, x: array) -> array:
        residual = x
        if self._downsample:
            residual = _avg_pool3d_stride2(residual)
        if self._has_proj:
            residual = self.skip_proj(residual)

        h1 = self.conv1.conv_only(x)
        dtype = h1.dtype
        w2 = (
            self.conv2.conv.weight
            if self.conv2.conv.weight.dtype == dtype
            else self.conv2.conv.weight.astype(dtype)
        )
        spatial = (int(h1.shape[1]), int(h1.shape[2]), int(h1.shape[3]))
        out_ch = int(w2.shape[0])
        bits = 16 if dtype == mx.float16 else 32
        if (
            nax_available(mx)
            and instance_norm_ndhwc_eligible(h1)
            and nax_eligible(w2, layout="ndhwc")
            and nax_conv3d_beneficial(
                spatial, out_ch, out_ch, stride=1, fused=True, dtype_bits=bits
            )
        ):
            # Fuse conv1.norm (affine InstanceNorm) + LeakyReLU(0.01) directly into conv2's NAX
            # pack kernel so the full normalized intermediate tensor is never materialized.
            packed2 = self._packed_cache.get(w2, layout="ndhwc", dtype=dtype, mx=mx)
            bias2 = (
                self.conv2.conv.bias
                if self.conv2.conv.bias.dtype == mx.float32
                else self.conv2.conv.bias.astype(mx.float32)
            )
            h2 = nax_group_norm_conv3d(
                h1,
                self.conv1.norm.weight,
                self.conv1.norm.bias,
                packed2,
                bias2,
                groups=out_ch,
                eps=self.conv1.norm.eps,
                layout="ndhwc",
                activation="leaky_relu",
                leaky_slope=0.01,
                stride=1,
                mx=mx,
            )
        else:
            h1_act = self.conv1.norm(h1, leaky_slope=0.01, out_dtype=dtype)
            h2 = self.conv2.conv_only(h1_act)

        return self.conv2.norm(h2, residual=residual, leaky_slope=0.01, out_dtype=x.dtype)


class EncoderStage(nn.Module):
    """One residual encoder stage holding ``n_blocks`` ``BasicBlockD`` modules."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_blocks: int,
        stride: int,
        *,
        packed_cache: PackedWeightCache | None = None,
    ) -> None:
        super().__init__()
        cache = PackedWeightCache() if packed_cache is None else packed_cache
        blocks: list[BasicBlockD] = [
            BasicBlockD(in_channels, out_channels, stride=stride, packed_cache=cache)
        ]
        for _ in range(1, n_blocks):
            blocks.append(BasicBlockD(out_channels, out_channels, stride=1, packed_cache=cache))
        self.blocks = blocks

    def __call__(self, x: array) -> array:
        eval_per_block = int(x.shape[1]) * int(x.shape[2]) * int(x.shape[3]) >= 250_000
        for block in self.blocks:
            x = block(x)
            if eval_per_block:
                mx.eval(x)
        return x


def fast_up2x(layer: nn.ConvTranspose3d, x: array) -> array:
    """Exact ``ConvTranspose3d(k=2, s=2, p=0)`` via 1x1 matmul + 2x2x2 voxel shuffle."""
    n, d, h, w, c_in = x.shape
    dtype = x.dtype
    weight = layer.weight if layer.weight.dtype == dtype else layer.weight.astype(dtype)
    bias = layer.bias if layer.bias.dtype == dtype else layer.bias.astype(dtype)
    c_out = weight.shape[0]
    w_mat = mx.reshape(mx.transpose(weight, (1, 2, 3, 0, 4)), (8 * c_out, c_in))
    y = mx.matmul(x, mx.transpose(w_mat, (1, 0)))
    y = mx.reshape(y, (n, d, h, w, 2, 2, 2, c_out))
    y = mx.transpose(y, (0, 1, 4, 2, 5, 3, 6, 7))
    return mx.reshape(y, (n, d * 2, h * 2, w * 2, c_out)) + bias


class NNInteractiveResEncUNet(nn.Module):
    """ResEnc-L 6-stage 3D U-Net (8 input channels -> 2 binary logits) for nnInteractive v2.0."""

    def __init__(self, *, precision: Precision = "fast-fp16") -> None:
        super().__init__()
        self._precision: Precision = parse_precision(precision)
        self._packed_cache = PackedWeightCache()
        self.stem = ConvNormAct(
            IN_CHANNELS,
            FEATURES_PER_STAGE[0],
            kernel_size=3,
            stride=1,
            padding=1,
            packed_cache=self._packed_cache,
        )
        stages: list[EncoderStage] = []
        in_ch = FEATURES_PER_STAGE[0]
        for stage_idx, (out_ch, n_blocks) in enumerate(
            zip(FEATURES_PER_STAGE, N_BLOCKS_PER_STAGE, strict=True)
        ):
            stride = 1 if stage_idx == 0 else 2
            stages.append(
                EncoderStage(
                    in_ch, out_ch, n_blocks, stride=stride, packed_cache=self._packed_cache
                )
            )
            in_ch = out_ch
        self.encoder_stages = stages

        transpconvs: list[nn.ConvTranspose3d] = []
        dec_convs: list[ConvNormAct] = []
        n_stages = len(FEATURES_PER_STAGE)
        for i in range(n_stages - 1):
            below = FEATURES_PER_STAGE[n_stages - 1 - i]
            skip_ch = FEATURES_PER_STAGE[n_stages - 2 - i]
            transpconvs.append(
                nn.ConvTranspose3d(below, skip_ch, kernel_size=2, stride=2, padding=0, bias=True)
            )
            dec_convs.append(
                ConvNormAct(
                    skip_ch * 2,
                    skip_ch,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    with_act=True,
                    packed_cache=self._packed_cache,
                )
            )
        self.transpconvs = transpconvs
        self.decoder_convs = dec_convs
        self.seg_head = nn.Conv3d(
            FEATURES_PER_STAGE[0], NUM_CLASSES, kernel_size=1, stride=1, padding=0, bias=True
        )

    @property
    def precision(self) -> Precision:
        """Active precision tier (``'source-fp32'`` or ``'fast-fp16'``)."""
        return self._precision

    def cast_compute_weights_fp16(self) -> None:
        """Cast internal conv/upsample weights to FP16 while keeping norms, biases, & head FP32."""
        dropped: list[array] = [self.stem.cast_weight_fp16()]
        for stage in self.encoder_stages:
            for block in stage.blocks:
                dropped.extend(block.cast_weights_fp16())
        for cna in self.decoder_convs:
            dropped.append(cna.cast_weight_fp16())
        for up in self.transpconvs:
            up.weight = up.weight.astype(mx.float16)
            up.bias = up.bias.astype(mx.float16)
        self._packed_cache.drop(dropped)

    def __call__(self, x: array) -> array:
        """Forward pass on ``(1, D, H, W, 8)`` returning ``(1, D, H, W, 2)`` FP32 logits."""
        compute_dtype = mx.float16 if self._precision == "fast-fp16" else mx.float32
        inp = x if x.dtype == compute_dtype else x.astype(compute_dtype)
        h = self.stem(inp)
        mx.eval(h)
        skips: list[array | None] = []
        for stage in self.encoder_stages:
            h = stage(h)
            mx.eval(h)
            skips.append(h)

        # Release skip references as the decoder consumes them to minimize peak Metal memory.
        lres = skips[-1]
        skips[-1] = None
        assert lres is not None
        n_stages = len(self.encoder_stages)
        for i, (up, conv) in enumerate(zip(self.transpconvs, self.decoder_convs, strict=True)):
            skip_idx = n_stages - 2 - i
            skip = skips[skip_idx]
            skips[skip_idx] = None
            assert skip is not None
            h_up = fast_up2x(up, lres)
            del lres
            up_voxels = int(h_up.shape[1]) * int(h_up.shape[2]) * int(h_up.shape[3])
            if up_voxels >= _SPLIT_DECODER_MIN_VOXELS:
                mx.eval(h_up)
            lres = conv.call_concat_pair(h_up, skip)
            del h_up, skip
            mx.eval(lres)
        # Keep final segmentation logits in FP32.
        out_in = lres if lres.dtype == mx.float32 else lres.astype(mx.float32)
        return self.seg_head(out_in)


def load_weights(
    weights_file: Path, *, precision: Precision = "fast-fp16"
) -> NNInteractiveResEncUNet:
    """Load converted SafeTensors weights into an eval-mode ``NNInteractiveResEncUNet``.

    The file must be labeled as v2.0. v1.0 has the same tensor shapes but other prompt channels,
    so its weights would load and give wrong masks.
    """
    tier = parse_precision(precision)
    if not weights_file.is_file():
        raise AssetNotReadyError(f"nnInteractive weights file is missing: {weights_file}")
    apply_cache_limit(mx)
    loaded, metadata = cast(
        "tuple[dict[str, array], dict[str, str]]", mx.load(str(weights_file), return_metadata=True)
    )
    if metadata.get("checkpoint") != CHECKPOINT:
        raise AssetNotReadyError(
            f"{weights_file} does not hold {CHECKPOINT} weights; omit weights_path to download them"
        )
    items: list[tuple[str, array]] = [(k, v.astype(mx.float32)) for k, v in loaded.items()]
    net = NNInteractiveResEncUNet(precision=tier)
    net.eval()
    net.load_weights(items, strict=True)
    if tier == "fast-fp16":
        net.cast_compute_weights_fp16()
    mx.eval(net.parameters())
    return net
