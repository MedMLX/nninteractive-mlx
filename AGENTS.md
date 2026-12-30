# nnInteractive MLX

Native Apple Silicon MLX runtime for DKFZ nnInteractive v2.0 3D interactive medical image
segmentation (points, 2D boxes, scribbles, lassos, and initial masks).

## Commands

```bash
uv run ruff check src tests
uv run pyright --warnings src tests
uv run pytest
```

## Contracts

- Pure MLX runtime on Apple Silicon Metal with zero PyTorch runtime dependency.
- Native NIfTI `(X, Y, Z)` array order, as upstream callers pass it: no reorientation; prompts
  index that array and masks are written on the source grid with the source header.
- `ResidualEncoderUNet` (ResEnc-L `3d_fullres_ps192_bs24`, 8 input channels, 2 output channels) with
  release-as-you-go decoder skips. `fast-fp16` is the default, as upstream runs half precision;
  check parity against upstream in `source-fp32`.
- Session behavior follows upstream 2.9.0: nonzero-bbox z-score normalization, Euclidean
  distance-transform point placement, exponential interaction decay (0.98), adaptive auto-zoom up
  to 4×, a refinement patch that always holds the prompt, and patches that fade into the coarse
  mask over a 24-voxel margin.
- Prompt channels follow the checkpoint's `inference_info.json`: boxes 1/2, lassos 3/4, points and
  scribbles 5/6. v1.0 has the same tensor shapes but other channels, so `load_weights` accepts only
  files labeled `nnInteractive_v2.0`.
- Core's `nninteractive` weights entry stays on v1.0 for releases up to 0.2.0; this package uses
  `nninteractive-v2`.
- Pretrained `nnInteractive_v2.0` weights are CC BY-NC-SA 4.0 (MIC-DKFZ).
