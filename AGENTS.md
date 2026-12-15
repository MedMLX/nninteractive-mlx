# nnInteractive MLX

Native Apple Silicon MLX runtime for DKFZ nnInteractive v1.0 3D interactive medical image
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
- Float32 inference with `ResidualEncoderUNet` (ResEnc-L `3d_fullres_ps192_bs24`, 8 input channels,
  2 output channels) and release-as-you-go decoder skips.
- Exact nonzero-bbox z-score normalization, Euclidean distance-transform point placement,
  exponential interaction decay (0.98), adaptive auto-zoom up to 4×, and coarse-to-fine local
  refinement.
- Pretrained `nnInteractive_v1.0` weights are CC BY-NC-SA 4.0 (MIC-DKFZ).
