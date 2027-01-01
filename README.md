<div align="center">

# nnInteractive

Segment any object in a 3D CT, MRI, PET or microscopy volume from clicks, boxes, scribbles or lassos.

[![PyPI](https://img.shields.io/pypi/v/nninteractive-mlx)](https://pypi.org/project/nninteractive-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/nninteractive-mlx)](https://pypi.org/project/nninteractive-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/nninteractive-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/nninteractive-mlx/blob/v0.2.0/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/nninteractive-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/nninteractive-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/nninteractive-mlx/main/docs/example.png" alt="Axial abdominal CT with a click on the liver and a box around a liver tumor, the predicted liver and tumor masks on that slice, and a 3D view of both masks" width="100%"></a>

<sub>Contrast-enhanced CT from <a href="https://doi.org/10.7937/TCIA.5FNA-0924">HCC-TACE-Seg</a> case HCC_063 (The Cancer Imaging Archive, CC BY 4.0). One click on the liver and one box around the tumor, on the same slice, each segmented in its own run. The 3D view smooths the mask surfaces.</sub>

[Model guide](https://medmlx.org/models/nninteractive-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/nninteractive-mlx) · [Original model](https://github.com/MIC-DKFZ/nnInteractive)

</div>

| Input | Output |
| :--- | :--- |
| 3D CT, MRI, PET or microscopy · NIfTI, with point, box, scribble or lasso prompts | Binary mask on the input grid |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `nninteractive` | 409 MB | 3.93 GB | 512×512×99 abdominal CT, one click on the liver with 2.25× AutoZoom and refinement |

These figures are for the unreleased development version. MedMLX declares 6.17 GB for
the published 0.2.0 package.

The MedMLX memory estimate adds 19 bytes per voxel for the normalized image, prompt
channels and mask in host memory.

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "nninteractive-mlx>=0.2.0"
```

The published 0.2.0 package uses nnInteractive v1.0 weights and defaults to
`source-fp32`. The rest of this page describes the unreleased development version,
which uses v2.0 weights and defaults to `fast-fp16`. To try it from a checkout of the
`dev` branch, run `uv pip install -e .` in the active environment. Keep the two
checkpoints separate.

## Run

```python
from nninteractive_mlx import run

result = run(
    image_path="ct.nii.gz",
    output_dir="out",
    points_voxels=[[199, 157, 66]],
    point_labels=[1],
)
print(result["outputs"]["mask"])
```

Weights download from [`MedMLX/nninteractive-mlx`](https://huggingface.co/MedMLX/nninteractive-mlx)
on first use; `medmlx setup nninteractive` downloads ahead of time. For local weights,
pass `weights_path` as a folder containing the converted v2.0 `model.safetensors`; v1.0
weights are rejected.

Prompts index the NIfTI data array in its native `(X, Y, Z)` order; the image is not
reoriented or resampled. A point is a zero-based `[x, y, z]` voxel index. A box is three
half-open `[start, stop)` ranges in the same order, one of them a single slice. A scribble
or lasso is a NIfTI mask with the image's shape and affine: its nonzero voxels are the
scribbled voxels, or the inside of the lasso. To combine prompts, pass them in interaction
order:

```python
result = run(
    image_path="ct.nii.gz",
    output_dir="out-prompts",
    prompts=[
        {"box": [[98, 149], [213, 263], [66, 67]], "label": 1},
        {"point": [124, 240, 62], "label": 1},
        {"scribble_path": "scribble.nii.gz", "label": 0},
    ],
)
```

### Interactive segmentation

`load_model` keeps the network and the normalized image in memory between calls, so each
new prompt refines the current mask. It takes `weights_path`, `do_autozoom` and
`precision`:

```python
from nninteractive_mlx import load_model

with load_model() as model:
    model.set_image(image_path="ct.nii.gz")
    model.add_prompt(box=[[98, 149], [213, 263], [66, 67]])
    model.add_prompt(point=[124, 240, 62])
    model.add_prompt(point=[146, 261, 65], label=0, output_dir="out-session")
    model.reset()
```

- `set_image` reads and normalizes the scan once; a later call on the same file reuses it.
  `initial_mask_path` seeds the segmentation with an existing mask.
- `add_prompt` takes one `point`, `box`, `scribble_path` or `lasso_path`, or a
  `scribble_mask` or `lasso_mask` array on the image grid, with `label` 1 (include) or 0
  (exclude). With `output_dir` it writes the current mask; `model.session.prediction` holds
  it either way.
- `refine` applies a `prompts` list, or `points_voxels` with `point_labels`, to the current
  mask and writes the result to `output_dir`.
- `reset` clears the prompts and the mask and keeps the image.
- `model.run` reuses the network across scans. On the same scan, it clears earlier
  prompts by default. Pass `reset_interactions=False` to refine the previous mask.
  A different scan starts with an empty prompt history. Set `do_autozoom` on a
  call to override the loaded model's setting for that call.

### Inputs and outputs

| Argument | Meaning |
| --- | --- |
| `image_path` | 3D NIfTI (`.nii` or `.nii.gz`), used in its stored `(X, Y, Z)` order |
| `output_dir` | Directory for `mask.nii.gz`; created if missing |
| `points_voxels` | Zero-based `[x, y, z]` indices, applied in order with a prediction after each |
| `point_labels` | `1` includes and `0` excludes; one per point |
| `prompts` | Ordered entries in place of the two point lists: `{"point": [x, y, z], "label": l}`, `{"box": [[x0, x1], [y0, y1], [z0, z1]], "label": l}`, `{"scribble_path": path, "label": l}` or `{"lasso_path": path, "label": l}` |
| `initial_mask_path` | Optional NIfTI mask with the image's shape and affine; nonzero voxels seed the segmentation |
| `do_autozoom` | `True` by default; widens the field of view up to 4× for objects larger than one patch |
| `weights_path` | Optional folder containing `model.safetensors` |
| `precision` | `fast-fp16` (default; convolutions in float16, normalization and the segmentation head in float32) or `source-fp32` (all float32; 6.20 GB peak on the CT above) |
| `overwrite` | `False` by default; an existing mask is replaced only when `True` |

- **Mask:** uint8, 1 for the object and 0 elsewhere, on the input grid with the input
  header (affine, qform, sform and units).
- **Return value:** `{"outputs": {"mask": path}, "artifacts": {"mask": ...}, "details": {...}}`.
  `details` holds the weights revision, precision, prompt count, AutoZoom setting,
  foreground voxel count and whether the image came from the cache.
- **Errors:** invalid images, prompts or masks raise `InvalidInputError`; missing weights
  raise `AssetNotReadyError`.

### Limits

- **Coordinates:** prompts index the stored array. A viewer that displays the scan in a
  standard orientation may number voxels differently, so convert its coordinates first.
- **Boxes:** the v2.0 weights take boxes that span a single slice.
- **Weights license:** the nnInteractive v2.0 weights are CC BY-NC-SA 4.0, for
  non-commercial use only.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `nninteractive` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `segment` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[segment,mcp]>=0.17.0"
medmlx doctor nninteractive
medmlx describe nninteractive
```

This install runs the published 0.2.0 package with v1.0 weights. Replace the example point with a voxel inside your target in the stored array. Inspect `outputs/cli-click/mask.nii.gz` on that slice.

```sh
medmlx run nninteractive image_path=ct.nii.gz \
  'points_voxels:=[[199,157,66]]' 'point_labels:=[1]' output_dir=outputs/cli-click
```

## License

[Apache-2.0](https://github.com/MedMLX/nninteractive-mlx/blob/v0.2.0/LICENSE). See [third-party notices](https://github.com/MedMLX/nninteractive-mlx/blob/v0.2.0/THIRD_PARTY_NOTICES.md). The nnInteractive v1.0 and v2.0 weights by the DKFZ Division of Medical Image Computing are [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and limited to non-commercial use.
