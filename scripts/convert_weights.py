"""Convert the DKFZ nnInteractive v2.0 PyTorch checkpoint to deduplicated MLX SafeTensors."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.numpy import save_file

UPSTREAM_REPO = "nnInteractive/nnInteractive"
UPSTREAM_PREFIX = "nnInteractive_v2.0"
UPSTREAM_REVISION = "363751c68475583a239472aa9fbcf1dc3e8b2ff7"


def _remap_key(key: str) -> str | None:
    if ".all_modules." in key or key.startswith("decoder.encoder."):
        return None
    if key.startswith("encoder.stem.convs.0."):
        return "stem." + key.removeprefix("encoder.stem.convs.0.")
    if key.startswith("encoder.stages."):
        tail = key.removeprefix("encoder.stages.")
        tail = tail.replace(".skip.1.", ".skip_proj.")
        return "encoder_stages." + tail
    if key.startswith("decoder.transpconvs."):
        return "transpconvs." + key.removeprefix("decoder.transpconvs.")
    if key.startswith("decoder.stages."):
        rest = key.removeprefix("decoder.stages.")
        idx, _, tail = rest.partition(".")
        if not tail.startswith("convs.0."):
            raise ValueError(f"Unexpected decoder stage weight key: {key}")
        return f"decoder_convs.{idx}." + tail.removeprefix("convs.0.")
    if key.startswith("decoder.seg_layers.4."):
        return "seg_head." + key.removeprefix("decoder.seg_layers.4.")
    if key.startswith("decoder.seg_layers."):
        # Deep-supervision heads (0..3) are unused at inference.
        return None
    raise ValueError(f"Unrecognized nnInteractive weight key: {key}")


def _upstream_file(name: str) -> Path:
    return Path(
        hf_hub_download(UPSTREAM_REPO, f"{UPSTREAM_PREFIX}/{name}", revision=UPSTREAM_REVISION)
    )


def convert(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = _upstream_file("fold_0/checkpoint_final.pth")
    plans_path = _upstream_file("plans.json")
    info_path = _upstream_file("inference_info.json")
    lic_path = _upstream_file("LICENSE")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd: dict[str, torch.Tensor] = ckpt["network_weights"]

    tensors: dict[str, np.ndarray] = {}
    for raw_key, val in sd.items():
        mapped = _remap_key(raw_key)
        if mapped is None:
            continue
        arr = val.detach().cpu().to(torch.float32).numpy()
        if mapped.startswith("transpconvs.") and mapped.endswith(".weight") and arr.ndim == 5:
            # PyTorch ConvTranspose3d: (C_in, C_out, KD, KH, KW) -> MLX: (C_out, KD, KH, KW, C_in)
            arr = np.ascontiguousarray(arr.transpose(1, 2, 3, 4, 0))
        elif arr.ndim == 5:
            # PyTorch Conv3d: (C_out, C_in, KD, KH, KW) -> MLX: (C_out, KD, KH, KW, C_in)
            arr = np.ascontiguousarray(arr.transpose(0, 2, 3, 4, 1))
        tensors[mapped] = np.ascontiguousarray(arr)

    out_file = output_dir / "model.safetensors"
    # v1.0 has the same tensor shapes but other prompt channels, so the loader checks this label.
    save_file(tensors, str(out_file), metadata={"checkpoint": UPSTREAM_PREFIX})
    shutil.copy2(plans_path, output_dir / "plans.json")
    shutil.copy2(info_path, output_dir / "inference_info.json")
    shutil.copy2(lic_path, output_dir / "LICENSE")
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["NNInteractiveResEncUNet"],
                "model_type": "nninteractive",
                "version": "2.0",
                "patch_size": [192, 192, 192],
                "in_channels": 8,
                "num_classes": 2,
                "point_radius": 4,
                "interaction_decay": 0.98,
                "license": "CC BY-NC-SA 4.0",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    size_mb = out_file.stat().st_size / 1e6
    print(f"Converted {len(tensors)} tensors to {out_file} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    convert(Path(sys.argv[1]))
