import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import rasterio
import torch

from .dataset import Normalization, RGB_BANDS, read_image, tiff_files
from .model import ARCHITECTURE, ROOT, S2BFieldNet


DEFAULT_CONFIG = ROOT / "config/inference.json"


def configure_backend(backend):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = backend["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = backend["cudnn_benchmark"]
    torch.backends.cudnn.allow_tf32 = backend["cudnn_allow_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = backend["matmul_allow_tf32"]


def read_checkpoint(path):
    if not path.is_file():
        raise FileNotFoundError(f"Segmentation checkpoint missing: {path}. Run src.train or supply an existing checkpoint.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != ARCHITECTURE or checkpoint.get("rgb_bands") != list(RGB_BANDS):
        raise ValueError("Expected a complete S2B-FieldNet segmentation checkpoint with RGB bands [3, 2, 1]")
    return checkpoint


def logit_cutoff(probability):
    if not 0 < probability < 1:
        raise ValueError("Probability threshold must be between 0 and 1")
    return math.log(probability / (1 - probability))


def write_mask(path, mask, profile):
    with rasterio.open(path, "w", driver="GTiff", height=profile["height"], width=profile["width"],
                       count=1, dtype="uint8", compress="lzw", nodata=None,
                       crs=profile["crs"], transform=profile["transform"]) as output:
        output.write(mask, 1)


def device_for(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select --device cpu to run on the CPU.")
    return torch.device(name)


def main():
    parser = argparse.ArgumentParser(description="S2B-FieldNet Wuhan-1 cropland inference")
    parser.add_argument("--checkpoint", "--pretrained", type=Path, required=True)
    parser.add_argument("--input_dataset", type=Path, required=True, help="Dataset root containing test/images")
    parser.add_argument("--output_dir", "--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    images = tiff_files(args.input_dataset / "test/images")
    outputs = [args.output_dir / f"{path.stem}.tif" for path in images]
    if len({path.name.casefold() for path in outputs}) != len(outputs):
        raise ValueError("Input TIFF stems must be unique")
    for path in outputs:
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")

    config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    checkpoint = read_checkpoint(args.checkpoint)
    configure_backend(checkpoint.get("inference_backend", config["inference_backend"]))
    torch.set_num_threads(4)
    device = device_for(args.device)
    normalization = Normalization(checkpoint["normalization"])
    cutoff = logit_cutoff(checkpoint.get("threshold", config["threshold"]))
    model = S2BFieldNet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for image_path, output_path in zip(images, outputs, strict=True):
            image, profile = read_image(image_path)
            if min(image.shape[-2:]) < 32:
                raise ValueError(f"{image_path}: both image dimensions must be at least 32 pixels")
            image = normalization.standardize(normalization.clip(image))
            tensor = torch.from_numpy(image).unsqueeze(0).to(device)
            logits = model(tensor)[0, 0]
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"{image_path}: non-finite segmentation logits")
            mask = (logits >= cutoff).to(torch.uint8).cpu().numpy()
            write_mask(output_path, mask, profile)
    print(f"S2B-FieldNet: wrote {len(outputs)} masks to {args.output_dir}")


if __name__ == "__main__":
    main()
