from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import random

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


RGB_BANDS = (3, 2, 1)


@dataclass(frozen=True)
class SamplePair:
    image: Path
    mask: Path


def tiff_files(directory):
    files = sorted(path for path in directory.iterdir()
                   if path.is_file() and path.suffix.lower() in {".tif", ".tiff"})
    if not files:
        raise FileNotFoundError(f"No TIFF files in {directory}")
    if len({path.name.casefold() for path in files}) != len(files):
        raise ValueError(f"TIFF names differ only by case in {directory}")
    return files


def file_hash(path):
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def load_split(root, split_path):
    split = json.loads(split_path.read_text(encoding="utf-8-sig"))
    if split.get("version") != 1:
        raise ValueError("Expected split version 1")
    train, val = split["train"], split["validation"]
    names = set(train) | set(val)
    if not train or not val or len(names) != len(train) + len(val):
        raise ValueError("Training and validation must be nonempty, disjoint and deduplicated")
    images = {path.name: path for path in tiff_files(root / "train/images")}
    masks = {path.name: path for path in tiff_files(root / "train/masks")}
    if names != images.keys() or names != masks.keys():
        raise ValueError("Split must cover the exact filenames in train/images and train/masks")

    if "image_pixel_hashes" in split:
        pixels = split["image_pixel_hashes"]
        if {pixels[name] for name in train} & {pixels[name] for name in val}:
            raise ValueError("Training and validation contain identical image pixels")
    if "dataset_file_hashes" in split:
        records = split["dataset_file_hashes"]
        for name in sorted(names):
            expected = records[name]
            if (file_hash(images[name]) != expected["image_sha256"]
                    or file_hash(masks[name]) != expected["mask_sha256"]):
                raise ValueError(f"Dataset file hash differs from the split: {name}")

    return ([SamplePair(images[name], masks[name]) for name in train],
            [SamplePair(images[name], masks[name]) for name in val])


def read_image(path):
    with rasterio.open(path) as source:
        if source.dtypes != ("uint16",) * 3:
            raise ValueError(f"{path}: expected three UInt16 bands")
        image = source.read(list(RGB_BANDS), masked=False)
        return np.ascontiguousarray(image, dtype=np.float32), dict(source.profile)


def read_mask(path):
    with rasterio.open(path) as source:
        if source.dtypes != ("uint8",):
            raise ValueError(f"{path}: expected a single UInt8 mask band")
        mask = source.read(1, masked=False)
    if mask.max() > 1:
        raise ValueError(f"{path}: expected mask class IDs 0 and 1")
    return np.ascontiguousarray(mask, dtype=np.int64)


def fit_normalization(paths):
    paths = list(paths)
    histograms = np.zeros((3, 1 << 16), dtype=np.int64)
    samples = []
    pixels_per_image = 4096
    percentiles = (1.0, 99.0)
    for path in paths:
        image, _ = read_image(path)
        flat = image.reshape(3, -1)
        indices = np.linspace(0, flat.shape[1] - 1, pixels_per_image, dtype=np.int64)
        samples.append(flat if flat.shape[1] <= pixels_per_image else flat[:, indices])
        for histogram, band in zip(histograms, flat, strict=True):
            histogram += np.bincount(band.astype(np.intp), minlength=len(histogram))
    pixels = np.concatenate(samples, axis=1)
    limits = np.percentile(pixels, percentiles, axis=1)
    lower = limits[0].astype(np.float32)
    upper = np.maximum(limits[1], lower + 1.0).astype(np.float32)
    levels = np.arange(histograms.shape[1], dtype=np.float32)
    scaled = np.clip((levels - lower[:, None]) / (upper - lower)[:, None], 0, 1)
    count = int(histograms[0].sum())
    mean = (histograms * scaled).sum(axis=1) / count
    variance = (histograms * (scaled - mean[:, None]) ** 2).sum(axis=1) / count
    reference = scaled[np.arange(3), histograms.argmax(axis=1)]
    constant = ~np.any((histograms > 0) & (scaled != reference[:, None]), axis=1)
    return {
        "version": 2, "method": "train_percentile_clip_rrn",
        "scope": "training-only quantiles and clipped population moments",
        "band_indices": list(RGB_BANDS), "channel_order": ["R", "G", "B"],
        "percentiles": list(percentiles), "lower": lower.tolist(), "upper": upper.tolist(),
        "mean": mean.tolist(), "std": np.where(constant, 1.0, np.sqrt(variance)).tolist(),
        "minimum_span_adjusted_channels": np.flatnonzero(limits[1] < lower + 1.0).tolist(),
        "sample_method": "equally_spaced_flat_pixels_per_image", "pixels_per_image": pixels_per_image,
        "sampled_pixel_count": int(pixels.shape[1]), "fit_image_count": len(paths),
        "fit_image_names": [path.name for path in paths], "moment_pixel_count": count,
        "constant_channels": np.flatnonzero(constant).tolist(),
    }


class Normalization:
    def __init__(self, stats):
        if stats.get("band_indices") != list(RGB_BANDS):
            raise ValueError("Expected normalization fitted to RGB bands [3, 2, 1]")
        vectors = np.asarray([stats[key] for key in ("lower", "upper", "mean", "std")], dtype=np.float32)
        if vectors.shape != (4, 3) or not np.isfinite(vectors).all():
            raise ValueError("Normalization requires four finite RGB vectors")
        self.lower, upper, self.mean, self.std = vectors[:, :, None, None]
        self.span = upper - self.lower
        if (self.span <= 0).any() or (self.std <= 0).any():
            raise ValueError("Normalization spans and standard deviations must be positive")

    def clip(self, image):
        return np.clip((image - self.lower) / self.span, 0.0, 1.0)

    def standardize(self, image):
        return np.ascontiguousarray((image - self.mean) / self.std)


def augment_pair(image, mask, rng):
    from torchvision.transforms.functional import gaussian_blur

    if rng.random() < 0.5:
        image, mask = image[:, :, ::-1], mask[:, ::-1]
    if rng.random() < 0.5:
        image, mask = image[:, ::-1, :], mask[::-1, :]
    sigma = 0.15 + rng.random() * (1.3 - 0.15)
    kernel_size = 2 * math.ceil(3 * sigma) + 1
    blurred = gaussian_blur(torch.from_numpy(np.ascontiguousarray(image)),
                            [kernel_size, kernel_size], [sigma, sigma])
    return blurred.numpy(), mask


def radiometric_jitter(image, rng):
    brightness = rng.uniform(-0.06, 0.06)
    contrast = 1 + rng.uniform(-0.15, 0.15)
    gamma = 1 + rng.uniform(-0.20, 0.20)
    adjusted = np.clip((image - 0.5) * np.float32(contrast) + np.float32(0.5 + brightness), 0, 1)
    return np.power(adjusted, np.float32(gamma))


class CroplandDataset(Dataset):
    def __init__(self, pairs, stats, *, seed=42, epoch=None):
        self.pairs = pairs
        self.normalization = Normalization(stats)
        self.seed = seed
        self.epoch = epoch

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        image, _ = read_image(pair.image)
        mask = read_mask(pair.mask)
        if image.shape[1:] != (512, 512) or mask.shape != (512, 512):
            raise ValueError(f"{pair.image.name}: image and mask must both be 512×512")
        if self.epoch is not None:
            rng = random.Random((self.seed + self.epoch * 1_000_003 + index) % 2**32)
            image, mask = augment_pair(image, mask, rng)
            image = radiometric_jitter(self.normalization.clip(image), rng)
        else:
            image = self.normalization.clip(image)
        return torch.from_numpy(self.normalization.standardize(image)), torch.from_numpy(np.ascontiguousarray(mask))
