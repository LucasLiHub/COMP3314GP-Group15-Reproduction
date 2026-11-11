"""Corel image auditing and the 285-dimensional features in Section VI-B."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path

from matplotlib.colors import rgb_to_hsv
import numpy as np
from PIL import Image


FEATURE_VERSION = 1
FEATURE_SETTINGS = {
    "version": FEATURE_VERSION,
    "color": "Joint HSV histogram, 8 x 8 x 4 bins, divided by pixel count.",
    "luminance": "Full-range Y = 0.299 R + 0.587 G + 0.114 B, RGB in [0, 1].",
    "texture": "Three orthonormal Haar levels, signed mean and population SD of LL/LH/HL/HH.",
    "wavelet_boundary": "Replicate the final row or column before each odd-sized level.",
    "shape": "Five global MPEG-7 edge-filter frequencies, threshold 11/255.",
    "edge_blocks": "Power-of-two square blocks, approximately 1100 per image, minimum 2.",
    "geometry": "Retain original dimensions and orientation; discard incomplete edge blocks.",
    "normalization": "Per-coordinate database mean and population SD, without labels.",
    "image_policy": "Decode by content and convert to RGB; retain all supplied files and labels.",
}


def image_features(rgb):
    """Extract 256 HSV, 24 Haar, and five global edge-histogram values."""
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 8:
        raise ValueError("A color image must have three channels and at least eight pixels per axis.")
    if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("RGB values must be finite and lie in [0, 1].")
    hsv = rgb_to_hsv(rgb)
    bins = np.minimum((hsv * [8, 8, 4]).astype(int), [7, 7, 3])
    indices = (bins[:, :, 0] * 8 + bins[:, :, 1]) * 4 + bins[:, :, 2]
    color = np.bincount(indices.ravel(), minlength=256) / indices.size
    luminance = rgb @ np.array([.299, .587, .114])

    approximation = luminance
    texture = []
    for _ in range(3):
        height, width = approximation.shape
        padded = np.pad(approximation, ((0, height % 2), (0, width % 2)), mode="edge")
        first, second = padded[::2, ::2], padded[::2, 1::2]
        third, fourth = padded[1::2, ::2], padded[1::2, 1::2]
        subbands = [(first + second + third + fourth) / 2,
                    (first - second + third - fourth) / 2,
                    (first + second - third - fourth) / 2,
                    (first - second - third + fourth) / 2]
        for subband in subbands:
            texture.extend([subband.mean(), subband.std()])
        approximation = subbands[0]

    height, width = luminance.shape
    block_size = 2 ** max(1, int(np.floor(np.log2(np.sqrt(height * width / 1100)))))
    block_size = min(block_size, 2 ** int(np.floor(np.log2(min(height, width)))))
    block_rows, block_columns = height // block_size, width // block_size
    blocks = luminance[:block_rows * block_size, :block_columns * block_size]
    blocks = blocks.reshape(block_rows, block_size, block_columns, block_size).transpose(0, 2, 1, 3)
    half = block_size // 2
    quadrants = np.stack([blocks[:, :, :half, :half].mean(axis=(-2, -1)),
                          blocks[:, :, :half, half:].mean(axis=(-2, -1)),
                          blocks[:, :, half:, :half].mean(axis=(-2, -1)),
                          blocks[:, :, half:, half:].mean(axis=(-2, -1))], axis=-1)
    filters = np.array([[1, 1, -1, -1], [np.sqrt(2), 0, 0, -np.sqrt(2)],
                        [1, -1, 1, -1], [0, np.sqrt(2), -np.sqrt(2), 0],
                        [2, -2, -2, 2]])
    responses = np.abs(quadrants @ filters.T)
    edge_blocks = responses.max(axis=-1) >= 11 / 255
    edge_types = responses.argmax(axis=-1)[edge_blocks]
    shape = np.bincount(edge_types, minlength=5) / edge_blocks.size
    return np.concatenate([color, np.asarray(texture), shape])


def atomic_npz(path, **arrays):
    """Replace a complete compressed array archive after a successful write."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def load_corel_features(directory, cache, workers=4):
    """Validate source hashes before reusing a self-contained feature cache."""
    directory, cache = Path(directory), Path(cache)
    classes = sorted((path for path in directory.iterdir() if path.is_dir() and path.name.isdecimal()),
                     key=lambda path: int(path.name))
    paths = [path for category in classes for path in sorted(category.iterdir()) if path.is_file()]
    if not paths:
        raise ValueError("The Corel directory must contain numeric category folders with images.")
    relative_paths = [path.relative_to(directory).as_posix() for path in paths]
    labels = np.array([int(path.parent.name) for path in paths], dtype=np.int64)

    def file_hash(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        hashes = list(executor.map(file_hash, paths))
    signature = hashlib.sha256(json.dumps({"settings": FEATURE_SETTINGS,
                                          "files": list(zip(relative_paths, hashes))},
                                         sort_keys=True).encode()).hexdigest()
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            report = json.loads(str(saved["report"]))
            if report["source_signature"] == signature:
                features = saved["features"].copy()
                if features.shape != (len(paths), 285) or not np.isfinite(features).all():
                    raise ValueError("The saved feature cache has invalid dimensions or values.")
                return features, labels, relative_paths, report

    def extract(item):
        path, expected_hash = item
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_hash:
            raise ValueError(f"A source image changed during extraction: {path.name}.")
        with Image.open(BytesIO(raw)) as image:
            decoded_format, original_mode, size = image.format, image.mode, image.size
            rgb = image.convert("RGB")
            pixels = np.asarray(rgb)
            pixel_hash = hashlib.sha256(repr(size).encode() + pixels.tobytes()).hexdigest()
            features = image_features(pixels.astype(np.float64) / 255)
        return features, {"size": list(size), "mode": original_mode,
                          "format": decoded_format, "pixel_sha256": pixel_hash}

    values, descriptions = [], []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, (value, description) in enumerate(executor.map(extract, zip(paths, hashes)), 1):
            values.append(value)
            descriptions.append(description)
            if index % 1000 == 0:
                print(f"Extracted {index}/{len(paths)} Corel feature vectors.", flush=True)
    raw_features = np.stack(values)
    mean, scale = raw_features.mean(axis=0), raw_features.std(axis=0)
    scale[scale < np.finfo(float).eps] = 1
    features = (raw_features - mean) / scale
    duplicates = defaultdict(list)
    records = []
    for path, digest, label, description in zip(relative_paths, hashes, labels, descriptions):
        records.append({"path": path, "label": int(label), "sha256": digest, **description})
        duplicates[description["pixel_sha256"]].append(path)
    report = {"source_signature": signature, "feature_settings": FEATURE_SETTINGS,
              "feature_sha256": hashlib.sha256(features.tobytes()).hexdigest(),
              "images": len(paths), "classes": len(classes),
              "class_counts": dict(sorted(Counter(map(int, labels)).items())),
              "feature_dimension": features.shape[1], "files": records,
              "pixel_duplicate_groups": [group for group in duplicates.values() if len(group) > 1],
              "format_anomalies": [row for row in records
                                   if row["mode"] != "RGB" or row["format"] != "JPEG"],
              "semantic_review_notes": ["91/91_9145.jpg shows cigars among instrument examples; retained as supplied."]
              if "91/91_9145.jpg" in relative_paths else []}
    cache.parent.mkdir(parents=True, exist_ok=True)
    atomic_npz(cache, features=features, raw_features=raw_features, mean=mean, scale=scale,
               labels=labels, paths=np.asarray(relative_paths), report=json.dumps(report, sort_keys=True))
    return features, labels, relative_paths, report
