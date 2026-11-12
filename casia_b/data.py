"""Decode CASIA-B PNG recordings and cache their estimated cycle means."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .cycles import average_cycles, gait_signals


RECORDINGS = ["nm-01", "nm-02", "nm-03", "nm-04", "nm-05", "nm-06",
              "bg-01", "bg-02", "cl-01", "cl-02"]
SPLITS = {"Train": ["nm-01", "nm-02", "nm-03"], "Validation": ["nm-04"],
          "Gallery": ["nm-01", "nm-02", "nm-03", "nm-04"],
          "NM": ["nm-05", "nm-06"], "BG": ["bg-01", "bg-02"],
          "CL": ["cl-01", "cl-02"]}


@dataclass
class CasiaSet:
    name: str
    images: np.ndarray
    labels: np.ndarray
    sequence_ids: np.ndarray

    @property
    def features(self):
        return self.images.reshape(len(self.images), -1)


def make_splits(images, labels, sequence_ids):
    types = np.asarray(["-".join(value.split("-")[1:3]) for value in sequence_ids])
    splits = {}
    for name, recordings in SPLITS.items():
        keep = np.isin(types, recordings)
        splits[name] = CasiaSet(name, images[keep], labels[keep], sequence_ids[keep])
    train_ids = set(splits["Train"].sequence_ids)
    validation_ids = set(splits["Validation"].sequence_ids)
    gallery_ids = set(splits["Gallery"].sequence_ids)
    test_ids = set(np.concatenate([splits[name].sequence_ids for name in ["NM", "BG", "CL"]]))
    if train_ids & validation_ids or gallery_ids & test_ids:
        raise ValueError("Recording-level training, validation, and test splits overlap.")
    expected = set(np.unique(labels))
    for split in splits.values():
        if set(np.unique(split.labels)) != expected:
            raise ValueError(f"Identity coverage is incomplete in {split.name}.")
    return splits


def inventory(directory, view, exclusions):
    identities = sorted(path for path in directory.iterdir() if path.is_dir() and path.name.isdigit())
    jobs, metadata, excluded = [], [], []
    for identity in identities:
        for recording in RECORDINGS:
            sequence = f"{identity.name}-{recording}-{view}"
            folder = identity / recording / view
            if not folder.is_dir() and int(identity.name) not in exclusions:
                raise ValueError(f"Required sequence directory is missing: {folder}")
            files = sorted(folder.glob("*.png"))
            numbers = []
            for path in files:
                match = re.fullmatch(re.escape(sequence) + r"-(\d+)\.png", path.name)
                if match is None:
                    raise ValueError(f"Unexpected CASIA-B frame name: {path.name}")
                numbers.append(int(match[1]))
            order = np.argsort(numbers, kind="stable")
            files = [files[index] for index in order]
            numbers = [numbers[index] for index in order]
            if int(identity.name) in exclusions:
                excluded.append({"sequence_id": sequence, "frames": len(files),
                                 "reason": "Identity excluded before fitting or scoring."})
                continue
            if not files:
                raise ValueError(f"Required sequence has no PNG frames: {sequence}")
            for path in files:
                stat = path.stat()
                metadata.append((path.relative_to(directory).as_posix(), stat.st_size, stat.st_mtime_ns))
            jobs.append((sequence, int(identity.name), files, numbers))
    if len(identities) < 2 or len({job[1] for job in jobs}) < 2:
        raise ValueError("CASIA-B closed-set evaluation needs at least two identities.")
    return jobs, metadata, excluded, [int(path.name) for path in identities]


def decode_recording(job, threshold, min_step, max_step):
    sequence, identity, files, numbers = job
    frames, retained_numbers, hashes, blank = [], [], [], []
    formats, modes, intermediate = set(), set(), 0
    for path, number in zip(files, numbers):
        raw = path.read_bytes()
        hashes.append((path.name, sha256(raw).hexdigest()))
        with Image.open(BytesIO(raw)) as image:
            formats.add(image.format)
            modes.add(image.mode)
            values = np.asarray(image.convert("L"))
        if values.shape != (64, 64):
            raise ValueError(f"Expected a 64 by 64 silhouette: {path}")
        intermediate += int(np.any((values > 0) & (values < 255)))
        foreground = values >= threshold
        if not foreground.any():
            blank.append(number)
            continue
        frames.append(foreground)
        retained_numbers.append(number)
    if not frames:
        raise ValueError(f"The recording has no nonempty thresholded frames: {sequence}")
    frames = np.stack(frames)
    means, audit = average_cycles(frames, retained_numbers, min_step, max_step)
    audit.update(sequence_id=sequence, identity=identity, stored_frames=len(files),
                 decoded_frames=len(files), blank_frames=blank,
                 intermediate_grayscale_frames=intermediate,
                 image_formats=sorted(formats), image_modes=sorted(modes),
                 content_sha256=sha256(json.dumps(hashes).encode()).hexdigest(),
                 frame_numbers=retained_numbers, signals=gait_signals(frames).tolist())
    return means, audit


def load_dataset(directory, cache, view="090", exclusions=(5,), threshold=128,
                 min_step=6, max_step=20, workers=8):
    directory, cache = Path(directory).resolve(), Path(cache)
    jobs, metadata, excluded, identities = inventory(directory, view, exclusions)
    preprocessing = {"view": view, "excluded_identities": sorted(exclusions),
                     "threshold": threshold, "min_step": min_step, "max_step": max_step,
                     "image_shape": [64, 64],
                     "period": "Double the earliest strong lower-half area/width autocorrelation peak.",
                     "gaps": "Split at every missing or blank frame; discard incomplete tails.",
                     "cache_validation": "Ordered relative paths, sizes, modification times, and preprocessing code.",
                     "sources": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ["data.py", "cycles.py"]}}
    signature = sha256(json.dumps({"files": metadata, "preprocessing": preprocessing},
                                  sort_keys=True).encode()).hexdigest()
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            if str(saved["signature"]) == signature:
                images, labels, sequence_ids = (saved[name].copy() for name in
                                                ["images", "labels", "sequence_ids"])
                audit = json.loads(str(saved["audit"]))
                if (images.shape != (len(labels), 64, 64) or len(sequence_ids) != len(labels)
                        or not np.isfinite(images).all() or np.any((images < 0) | (images > 1))):
                    raise ValueError("The CASIA-B cycle cache is invalid.")
                print(f"Reused {len(images)} cached cycle means.", flush=True)
                return make_splits(images, labels, sequence_ids), audit
    results = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(decode_recording, job, threshold, min_step, max_step) for job in jobs]
        for index, future in enumerate(futures, 1):
            results.append(future.result())
            if index % 100 == 0 or index == len(jobs):
                print(f"Decoded {index}/{len(jobs)} CASIA-B recordings.", flush=True)
    images = np.concatenate([means for means, _ in results])
    records = [record for _, record in results]
    labels = np.concatenate([np.full(len(means), record["identity"], dtype=np.int64)
                             for means, record in results])
    sequence_ids = np.concatenate([np.full(len(means), record["sequence_id"])
                                   for means, record in results])
    splits = make_splits(images, labels, sequence_ids)
    audit = {"source_directory": str(directory), "signature": signature,
             "scope": "All decoded eligible recordings at the selected view.",
             "available_identities": identities, "preprocessing": preprocessing,
             "excluded_recordings": excluded, "identities": len(np.unique(labels)),
             "recordings": len(jobs), "frames": sum(record["stored_frames"] for record in records),
             "cycle_means": len(images), "records": records,
             "recording_manifest_sha256": sha256(json.dumps([
                 (record["sequence_id"], record["content_sha256"]) for record in records]).encode()).hexdigest(),
             "splits": {name: {"recordings": len(np.unique(split.sequence_ids)),
                               "cycles": len(split.labels), "identities": len(np.unique(split.labels))}
                        for name, split in splits.items()}}
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, images=images, labels=labels, sequence_ids=sequence_ids,
                            signature=signature, audit=json.dumps(audit))
    temporary.replace(cache)
    return splits, audit
