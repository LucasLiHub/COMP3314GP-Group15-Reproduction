"""Read the MPCA sample package while preserving its identity labels."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat


@dataclass
class GaitSet:
    name: str
    images: np.ndarray
    labels: np.ndarray
    audit: dict
    segments: np.ndarray | None = None

    @property
    def features(self):
        return self.images.reshape(len(self.images), -1)


def load_mpca_set(path, name, gallery_labels=None):
    """Average each supplied normalized half-cycle over its time axis.

    The MAT files provide one recording per positive identity in each split.
    Label zero has no gallery identity and is excluded from closed-set scoring.
    Full-cycle boundaries and original frame durations cannot be recovered here.
    """
    path = Path(path)
    contents = loadmat(path, variable_names=["fea3D", "gnd"])
    if not {"fea3D", "gnd"}.issubset(contents):
        raise ValueError(f"{path} must contain fea3D and gnd.")
    frames = contents["fea3D"]
    raw_labels = np.asarray(contents["gnd"]).reshape(-1)
    if frames.ndim != 4 or min(frames.shape) < 1:
        raise ValueError(f"{path} must have shape (height, width, time, samples).")
    if frames.shape[3] != len(raw_labels):
        raise ValueError(f"Sample and label counts differ in {path}.")
    if not np.isfinite(raw_labels).all() or not np.equal(raw_labels, np.floor(raw_labels)).all():
        raise ValueError(f"{path} contains noninteger or nonfinite identity labels.")
    if not np.isin(frames, [0, 1]).all():
        raise ValueError(f"{path} must contain binary silhouettes encoded as 0 and 1.")
    labels = raw_labels.astype(np.int64)
    if np.any(labels < 0):
        raise ValueError(f"{path} contains negative identity labels.")
    if np.any(frames.sum(axis=(0, 1, 2)) == 0):
        raise ValueError(f"{path} contains empty silhouette segments.")

    keep = labels > 0
    if gallery_labels is None and not keep.all():
        raise ValueError("The gallery must have a positive identity for every segment.")
    identities, counts = np.unique(labels[keep], return_counts=True)
    if len(identities) < 2:
        raise ValueError(f"{path} must contain at least two known identities.")
    if gallery_labels is not None and not np.isin(identities, gallery_labels).all():
        raise ValueError(f"{path} contains positive identities absent from the gallery.")

    # Averaging before any subspace fitting keeps the temporal adaptation explicit.
    images = frames.mean(axis=2, dtype=np.float64).transpose(2, 0, 1)[keep]
    audit = {
        "file": path.name,
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "tensor_shape": list(frames.shape),
        "binary_values": [0, 1],
        "stored_segments": len(labels),
        "excluded_label_zero_segments": int((~keep).sum()),
        "used_segments": int(keep.sum()),
        "known_sequences": len(identities),
        "identity_labels": identities.tolist(),
        "segments_per_identity": counts.tolist(),
        "feature_dimension": int(np.prod(images.shape[1:])),
    }
    segments = frames.transpose(3, 2, 0, 1)[keep]
    return GaitSet(name, images, labels[keep], audit, segments)


def load_dataset(directory, probes):
    directory = Path(directory)
    gallery = load_mpca_set(directory / "Gal.mat", "Gallery")
    identities = np.unique(gallery.labels)
    probe_sets = [
        load_mpca_set(directory / f"Prb{name}.mat", name, identities)
        for name in probes
    ]
    for probe in probe_sets:
        if probe.images.shape[1:] != gallery.images.shape[1:]:
            raise ValueError(f"Probe {probe.name} and gallery image sizes differ.")
    return gallery, probe_sets

