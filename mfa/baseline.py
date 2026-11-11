"""USF silhouette matching from Sarkar et al. (PAMI 2005), equations (3)-(5)."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from .evaluation import identify_distances


def frame_similarities(probe, gallery):
    """Tanimoto foreground intersection over union for every pair of frames."""
    if probe.shape[1:] != gallery.shape[1:]:
        raise ValueError("Probe and gallery frame sizes must match.")
    probe = probe.reshape(len(probe), -1).astype(np.float64)
    gallery = gallery.reshape(len(gallery), -1).astype(np.float64)
    intersection = probe @ gallery.T
    union = probe.sum(axis=1)[:, None] + gallery.sum(axis=1)[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def baseline_similarity(probe, gallery, period):
    """Slide each complete probe cycle over all contiguous gallery windows.

    Inputs are ordered boolean foreground frames with shape (time, height,
    width). period is the probe gait-period length in original frame units.
    """
    if not isinstance(period, (int, np.integer)) or period < 1:
        raise ValueError("A positive integer probe period is required.")
    if probe.ndim != 3 or gallery.ndim != 3 or min(len(probe), len(gallery)) < period:
        raise ValueError("Both ordered silhouette recordings must span at least one probe period.")
    similarities = frame_similarities(probe, gallery)
    starts = np.arange(len(gallery) - period + 1)
    correlations = []
    for begin in range(0, len(probe) - period + 1, period):
        values = np.zeros(len(starts))
        for time in range(period):
            values += similarities[begin + time, starts + time]
        correlations.append(float(values.max()))
    return float(np.median(correlations))


def identify_normalized_segments(gallery, probe, foreground_value=0):
    """Apply Tanimoto correlation to the available, time-normalized half cycles.

    Each supplied segment supplies one probe window and one admissible gallery
    window. Their stored frame positions provide the within-window alignment.
    """
    if gallery.segments is None or probe.segments is None:
        raise ValueError("The adapted baseline requires the supplied binary segments.")
    if gallery.segments.shape[1:] != probe.segments.shape[1:]:
        raise ValueError("The adapted baseline requires equally sized normalized segments.")
    correlations = np.zeros((len(probe.labels), len(gallery.labels)))
    for time in range(gallery.segments.shape[1]):
        correlations += frame_similarities(
            probe.segments[:, time] == foreground_value,
            gallery.segments[:, time] == foreground_value,
        )
    gallery_ids = np.unique(gallery.labels)
    probe_ids = np.unique(probe.labels)
    maxima = np.column_stack([
        correlations[:, gallery.labels == identity].max(axis=1) for identity in gallery_ids
    ])
    distances = -np.vstack([
        np.median(maxima[probe.labels == identity], axis=0) for identity in probe_ids
    ])
    return identify_distances(distances, gallery_ids, probe_ids)


def load_ordered_recordings(path, expected_labels, foreground_value=0, require_periods=True):
    """Read packed ordered recordings with explicit offsets and probe periods."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        frames = data["frames"]
        offsets = data["offsets"]
        labels = data["labels"]
        periods = data["periods"] if "periods" in data else np.zeros(len(labels), dtype=np.int64)
    if frames.ndim != 3 or min(frames.shape) < 1 or not np.isin(frames, [0, 1]).all():
        raise ValueError("Ordered frames must be binary with shape (time, height, width).")
    for values in [offsets, labels, periods]:
        if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
            raise ValueError("Offsets, identity labels, and periods must be integer vectors.")
    if (len(offsets) != len(labels) + 1 or len(periods) != len(labels)
            or offsets[0] != 0 or offsets[-1] != len(frames)
            or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError("Recording offsets and metadata have inconsistent lengths.")
    if len(np.unique(labels)) != len(labels) or np.any(labels <= 0):
        raise ValueError("Each ordered recording needs a unique positive identity.")
    if np.any(periods < 0) or (require_periods and np.any(periods == 0)):
        raise ValueError("Each probe recording needs a positive gait period.")
    if not np.array_equal(np.sort(labels), np.sort(np.unique(expected_labels))):
        raise ValueError("Ordered recording identities must match the evaluated MAT split.")
    recordings = {
        int(label): (frames[offsets[i]:offsets[i + 1]] == foreground_value, int(periods[i]))
        for i, label in enumerate(labels)
    }
    return recordings, {"file": path.name, "sha256": sha256(path.read_bytes()).hexdigest(),
                        "recordings": len(labels), "frames": len(frames)}


def identify_ordered_recordings(gallery, probe):
    gallery_ids = np.array(sorted(gallery))
    probe_ids = np.array(sorted(probe))
    distances = np.empty((len(probe_ids), len(gallery_ids)))
    for row, identity in enumerate(probe_ids):
        probe_frames, period = probe[int(identity)]
        for column, gallery_id in enumerate(gallery_ids):
            distances[row, column] = -baseline_similarity(
                probe_frames, gallery[int(gallery_id)][0], period
            )
    return identify_distances(distances, gallery_ids, probe_ids)
