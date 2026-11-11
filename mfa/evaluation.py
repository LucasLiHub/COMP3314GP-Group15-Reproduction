"""Sequence matching from equation (9) and closed-set identification metrics."""

import numpy as np
from scipy.spatial.distance import cdist


def sequence_distances(gallery, gallery_labels, probe, probe_labels):
    """Return the directional median-of-minimum squared Euclidean distances."""
    gallery_ids = np.unique(gallery_labels)
    probe_ids = np.unique(probe_labels)
    if not np.isin(probe_ids, gallery_ids).all():
        raise ValueError("Closed-set scoring requires every probe identity in the gallery.")
    pairwise = cdist(probe, gallery, metric="sqeuclidean")
    nearest = np.column_stack([
        pairwise[:, gallery_labels == identity].min(axis=1)
        for identity in gallery_ids
    ])
    distances = np.vstack([
        np.median(nearest[probe_labels == identity], axis=0)
        for identity in probe_ids
    ])
    return distances, gallery_ids, probe_ids


def identify(gallery, gallery_labels, probe, probe_labels):
    distances, gallery_ids, probe_ids = sequence_distances(
        gallery, gallery_labels, probe, probe_labels
    )
    return identify_distances(distances, gallery_ids, probe_ids)


def identify_distances(distances, gallery_ids, probe_ids):
    if not np.isin(probe_ids, gallery_ids).all():
        raise ValueError("Closed-set scoring requires every probe identity in the gallery.")
    # Sorted gallery IDs and stable sorting make exact matching ties reproducible.
    predictions = gallery_ids[np.argsort(distances, axis=1, kind="stable")]
    ranks = np.argmax(predictions == probe_ids[:, None], axis=1) + 1
    return {
        "sequences": len(probe_ids),
        "correct_rank1": int(np.sum(ranks <= 1)),
        "correct_rank5": int(np.sum(ranks <= 5)),
        "rank1": float(np.mean(ranks <= 1)),
        "rank5": float(np.mean(ranks <= 5)),
    }
