"""Score each CASIA-B probe recording independently using equation (9)."""

import numpy as np
from scipy.spatial.distance import cdist

from mfa.evaluation import identify_distances


def identify_recordings(gallery_features, gallery, probe_features, probe):
    gallery_ids = np.unique(gallery.labels)
    sequences = np.unique(probe.sequence_ids)
    if not np.isin(probe.labels, gallery_ids).all():
        raise ValueError("Every probe identity must occur in the gallery.")
    pairwise = cdist(probe_features, gallery_features, metric="sqeuclidean")
    nearest = np.column_stack([pairwise[:, gallery.labels == identity].min(axis=1)
                               for identity in gallery_ids])
    distances, truths = [], []
    for sequence in sequences:
        keep = probe.sequence_ids == sequence
        identity = np.unique(probe.labels[keep])
        if len(identity) != 1:
            raise ValueError("A recording must belong to exactly one identity.")
        truths.append(int(identity[0]))
        distances.append(np.median(nearest[keep], axis=0))
    distances, truths = np.asarray(distances), np.asarray(truths)
    metrics = identify_distances(distances, gallery_ids, truths)
    order = np.argsort(distances, axis=1, kind="stable")
    predictions = gallery_ids[order]
    ranks = np.argmax(predictions == truths[:, None], axis=1) + 1
    records = [{"sequence_id": str(sequence), "identity": int(identity),
                "prediction": int(prediction[0]), "rank": int(rank),
                "top5": " ".join(map(str, prediction[:5])),
                "true_distance": float(row[np.flatnonzero(gallery_ids == identity)[0]])}
               for sequence, identity, prediction, rank, row in
               zip(sequences, truths, predictions, ranks, distances)]
    return metrics, records, distances
