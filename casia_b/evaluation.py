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


class ProbeEvaluator:
    """Batch equation-(9) scoring with roundoff-screened BLAS distances.

    Near Rank-1 or Rank-5 boundaries are recomputed using direct squared
    distances. Final exported predictions use identify_recordings directly.
    """

    def __init__(self, gallery, probes):
        self.gallery_ids = np.unique(gallery.labels)
        self.gallery_cycles = [np.flatnonzero(gallery.labels == identity) for identity in self.gallery_ids]
        self.features = np.concatenate([probe.features for probe in probes])
        sequence_ids = np.concatenate([probe.sequence_ids for probe in probes])
        labels = np.concatenate([probe.labels for probe in probes])
        self.sequence_ids = np.unique(sequence_ids)
        self.probe_cycles = [np.flatnonzero(sequence_ids == sequence) for sequence in self.sequence_ids]
        self.truths = np.asarray([labels[indices[0]] for indices in self.probe_cycles])
        if not np.isin(self.truths, self.gallery_ids).all():
            raise ValueError("Every probe identity must occur in the gallery.")
        for indices, identity in zip(self.probe_cycles, self.truths):
            if not np.all(labels[indices] == identity):
                raise ValueError("A recording must have one identity.")
        self.groups = {}
        for count in sorted({len(indices) for indices in self.probe_cycles}):
            rows = np.asarray([index for index, indices in enumerate(self.probe_cycles) if len(indices) == count])
            self.groups[count] = rows, np.stack([self.probe_cycles[index] for index in rows])
        self.conditions = {probe.name: np.flatnonzero(np.isin(self.sequence_ids, probe.sequence_ids))
                           for probe in probes}
        if sum(map(len, self.conditions.values())) != len(self.sequence_ids):
            raise ValueError("Probe groups must have distinct recording identifiers.")

    def score_features(self, gallery_features, probe_features):
        gallery_norms = np.einsum("ij,ij->i", gallery_features, gallery_features)
        probe_norms = np.einsum("ij,ij->i", probe_features, probe_features)
        pairwise = probe_features @ gallery_features.T
        pairwise *= -2
        pairwise += probe_norms[:, None]
        pairwise += gallery_norms[None, :]
        np.maximum(pairwise, 0, out=pairwise)
        nearest = np.column_stack([pairwise[:, indices].min(axis=1) for indices in self.gallery_cycles])
        distances = np.empty((len(self.sequence_ids), len(self.gallery_ids)))
        for rows, indices in self.groups.values():
            distances[rows] = np.median(nearest[indices], axis=1)
        order = np.argsort(distances, axis=1, kind="stable")
        ordered = np.take_along_axis(distances, order, axis=1)
        error_bound = (32 * gallery_features.shape[1] * np.finfo(float).eps *
                       (gallery_norms.max() + probe_norms.max()) + 1e-13)
        near = ordered[:, 1] - ordered[:, 0] <= error_bound
        if len(self.gallery_ids) > 5:
            near |= ordered[:, 5] - ordered[:, 4] <= error_bound
        for index in np.flatnonzero(near):
            direct = cdist(probe_features[self.probe_cycles[index]], gallery_features, "sqeuclidean")
            distances[index] = [np.median(direct[:, columns].min(axis=1)) for columns in self.gallery_cycles]
        if not np.isfinite(distances).all():
            raise ValueError("A fitted projection produced nonfinite distances.")
        predictions = self.gallery_ids[np.argsort(distances, axis=1, kind="stable")]
        correct1 = predictions[:, 0] == self.truths
        correct5 = np.any(predictions[:, :5] == self.truths[:, None], axis=1)
        scores = {}
        for condition, indices in self.conditions.items():
            count1, count5 = int(correct1[indices].sum()), int(correct5[indices].sum())
            scores[condition] = {"sequences": len(indices), "correct_rank1": count1,
                                 "correct_rank5": count5, "rank1": count1 / len(indices),
                                 "rank5": count5 / len(indices)}
        return scores, int(near.sum())
