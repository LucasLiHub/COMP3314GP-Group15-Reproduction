"""Independent relevance-feedback sessions and resumable CBIR job execution."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from .cbir_data import atomic_npz
from .cbir_methods import kdbda_projection, kmba_projection, linear_feedback_projection


WORKER = {}


def prepare_distances(features, directory, feature_hash):
    """Build one shared, read-only squared-distance cache with an atomic rename."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"corel-distances-{feature_hash}.npy"
    size = len(features)
    if path.is_file():
        saved = np.load(path, mmap_mode="r", allow_pickle=False)
        if saved.shape == (size, size) and saved.dtype == np.float64:
            return path
        raise ValueError("The distance cache has an unexpected shape or data type.")
    temporary = path.with_name(path.name + ".tmp")
    distances = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float64,
                                          shape=(size, size))
    for start in range(0, size, 500):
        end = min(start + 500, size)
        cdist(features[start:end], features, metric="sqeuclidean", out=distances[start:end])
        print(f"Cached pairwise distances for {end}/{size} images.", flush=True)
    distances.flush()
    del distances
    os.replace(temporary, path)
    return path


def ranked_unseen(scores, initial_distances, known):
    """Resolve score ties by original distance, then database index."""
    order = np.lexsort((np.arange(len(scores)), initial_distances, scores))
    return order[~known[order]]


def evaluate_query(features, distances, labels, query, method, bandwidth, settings):
    """Train solely on accumulated feedback and evaluate each displayed result list.

    The cited direct-BDA system's Section IV keeps known positives in Retrieved
    and selects new feedback from All Images, which excludes all earlier labels.
    The query is an initial positive and is excluded from every retrieved list.
    """
    rounds, cutoffs = settings["rounds"], settings["cutoffs"]
    feedback_count = settings["feedback_per_class"]
    correct = np.zeros((rounds + 1, len(cutoffs)), dtype=np.int16)
    positive_ids = np.full((rounds, feedback_count), -1, dtype=np.int32)
    negative_ids = np.full_like(positive_ids, -1)
    dimensions = np.zeros(rounds + 1, dtype=np.int16)
    trained = np.zeros(rounds + 1, dtype=bool)
    positive_counts = np.zeros(rounds + 1, dtype=np.int16)
    negative_counts = np.zeros_like(positive_counts)
    positives, negatives = [int(query)], []
    known = np.zeros(len(labels), dtype=bool)
    known[query] = True
    initial_distances = np.asarray(distances[query])
    scores = initial_distances.copy()

    for iteration in range(rounds + 1):
        unseen = ranked_unseen(scores, initial_distances, known)
        retrieved = np.concatenate([np.asarray(positives[1:], dtype=int), unseen])
        relevant = labels[retrieved] == labels[query]
        cumulative = np.cumsum(relevant)
        correct[iteration] = cumulative[np.asarray(cutoffs) - 1]
        positive_counts[iteration], negative_counts[iteration] = len(positives), len(negatives)
        if iteration == rounds:
            break
        if method == "Euclidean":
            continue

        pool = unseen[:settings["feedback_pool"]]
        is_positive = labels[pool] == labels[query]
        added_positive = pool[is_positive][:feedback_count]
        added_negative = pool[~is_positive][:feedback_count]
        positive_ids[iteration, :len(added_positive)] = added_positive
        negative_ids[iteration, :len(added_negative)] = added_negative
        positives.extend(map(int, added_positive))
        negatives.extend(map(int, added_negative))
        known[added_positive] = known[added_negative] = True
        if len(positives) < 2 or not negatives:
            continue

        training = np.array(positives + negatives)
        local_distances = np.asarray(distances[training])[:, training]
        if method in ["BDA", "MBA"]:
            projection = linear_feedback_projection(
                features[training], len(positives), local_distances, method,
                settings["dimension"], settings["k1"], settings["k2"],
                settings["bda_shrinkage"], settings["rank_tolerance"],
            )
            projected = features @ projection
            center = features[positives].mean(axis=0) @ projection
        else:
            kernel_rows = np.exp(-np.asarray(distances[training]) / (2 * bandwidth**2))
            kernel = kernel_rows[:, training]
            if method == "KMBA":
                projection = kmba_projection(
                    kernel, local_distances, len(positives), settings["dimension"],
                    settings["k1"], settings["k2"], settings["rank_tolerance"],
                )
            elif method == "KDBDA":
                projection = kdbda_projection(kernel, len(positives), settings["dimension"],
                                               settings["rank_tolerance"])
            else:
                raise ValueError(f"Unknown feedback method {method}.")
            projected = kernel_rows.T @ projection
            center = kernel[:len(positives)].mean(axis=0) @ projection
        offsets = projected - center
        scores = np.einsum("ij,ij->i", offsets, offsets)
        if not np.isfinite(scores).all():
            raise ValueError("A feedback model produced nonfinite retrieval scores.")
        dimensions[iteration + 1] = projection.shape[1]
        trained[iteration + 1] = True
    return {"correct": correct, "positive_ids": positive_ids, "negative_ids": negative_ids,
            "dimensions": dimensions, "trained": trained,
            "positive_counts": positive_counts, "negative_counts": negative_counts}


def initialize_worker(feature_cache, distance_cache, labels, queries, settings):
    with np.load(feature_cache, allow_pickle=False) as saved:
        features = saved["features"].copy()
    WORKER.update(features=features, distances=np.load(distance_cache, mmap_mode="r"),
                  labels=np.asarray(labels), queries=np.asarray(queries), settings=settings)


def run_job(job, output, experiment_signature):
    """Checkpoint completed queries atomically so interrupted jobs can resume."""
    queries = WORKER["queries"]
    settings = {**WORKER["settings"],
                **{field: job[field] for field in ["dimension", "k1", "k2"] if field in job}}
    query_count, rounds = len(queries), settings["rounds"]
    signature = hashlib.sha256(json.dumps({"experiment": experiment_signature, "job": job},
                                         sort_keys=True).encode()).hexdigest()
    path = Path(output) / "jobs" / f"{job['name']}.npz"
    result = {"correct": np.zeros((query_count, rounds + 1, len(settings["cutoffs"])), dtype=np.int16),
              "positive_ids": np.full((query_count, rounds, settings["feedback_per_class"]), -1,
                                      dtype=np.int32),
              "negative_ids": np.full((query_count, rounds, settings["feedback_per_class"]), -1,
                                      dtype=np.int32),
              "dimensions": np.zeros((query_count, rounds + 1), dtype=np.int16),
              "trained": np.zeros((query_count, rounds + 1), dtype=bool),
              "positive_counts": np.zeros((query_count, rounds + 1), dtype=np.int16),
              "negative_counts": np.zeros((query_count, rounds + 1), dtype=np.int16)}
    completed = 0
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["signature"]) != signature or not np.array_equal(saved["queries"], queries):
                raise ValueError(f"The saved job {job['name']} belongs to another experiment.")
            completed = int(saved["completed_queries"])
            if not 0 <= completed <= query_count:
                raise ValueError(f"The saved job {job['name']} has an invalid completed-query count.")
            for field in result:
                if saved[field].shape != result[field].shape:
                    raise ValueError(f"The saved job {job['name']} has incompatible result shapes.")
                result[field] = saved[field].copy()
    for index in range(completed, query_count):
        session = evaluate_query(WORKER["features"], WORKER["distances"], WORKER["labels"],
                                 int(queries[index]), job["method"], job["bandwidth"], settings)
        for field, value in session.items():
            result[field][index] = value
        completed = index + 1
        if completed % 25 == 0 or completed == query_count:
            atomic_npz(path, **result, completed_queries=completed, signature=signature,
                       queries=queries, job=json.dumps(job, sort_keys=True))
            print(f"{job['name']} completed {completed}/{query_count} queries.", flush=True)
    return job["name"]
