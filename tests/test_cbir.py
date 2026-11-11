"""Regressions for feature definitions, biased subspaces, and feedback isolation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from PIL import Image
from scipy.linalg import eigh
from scipy.spatial.distance import cdist

from mfa.cbir_data import atomic_npz, image_features, load_corel_features
from mfa.cbir_evaluation import WORKER, evaluate_query, initialize_worker, run_job
from mfa.cbir_methods import biased_graphs, kdbda_projection, kmba_projection, linear_feedback_projection
from mfa.methods import graph_scatter
from run_cbir import build_parameter_jobs, collect_results


class CBIRRules(unittest.TestCase):
    def test_constant_image_has_joint_histogram_and_three_haar_levels(self):
        rgb = np.zeros((9, 11, 3))
        rgb[:, :, 0] = 1
        features = image_features(rgb)
        self.assertEqual(features.shape, (285,))
        self.assertEqual(features[31], 1.)
        self.assertEqual(features[:256].sum(), 1.)
        expected = np.zeros(24)
        expected[[0, 8, 16]] = [.598, 1.196, 2.392]
        assert_allclose(features[256:280], expected, atol=1e-14)
        assert_array_equal(features[280:], 0)

    def test_corel_loader_retains_zero_category_and_validates_cache_sources(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for label, color in [(0, (255, 0, 0)), (1, (0, 255, 0))]:
                (root / str(label)).mkdir()
                Image.new("RGB", (8, 8), color).save(root / str(label) / f"{label}_1.png")
            first, labels, paths, report = load_corel_features(root, root / "features.npz", workers=1)
            assert_array_equal(labels, [0, 1])
            self.assertEqual(paths, ["0/0_1.png", "1/1_1.png"])
            cached, _, _, cached_report = load_corel_features(root, root / "features.npz", workers=1)
            assert_array_equal(first, cached)
            self.assertEqual(report["source_signature"], cached_report["source_signature"])
            Image.new("RGB", (8, 8), (0, 0, 255)).save(root / "0/0_1.png")
            _, _, _, changed = load_corel_features(root, root / "features.npz", workers=1)
            self.assertNotEqual(report["source_signature"], changed["source_signature"])

    def test_mba_graph_has_positive_neighbors_and_one_global_margin_pair(self):
        samples = np.array([0., 1., 9., 2., 3.])[:, None]
        intrinsic, penalty = biased_graphs(cdist(samples, samples, "sqeuclidean"), 3, 1, 1)
        self.assertFalse(intrinsic[3:].any())
        self.assertEqual(intrinsic.sum(), 4)
        self.assertEqual(penalty.sum(), 2)
        self.assertTrue(penalty[1, 3])
        assert_array_equal(intrinsic, intrinsic.T)
        assert_array_equal(penalty, penalty.T)

    def test_bda_joint_span_matches_full_regularized_problem(self):
        samples = np.random.default_rng(2).normal(size=(9, 6))
        projection = linear_feedback_projection(samples, 4, cdist(samples, samples), "BDA", 2)
        centered = samples - samples[:4].mean(axis=0)
        within = centered[:4].T @ centered[:4]
        between = centered[4:].T @ centered[4:]
        regularized = .9 * within + .1 * np.trace(within) / 6 * np.eye(6)
        _, expected = eigh(between, regularized)
        expected = expected[:, -2:]
        expected /= np.linalg.norm(expected, axis=0, keepdims=True)
        assert_allclose(projection @ projection.T, expected @ expected.T, atol=1e-11)

    def test_kmba_solves_equation_18_and_normalizes_rkhs_directions(self):
        samples = np.random.default_rng(3).normal(size=(7, 3))
        distances = cdist(samples, samples, "sqeuclidean")
        kernel = np.exp(-distances / 2)
        projection = kmba_projection(kernel, distances, 4, 2, 2, 5)
        assert_allclose(np.diag(projection.T @ kernel @ projection), 1, atol=1e-11)
        intrinsic, penalty = biased_graphs(distances, 4, 2, 5)
        within, between = graph_scatter(kernel, intrinsic), graph_scatter(kernel, penalty)
        total = within + between
        for direction in projection.T:
            value = (direction @ between @ direction) / (direction @ total @ direction)
            assert_allclose(between @ direction, value * total @ direction, atol=1e-10)

    def test_direct_kernel_bda_matches_modified_physical_scatter_normalization(self):
        mapped = np.random.default_rng(5).normal(size=(8, 5))
        kernel = mapped @ mapped.T
        coefficients = kdbda_projection(kernel, 4, dimension=3)
        projection = mapped.T @ coefficients
        centered = mapped - mapped[:4].mean(axis=0)
        positive = centered[:4].T @ centered[:4]
        negative = centered[4:].T @ centered[4:]
        assert_allclose(projection.T @ (positive + negative) @ projection, np.eye(3), atol=1e-10)
        values, vectors = eigh(negative)
        keep = values > values[-1] * 1e-10
        whitening = vectors[:, keep] / np.sqrt(values[keep])
        values, vectors = eigh(whitening.T @ positive @ whitening + np.eye(keep.sum()))
        expected = whitening @ (vectors[:, :3] / np.sqrt(values[:3]))
        assert_allclose(projection @ projection.T, expected @ expected.T, atol=1e-10)
        self.assertEqual(kdbda_projection(kernel, 2, dimension=10).shape[1], 1)

    def test_feedback_never_relabels_samples_and_round_zero_is_shared(self):
        samples = np.column_stack([np.arange(20, dtype=float), np.sin(np.arange(20))])
        labels = np.repeat([0, 1], [6, 14])
        distances = cdist(samples, samples, "sqeuclidean")
        settings = {"rounds": 2, "cutoffs": [2, 4], "feedback_pool": 8,
                    "feedback_per_class": 1, "dimension": 2, "k1": 3, "k2": 10,
                    "bda_shrinkage": .1, "rank_tolerance": 1e-10}
        reference = None
        for method in ["Euclidean", "BDA", "MBA", "KDBDA", "KMBA"]:
            result = evaluate_query(samples, distances, labels, 0, method, 5., settings)
            if reference is None:
                reference = result["correct"][0]
            assert_array_equal(result["correct"][0], reference)
            added = np.concatenate([result["positive_ids"].ravel(), result["negative_ids"].ravel()])
            added = added[added >= 0]
            self.assertEqual(len(added), len(set(added)))
            self.assertNotIn(0, added)
            assert_array_equal(labels[result["positive_ids"][result["positive_ids"] >= 0]], 0)
            assert_array_equal(labels[result["negative_ids"][result["negative_ids"] >= 0]], 1)
        labels[0], labels[1:6] = 2, 0
        result = evaluate_query(samples, distances, labels, 0, "Euclidean", 0., settings)
        assert_array_equal(result["correct"], 0)

    def test_completed_query_checkpoint_is_reused(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "jobs").mkdir()
            samples = np.arange(20, dtype=float)[:, None]
            np.savez(root / "features.npz", features=samples)
            np.save(root / "distances.npy", cdist(samples, samples, "sqeuclidean"))
            settings = {"rounds": 1, "cutoffs": [2], "feedback_pool": 4,
                        "feedback_per_class": 1}
            initialize_worker(root / "features.npz", root / "distances.npy",
                              np.repeat([0, 1], 10), [0, 10], settings)
            job = {"name": "Euclidean", "method": "Euclidean", "bandwidth": 0., "kernel_index": -1}
            run_job(job, root, "test")
            before = (root / "jobs/Euclidean.npz").read_bytes()
            run_job(job, root, "test")
            self.assertEqual(before, (root / "jobs/Euclidean.npz").read_bytes())
            WORKER.clear()

    def test_width_selection_uses_one_setting_for_all_queries(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "jobs").mkdir()
            jobs = [{"name": f"KMBA-n{index}", "method": "KMBA", "kernel_index": index,
                     "bandwidth": float(index + 1)} for index in range(2)]
            for job, counts in zip(jobs, [[1, 0], [0, 1]]):
                correct = np.zeros((2, 2, 1), dtype=np.int16)
                correct[:, 1, 0] = counts
                atomic_npz(root / "jobs" / f"{job['name']}.npz", correct=correct,
                           completed_queries=2, queries=np.arange(2))
            summary, selected = collect_results(root, jobs, 2, {"cutoffs": [1], "rounds": 1})
            self.assertEqual(selected["KMBA"]["kernel_index"], 0)
            final = next(row for row in summary if row["iteration"] == 1)
            self.assertEqual(final["mean_precision"], .5)

    def test_parameter_jobs_include_only_applicable_parameters(self):
        jobs = build_parameter_jobs(["Euclidean", "BDA", "MBA", "KDBDA", "KMBA"],
                                    [2, 5], [1, 3], [5, 10], [14, 17], 1.)
        self.assertEqual(len(jobs), 31)
        self.assertEqual(len({job["name"] for job in jobs}), 31)
        for job in jobs:
            if job["method"] in ["BDA", "KDBDA", "Euclidean"]:
                self.assertNotIn("k1", job)
                self.assertNotIn("k2", job)
            if job["method"] in ["BDA", "MBA", "Euclidean"]:
                self.assertEqual(job["kernel_index"], -1)

    def test_shared_bandwidth_candidates_select_one_complete_parameter_job(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "jobs").mkdir()
            jobs = build_parameter_jobs(["MBA"], [2, 5], [1], [10], [-1], 1.)
            for job, counts in zip(jobs, [[1, 0], [2, 1]]):
                correct = np.zeros((2, 2, 1), dtype=np.int16)
                correct[:, 1, 0] = counts
                atomic_npz(root / "jobs" / f"{job['name']}.npz", correct=correct,
                           completed_queries=2, queries=np.arange(2))
            summary, selected = collect_results(root, jobs, 2, {"cutoffs": [2], "rounds": 1})
            self.assertEqual(selected["MBA"]["dimension"], 5)
            self.assertEqual(len(summary), 2)
            self.assertTrue(all(row["job_name"] == selected["MBA"]["name"] for row in summary))
            self.assertEqual(summary[-1]["mean_precision"], .75)

    def test_job_parameters_override_worker_defaults_without_mutating_them(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "jobs").mkdir()
            samples = np.column_stack([np.arange(20, dtype=float), np.sin(np.arange(20))])
            labels = np.repeat([0, 1], [6, 14])
            distances = cdist(samples, samples, "sqeuclidean")
            np.savez(root / "features.npz", features=samples)
            np.save(root / "distances.npy", distances)
            settings = {"rounds": 2, "cutoffs": [2, 4], "feedback_pool": 8,
                        "feedback_per_class": 1, "dimension": 2, "k1": 3, "k2": 10,
                        "bda_shrinkage": .1, "rank_tolerance": 1e-10}
            initialize_worker(root / "features.npz", root / "distances.npy", labels, [0], settings)
            job = build_parameter_jobs(["MBA"], [1], [1], [5], [-1], 1.)[0]
            run_job(job, root, "parameter-test")
            expected = evaluate_query(samples, distances, labels, 0, "MBA", 0.,
                                      {**settings, "dimension": 1, "k1": 1, "k2": 5})
            with np.load(root / "jobs" / f"{job['name']}.npz", allow_pickle=False) as saved:
                for field, values in expected.items():
                    assert_array_equal(saved[field][0], values)
                self.assertTrue(np.all(saved["dimensions"][saved["trained"]] == 1))
            self.assertEqual(WORKER["settings"], settings)
            WORKER.clear()


if __name__ == "__main__":
    unittest.main()
