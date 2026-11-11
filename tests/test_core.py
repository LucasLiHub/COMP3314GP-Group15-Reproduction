"""Small regressions for the paper-specific graph, solver, and matching rules."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.io import savemat
from scipy.linalg import eigh

from mfa.data import load_mpca_set
from mfa.evaluation import identify, sequence_distances
from mfa.methods import (
    TraceRatioProblem,
    build_graphs,
    discriminant_directions,
    fit_lda,
    fit_pca,
    graph_scatter,
    iterate_mfa2,
)
from run_experiment import dimensions_for, summarize


class PaperRules(unittest.TestCase):
    def test_penalty_uses_class_pairs(self):
        samples = np.array([0, 1, 2, 3, 10, 20, 21, 22, 23], dtype=float)[:, None]
        labels = np.repeat([1, 2, 3], 3)
        intrinsic, penalty = build_graphs(samples, labels, 1, 1)
        expected = np.zeros((9, 9), dtype=bool)
        expected[2, 3] = expected[3, 2] = True
        expected[5, 6] = expected[6, 5] = True
        assert_array_equal(penalty, expected)
        assert_array_equal(intrinsic, intrinsic.T)
        self.assertFalse(np.diag(intrinsic).any())
        self.assertFalse(intrinsic[labels[:, None] != labels].any())

    def test_graph_scatter_matches_edge_differences(self):
        samples = np.array([[0., 1.], [1., 2.], [3., 0.], [4., 2.]])
        intrinsic, _ = build_graphs(samples, np.array([1, 1, 2, 2]), 1, 1)
        differences = [samples[0] - samples[1], samples[2] - samples[3]]
        expected = sum(np.outer(vector, vector) for vector in differences)
        assert_allclose(graph_scatter(samples, intrinsic), expected)

    def test_ged_preserves_generalized_eigenvectors(self):
        within = np.array([[2., .2], [.2, 1.]])
        between = np.array([[1., .3], [.3, 3.]])
        directions = discriminant_directions(within, between)
        values = eigh(between, within, eigvals_only=True)[::-1]
        for value, vector in zip(values, directions.T):
            assert_allclose(between @ vector, value * (within @ vector), atol=1e-12)
        assert_allclose(np.linalg.norm(directions, axis=0), 1)

    def test_ged_keeps_zero_within_scatter_direction(self):
        directions = discriminant_directions(np.diag([0., 2.]), np.diag([3., 0.]))
        assert_allclose(np.abs(directions[:, 0]), [1., 0.])

    def test_mfa2_is_orthogonal_and_monotone(self):
        random = np.random.default_rng(4)
        first = random.normal(size=(6, 6))
        second = random.normal(size=(6, 6))
        within = first.T @ first + np.eye(6)
        between = second.T @ second
        problem = TraceRatioProblem.from_scatters(within, between)
        previous = 0.
        for projection, diagnostics in iterate_mfa2(problem, np.zeros(6), 2, 20):
            assert_allclose(projection.matrix.T @ projection.matrix, np.eye(2), atol=1e-12)
            self.assertGreaterEqual(diagnostics["trace_ratio"] + 1e-12, previous)
            previous = diagnostics["trace_ratio"]

    def test_mfa2_one_dimension_matches_optimal_ratio(self):
        within = np.diag([1., 5., 2.])
        between = np.array([[3., .5, 0.], [.5, 1., 0.], [0., 0., 2.]])
        expected = eigh(between, within + between, eigvals_only=True)[-1]
        problem = TraceRatioProblem.from_scatters(within, between)
        records = list(iterate_mfa2(problem, np.zeros(3), 1, 50))
        self.assertAlmostEqual(records[-1][1]["trace_ratio"], expected, places=10)

    def test_matching_is_directional_median_of_minimums(self):
        gallery = np.array([[0.], [10.]])
        gallery_labels = np.array([1, 2])
        probe = np.array([[0.], [2.], [100.]])
        probe_labels = np.ones(3, dtype=int)
        distances, _, _ = sequence_distances(gallery, gallery_labels, probe, probe_labels)
        assert_allclose(distances[0, 0], 4.)
        result = identify(gallery, gallery_labels, probe, probe_labels)
        self.assertEqual(result["sequences"], 1)
        self.assertEqual(result["correct_rank1"], 1)

    def test_segment_mean_and_unknown_identity_exclusion(self):
        with TemporaryDirectory() as directory:
            frames = np.ones((2, 2, 4, 3), dtype=np.uint8)
            frames[:, :, 2:, 0] = 0
            path = Path(directory) / "probe.mat"
            savemat(path, {"fea3D": frames, "gnd": np.array([1, 2, 0])})
            dataset = load_mpca_set(path, "A", np.array([1, 2]))
            assert_allclose(dataset.images[0], .5)
            assert_array_equal(dataset.labels, [1, 2])
            self.assertEqual(dataset.audit["excluded_label_zero_segments"], 1)

    def test_lda_respects_class_rank(self):
        random = np.random.default_rng(8)
        samples = random.normal(size=(24, 5))
        labels = np.repeat([1, 2, 3], 8)
        pca = fit_pca(samples)
        projection = fit_lda(samples, labels, pca)
        self.assertEqual(projection.matrix.shape[1], 2)

    def test_dimension_grid_checks_each_method_bound(self):
        self.assertEqual(dimensions_for(["all"], 3, "LDA"), [1, 2, 3])
        with self.assertRaises(ValueError):
            dimensions_for(["4"], 3, "LDA")

    def test_summary_pools_counts_and_keeps_rank_specific_parameters(self):
        first = {"sequences": 2, "correct_rank1": 1, "correct_rank5": 2,
                 "rank1": .5, "rank5": 1., "dimension": 1,
                 "k1": 1, "k2": 50, "iteration": 1}
        second = {**first, "sequences": 1, "correct_rank1": 0,
                  "correct_rank5": 1, "rank1": 0., "dimension": 2}
        best = {("MFA2", "A", 1): first, ("MFA2", "A", 5): {**first, "iteration": 2},
                ("MFA2", "B", 1): second, ("MFA2", "B", 5): second}
        rows = summarize(best)
        self.assertEqual(rows[0]["rank1_iteration"], 1)
        self.assertEqual(rows[0]["rank5_iteration"], 2)
        self.assertAlmostEqual(rows[-1]["rank1"], 1 / 3)
        self.assertEqual(rows[-1]["rank5"], 1.)


if __name__ == "__main__":
    unittest.main()
