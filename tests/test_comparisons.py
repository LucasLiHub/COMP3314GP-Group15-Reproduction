"""Regressions for the source-paper baseline, LPP, DATER, and MMFA equations."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.distance import cdist

from mfa.baseline import (
    baseline_similarity,
    frame_similarities,
    identify_normalized_segments,
    identify_ordered_recordings,
    load_ordered_recordings,
)
from mfa.data import GaitSet
from mfa.matrix_methods import (
    MatrixGraphProblem,
    MatrixProjection,
    graph_laplacian,
    iterate_dater,
    iterate_mmfa,
    matrix_graph_scatter,
    scatter_from_matrices,
)
from mfa.methods import Projection, build_graphs, discriminant_directions, fit_lpp


class ComparisonRules(unittest.TestCase):
    def test_tanimoto_uses_foreground_union(self):
        first = np.array([[[1, 1], [0, 0]]], dtype=bool)
        second = np.array([[[1, 0], [1, 0]]], dtype=bool)
        assert_allclose(frame_similarities(first, second), [[1 / 3]])
        assert_allclose(frame_similarities(first * False, second * False), [[0.]])

    def test_baseline_slides_over_the_entire_gallery_and_takes_median(self):
        first, second, third = np.eye(3, dtype=bool).reshape(3, 1, 3)
        gallery = np.stack([third, first, second])
        probe = np.stack([first, second, first, second, third, third, second])
        self.assertEqual(baseline_similarity(probe, gallery, 2), 2.)
        with self.assertRaises(ValueError):
            baseline_similarity(probe, gallery, 4)

    def test_adapted_baseline_respects_foreground_polarity_and_recordings(self):
        silhouettes = 1 - np.eye(4, dtype=np.uint8).reshape(4, 2, 2)
        segments = np.stack([silhouettes[:2], silhouettes[:2], silhouettes[2:], silhouettes[2:]])
        labels = np.repeat([1, 2], 2)
        dataset = GaitSet("Gallery", segments.mean(axis=1), labels, {}, segments)
        result = identify_normalized_segments(dataset, dataset, foreground_value=0)
        self.assertEqual(result["sequences"], 2)
        self.assertEqual(result["correct_rank1"], 2)

    def test_ordered_npz_loading_and_identification(self):
        frames = np.eye(4, dtype=np.uint8).reshape(4, 2, 2)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ordered.npz"
            np.savez(path, frames=frames, offsets=[0, 2, 4], labels=[1, 2], periods=[2, 2])
            recordings, audit = load_ordered_recordings(path, [1, 1, 2, 2], foreground_value=1)
            self.assertEqual(audit["recordings"], 2)
            self.assertEqual(identify_ordered_recordings(recordings, recordings)["correct_rank1"], 2)
            with self.assertRaises(ValueError):
                load_ordered_recordings(path, [1, 3])
            gallery_path = Path(directory) / "gallery.npz"
            np.savez(gallery_path, frames=frames, offsets=[0, 2, 4], labels=[1, 2])
            recordings, _ = load_ordered_recordings(gallery_path, [1, 2], require_periods=False)
            self.assertEqual(len(recordings), 2)
            with self.assertRaises(ValueError):
                load_ordered_recordings(gallery_path, [1, 2])

    def test_lpp_solves_the_smallest_heat_kernel_generalized_eigenproblem(self):
        samples = np.array([[0., 0.], [1., .1], [4., 1.], [5., 2.]])
        pca = Projection(np.zeros(2), np.eye(2))
        model, diagnostics = fit_lpp(samples, pca, neighbors=1, heat_scale=2.)
        distances = cdist(samples, samples, metric="sqeuclidean")
        adjacency = np.zeros((4, 4), dtype=bool)
        adjacency[0, 1] = adjacency[1, 0] = True
        adjacency[2, 3] = adjacency[3, 2] = True
        weights = np.where(adjacency, np.exp(-distances / 2.), 0.)
        degree = np.diag(weights.sum(axis=1))
        left = samples.T @ (degree - weights) @ samples
        right = samples.T @ degree @ samples
        eigenvalues = []
        for vector in model.matrix.T:
            value = vector @ left @ vector / (vector @ right @ vector)
            eigenvalues.append(value)
            assert_allclose(left @ vector, value * (right @ vector), atol=1e-11)
        self.assertLessEqual(eigenvalues[0], eigenvalues[1])
        self.assertEqual(diagnostics["undirected_edges"], 2)

    def test_ordered_loader_rejects_decreasing_unsigned_offsets(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ordered.npz"
            np.savez(path, frames=np.ones((6, 2, 2), dtype=np.uint8),
                     offsets=np.array([0, 5, 3, 6], dtype=np.uint64),
                     labels=np.array([1, 2, 3]), periods=np.array([1, 1, 1]))
            with self.assertRaises(ValueError):
                load_ordered_recordings(path, [1, 2, 3])

    def test_bilinear_features_match_explicit_two_sided_projection(self):
        random = np.random.default_rng(1)
        images = random.normal(size=(5, 3, 4))
        model = MatrixProjection(images.mean(axis=0), random.normal(size=(3, 2)),
                                 random.normal(size=(4, 2)))
        expected = np.stack([model.rows.T @ (image - model.mean) @ model.columns for image in images])
        assert_allclose(model.transform(images.reshape(5, -1)), expected.reshape(5, -1))

    def test_lpp_handles_zero_length_neighbor_edges(self):
        samples = np.array([[0.], [0.], [1.], [1.]])
        pca = Projection(np.zeros(1), np.eye(1))
        model, diagnostics = fit_lpp(samples, pca, neighbors=1)
        self.assertEqual(diagnostics["heat_scale"], 1.)
        self.assertTrue(np.isfinite(model.matrix).all())

    def test_matrix_graph_scatter_equals_sum_of_edge_outer_products(self):
        random = np.random.default_rng(2)
        images = random.normal(size=(8, 3, 4))
        labels = np.repeat([1, 2], 4)
        intrinsic, _ = build_graphs(images.reshape(8, -1), labels, 1, 2)
        rows, columns = np.nonzero(np.triu(intrinsic, 1))
        expected = sum((images[i] - images[j]) @ (images[i] - images[j]).T
                       for i, j in zip(rows, columns))
        assert_allclose(matrix_graph_scatter(images, graph_laplacian(intrinsic)), expected)

    def test_dater_updates_both_modes_from_the_previous_iteration(self):
        random = np.random.default_rng(3)
        images = random.normal(size=(12, 3, 4))
        labels = np.repeat([1, 2, 3], 4)
        class_means = np.stack([images[labels == identity].mean(axis=0) for identity in [1, 2, 3]])
        residuals = images - class_means[labels - 1]
        offsets = 2 * (class_means - images.mean(axis=0))
        expected_rows = discriminant_directions(scatter_from_matrices(residuals),
                                               scatter_from_matrices(offsets))[:, :2]
        expected_columns = discriminant_directions(
            scatter_from_matrices(residuals.swapaxes(1, 2)),
            scatter_from_matrices(offsets.swapaxes(1, 2)),
        )[:, :2]
        model, _ = next(iterate_dater(images, labels, 2, 2, max_iterations=1))
        assert_allclose(np.abs(model.rows), np.abs(expected_rows))
        assert_allclose(np.abs(model.columns), np.abs(expected_columns))

    def test_mmfa_updates_rows_using_the_new_column_projection(self):
        random = np.random.default_rng(4)
        images = random.normal(size=(12, 3, 4))
        labels = np.repeat([1, 2, 3], 4)
        intrinsic, penalty = build_graphs(images.reshape(12, -1), labels, 1, 2)
        problem = MatrixGraphProblem.from_graphs(images, intrinsic, penalty)
        column_samples = problem.images.swapaxes(1, 2)
        columns = discriminant_directions(
            matrix_graph_scatter(column_samples, problem.intrinsic_laplacian),
            matrix_graph_scatter(column_samples, problem.penalty_laplacian),
        )[:, :2]
        row_samples = problem.images @ columns
        rows = discriminant_directions(
            matrix_graph_scatter(row_samples, problem.intrinsic_laplacian),
            matrix_graph_scatter(row_samples, problem.penalty_laplacian),
        )[:, :2]
        model, diagnostics = next(iterate_mmfa(problem, 2, 2, max_iterations=1))
        assert_allclose(np.abs(model.rows), np.abs(rows))
        assert_allclose(np.abs(model.columns), np.abs(columns))
        self.assertGreaterEqual(diagnostics["within_energy"], 0)


if __name__ == "__main__":
    unittest.main()
