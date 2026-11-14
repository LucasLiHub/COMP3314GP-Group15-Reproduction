"""Regressions for the source-paper LPP, DATER, and MMFA equations."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.distance import cdist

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
