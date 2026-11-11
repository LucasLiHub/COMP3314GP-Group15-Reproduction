"""Two-sided DATER and MMFA on the supplied 2D mean silhouettes."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, diags

from .methods import discriminant_directions, symmetric


class MatrixDimensionError(ValueError):
    """A requested mode dimension exceeds its current discriminant rank."""


@dataclass
class MatrixProjection:
    mean: np.ndarray
    rows: np.ndarray
    columns: np.ndarray

    def transform(self, samples, dimension=None):
        size = self.rows.shape[1] * self.columns.shape[1]
        if dimension is not None and dimension != size:
            raise ValueError("The bilinear feature size must match both fitted mode dimensions.")
        images = samples.reshape(-1, *self.mean.shape) - self.mean
        features = np.einsum("ha,nhw,wb->nab", self.rows, images, self.columns, optimize=True)
        return features.reshape(len(samples), size)


def scatter_from_matrices(matrices):
    """Sum A_i A_i.T over the sample and complementary-mode axes."""
    return symmetric(np.einsum("nik,njk->ij", matrices, matrices, optimize=True))


def graph_laplacian(graph):
    weights = csr_matrix(graph, dtype=np.float64)
    return diags(np.asarray(weights.sum(axis=1)).ravel()) - weights


def matrix_graph_scatter(matrices, laplacian):
    """Compute mode scatter with an unchanged sample graph and projected matrices."""
    weighted = (laplacian @ matrices.reshape(len(matrices), -1)).reshape(matrices.shape)
    return symmetric(np.einsum("nik,njk->ij", matrices, weighted, optimize=True))


def mode_directions(within, between, dimension, rank_tolerance):
    directions = discriminant_directions(within, between, rank_tolerance)
    if dimension > directions.shape[1]:
        raise MatrixDimensionError(
            f"Requested mode dimension {dimension} exceeds discriminant rank {directions.shape[1]}."
        )
    return directions[:, :dimension]


def iterate_dater(images, labels, row_dimension, column_dimension,
                  max_iterations=10, rank_tolerance=1e-10):
    """DATER/2-2 from Yan et al. (CVPR 2005), Figure 3.

    Both mode updates use the projections from the preceding outer iteration,
    as specified by the t-1 superscripts in Figure 3. Identity initialization
    starts with full-size complementary modes. Each update uses Fisher GED.
    """
    height, width = images.shape[1:]
    if not (1 <= row_dimension <= height and 1 <= column_dimension <= width):
        raise ValueError("Matrix dimensions must fit within the silhouette size.")
    if max_iterations < 1:
        raise ValueError("The iteration count must be positive.")
    mean = images.mean(axis=0)
    identities, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    class_means = np.stack([images[labels == identity].mean(axis=0) for identity in identities])
    residuals = images - class_means[inverse]
    class_offsets = np.sqrt(counts)[:, None, None] * (class_means - mean)
    rows, columns = np.eye(height), np.eye(width)
    for iteration in range(1, max_iterations + 1):
        next_rows = mode_directions(
            scatter_from_matrices(residuals @ columns),
            scatter_from_matrices(class_offsets @ columns), row_dimension, rank_tolerance,
        )
        within_columns = np.einsum("ha,nhw->nwa", rows, residuals, optimize=True)
        between_columns = np.einsum("ha,nhw->nwa", rows, class_offsets, optimize=True)
        next_columns = mode_directions(
            scatter_from_matrices(within_columns), scatter_from_matrices(between_columns),
            column_dimension, rank_tolerance,
        )
        rows, columns = next_rows, next_columns
        model = MatrixProjection(mean, rows, columns)
        within_energy = float(np.sum((rows.T @ residuals @ columns)**2))
        between_energy = float(np.sum((rows.T @ class_offsets @ columns)**2))
        yield model, {"iteration": iteration, "within_energy": within_energy,
                      "between_energy": between_energy}


@dataclass
class MatrixGraphProblem:
    images: np.ndarray
    mean: np.ndarray
    intrinsic_laplacian: csr_matrix
    penalty_laplacian: csr_matrix

    @classmethod
    def from_graphs(cls, images, intrinsic, penalty):
        mean = images.mean(axis=0)
        return cls(images - mean, mean, graph_laplacian(intrinsic), graph_laplacian(penalty))


def iterate_mmfa(problem, row_dimension, column_dimension,
                 max_iterations=10, rank_tolerance=1e-10):
    """MMFA Procedure 1, equations (10)-(15), of Xu et al. (TIP 2007).

    The first update solves V using the previous U. The second update solves
    U using the newly computed V. The two original graphs stay fixed.
    """
    images = problem.images
    height, width = images.shape[1:]
    if not (1 <= row_dimension <= height and 1 <= column_dimension <= width):
        raise ValueError("Matrix dimensions must fit within the silhouette size.")
    if max_iterations < 1:
        raise ValueError("The iteration count must be positive.")
    rows = np.eye(height)
    for iteration in range(1, max_iterations + 1):
        column_samples = np.einsum("ha,nhw->nwa", rows, images, optimize=True)
        columns = mode_directions(
            matrix_graph_scatter(column_samples, problem.intrinsic_laplacian),
            matrix_graph_scatter(column_samples, problem.penalty_laplacian),
            column_dimension, rank_tolerance,
        )
        row_samples = images @ columns
        rows = mode_directions(
            matrix_graph_scatter(row_samples, problem.intrinsic_laplacian),
            matrix_graph_scatter(row_samples, problem.penalty_laplacian),
            row_dimension, rank_tolerance,
        )
        model = MatrixProjection(problem.mean, rows, columns)
        features = model.transform((images + problem.mean).reshape(len(images), -1))
        within_energy = float(np.sum(features * (problem.intrinsic_laplacian @ features)))
        between_energy = float(np.sum(features * (problem.penalty_laplacian @ features)))
        yield model, {"iteration": iteration, "within_energy": within_energy,
                      "between_energy": between_energy}
