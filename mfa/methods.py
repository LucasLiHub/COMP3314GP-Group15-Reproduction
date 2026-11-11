"""Vector subspace methods for Xu et al.'s gait recognition experiments."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, qr, svd
from scipy.spatial.distance import cdist


@dataclass
class Projection:
    mean: np.ndarray
    matrix: np.ndarray

    def transform(self, samples, dimension=None):
        dimension = self.matrix.shape[1] if dimension is None else dimension
        if not 1 <= dimension <= self.matrix.shape[1]:
            raise ValueError("The requested dimension exceeds the fitted projection.")
        return (samples - self.mean) @ self.matrix[:, :dimension]


def symmetric(matrix):
    return (matrix + matrix.T) * 0.5


def positive_eigenspace(matrix, rank_tolerance=1e-10):
    """Keep numerical positive eigenvalues using a relative spectral threshold."""
    values, vectors = eigh(symmetric(matrix))
    if values[-1] <= 0:
        raise ValueError("The scatter matrix has no positive eigenspace.")
    keep = values > rank_tolerance * values[-1]
    return values[keep][::-1], vectors[:, keep][:, ::-1]


def fit_pca(samples, energy=0.98, rank_tolerance=1e-10):
    if not 0 < energy <= 1:
        raise ValueError("PCA energy must lie in (0, 1].")
    mean = samples.mean(axis=0)
    _, singular_values, vectors = svd(samples - mean, full_matrices=False)
    variances = singular_values**2
    if variances[0] <= 0:
        raise ValueError("The gallery contains no variation.")
    variances = variances[variances > variances[0] * rank_tolerance]
    dimension = min(
        len(variances),
        int(np.searchsorted(np.cumsum(variances), energy * variances.sum())) + 1,
    )
    return Projection(mean, vectors[:dimension].T.copy())


def build_graphs(samples, labels, k1, k2):
    """Build binary undirected graphs from equations (5) and (6).

    k2 counts the closest cross-class pairs for EACH CLASS. A pair can be
    selected at either endpoint class, and the final union contains it once.
    Stable sorting breaks exact distance ties by input sample index.
    """
    labels = np.asarray(labels)
    if len(labels) != len(samples) or k1 < 1 or k2 < 1:
        raise ValueError("Graph parameters and sample labels must be valid.")
    if len(np.unique(labels)) < 2:
        raise ValueError("MFA requires at least two classes.")
    distances = cdist(samples, samples, metric="sqeuclidean")
    intrinsic = np.zeros(distances.shape, dtype=bool)
    penalty = np.zeros(distances.shape, dtype=bool)
    for identity in np.unique(labels):
        inside = np.flatnonzero(labels == identity)
        outside = np.flatnonzero(labels != identity)
        if k1 >= len(inside):
            raise ValueError(f"k1={k1} requires more than {len(inside)} samples per class.")
        if k2 > len(inside) * len(outside):
            raise ValueError("k2 exceeds the number of available cross-class pairs.")
        local = distances[np.ix_(inside, inside)].copy()
        np.fill_diagonal(local, np.inf)
        neighbors = np.argsort(local, axis=1, kind="stable")[:, :k1]
        intrinsic[inside[:, None], inside[neighbors]] = True

        cross = distances[np.ix_(inside, outside)]
        pairs = np.argsort(cross, axis=None, kind="stable")[:k2]
        rows, columns = np.unravel_index(pairs, cross.shape)
        penalty[inside[rows], outside[columns]] = True
    intrinsic |= intrinsic.T
    penalty |= penalty.T
    return intrinsic, penalty


def graph_scatter(samples, graph):
    """Compute X L X^T with samples stored as rows, omitting the common factor 2."""
    weights = graph.astype(np.float64)
    laplacian = np.diag(weights.sum(axis=1)) - weights
    return symmetric(samples.T @ laplacian @ samples)


def discriminant_directions(within, between, rank_tolerance=1e-10):
    """Solve the between/within GED without adding a ridge term.

    Use B v = gamma (B + W) v. On the joint support this is the same
    generalized eigenproblem as B v = lambda W v with gamma=lambda/(1+lambda).
    It retains directions with zero within-class scatter as gamma=1 and
    removes only the joint null space. Output vectors have unit Euclidean norm.
    """
    _, support = positive_eigenspace(within + between, rank_tolerance)
    reduced_between = symmetric(support.T @ between @ support)
    reduced_total = symmetric(support.T @ (within + between) @ support)
    values, vectors = eigh(reduced_between, reduced_total)
    order = np.argsort(values)[::-1]
    keep = order[values[order] > rank_tolerance * max(1.0, values[-1])]
    if not len(keep):
        raise ValueError("The between-class scatter has no discriminant directions.")
    directions = support @ vectors[:, keep]
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    return directions


def fit_lda(samples, labels, pca, rank_tolerance=1e-10):
    """Fisher LDA after gallery-only 98%-energy PCA, as in Section VI-A."""
    reduced = pca.transform(samples)
    within = np.zeros((reduced.shape[1], reduced.shape[1]))
    between = np.zeros_like(within)
    mean = reduced.mean(axis=0)
    for identity in np.unique(labels):
        group = reduced[labels == identity]
        class_mean = group.mean(axis=0)
        centered = group - class_mean
        within += centered.T @ centered
        difference = class_mean - mean
        between += len(group) * np.outer(difference, difference)
    directions = discriminant_directions(within, between, rank_tolerance)
    directions = directions[:, :len(np.unique(labels)) - 1]
    return Projection(pca.mean, pca.matrix @ directions)


def fit_lpp(samples, pca, neighbors=7, heat_scale=None, rank_tolerance=1e-10):
    """Laplacianfaces, He et al. (2005), Section 6.2 and equations (34)-(38).

    Build the unsupervised heat-kernel graph after 98%-variance PCA. The
    gallery mean squared edge distance supplies t when the caller omits it.
    The target MFA paper leaves the LPP neighborhood and t unspecified.
    """
    reduced = pca.transform(samples)
    if not 1 <= neighbors < len(reduced):
        raise ValueError("LPP neighbors must lie between 1 and gallery size minus 1.")
    distances = cdist(reduced, reduced, metric="sqeuclidean")
    nearest_distances = distances.copy()
    np.fill_diagonal(nearest_distances, np.inf)
    nearest = np.argsort(nearest_distances, axis=1, kind="stable")[:, :neighbors]
    adjacency = np.zeros(distances.shape, dtype=bool)
    adjacency[np.arange(len(samples))[:, None], nearest] = True
    adjacency |= adjacency.T
    if heat_scale is None:
        heat_scale = float(distances[adjacency].mean())
        if heat_scale == 0:
            heat_scale = 1.0
    if not np.isfinite(heat_scale) or heat_scale <= 0:
        raise ValueError("The LPP heat-kernel scale must be finite and positive.")
    weights = np.zeros_like(distances)
    weights[adjacency] = np.exp(-distances[adjacency] / heat_scale)
    degrees = weights.sum(axis=1)
    degree_scatter = symmetric(reduced.T @ (degrees[:, None] * reduced))
    laplacian_scatter = symmetric(degree_scatter - reduced.T @ weights @ reduced)
    _, support = positive_eigenspace(degree_scatter, rank_tolerance)
    _, eigenvectors = eigh(
        symmetric(support.T @ laplacian_scatter @ support),
        symmetric(support.T @ degree_scatter @ support),
    )
    directions = support @ eigenvectors
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    return Projection(pca.mean, pca.matrix @ directions), {
        "neighbors": neighbors,
        "heat_scale": heat_scale,
        "undirected_edges": int(adjacency.sum() // 2),
        "available_dimensions": directions.shape[1],
    }


def fit_mfa1(within, between, pca, rank_tolerance=1e-10):
    """Ratio Trace approximation of equation (7), following the 98%-PCA step."""
    reduced_within = symmetric(pca.matrix.T @ within @ pca.matrix)
    reduced_between = symmetric(pca.matrix.T @ between @ pca.matrix)
    directions = discriminant_directions(reduced_within, reduced_between, rank_tolerance)
    return Projection(pca.mean, pca.matrix @ directions)


@dataclass
class TraceRatioProblem:
    basis: np.ndarray
    within: np.ndarray
    between: np.ndarray

    @classmethod
    def from_scatters(cls, within, between, rank_tolerance=1e-10):
        # Procedure 2 uses the positive eigenspace of the graph total scatter.
        # The basis is orthonormal and is deliberately left unwhitened.
        _, basis = positive_eigenspace(within + between, rank_tolerance)
        return cls(
            basis,
            symmetric(basis.T @ within @ basis),
            symmetric(basis.T @ between @ basis),
        )


def iterate_mfa2(problem, mean, dimension, max_iterations=10, seed=0, tolerance=1e-6):
    """Yield each Procedure 2 iterate and its numerical diagnostics.

    A separate optimization is required for every target dimension. Taking
    prefixes from an optimization at a larger dimension changes the objective.
    """
    rank = problem.basis.shape[1]
    if not 1 <= dimension <= rank or max_iterations < 1 or tolerance < 0:
        raise ValueError("Invalid MFA-2 dimension, iteration count, or tolerance.")
    random = np.random.default_rng(seed)
    current, _ = qr(random.standard_normal((rank, dimension)), mode="economic")
    total = problem.within + problem.between
    for iteration in range(1, max_iterations + 1):
        denominator = float(np.sum(current * (total @ current)))
        if denominator <= 0:
            raise ValueError("The trace-ratio denominator must be positive.")
        ratio_before = float(np.sum(current * (problem.between @ current)) / denominator)
        difference = symmetric(problem.between - ratio_before * total)
        _, updated = eigh(difference, subset_by_index=[rank - dimension, rank - 1])
        updated = updated[:, ::-1]

        # Eigenvector signs are arbitrary. Align signs before the paper's stop test.
        signs = np.where(np.sum(updated * current, axis=0) < 0, -1.0, 1.0)
        updated = updated * signs
        change = float(np.linalg.norm(updated - current))
        ratio_after = float(
            np.sum(updated * (problem.between @ updated))
            / np.sum(updated * (total @ updated))
        )
        converged = change < np.sqrt(dimension) * tolerance
        yield Projection(mean, problem.basis @ updated), {
            "iteration": iteration,
            "lambda_before": ratio_before,
            "trace_ratio": ratio_after,
            "projection_change": change,
            "converged": bool(converged),
        }
        current = updated
        if converged:
            break

