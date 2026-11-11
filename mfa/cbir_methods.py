"""BDA, MBA, KMBA, and direct kernel BDA for relevance feedback."""

import numpy as np
from scipy.linalg import eigh, svd

from .methods import discriminant_directions, graph_scatter, positive_eigenspace, symmetric


def biased_graphs(distances, positives, k1=3, k2=10):
    """Equation (17): positive-only neighbors and globally closest positive/negative pairs."""
    size = len(distances)
    if not 2 <= positives < size or k1 < 1 or k2 < 1:
        raise ValueError("MBA needs two positives, one negative, and positive graph parameters.")
    intrinsic = np.zeros((size, size), dtype=bool)
    penalty = np.zeros_like(intrinsic)
    local = distances[:positives, :positives].copy()
    np.fill_diagonal(local, np.inf)
    neighbors = np.argsort(local, axis=1, kind="stable")[:, :min(k1, positives - 1)]
    intrinsic[np.arange(positives)[:, None], neighbors] = True
    cross = distances[:positives, positives:]
    selected = np.argsort(cross, axis=None, kind="stable")[:min(k2, cross.size)]
    rows, columns = np.unravel_index(selected, cross.shape)
    penalty[rows, columns + positives] = True
    return intrinsic | intrinsic.T, penalty | penalty.T


def linear_feedback_projection(samples, positives, distances, method, dimension=10,
                               k1=3, k2=10, shrinkage=.1, rank_tolerance=1e-10):
    """Fit equations (16)-(17) in the exact joint sample span."""
    center = samples[:positives].mean(axis=0)
    _, singular_values, right = svd(samples - center, full_matrices=False)
    if singular_values[0] <= np.finfo(float).eps:
        raise ValueError("Feedback samples have no feature variation.")
    keep = singular_values > singular_values[0] * rank_tolerance
    basis = right[keep].T
    reduced = (samples - center) @ basis
    if method == "BDA":
        positive_offsets, negative_offsets = reduced[:positives], reduced[positives:]
        within = positive_offsets.T @ positive_offsets
        between = negative_offsets.T @ negative_offsets
        # BiasMap (2001), equation (4), with the original feature dimension.
        ridge = shrinkage * np.trace(within) / samples.shape[1]
        ridge = max(ridge, np.finfo(float).eps * max(1., np.trace(between)))
        regularized = (1 - shrinkage) * within + ridge * np.eye(len(within))
        values, vectors = eigh(symmetric(between), symmetric(regularized))
        selected = np.flatnonzero(values > rank_tolerance * max(1., values[-1]))[::-1][:dimension]
        if not len(selected):
            raise ValueError("The negative scatter has no positive discriminant direction.")
        directions = vectors[:, selected]
        directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    elif method == "MBA":
        intrinsic, penalty = biased_graphs(distances, positives, k1, k2)
        directions = discriminant_directions(graph_scatter(reduced, intrinsic),
                                             graph_scatter(reduced, penalty), rank_tolerance)
        directions = directions[:, :dimension]
    else:
        raise ValueError("The linear feedback method must be BDA or MBA.")
    return basis @ directions


def kmba_projection(kernel, distances, positives, dimension=10, k1=3, k2=10,
                    rank_tolerance=1e-10):
    """Equation (18), solved by GED with unit-RKHS-norm projection directions."""
    intrinsic, penalty = biased_graphs(distances, positives, k1, k2)
    directions = discriminant_directions(graph_scatter(kernel, intrinsic),
                                         graph_scatter(kernel, penalty), rank_tolerance)
    directions = directions[:, :dimension]
    norms = np.sqrt(np.maximum(np.sum(directions * (kernel @ directions), axis=0), 0))
    if np.any(norms <= np.finfo(float).eps):
        raise ValueError("The kernel projection has a zero RKHS norm.")
    return directions / norms


def kdbda_projection(kernel, positives, dimension=10, rank_tolerance=1e-10):
    """Tao et al. (2006), Table I and modified criterion (28).

    Remove the null space of negative scatter, whiten that scatter, then
    diagonalize the positive scatter plus identity. The final inverse square
    root is part of the published direct method.
    """
    size = len(kernel)
    negatives = size - positives
    if positives < 2 or negatives < 1:
        raise ValueError("Direct kernel BDA needs two positives and one negative.")
    negative_offsets = np.zeros((size, negatives))
    negative_offsets[:positives] = -1 / positives
    negative_offsets[positives:] = np.eye(negatives)
    positive_offsets = np.zeros((size, positives))
    positive_offsets[:positives] = np.eye(positives) - 1 / positives
    negative_gram = symmetric(negative_offsets.T @ kernel @ negative_offsets)
    values, vectors = positive_eigenspace(negative_gram, rank_tolerance)
    # Phi_y E / sqrt(lambda) are unit physical eigenvectors. Whitening the
    # physical negative scatter contributes another 1/sqrt(lambda).
    whitening = negative_offsets @ (vectors / values)
    cross = positive_offsets.T @ kernel @ whitening
    positive_scatter = symmetric(cross.T @ cross)
    values, vectors = eigh(positive_scatter)
    # The cited paper's rank analysis bounds dim(f(z)) by N_positive - 1.
    selected = np.arange(min(dimension, positives - 1, len(values)))
    # Equation (28) adds the whitened negative scatter, which is identity.
    denominator = np.maximum(values[selected], 0) + 1
    return whitening @ (vectors[:, selected] / np.sqrt(denominator))
