"""Multiplicity-preserving LOF with k distinct neighbors and inclusive ties.

Breunig et al. (SIGMOD 2000, Section 4) include every neighbor at the k-distance
boundary and suggest k-distinct-distance for coincident observations. Here k
counts OTHER distinct coordinates. Neighborhood averages still count every
original booking, excluding the query booking exactly once. This is an explicit
variant, not sklearn's fixed-k, row-counted LOF.
"""
from __future__ import annotations

from math import fsum

import numpy as np
from scipy.spatial.distance import cdist


TIE_ATOL = 1e-12
TIE_RTOL = 1e-10
SCORE_ATOL = 1e-10
SCORE_RTOL = 1e-8
ORDER_REPETITIONS = 20


def euclidean_distances(values):
    values = np.asarray(values, dtype=np.float64)
    if (values.ndim != 2 or len(values) < 2 or values.shape[1] == 0
            or not np.isfinite(values).all()):
        raise ValueError("Supply at least two finite feature vectors.")
    distances = cdist(values, values, metric="euclidean")
    if not np.isfinite(distances).all():
        raise ValueError("Euclidean distances overflowed; inspect the feature scale.")
    return distances


def distance_shells(distances, neighbors):
    """Audit k/k+1 distances, boundary ties and inclusive neighbor counts.

    The diagonal is excluded. A declared absolute/relative tolerance identifies
    numerical ties; no feature is rounded or perturbed. For k=n-1 there is no
    k+1 neighbor, so that distance is NaN and the boundary-cut indicator is false.
    """
    distances = np.asarray(distances, dtype=float)
    n = len(distances)
    if (distances.ndim != 2 or distances.shape != (n, n)
            or not np.isfinite(distances).all() or (distances < 0).any()
            or not np.allclose(distances, distances.T, rtol=0, atol=TIE_ATOL)
            or np.any(np.diag(distances) != 0)):
        raise ValueError("Supply a finite, symmetric nonnegative distance matrix with zero diagonal.")
    if (isinstance(neighbors, (bool, np.bool_))
            or not isinstance(neighbors, (int, np.integer)) or not 1 <= neighbors < n):
        raise ValueError("k must be an integer between 1 and the number of vectors minus one.")
    ordered = distances.copy()
    np.fill_diagonal(ordered, np.inf)
    positions = (neighbors - 1, neighbors) if neighbors < n - 1 else (neighbors - 1,)
    ordered.partition(positions, axis=1)
    radius = ordered[:, neighbors - 1].copy()
    next_distance = ordered[:, neighbors].copy() if neighbors < n - 1 else np.full(n, np.nan)
    tolerance = TIE_ATOL + TIE_RTOL * np.abs(radius)
    at_boundary = np.abs(distances - radius[:, None]) <= tolerance[:, None]
    inside = distances <= (radius + tolerance)[:, None]
    np.fill_diagonal(at_boundary, False)
    np.fill_diagonal(inside, False)
    return {
        "k_distance": radius, "next_distance": next_distance,
        "boundary_cut_tie": np.isfinite(next_distance)
        & (np.abs(next_distance - radius) <= tolerance),
        "boundary_neighbors": at_boundary.sum(axis=1),
        "inclusive_distinct_neighbors": inside.sum(axis=1),
    }


def weighted_distinct_lof(vectors, multiplicity, neighbors):
    """Return negative LOF scores on distinct support, preserving row frequency.

    Each vector must be distinct and have positive integer multiplicity m. Its
    query neighborhood includes m-1 colocated OTHER records plus every record at
    each included distinct vector. Reachability uses the NEIGHBOR's k-distance.
    Positive-distance neighborhoods are required; no epsilon masks degeneracy.

    math.fsum makes the positive reductions robust to support ordering, including
    cutoff ties. It does not change neighborhoods or discard tied candidates.
    """
    vectors = np.asarray(vectors, dtype=np.float64)
    counts = np.asarray(multiplicity)
    if (counts.ndim != 1 or vectors.ndim != 2 or len(counts) != len(vectors)
            or not np.issubdtype(counts.dtype, np.integer)
            or np.issubdtype(counts.dtype, np.bool_) or (counts < 1).any()):
        raise ValueError("Supply one positive integer multiplicity per distinct vector.")
    distances = euclidean_distances(vectors)
    off_diagonal = ~np.eye(len(vectors), dtype=bool)
    if np.any(distances[off_diagonal] == 0):
        raise ValueError("Compress identical vectors before fitting distinct-neighbor LOF.")
    shell = distance_shells(distances, neighbors)
    radii = shell["k_distance"]
    if (radii <= 0).any():
        raise ValueError("Distinct-neighbor k-distances must be strictly positive.")
    neighborhoods, weights = [], []
    mean_reachability = np.empty(len(vectors))
    record_neighbors = np.empty(len(vectors), dtype=np.int64)
    for i, radius in enumerate(radii):
        included = np.flatnonzero(distances[i] <= radius + TIE_ATOL + TIE_RTOL * abs(radius))
        weight = counts[included].copy()
        weight[included == i] -= 1
        positive = weight > 0
        included, weight = included[positive], weight[positive]
        neighborhoods.append(included)
        weights.append(weight)
        record_neighbors[i] = weight.sum()
        reachability = np.maximum(radii[included], distances[i, included])
        mean_reachability[i] = fsum((weight * reachability).tolist()) / record_neighbors[i]
    if not np.isfinite(mean_reachability).all() or (mean_reachability <= 0).any():
        raise ValueError("Local reachability denominators must be positive and finite.")
    density = 1 / mean_reachability
    scores = np.array([
        -(fsum((weight * density[included]).tolist()) / record_neighbors[i]) / density[i]
        for i, (included, weight) in enumerate(zip(neighborhoods, weights))
    ])
    if not np.isfinite(density).all() or not np.isfinite(scores).all():
        raise ValueError("Distinct-neighbor LOF produced nonfinite density or scores.")
    return {"negative_scores": scores, "density": density,
            "mean_reachability": mean_reachability, "record_neighbors": record_neighbors,
            **shell}
