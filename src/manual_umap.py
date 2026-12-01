"""Small, explicit UMAP implementation using only NumPy, SciPy and sklearn.

The algorithm follows McInnes, Healy and Melville (2018), Algorithms 1--5:
https://arxiv.org/abs/1802.03426
The fuzzy union and embedding objective are also explained by the authors at
https://umap-learn.readthedocs.io/en/latest/how_umap_works.html

This educational implementation uses exact Euclidean neighbours, componentwise
spectral initialization and mini-batch stochastic optimization. It is intended
for the explicitly sampled training rows in this project, rather than for the
entire large dataset. It provides neither approximate neighbour search nor an
out-of-sample transform, and is not numerically equivalent to umap-learn.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import sparse
from scipy.optimize import curve_fit
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.sparse.linalg import ArpackNoConvergence, eigsh
from sklearn.neighbors import NearestNeighbors


def _fuzzy_graph(values, n_neighbors):
    """Return the symmetric fuzzy union and local distance parameters.

    For row i, rho is its first strictly positive neighbour distance. Binary
    search chooses sigma so sum(exp(-max(d-rho, 0)/sigma)) is log2(k).
    Duplicate/tied points can make that target unattainable; in that case the
    positive numerical sigma floor is used and those tied edges retain weight 1.
    """
    rows = len(values)
    search = NearestNeighbors(n_neighbors=n_neighbors + 1, algorithm="brute", n_jobs=1)
    distances, indices = search.fit(values).kneighbors(values)
    neighbour_distances = np.empty((rows, n_neighbors), dtype=float)
    neighbour_indices = np.empty((rows, n_neighbors), dtype=int)
    for position in range(rows):
        keep = indices[position] != position
        neighbour_distances[position] = distances[position, keep][:n_neighbors]
        neighbour_indices[position] = indices[position, keep][:n_neighbors]
    positive = np.where(neighbour_distances > 0, neighbour_distances, np.inf)
    rho = positive.min(axis=1)
    rho[~np.isfinite(rho)] = 0.0
    adjusted = np.maximum(neighbour_distances - rho[:, None], 0.0)
    target = np.log2(n_neighbors)
    scale_floor = max(float(neighbour_distances.mean()) * 1e-3, np.finfo(float).eps)
    lower = np.full(rows, scale_floor)
    upper = np.maximum(neighbour_distances.max(axis=1), scale_floor)
    for _ in range(32):
        too_small = np.exp(-adjusted / upper[:, None]).sum(axis=1) < target
        if not too_small.any():
            break
        upper[too_small] *= 2
    for _ in range(64):
        middle = (lower + upper) / 2
        below_target = np.exp(-adjusted / middle[:, None]).sum(axis=1) < target
        lower = np.where(below_target, middle, lower)
        upper = np.where(below_target, upper, middle)
    sigma = np.maximum((lower + upper) / 2, scale_floor)
    memberships = np.exp(-adjusted / sigma[:, None])
    directed = sparse.csr_matrix(
        (memberships.ravel(),
         (np.repeat(np.arange(rows), n_neighbors), neighbour_indices.ravel())),
        shape=(rows, rows),
    )
    graph = directed + directed.T - directed.multiply(directed.T)
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.data = np.clip(graph.data, 0, 1)
    return graph, rho, sigma, directed


def _spectral_initialization(graph, n_components, rng):
    """Initialize each connected component with normalized-Laplacian vectors.

    Relative positions of disconnected components are arbitrary. Placing their
    centres on a circle keeps that arbitrary choice explicit and deterministic.
    """
    count, labels = connected_components(graph, directed=False)
    embedding = np.zeros((graph.shape[0], n_components), dtype=float)
    for component in range(count):
        positions = np.flatnonzero(labels == component)
        size = len(positions)
        if size <= n_components + 1:
            local = rng.normal(scale=0.01, size=(size, n_components))
        else:
            block = graph[positions][:, positions]
            normalized_laplacian = laplacian(block, normed=True)
            try:
                eigenvalues, vectors = eigsh(
                    normalized_laplacian, k=n_components + 1, which="SM",
                    v0=rng.normal(size=size), tol=1e-5, maxiter=max(1000, size * 10),
                )
            except ArpackNoConvergence:
                eigenvalues, vectors = np.linalg.eigh(normalized_laplacian.toarray())
            order = np.argsort(eigenvalues)
            local = vectors[:, order[1:n_components + 1]].copy()
            # Eigenvector signs are arbitrary; fix them before seeded jitter.
            for axis in range(n_components):
                pivot = np.argmax(np.abs(local[:, axis]))
                if local[pivot, axis] < 0:
                    local[:, axis] *= -1
            local *= 5.0 / max(float(np.abs(local).max()), np.finfo(float).eps)
        if count > 1:
            angle = 2 * np.pi * component / count
            local[:, 0] += 10 * np.cos(angle)
            if n_components > 1:
                local[:, 1] += 10 * np.sin(angle)
        embedding[positions] = local
    embedding += rng.normal(scale=1e-4, size=embedding.shape)
    return embedding


def _kernel_parameters(min_dist, spread):
    """Fit q(d)=1/(1+a*d**(2*b)) to UMAP's flat/exponential distance target."""
    distances = np.linspace(0, 3 * spread, 300)
    target = np.exp(-np.maximum(distances - min_dist, 0) / spread)

    def kernel(distance, a, b):
        return 1 / (1 + a * distance ** (2 * b))

    parameters, _ = curve_fit(
        kernel, distances, target, p0=(1.0, 1.0),
        bounds=((1e-6, 1e-6), (np.inf, np.inf)), maxfev=10000,
    )
    return float(parameters[0]), float(parameters[1])


def _optimize_layout(embedding, graph, a, b, n_epochs, negative_sample_rate,
                     learning_rate, rng):
    """Optimize positive fuzzy edges with uniformly sampled repulsive points.

    An edge is sampled with probability proportional to its fuzzy membership.
    Positive gradients update both endpoints; negative gradients update the
    source only. Mini-batches use NumPy scatter-add rather than compiled loops,
    so trajectories intentionally differ from sequential UMAP implementations.
    """
    edges = graph.tocoo()
    probability = edges.data / edges.data.max()
    samples = len(embedding)
    batch_size = min(256, max(16, samples // 2))
    for epoch in range(n_epochs):
        alpha = learning_rate * (1 - epoch / n_epochs)
        chosen = np.flatnonzero(rng.random(len(probability)) < probability)
        rng.shuffle(chosen)
        for start in range(0, len(chosen), batch_size):
            batch = chosen[start:start + batch_size]
            source, destination = edges.row[batch], edges.col[batch]
            delta = embedding[source] - embedding[destination]
            squared = np.maximum(np.einsum("ij,ij->i", delta, delta), 1e-12)
            coefficient = -2 * a * b * squared ** (b - 1) / (1 + a * squared**b)
            attractive = alpha * np.clip(coefficient[:, None] * delta, -4, 4)
            np.add.at(embedding, source, attractive)
            np.add.at(embedding, destination, -attractive)

            negative_source = np.repeat(source, negative_sample_rate)
            negative_destination = rng.integers(samples, size=len(negative_source))
            keep = negative_source != negative_destination
            negative_source, negative_destination = negative_source[keep], negative_destination[keep]
            delta = embedding[negative_source] - embedding[negative_destination]
            squared = np.einsum("ij,ij->i", delta, delta)
            coefficient = 2 * b / ((1e-3 + squared) * (1 + a * squared**b))
            repulsive = alpha * np.clip(coefficient[:, None] * delta, -4, 4)
            np.add.at(embedding, negative_source, repulsive)
        embedding -= embedding.mean(axis=0)
    return embedding


class ManualUMAP:
    """Training-only Euclidean UMAP for a bounded visualization sample.

    The graph construction and optimizer are written out in this module. NumPy
    supplies vector operations, SciPy supplies sparse matrices/eigensolvers and
    curve fitting, and sklearn supplies exact nearest-neighbour distances.
    Labels are never accepted or used. There is deliberately no transform().
    """

    def __init__(self, n_neighbors=15, n_components=2, min_dist=0.1, spread=1.0,
                 n_epochs=250, negative_sample_rate=5, learning_rate=0.5,
                 random_state=42):
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.min_dist = min_dist
        self.spread = spread
        self.n_epochs = n_epochs
        self.negative_sample_rate = negative_sample_rate
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit_transform(self, X):
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or len(values) < 3 or values.shape[1] < 1:
            raise ValueError("UMAP needs a 2D array with at least three rows and one feature.")
        if not np.isfinite(values).all():
            raise ValueError("UMAP requires finite input values.")
        for name, value, minimum in (
            ("n_neighbors", self.n_neighbors, 2), ("n_components", self.n_components, 1),
            ("n_epochs", self.n_epochs, 1), ("negative_sample_rate", self.negative_sample_rate, 1),
        ):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if self.n_components >= len(values):
            raise ValueError("n_components must be smaller than n_samples.")
        if not np.isfinite(self.spread) or self.spread <= 0:
            raise ValueError("spread must be finite and positive.")
        if not np.isfinite(self.min_dist) or not 0 <= self.min_dist <= self.spread:
            raise ValueError("min_dist must be finite and between zero and spread.")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        self.n_neighbors_ = min(self.n_neighbors, len(values) - 1)
        if self.n_neighbors_ != self.n_neighbors:
            warnings.warn("n_neighbors reduced to n_samples - 1.", UserWarning, stacklevel=2)
        rng = np.random.default_rng(self.random_state)
        self.graph_, self.rho_, self.sigma_, self.directed_graph_ = _fuzzy_graph(values, self.n_neighbors_)
        self.a_, self.b_ = _kernel_parameters(self.min_dist, self.spread)
        initial = _spectral_initialization(self.graph_, self.n_components, rng)
        self.embedding_ = _optimize_layout(
            initial, self.graph_, self.a_, self.b_, self.n_epochs,
            self.negative_sample_rate, self.learning_rate, rng,
        )
        self.n_features_in_ = values.shape[1]
        return self.embedding_.copy()
