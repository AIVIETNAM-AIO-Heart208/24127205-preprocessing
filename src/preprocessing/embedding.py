"""Two-dimensional UMAP for the WeatherAUS visualization."""

import numpy as np
from scipy import sparse
from scipy.optimize import curve_fit
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.sparse.linalg import eigsh
from sklearn.neighbors import NearestNeighbors


def fuzzy_graph(values, n_neighbors):
    """Construct the sparse fuzzy union of the directed neighbor memberships."""
    if not 2 <= n_neighbors < len(values):
        raise ValueError("Require 2 <= n_neighbors < number of observations")
    # With no query argument, sklearn excludes each row's own index, even for ties.
    distances, indices = (
        NearestNeighbors(n_neighbors=n_neighbors).fit(values).kneighbors()
    )
    rho = np.min(np.where(distances > 0, distances, np.inf), axis=1)
    rho[~np.isfinite(rho)] = 0
    shifted = np.maximum(distances - rho[:, None], 0)
    target = np.log2(n_neighbors)
    lower = np.zeros((len(values), 1))
    upper = np.maximum(shifted.max(axis=1, keepdims=True), 1e-12) * 64
    for _ in range(64):
        sigma = (lower + upper) / 2
        weight = np.exp(-shifted / sigma)
        too_small = weight.sum(axis=1, keepdims=True) < target
        lower, upper = (
            np.where(too_small, sigma, lower),
            np.where(too_small, upper, sigma),
        )
    directed = sparse.csr_matrix(
        (
            weight.ravel(),
            (np.repeat(np.arange(len(values)), n_neighbors), indices.ravel()),
        ),
        shape=(len(values), len(values)),
    )
    graph = directed + directed.T - directed.multiply(directed.T)
    graph.eliminate_zeros()
    return graph


def umap_2d(values, n_neighbors, min_dist, random_state, epochs=200):
    """Fit a fuzzy neighbor graph and optimize a two-dimensional layout."""
    if epochs < 1 or not 0 <= min_dist <= 1:
        raise ValueError("Require positive epochs and min_dist between zero and one")
    rng = np.random.default_rng(random_state)
    graph = fuzzy_graph(values, n_neighbors)
    if len(values) > 3 and connected_components(graph, return_labels=False) == 1:
        _, vectors = eigsh(
            laplacian(graph, normed=True).tocsr(),
            k=3,
            which="SM",
            v0=rng.normal(size=len(values)),
        )
        embedding = vectors[:, 1:]
        embedding *= 10 / np.abs(embedding).max()
        embedding += rng.normal(scale=1e-4, size=embedding.shape)
    else:
        embedding = rng.uniform(-10, 10, (len(values), 2))

    # Match the low-dimensional similarity curve with spread fixed at one.
    grid = np.linspace(0, 3, 300)
    a, b = curve_fit(
        lambda x, a, b: 1 / (1 + a * x ** (2 * b)),
        grid,
        np.exp(-np.maximum(grid - min_dist, 0)),
        bounds=(1e-6, np.inf),
    )[0]
    edges = sparse.triu(graph, k=1, format="coo")

    for epoch in range(epochs):
        step = 0.5 * (1 - epoch / epochs)
        active = rng.permutation(np.flatnonzero(rng.random(edges.nnz) < edges.data))
        for batch in np.array_split(active, max(1, (len(active) + 255) // 256)):
            left, right = edges.row[batch], edges.col[batch]
            delta = embedding[left] - embedding[right]
            r2 = np.maximum(np.einsum("ij,ij->i", delta, delta), 1e-8)
            attraction = -2 * a * b * r2 ** (b - 1) / (1 + a * r2**b)
            update = step * np.clip(attraction[:, None] * delta, -4, 4)
            np.add.at(embedding, left, update)
            np.add.at(embedding, right, -update)

            # Use both endpoints as anchors, with three random negatives per endpoint.
            anchors = np.repeat(np.column_stack((left, right)).ravel(), 3)
            negatives = rng.integers(len(values), size=len(anchors))
            delta = embedding[anchors] - embedding[negatives]
            r2 = np.einsum("ij,ij->i", delta, delta)
            repulsion = 2 * b / ((0.001 + r2) * (1 + a * r2**b))
            update = step * np.clip(repulsion[:, None] * delta, -4, 4)
            np.add.at(embedding, anchors, update)
    return embedding - embedding.mean(axis=0)
