"""Fit the three reducers and compare geometry using one shared sample."""

import logging
from dataclasses import dataclass
from itertools import product
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import pairwise_distances
from umap import UMAP


LOGGER = logging.getLogger(__name__)
NEIGHBOR_COUNTS = (5, 15, 30, 50)
INSPECTION_K = 15
PRIMARY_UMAP = ("UMAP", 2, 15, 0.1)


@dataclass
class NeighborhoodScores:
    summary: list
    overlap_at_inspection_k: np.ndarray
    closest: np.ndarray


def nearest_order(matrix):
    """Sort exact Euclidean neighbors, breaking distance ties by sample order."""
    distances = pairwise_distances(matrix, metric="euclidean")
    np.fill_diagonal(distances, np.inf)
    return np.argsort(distances, axis=1, kind="stable").astype(np.int32)


def reference_ranks(matrix):
    """Build one-based ranks once so each embedding uses the same reference."""
    order = nearest_order(matrix)
    n = len(matrix)
    ranks = np.empty_like(order)
    ranks[np.arange(n)[:, None], order] = np.arange(1, n + 1, dtype=np.int32)
    return ranks


def score_neighbors(ranks, closest):
    """Score the same ordered embedding neighbors against a reference geometry."""
    n = len(ranks)
    original_ranks = ranks[np.arange(n)[:, None], closest]
    summary = []
    for k in NEIGHBOR_COUNTS:
        neighbor_ranks = original_ranks[:, :k]
        overlap = np.mean(neighbor_ranks <= k, axis=1)
        penalty = np.maximum(neighbor_ranks - k, 0).sum()
        trust = 1 - 2 * penalty / (n * k * (2 * n - 3 * k - 1))
        summary.append(
            dict(k=k, trustworthiness=float(trust), neighbor_preservation=float(overlap.mean()))
        )
    inspected = original_ranks[:, :INSPECTION_K]
    return NeighborhoodScores(summary, np.mean(inspected <= INSPECTION_K, axis=1), closest)


def score_embedding(ranks, embedding):
    """Compute trustworthiness and retained-neighbor fraction at each k."""
    closest = nearest_order(embedding)[:, :max(NEIGHBOR_COUNTS)].copy()
    return score_neighbors(ranks, closest)


def reducer_settings(sweep):
    """Yield the primary comparison first, followed by the optional sensitivity runs."""
    yield "PCA", 2, None, None
    yield "NMF", 2, None, None
    yield PRIMARY_UMAP
    if sweep:
        for neighbors, min_dist in product((15, 30, 50), (0.1, 0.5)):
            if (neighbors, min_dist) != (15, 0.1):
                yield "UMAP", 2, neighbors, min_dist
        for dimensions, method in product((5, 10), ("PCA", "NMF", "UMAP")):
            yield (method, dimensions, 15, 0.1) if method == "UMAP" else (method, dimensions, None, None)


def fit_reducer(matrix, method, dimensions, neighbors, min_dist, seed):
    # Part B: Baseline evaluation
    if method == "PCA":
        model = PCA(n_components=dimensions, svd_solver="full")
    elif method == "NMF":
        model = NMF(n_components=dimensions, init="nndsvda", max_iter=2000, random_state=seed)
    else:
        # Part B: Novel technique fitting and application
        model = UMAP(
            n_components=dimensions, n_neighbors=neighbors, min_dist=min_dist,
            metric="euclidean", random_state=seed, n_jobs=1,
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        started = perf_counter()
        embedding = model.fit_transform(matrix)
        fit_seconds = perf_counter() - started
    converged = None
    if method == "NMF":
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    for warning in caught:
        LOGGER.warning("%s: %s", method, warning.message)
    if not np.isfinite(embedding).all():
        raise ValueError(f"{method} produced a nonfinite embedding.")
    return model, embedding, fit_seconds, converged


def evaluation_sample(row_count, sample_size, seed):
    """Select the evaluation rows once for all feature sets and models."""
    count = min(sample_size, row_count)
    if count <= 2 * max(NEIGHBOR_COUNTS):
        raise ValueError("Neighborhood evaluation requires at least 101 soundings in the metric sample.")
    return np.sort(np.random.default_rng(seed).choice(row_count, count, replace=False))


def benchmark(matrix, feature_names, *, seed, sample, sweep, ranks=None):
    needed_features = 10 if sweep else 2
    if min(matrix.shape) < needed_features:
        raise ValueError(f"Requested embeddings require at least {needed_features} rows and features.")
    if ranks is None:
        ranks = reference_ranks(matrix[sample])
    rows, loadings = [], []
    primary_embeddings, primary_scores = {}, {}

    for method, dimensions, neighbors, min_dist in reducer_settings(sweep):
        primary = (method, dimensions, neighbors, min_dist) == PRIMARY_UMAP or (method != "UMAP" and dimensions == 2)
        if method == "UMAP":
            LOGGER.info("Fitting UMAP (%sD, n_neighbors=%s, min_dist=%s)", dimensions, neighbors, min_dist)
        else:
            LOGGER.info("Fitting %s (%sD)", method, dimensions)
        model, embedding, seconds, converged = fit_reducer(
            matrix, method, dimensions, neighbors, min_dist, seed,
        )
        scores = score_embedding(ranks, embedding[sample])
        for summary in scores.summary:
            rows.append(dict(method=method, dimensions=dimensions, umap_neighbors=neighbors,
                             umap_min_dist=min_dist, primary=primary, fit_seconds=seconds,
                             nmf_converged=converged, **summary))

        if primary:
            primary_embeddings[method] = embedding
            primary_scores[method] = scores
        if method in {"PCA", "NMF"}:
            for i, values in enumerate(model.components_, start=1):
                for name, value in zip(feature_names, values, strict=True):
                    loadings.append(
                        dict(method=method, dimensions=dimensions, component=i, feature=name, loading=value)
                    )

    return pd.DataFrame(rows), pd.DataFrame(loadings), primary_embeddings, primary_scores
