"""Find-similar-tracks ranking, shared by the fairness audit (Stage 3) and the API (Stage 4)."""

import numpy as np

TOP_K = 10


def popularity_percentile(reference_popularity, popularity):
    """Position of each popularity value inside the reference (train) distribution, from 0 to 1."""
    ordered = np.sort(np.asarray(reference_popularity))
    return np.searchsorted(ordered, popularity, side="right") / len(ordered)


def top_tracks(query_features, catalog_features, catalog_percentile, popularity_weight=0.0, k=TOP_K):
    """Indices of the k best catalog tracks for every query row.

    score = -audio distance + popularity_weight * popularity percentile.
    A positive weight favours popular tracks, a negative weight is a bonus for unpopular ones.
    """
    squared = (
        (query_features**2).sum(axis=1)[:, None]
        + (catalog_features**2).sum(axis=1)[None, :]
        - 2 * query_features @ catalog_features.T
    )
    score = -np.sqrt(np.maximum(squared, 0)) + popularity_weight * catalog_percentile
    best = np.argpartition(-score, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(score, best, axis=1), axis=1)
    return np.take_along_axis(best, order, axis=1)
