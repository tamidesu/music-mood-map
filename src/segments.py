"""The mood segments: one place to fit them and to measure their stability."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from tracks import AUDIO_FEATURES, CLUSTER_NAMES, SEED


def make_kmeans(seed=SEED):
    return KMeans(n_clusters=len(CLUSTER_NAMES), n_init=10, random_state=seed)


def fit_segments(train_tracks):
    """Return the scaler and the K-Means model, both fitted on train songs only."""
    scaler = StandardScaler().fit(train_tracks[AUDIO_FEATURES])
    kmeans = make_kmeans().fit(scaler.transform(train_tracks[AUDIO_FEATURES]))
    return scaler, kmeans


def bootstrap_ari(X_fit, X_reference, repeats=20, seed=SEED):
    """ARI between the full-data labels and the labels of refits on bootstrap samples."""
    reference = make_kmeans(seed).fit(X_fit).predict(X_reference)
    generator = np.random.default_rng(seed)
    scores = []
    for repeat in range(repeats):
        sample = generator.integers(len(X_fit), size=len(X_fit))
        labels = make_kmeans(seed + repeat + 1).fit(X_fit[sample]).predict(X_reference)
        scores.append(adjusted_rand_score(reference, labels))
    return np.array(scores)
