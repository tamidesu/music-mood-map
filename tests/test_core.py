import numpy as np
import pandas as pd

from drift import PSI_MAJOR, population_stability_index
from recommend import popularity_percentile, top_tracks
from tracks import split_tracks


def test_split_shares_no_artist_and_keeps_new_releases_apart():
    tracks = pd.DataFrame({
        "track_artist": [f"artist {number % 40}" for number in range(400)],
        "year": [2019 if number % 10 == 0 else 2010 for number in range(400)],
    })
    split = split_tracks(tracks)
    artists = [set(tracks.loc[split == name, "track_artist"]) for name in ["train", "validation", "test"]]
    assert all(artists)
    assert not (artists[0] & artists[1] or artists[0] & artists[2] or artists[1] & artists[2])
    assert (tracks.loc[split == "new", "year"] >= 2019).all()
    assert (tracks.loc[split != "new", "year"] < 2019).all()


def test_popularity_weight_changes_the_ranking():
    query = np.array([[0.0]])
    catalog = np.array([[0.1], [0.5], [2.0]])
    percentile = np.array([0.0, 1.0, 0.5])
    assert top_tracks(query, catalog, percentile, popularity_weight=0.0, k=2)[0].tolist() == [0, 1]
    assert top_tracks(query, catalog, percentile, popularity_weight=1.0, k=2)[0].tolist() == [1, 0]


def test_popularity_percentile_uses_reference_distribution():
    assert popularity_percentile([10, 20, 30, 40], np.array([5, 20, 90])).tolist() == [0.0, 0.5, 1.0]


def test_psi_is_zero_without_change_and_large_after_a_shift():
    values = np.random.default_rng(0).normal(size=5000)
    assert population_stability_index(values, values) < 1e-9
    assert population_stability_index(values, values + 1) > PSI_MAJOR
