"""Load, clean and split the Spotify songs table. Every stage uses these functions."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "spotify_songs.csv"
AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo",
]
NEW_RELEASE_YEAR = 2019
SEED = 42
# Names for the six K-Means clusters, written after reading their profiles in notebook 01.
CLUSTER_NAMES = {
    0: "Live feel",
    1: "Loud and intense",
    2: "Instrumental electronic",
    3: "Speech-heavy groove",
    4: "Calm acoustic",
    5: "Happy and danceable",
}


def load_tracks(path=DATA_PATH):
    """Return one row per song.

    The raw file has one row per playlist entry, and the same song can also have
    several track ids (single, album, remaster). We keep the most popular version.
    genre_count > 1 means the playlists disagree about the genre of the song.
    """
    rows = pd.read_csv(path).dropna(subset=["track_name", "track_artist"])
    rows = rows[rows["tempo"] > 0]
    rows["song"] = (
        rows["track_name"].str.strip().str.casefold()
        + " | "
        + rows["track_artist"].str.strip().str.casefold()
    )
    rows["genre_count"] = rows.groupby("song")["playlist_genre"].transform("nunique")
    tracks = (
        rows.sort_values(["track_popularity", "track_id", "playlist_id"], ascending=[False, True, True])
        .drop_duplicates("song")
        .drop_duplicates("track_id")
        .sort_values("track_id")
        .set_index("track_id")
    )
    tracks["year"] = tracks["track_album_release_date"].str[:4].astype(int)
    return tracks


def split_tracks(tracks, seed=SEED):
    """Hold out new releases for drift; split older songs so that no artist is shared."""
    split = pd.Series("new", index=tracks.index, name="split")
    older = tracks[tracks["year"] < NEW_RELEASE_YEAR]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_rows, rest_rows = next(splitter.split(older, groups=older["track_artist"]))
    rest = older.iloc[rest_rows]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    validation_rows, test_rows = next(splitter.split(rest, groups=rest["track_artist"]))

    split.loc[older.index[train_rows]] = "train"
    split.loc[rest.index[validation_rows]] = "validation"
    split.loc[rest.index[test_rows]] = "test"
    return split
