"""Train the service model, log the run to MLflow and save artifacts/service.joblib.

Run from the project root:  python src/train.py
"""

from pathlib import Path

import joblib
import mlflow
from sklearn.metrics import silhouette_score

from recommend import popularity_percentile
from segments import bootstrap_ari, fit_segments
from tracks import AUDIO_FEATURES, CLUSTER_NAMES, SEED, load_tracks, split_tracks

ROOT = Path(__file__).resolve().parents[1]
MODEL_VERSION = "1.0.0"


def check_cluster_names(centres):
    """The names are tied to cluster numbers, so fail loudly if a retrain reorders them."""
    expected = {"liveness": 0, "instrumentalness": 2, "speechiness": 3, "acousticness": 4, "valence": 5}
    for feature, cluster in expected.items():
        if centres[:, AUDIO_FEATURES.index(feature)].argmax() != cluster:
            raise ValueError(f"Cluster {cluster} no longer matches its name; review CLUSTER_NAMES")


def main():
    tracks = load_tracks()
    split = split_tracks(tracks)
    train = tracks[split == "train"]
    scaler, model = fit_segments(train)
    X_train = scaler.transform(train[AUDIO_FEATURES])
    X_validation = scaler.transform(tracks.loc[split == "validation", AUDIO_FEATURES])
    check_cluster_names(model.cluster_centers_)

    catalog = train[train["genre_count"] == 1]
    catalog_table = catalog[["track_name", "track_artist", "playlist_genre", "track_popularity"]]
    service = {
        "version": MODEL_VERSION,
        "scaler": scaler,
        "kmeans": model,
        "catalog": catalog_table,
        "catalog_features": scaler.transform(catalog[AUDIO_FEATURES]),
        "catalog_percentile": popularity_percentile(train["track_popularity"], catalog["track_popularity"]),
    }
    artifact = ROOT / "artifacts" / "service.joblib"
    artifact.parent.mkdir(exist_ok=True)
    joblib.dump(service, artifact, compress=3)

    scores = bootstrap_ari(X_train, X_validation)
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("music-mood-map")
    with mlflow.start_run(run_name=f"kmeans-{MODEL_VERSION}"):
        mlflow.log_params({"k": model.n_clusters, "seed": SEED, "features": len(AUDIO_FEATURES),
                           "train_songs": len(train), "model_version": MODEL_VERSION})
        metrics = {
            "silhouette": silhouette_score(X_train, model.labels_, sample_size=4000, random_state=SEED),
            "bootstrap_ari_mean": scores.mean(),
            "bootstrap_ari_std": scores.std(ddof=1),
        }
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(artifact))
    print({name: round(value, 4) for name, value in metrics.items()})
    print("saved", artifact)


if __name__ == "__main__":
    main()
