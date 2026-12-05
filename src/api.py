"""HTTP service: mood segment and similar tracks for a vector of audio features."""

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from recommend import top_tracks
from tracks import AUDIO_FEATURES, CLUSTER_NAMES

SERVICE = joblib.load(Path(__file__).resolve().parents[1] / "artifacts" / "service.joblib")


class AudioFeatures(BaseModel):
    # unknown fields are rejected, so popularity or genre cannot silently be sent as inputs
    model_config = ConfigDict(extra="forbid")

    danceability: float = Field(ge=0, le=1)
    energy: float = Field(ge=0, le=1)
    loudness: float = Field(ge=-60, le=5, description="decibels")
    speechiness: float = Field(ge=0, le=1)
    acousticness: float = Field(ge=0, le=1)
    instrumentalness: float = Field(ge=0, le=1)
    liveness: float = Field(ge=0, le=1)
    valence: float = Field(ge=0, le=1)
    tempo: float = Field(gt=0, le=300, description="beats per minute")


app = FastAPI(title="Music Mood Map", version=SERVICE["version"])


@app.get("/health")
def health():
    return {"status": "ok", "model_version": SERVICE["version"], "catalog_size": len(SERVICE["catalog"])}


@app.post("/predict")
def predict(track: AudioFeatures):
    frame = pd.DataFrame([track.model_dump()])[AUDIO_FEATURES]
    features = SERVICE["scaler"].transform(frame)
    cluster = int(SERVICE["kmeans"].predict(features)[0])
    best = top_tracks(features, SERVICE["catalog_features"], SERVICE["catalog_percentile"])[0]
    similar = SERVICE["catalog"].iloc[best].reset_index()
    return {
        "mood_cluster": cluster,
        "mood_name": CLUSTER_NAMES[cluster],
        "similar_tracks": similar.to_dict("records"),
        "note": "Segments describe audio features, not the listener's mood.",
    }
