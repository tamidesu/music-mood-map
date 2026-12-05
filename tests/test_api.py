from fastapi.testclient import TestClient

from api import app

client = TestClient(app)
CALM_TRACK = {
    "danceability": 0.5, "energy": 0.3, "loudness": -12.0, "speechiness": 0.04, "acousticness": 0.8,
    "instrumentalness": 0.0, "liveness": 0.1, "valence": 0.3, "tempo": 90.0,
}


def test_health_reports_model_version():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_version"]


def test_predict_returns_mood_and_ten_tracks():
    response = client.post("/predict", json=CALM_TRACK)
    assert response.status_code == 200
    assert response.json()["mood_name"] == "Calm acoustic"
    assert len(response.json()["similar_tracks"]) == 10


def test_predict_rejects_value_outside_range():
    assert client.post("/predict", json={**CALM_TRACK, "energy": 1.7}).status_code == 422


def test_predict_rejects_missing_feature():
    incomplete = {name: value for name, value in CALM_TRACK.items() if name != "tempo"}
    assert client.post("/predict", json=incomplete).status_code == 422


def test_predict_rejects_popularity_as_input():
    assert client.post("/predict", json={**CALM_TRACK, "track_popularity": 90}).status_code == 422
