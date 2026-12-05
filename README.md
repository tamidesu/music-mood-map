# The Music Mood Map

Machine Learning II, final research project (RK2), variant 9.

**Thesis under test:** "Clusters follow popularity, not sound." Result: rejected for audio-only clustering
(agreement with genre 0.107, with popularity 0.003, adjusted mutual information).

## Data

[30000 Spotify Songs](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-01-21) (TidyTuesday).
The file is expected at `data/spotify_songs.csv`
(SHA-256 `9902920cfe4940f0914ebb6716801a42f7f19ac88fbd6693eaae7e2822b16845`):

```bash
curl -L -o data/spotify_songs.csv https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-01-21/spotify_songs.csv
```

## Run

```bash
pip install -r requirements.txt
python src/train.py                      # saves artifacts/service.joblib and logs to MLflow
pytest -q
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## API demo

```bash
uvicorn api:app --app-dir src --port 8000      # then open http://localhost:8000/docs
```

```bash
docker build -t music-mood-map:1.0.0 .
docker run -p 8000:8000 music-mood-map:1.0.0
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, model version, catalog size |
| `POST /predict` | nine audio features → mood segment and 10 similar tracks |

## Rollback

1. Every release gets a new `MODEL_VERSION` in `src/train.py`, an image tag with that version and a git tag.
   Old images are kept.
2. Roll back if `/health` fails, the tests fail on the new artifact, precision@10 on the labelled probe drops
   clearly, or the popularity exposure gap leaves the range in the Model Card.
3. Stop the new container and start the previous tag:

   ```bash
   docker stop mood-map
   docker run -d --name mood-map-previous -p 8000:8000 music-mood-map:<previous version>
   ```

4. Check `GET /health` reports the previous version.
5. Revert the code with `git revert` (not by rewriting history) and record what happened.

## Layout

| Path | Content |
|---|---|
| `src/tracks.py` | cleaning and train / validation / test / new-release split |
| `src/segments.py` | mood segments and their bootstrap stability |
| `src/recommend.py` | similar-track ranking |
| `src/drift.py` | PSI and Kolmogorov–Smirnov |
| `src/train.py`, `src/api.py` | training with MLflow, FastAPI service |
| `notebooks/01` – `04` | clustering, generative models, fairness, drift |
| `tests/`, `.github/workflows/ci.yml`, `Dockerfile` | tests, CI, image |
| `MODEL_CARD.md` | model card |
| `STAGE5.md` | case study and essay |
| `PLAN.md` | project plan |

## Use of AI tools

Claude Code was used to plan the project and to draft the code, figures and text for all five stages and the
model card.
