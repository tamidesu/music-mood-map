# Model Card: Music Mood Map

## Model

- **Mood segments:** K-Means, k = 6, on nine standardised audio features.
- **Similar tracks:** nearest neighbours in the same feature space (top 10). Popularity weight is 0.
- Version 1.0.

## Intended use

- Suggest playlist material that sounds similar to a given track.
- Describe a track with a plain-language segment name.

**Not intended for:** judging a listener's mood or mental state, deciding artists' payments or visibility
on its own, or generating music.

## Data

30000 Spotify Songs (TidyTuesday, 2020-01-21): 26,158 songs after cleaning. Trained on 13,070 songs released
before 2019. No artist is shared between train, validation and test. No listener data.

## Performance (see notebooks 01 and 03)

| Measure | Value |
|---|---|
| Bootstrap stability of segments (ARI, 20 samples) | 0.95 |
| Silhouette | 0.16 (weak separation) |
| Agreement with genre / popularity (AMI) | 0.107 / 0.003 |
| Precision@10, same genre, test queries | 0.379 [0.368, 0.390]; random = 0.169 |

## Fairness (popularity terciles, test queries, 95% bootstrap intervals)

| Metric (high minus low) | With popularity weight 1 | Released (weight 0) |
|---|---|---|
| Exposure gap | 2.62 [2.58, 2.66] | 0.01 [-0.03, 0.05] |
| Opportunity gap, recall@10 per 1000 relevant | 4.12 [3.98, 4.27] | -0.18 [-0.30, -0.07] |
| Precision@10 | 0.355 | 0.379 |

- Worst intersection with the popularity push (validation): low popularity × pop.
- Proxies for popularity: release year, then loudness.

## Limitations and risks

- Segments are cuts through a continuous cloud; their borders change with the scaling (ARI 0.39 against a
  power transform).
- Genre labels come from playlist names and are only a proxy for relevance.
- Artist language, region and gender are unknown, so they were **not** audited.
- The catalog ends in January 2020; newer music has a different genre mix.

## Monitoring and rollback

PSI and Kolmogorov–Smirnov tests on the input features (notebook 04). Rollback steps are in the README.
