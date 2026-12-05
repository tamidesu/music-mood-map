# Stage 5: case study and essay

## Case study: the Netflix Prize and re-identification

**What happened.** In 2006 Netflix released about 100 million movie ratings from roughly 480,000 subscribers for
a recommendation competition. Names were replaced by numbers. Narayanan and Shmatikov showed that this was not
anonymity: with a few ratings and approximate dates, known from elsewhere, most subscribers' records could be
singled out. They matched some records with public IMDb reviews. A privacy lawsuit followed, and Netflix
cancelled the planned second competition in 2010.

**Why it happened.** Each person's set of ratings is almost unique. Removing names does not remove that
uniqueness, and the attacker only needs a second dataset to link to.

**Link to this project.**

- Our data describes songs, not listeners, so there is no person to re-identify today.
- A real mood-playlist service would add listening histories. These are as sparse and unique as film ratings.
  "Calm acoustic at 3 a.m. every night" can reveal something about a person.
- Synthetic data is not automatically safe. In Stage 2 we compared how close generated vectors are to train
  songs and to held-out songs (about 50%, no copies). That check can reveal copying, but passing it does **not** prove privacy.
- Our API takes only nine audio features, rejects any extra field and returns no data about users.

**What we would do before adding listener data:** collect the minimum, report only group-level results, run a
membership inference test, and treat any release of per-user records as identifiable.

**Source:** A. Narayanan, V. Shmatikov, "Robust De-anonymization of Large Sparse Datasets", IEEE Symposium on
Security and Privacy, 2008.

## Essay: my project in 2030

Today the Music Mood Map describes a song with nine numbers made by someone else. Our results show the limit:
the numbers form a continuous cloud, silhouette is only 0.16, and the six "moods" are cuts we chose.

**Foundation models.** By 2030 I would expect pretrained audio models to give embeddings directly from sound,
and also from lyrics. This could capture timbre and structure that nine numbers miss. It would not remove the
need for our null models: a richer space can produce even more convincing clusters that mean nothing.

**Regulation.** Recommender systems are already under rules such as the EU Digital Services Act, which asks
platforms to explain the main parameters of their recommendations. I expect stricter audits. Our popularity
weight is a good example: one number moved the high-popularity group to 2.6 exposure-ratio points above the low
group. Such a parameter should be published, tested and monitored.

**Edge AI.** The service is small: a scaler, six centroids and a nearest-neighbour search. It could run on a
phone, so listening history would never leave the device. This is a better privacy answer than anonymising data
after collecting it.

**Explainability.** "Recommended because it is similar in energy and acousticness" is something a listener can
check. With large embeddings this becomes harder, so I would keep a simple feature-based explanation next to any
stronger model.

**What I would do first:** get listener feedback. Our relevance measure, "same genre", is only a proxy, and no
better model can fix a weak definition of success.
