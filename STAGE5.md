# Stage 5: case study and essay

## Case study: the Netflix Prize and re-identification

**What happened.** In 2006 Netflix offered one million dollars to anyone who could predict film ratings 10%
better than its own system. To make this possible it released about 100 million ratings from roughly 480,000
subscribers. Each record held a number instead of a name, a film, a rating and a date. The competition was a
research success and the prize was awarded in 2009.

**The attack.** Narayanan and Shmatikov showed that the released data was not anonymous. An attacker who knows a
little about a person, for example a few films they rated and roughly when, can search for the record that
matches. In their analysis, eight ratings, two of which could be wrong, with dates known to within two weeks,
were enough to single out about 99% of records. As a demonstration they linked some records to public reviews
on IMDb, where people had used their own names. A matched record then exposes every other rating, including
films the person never discussed in public. A privacy lawsuit followed, and in 2010 Netflix cancelled the
planned second competition.

**Why it happened.** The data is sparse: there are thousands of films and each person rates only a small set.
That set works like a fingerprint, especially when it contains less popular films. Removing names does not
remove the fingerprint, and the attacker only needs a second source to compare with. "We deleted the
identifiers" was treated as the same thing as "nobody can be identified", and it is not.

**Link to this project.**

- My data describes songs, not listeners, so there is no person to re-identify today.
- A real mood-playlist service would add listening histories. These are as sparse as film ratings, and rare
  tracks would identify people most easily. "Calm acoustic at 3 a.m. every night" can reveal something private.
- Synthetic data is not automatically safe. In Stage 2, generated vectors were closer to train songs than to
  held-out songs in about 50% of cases, and there were no copies. This shows no sign of memorisation. It does
  **not** prove privacy: it is one distance-based test, on nine features, against one kind of leak.
- My API accepts only nine audio features, rejects any extra field and returns no data about users.

**What I would do before adding listener data.** Collect only what the feature needs and delete old histories.
Publish group-level results only, with a minimum group size. Run a membership inference test, not only a
nearest-neighbour check. Treat any release of per-user records as identifiable, even without names, and ask
what second dataset an attacker could join it with.

**Source:** A. Narayanan, V. Shmatikov, "Robust De-anonymization of Large Sparse Datasets", IEEE Symposium on
Security and Privacy, 2008.

## Essay: my project in 2030

Today the Music Mood Map describes a song with nine numbers computed by someone else. My results show the limit.
The numbers form a mostly continuous cloud, silhouette is only 0.16, a different scaling changes the grouping a
lot, and the six "moods" are cuts I chose. The clusters follow genre weakly (0.107) and popularity almost not at
all (0.003). By 2030 I would like the project to be stronger without becoming harder to question.

**Foundation models.** I expect pretrained audio models to give embeddings directly from sound, and also from
lyrics. They could capture timbre, structure and language, which nine numbers miss. Language would also let me
audit a bias that I cannot see today, because my data has no language or region. A richer space would not remove
the need for null models: it can produce even more convincing clusters that mean nothing. I would repeat the
same tests, shuffled data, bootstrap stability and a comparison with simple features, and keep the large model
only if it passes them better.

**Regulation.** Rules such as the EU Digital Services Act already ask online platforms to explain the main
parameters of their recommendations. I expect audits to become more detailed. My popularity weight is a good
example. With weight 1, the exposure gap between popular and unpopular tracks was 2.6; with weight 0 it was close
to zero, and precision did not fall. One line of code decided who gets heard. Such a parameter should be
documented in the Model Card, tested before release and monitored afterwards.

**Edge AI.** The current service is small: a scaler, six centroids and a nearest-neighbour search. A compact
audio model could also run on a phone by 2030. Then listening history would never leave the device, which is a
better privacy answer than anonymising data after collecting it. The cost is that monitoring becomes harder, so
the device would have to report only aggregated drift statistics.

**Explainability.** "Recommended because it is similar in energy and acousticness" is something a listener can
check and disagree with. With large embeddings this becomes harder. I would keep a simple feature-based
explanation next to any stronger model, and say clearly that a segment describes the sound, not how the listener
feels.

**What I would do first.** Get listener feedback. My relevance measure, "same genre", is only a proxy, so I do
not yet know whether people find the suggestions good. Second, refresh the data: it ends in January 2020, and
even between older and newer releases the genre mix changed and genre prediction from audio fell from 0.52 to
0.47. A better model cannot fix outdated data or a weak definition of success.
