# Changelog

## v1.0.0 — 2026-12-17

First release for [Challenge 1.8](challenge.md) at the Machine Learning for Microscopy Hackathon 3.

### Ranking and review

- **E1 · Identify the expert correction.** We trained the [four-mask ranker](research/four-combined/README.md) on 125 labeled cryo-FIB-SEM images. On the [25 public validation images](splits/README.md), estimated overlap alone ranked the correction first in 17 cases. A classifier raised that count to 24. We kept estimated overlap to break ties and order the remaining masks. The full order was correct in 20 cases.
- **E2 · Choose a prediction.** We added a [training-free selector](README.md#rank-three-predictions) that combines agreement among three predictions with evidence from image edges. For E2 and E3, we remove the expert correction before computing features.
- **E3 · Prioritize review.** We [compared two ways to rank tiles](research/valency.md) on the same 25 images. With 38 of 384 tiles per image, disagreement with the selected mask covered 84.35% of wrong pixels on average, compared with 83.56% for ordinary disagreement. We averaged over tied masks and shared the budget across tiles tied at the cutoff. Review time remains unmeasured.
- **3D · Rank masks per volume.** With only seven public references, we chose a training-free capture–recapture method. The release includes [67 rankings](research/volumes/recapture/README.md) covering 47 cryo-ET and 20 placenta synchrotron CT volumes.

### Release files

- Included the [trained model and checksums](research/four-combined/README.md#score-new-images), [reproduction instructions](README.md#reproduce-the-2d-results) and [offline tests](README.md#verify-the-release).
- Added the [two-page summary](submission/SegQ-Summary.pdf), [two-minute pitch](submission/SegQ-Pitch.mp4) and [English captions](submission/SegQ-Pitch.en.srt).
