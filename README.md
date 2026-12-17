# <img src="docs/assets/segq.svg" width="32" height="32" alt=""> SegQ

[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-15548a)](CHANGELOG.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-286da0)](pyproject.toml)
[![MIT license](https://img.shields.io/badge/License-MIT-14746b)](LICENSE)
[![MicHack 3 · Challenge 1.8](https://img.shields.io/badge/MicHack%203-Challenge%201.8-485b75)](challenge.md)

**SegQ ranks microscopy segmentation masks without an answer key.** For 2D cryo-FIB-SEM images of lamellae, it also highlights regions for expert review. The 3D workflow ranks masks for cryo-ET and synchrotron CT volumes.

[Two-minute pitch](submission/SegQ-Pitch.mp4) · [English captions](submission/SegQ-Pitch.en.srt) · [Project summary (PDF)](submission/SegQ-Summary.pdf) · [Model card](research/MODEL_CARD.md) · [Methods and results](research/README.md)

![Three views of FIB-SEM image 126 showing the original image, mask B overlaid in color and the review tiles outlined in yellow](docs/assets/review.jpg)

**Image 126 (crop).** SegQ chose mask B from three predictions and flagged 38 tiles across the full image. Comparing B with the expert correction showed that those tiles contained **2,316 of 2,535 misclassified pixels**.

<sub>Image and masks adapted from <a href="https://doi.org/10.5281/zenodo.24786597">Berger and Darrow (2026)</a> under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. We cropped the image, adjusted contrast and added overlays and tile outlines.</sub>

## Choose a workflow

| What you have | What to run | What you get |
| --- | --- | --- |
| Four masks, including one anonymous human correction | [Score four masks](research/four-combined/README.md#score-new-images) | The likely correction and a ranking of the other masks |
| Three model predictions | [Rank three predictions](#rank-three-predictions) | A mask ranking and a list of tiles to inspect first |
| Multiple masks for each 3D volume | [Rank 3D masks](#3d-volume-rankings) | One CSV per volume, best mask first |

## Results on 2D images

On 25 [public validation images](splits/README.md), reviewing **9.90% of the image area** (38 of 384 tiles) covered **84.35% of the selected mask’s errors** on average. We counted pixels that differed from the human correction. We have yet to measure review time.

| Task | What SegQ sees | Result on batch 06 |
| --- | --- | --- |
| [E1 · Identify the correction](research/four-combined/README.md) | Image and four anonymous masks, one corrected by a human | **24/25** corrections ranked first. All four masks were in the right order in **20/25** cases. |
| [E2 · Choose a prediction](#rank-three-predictions) | Image and three model predictions | **70%** of the possible credit (17.5/25) for choosing the mask with the highest foreground Dice. |
| [E3 · Prioritize review](#rank-three-predictions) | The same three predictions and the E2 choice | **84.35%** mean error coverage, versus **83.56%** for ordinary disagreement at the same review budget. |

E1 uses a supervised model trained on 125 public images. E2 and E3 require no training. We remove the corrected mask before computing any features for these two tasks. The organizers' 169 additional images remain unevaluated.

## Why these methods

- **Four masks.** The human correction can differ from all three predictions. Ranking by estimated overlap alone identified 17 of 25 corrections on batch 06. A classifier trained on 125 public examples identified 24. We let the classifier pick first place and use estimated overlap to break ties and rank the rest.
- **Three predictions.** Masks can agree and still be wrong. We combine agreement between masks with a check that boundaries follow image edges. Neither signal requires training.
- **Review tiles.** We give a pixel more weight when both other masks disagree with the chosen mask than when only one does. Ranking whole tiles keeps the surrounding area visible. Errors shared by all three masks can still go unnoticed.

We used [Valency Research MCP](research/valency.md) to find papers on local image cues and focused proofreading. Our research note explains why we dropped a brightness cue and chose directed disagreement for review.

## Reproduce the 2D results

For **E1**, [retrain and evaluate the ranker](research/four-combined/README.md#reproduce) or [score new images](research/four-combined/README.md#score-new-images) with the supplied model. Read the [safe loading instructions](SECURITY.md) before opening the model file.

For **E2 and E3**, run the following from the repository root. The base package supports Python 3.10+. We recommend Python 3.12 for all workflows. Choose a new output directory for each run.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

Download the [public FIB-SEM data](https://doi.org/10.5281/zenodo.24786597) (about 1.1 GB) and its separate answer key, then evaluate batch 06.

```sh
python -m segq.download
python -m segq.download --key
python -m segq.spatial_evaluation --split validation --out runs/validation
```

The evaluator uses the key to exclude the correction **before computing any features**. It opens the corrected mask only after ranking the predictions and selecting the tiles for that image. In the exported tables, A–C refer to the three remaining predictions in their original order.

See `runs/validation/evaluation.json` for the summary and `evaluation.csv` for individual results.

- **Mask ties.** Eight images had tied first choices. We split credit evenly across those choices and average error coverage within each image, then across images.
- **Tile ties.** The benchmark shares the remaining budget among equally ranked tiles at the cutoff. For `tiles.csv`, SegQ resolves ties from left to right, then top to bottom, giving **84.41%** mean coverage for those exact coordinates.

## Rank three predictions

Install the base package as shown [above](#reproduce-the-2d-results). For your own data, put two files in one folder.

- `data.csv` uses the header `image_id,image,label_A,label_B,label_C`. Give each image a unique ID and list the four TIFF paths inside the ZIP.
- `data.zip` contains single-plane TIFFs. Supply an 8- or 16-bit unsigned grayscale image and three aligned `uint8` masks with [labels 0–4](research/MODEL_CARD.md#inputs-and-outputs). Both image dimensions must be multiples of 64.

```sh
python -m segq.spatial_predict --data /path/to/three-predictions --out runs/review
```

1. In `rankings.csv`, choose a candidate with the lowest `rank`. Each tied winner gets a separate queue.
2. In `tiles.csv`, follow that candidate’s `priority` values from 1 upwards. The zero-based `x,y` coordinates mark the top-left pixel of each 64 × 64 tile.

Use `--budget` to request fewer than 38 tiles for small images.

## 3D volume rankings

With few public references, we chose a training-free capture–recapture method for 3D. It estimates foreground overlap from the regions the masks share across a whole volume. Shared omissions can bias the estimate.

| Rankings, best first | Masks per volume | Highest foreground Dice ranked first |
| --- | ---: | ---: |
| [47 cryo-ET volumes](research/volumes/recapture/cryo/submission/) | 8 | 3 of 5 with references |
| [20 placenta synchrotron CT volumes](research/volumes/recapture/placenta/submission/) | 10 | 2 of 2 with references |

All seven references informed development. The other 60 volumes have no public accuracy measurement. Each CSV lists the original filenames in one `file` column. [Reproduce the 3D rankings](research/volumes/recapture/README.md#reproduce).

## Verify the release

The offline tests check the scoring code, the supplied model's checksum and all 67 ranking files. They require no microscopy downloads.

```sh
python -m pip install -e ".[all]"
python -m unittest discover -s tests -v
```

## Team and license

Elias Lehner, Dominik Trebo, Christoffer Trebo, Stefan Geyer and Jakob Lesny developed SegQ for [Challenge 1.8](challenge.md) at the [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/). We used Codex for programming, analysis and documentation.

SegQ is available under the [MIT License](LICENSE). The [third-party notices](THIRD_PARTY_NOTICES.md) explain dataset attribution, model provenance and separate dependency licenses.

[Cite SegQ](CITATION.cff) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
