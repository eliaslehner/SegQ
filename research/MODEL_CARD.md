# SegQ model card · FIB-SEM ranker

**Version 1.0.0** · [SegQ team](../CITATION.cff) · [Fitted model](four-combined/model.joblib) · [Training manifest](four-combined/freeze.json) · [Reproduce the results](four-combined/README.md#reproduce)

## Intended use

The E1 ranker takes a cryo-FIB-SEM image of a lamella and four anonymous segmentation masks. **Exactly one must be a human correction.** SegQ identifies that mask and orders the other three by estimated similarity to it. A reviewer can use the ranking to compare existing masks. The model does not generate or correct segmentations.

The model learns from labeled examples. At inference the correction is one of the inputs, but its identity is unknown. If you have only predictions, use the [three-mask workflow](../README.md#rank-three-predictions). That workflow and the [3D rankings](volumes/recapture/README.md) run without this model.

## Inputs and outputs

Each case contains one 1024 × 1536 grayscale TIFF (height × width, `uint8` or `uint16`) and four aligned `uint8` label planes. The labels are 0 for background, 1 for the protective layer, 2 for lamella, 3 for cracks and holes, and 4 for vacuum. See the [manifest format and prediction command](four-combined/README.md#score-new-images).

`rankings.csv` contains four rows per `case_id`, one for each `candidate_id` from A to D. **Sort by ascending `rank` within each case.** The file lists candidates in A–D order.

| Field | Interpretation |
| --- | --- |
| `proofread_score` | Classifier score for the candidate being the human correction. The highest score gets first choice. |
| `estimated_miou` | Estimated mean intersection over union (mIoU) with the correction. It resolves first-place ties and orders the remaining masks. |
| `rank` | Final position. Unresolved ties share the average of the positions they occupy. |

Both scores range from 0 to 1. Neither is calibrated for acceptance decisions. The optional `--maps` output measures disagreement across all four inputs, including the anonymous correction. E3 uses only the three predictions.

## Training and evaluation

We trained on 125 images from batches 01–05 of [Berger and Darrow's public FIB-SEM dataset](https://doi.org/10.5281/zenodo.24786597). The public key identifies the correction in each training quartet. Its overlap with each candidate supplies the regression targets.

The [ranker](../segq/four_combined.py) computes 158 features per candidate from mask agreement, shape and image evidence. An ExtraTrees classifier selects the correction. An ExtraTrees regressor and a ridge regression model jointly estimate foreground mIoU.

| Public evaluation | Images per training fit | Correction first | Entire order correct |
| --- | ---: | ---: | ---: |
| Five folds, holding out each of batches 01–05 in turn | 100 | 119/125 | 92/125 |
| Batch 06, supplied model | 125 | 24/25 | 20/25 |
| Batch 06, separate fit with similar training images excluded | 80 | 23/25 | 20/25 |

First-place credit is shared across tied winners. For a complete order, all six pairwise comparisons must agree strictly with the measured foreground mIoU order. We average IoU over foreground classes present in either mask.

The last row is a sensitivity check on the **same 25 validation images**. It excludes training images linked to validation by thumbnail similarity. The supplied model uses all 125 training images.

## Limits

- Images in different [batches](../splits/README.md) may share an acquisition session or lamella. The classifier may recognize patterns specific to the original segmentation models or correction process.
- Batch 07 informed earlier comparisons. We have no independent result on the organizers' additional images, new microscopes or unfamiliar segmenters.
- Four automatic predictions violate the input assumption. A high score alone cannot establish that a mask is correct. Inspect the image before accepting a result.

## Loading and reuse

Only load a trusted `model.joblib`. Joblib uses pickle, which can execute code. Follow the [security instructions](../SECURITY.md) and verify the SHA-256 against a trusted copy of the training manifest. We saved the model with Python 3.14.3 and scikit-learn 1.10.0. We also verified its predictions on batch 06 with Python 3.12.12 and the same scikit-learn version.

SegQ uses the [MIT License](../LICENSE). The training data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [attribution and scope](../THIRD_PARTY_NOTICES.md).
