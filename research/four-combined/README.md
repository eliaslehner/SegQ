# E1 · Rank four FIB-SEM masks

Given one image and four anonymous masks, the [combined ranker](../../segq/four_combined.py) identifies the human correction. It uses estimated foreground mIoU to break ties and order the remaining candidates. See the [model card](../MODEL_CARD.md) for training data, metrics and limitations. For three predictions alone, use [E2 and E3](../../README.md#rank-three-predictions).

Run the commands below from the repository root in an active Python 3.12 environment. Choose a new output directory for each run.

## Score new images

Use a trusted copy of [model.joblib](model.joblib). Follow the [security instructions](../../SECURITY.md) and compare the SHA-256 with a trusted copy of [freeze.json](freeze.json) before loading it. The supplied model requires scikit-learn 1.10.0. You can also train a new model from the public data.

The [reader](../../segq/fibsem.py) takes a folder with `data.csv` and `data.zip`. Use the header `image_id,image,label_A,label_B,label_C,label_D` and one unique ID per image. The other fields are paths inside the ZIP to one 1024 × 1536 grayscale TIFF and four aligned `uint8` label planes. Scoring needs no key.

```sh
python -m pip install -e ".[four]" "scikit-learn==1.10.0"
python -m segq.four_combined_predict --model research/four-combined/model.joblib \
  --data /path/to/new-images --out runs/new-rankings
```

Read `runs/new-rankings/rankings.csv`. Sort each image's candidates by ascending `rank`. Use `--maps` to also save four-mask disagreement maps.

## Reproduce

The first 126 lines of the verified public key contain the header and the 125 training answers from [batches 01–05](../../splits/README.md). Each held-batch fit excludes the entire batch it scores. The evaluator checks the saved rankings before reading validation answers.

```sh
python -m pip install -e ".[four]" "scikit-learn==1.10.0"
python -m segq.download
python -m segq.download --key
mkdir -p runs
head -n 126 data/fibsem/key.csv > runs/train-only.csv
python -m segq.four_combined_run --train-key runs/train-only.csv --out runs/four-combined
python -m segq.four_combined_eval --out runs/four-combined
```

Read the `combined` entries in `runs/four-combined/evaluation/summary.json`. The correction ranked first in **119/125** held-batch cases and **24/25** validation cases. The entire order was correct in **92/125** and **20/25** respectively.

The [training manifest](freeze.json) records the environment and checksums for the model, code and result tables. The public copy omits the private development commit ID. A refit can produce different model bytes even when its rankings match. Per-image results stay in the local run directory.
