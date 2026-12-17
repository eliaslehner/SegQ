# Contributing to SegQ

Contributions, bug reports and independent evaluations on new microscopy datasets are welcome. By submitting a contribution, you confirm that you have the right to contribute it under the [MIT license](LICENSE). Identify third-party material, its source and its terms.

## Local setup

Use an isolated Python environment from the repository root. See the [package metadata](pyproject.toml) for optional dependencies.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[four,volumes]"
```

## Reproducible evaluations

- Keep source images, masks, answer keys, search logs and local outputs out of Git. Use synthetic fixtures for tests.
- Preserve the [batch split](splits/README.md). Keep a full image and every derivative in one partition.
- For E1, fit the supervised model only on training answers. Freeze predictions before accessing evaluation labels.
- For E2 and E3, remove the corrected mask before computing any features for the three predictions.
- Report the dataset, split, task, number of cases and handling of ties alongside any metrics. Generate new results in a fresh directory when scoring code changes.
