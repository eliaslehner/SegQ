# Security policy

## Safe model loading and deserialization

The [2D model](research/four-combined/model.joblib) uses joblib and pickle. [Loading a pickle can execute arbitrary code](https://scikit-learn.org/stable/model_persistence.html). Only use a trusted source. Check the SHA-256 against a trusted copy of the [manifest](research/four-combined/freeze.json) before passing a file to `--model`. A digest check detects a modified file. Its value depends on how you obtained the expected digest.

```sh
shasum -a 256 research/four-combined/model.joblib
# 34a67074fcc669447a0ec3fd72e386ad1e9dce71249a697a09b7690137f38b05
```

Use scikit-learn 1.10.0 for the supplied fit. You can also [train your own model](research/four-combined/README.md#reproduce) from the public FIB-SEM record. The training-free methods need no serialized model.

## Data

The downloaders compare the public files with the MD5 checksums published by Zenodo. Keep datasets, answer keys, masks and individual evaluation records outside Git.

## Reporting a vulnerability

Please contact the maintainers privately about suspected vulnerabilities. If private reporting is available, use the repository's **Security** tab. Exclude credentials and microscopy data from public issues.
