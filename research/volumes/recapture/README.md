# 3D rankings by volume

[47 cryo-ET rankings](cryo/submission/) · [20 placenta sCT rankings](placenta/submission/) · [Ranking code](../../../segq/volumes/recapture.py)

For each volume, SegQ estimates foreground overlap from the patterns of agreement among the supplied masks. The [capture–recapture method](../../../segq/volumes/recapture.py) needs no training or checkpoint. It ranks the original files from best to worst in a single `file` column. Shared errors can mislead this estimate.

| Public development set | Volumes ranked | Highest-Dice mask first | Mean foreground Dice of first choice |
| --- | ---: | ---: | ---: |
| [Cryo-ET](https://zenodo.org/records/24830753) | 47 | 3 of 5 | 0.8838 |
| [Placenta sCT](https://zenodo.org/records/24831145) | 20 | 2 of 2 | 0.9239 |

Only seven volumes have public reference masks. All seven informed development. The other 60 rankings have no public accuracy measurement. The best mask for foreground overlap may differ from the best one for boundary accuracy.

## Reproduce

Run from the repository root with about 30 GB free for both datasets. Use a fresh output directory. Set `D=placenta` to repeat for the second dataset. The staging command downloads the public archive and checks its digest. Scoring reads the staged images and predictions.

```sh
python -m pip install -e ".[volumes]"
mkdir -p runs
D=cryo
OUT=$(mktemp -d runs/volumes-XXXXXXXX)
python -m segq.volumes.run stage "$D"
python -m segq.volumes.run rank "$D" --run "$OUT/base"
python -m segq.volumes.run verify --run "$OUT/base"
python -m segq.volumes.recapture_run rank --run "$OUT/base" --out "$OUT/ranked"
python -m segq.volumes.recapture_run verify "$OUT/ranked"
diff -r "research/volumes/recapture/$D/submission" "$OUT/ranked/submission"
```

After freezing the ranks, evaluate the volumes with published references. The evaluator reads the input manifest and reference scores from the same report directory.

```sh
python -m segq.volumes.report --run "$OUT/base" --out "$OUT/report"
python -m segq.volumes.evaluate --run "$OUT/base"
cp -R "$OUT/base/evaluation" "$OUT/report/evaluation"
python -m segq.volumes.recapture_eval --bundle "$OUT/ranked" \
  --baseline "$OUT/report" --out "$OUT/metrics"
```

Read the `recapture` row of `$OUT/metrics/native.csv`. The repository contains the final rankings. The commands generate the intermediate counts and evaluation tables locally.
