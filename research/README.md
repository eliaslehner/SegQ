# SegQ methods and results

[Challenge and data](../challenge.md) · [2D split](../splits/README.md) · [Model card](MODEL_CARD.md) · [Valency MCP](valency.md)

| Task | Inputs at scoring time | Public development results |
| --- | --- | --- |
| [E1 · Identify the corrected mask](four-combined/README.md) | Image and four masks, including one correction | The supervised model ranked the correction first in 119 of 125 held-batch cases and 24 of 25 validation cases. |
| [E2 · Choose a prediction](../README.md#rank-three-predictions) | Image and three predictions | Agreement and image edges earned 17.5 of 25 best-choice credits by foreground Dice on batch 06. Tied first choices share credit. |
| [E3 · Prioritize review](../segq/spatial_disagreement.py) | The same three predictions and E2 selection | At 9.90% of image area on batch 06, directed disagreement covered 84.35% of wrong pixels on average with fractional tile ties and 84.41% with the exported tile order. |
| [3D · Rank masks per volume](volumes/recapture/README.md) | All original predictions for a volume | Capture–recapture ranked the highest-Dice mask first on 3 of 5 cryo-ET and 2 of 2 placenta sCT volumes with public references. |

The E1 fit used public training labels. A [training-free four-mask baseline](../segq/rank.py) is also available.

The [E2 and E3 evaluator](../segq/spatial_evaluation.py) excludes the correction before [scoring](../segq/scoring.py). The [prediction command](../segq/spatial_predict.py) takes only the image and three predictions.

E2, E3 and the 3D rankings require no training. The public development results do not establish performance on independent acquisitions.
