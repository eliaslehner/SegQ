# How Valency MCP changed SegQ's review queue

We used Valency Research MCP to find papers on two decisions for [FIB-SEM](https://zenodo.org/records/24786597). We searched with `semantic_search_papers`, followed related work with `find_similar_papers` and traced citations with `get_citing_papers`. We sent search terms and public paper identifiers. The measurements below come from SegQ.

## 15 December 2026 · Should brightness influence review?

[Audelan and Delingette](https://doi.org/10.1016/j.media.2020.101895) model local intensity and spatial smoothness. We tested a simpler cue that flags pixels whose brightness is closer to another class. On the first ten development images we held the selected prediction and review budget fixed. Averaging this cue with disagreement reduced mean coverage of errors shared by all three predictions from **82.55% to 12.52%**. We dropped the brightness cue.

## 16 December 2026 · Which tiles should an expert open first?

[Plaza's work on focused proofreading](https://arxiv.org/abs/1409.1199) and [CEREALS](https://arxiv.org/abs/1810.09726) led us to compare queues at a fixed review cost. We used area as a proxy for effort. Both queues received the same selected mask and 38 of 384 tiles per image. Each tile covers 64 × 64 pixels.

Ordinary disagreement counts votes outside the most common label. [Directed disagreement](../segq/spatial_disagreement.py) counts how many peers disagree with the selected prediction. On the 25 validation images in batch 06, directed disagreement covered **84.35%** of wrong pixels on average, compared with **83.56%** for ordinary disagreement. It won on 15 images, tied on two and lost on eight. We chose it for whole-tile review.

We removed the corrected mask before scoring the three predictions in both experiments. We averaged across tied selections within each image, shared the remaining budget across equally ranked tiles, then averaged across images. We did not measure review time or corrections made by experts.
