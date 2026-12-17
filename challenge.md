# Challenge 1.8 · Segmentation quality without ground truth

SegQ addresses a problem from the [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/). This page summarizes the task in the team's own words. The linked dataset records describe the inputs and their terms.

## Challenge organizers

Michele Darrow, Mark Basham and Angus Kirkland of the Rosalind Franklin Institute proposed the challenge.

## What to provide

Estimate segmentation quality without looking up the correct answer for the image being scored. Rank the supplied alternatives for each volume. Provide quality scores, maps of likely errors or both, and explain which cases or regions an expert should inspect first.

## Organizer clarification

The three datasets represent separate use cases. SegQ focuses on 2D FIB-SEM and also ranks whole 3D volumes.

| Public dataset | Task and available references |
| --- | --- |
| [Cryo-FIB-SEM](https://zenodo.org/records/24786597) | Identify the human-corrected mask among four candidates for each of 169 images. The other three are model predictions. The authors reserved another 169 images for testing. |
| [Cryo-ET](https://zenodo.org/records/24830753) | Rank the eight vesicle masks per tomogram. Five of the 47 volumes have public references. |
| [Placenta sCT](https://zenodo.org/records/24831145) | Rank the ten tissue masks per volume. Two of the 20 volumes have public references. |

The FIB-SEM authors prohibit using the source dataset [Zenodo 21804785](https://zenodo.org/records/21804785) to identify the corrected masks.

## 3D organizer guidance

List the original candidate files in descending quality order for each region of interest. Use a single column headed `file`. SegQ writes [one CSV per region](research/volumes/recapture/README.md), uses basenames and orders ties alphabetically. These packaging choices are SegQ conventions.

## How SegQ evaluates the work

**E1** addresses the four-mask FIB-SEM task. The [supervised ranker](research/four-combined/README.md) learned from 125 public training answers. It needs no key at inference. The [training-free baseline](segq/rank.py) scores anonymous masks using agreement and image edges.

**E2 and E3** are additional SegQ experiments. We remove the corrected mask before computing any features for the three predictions. E2 selects a prediction. E3 prioritizes regions of that prediction for review. We use the withheld mask to measure errors after scoring.

The [3D method](segq/volumes/recapture.py) uses the supplied masks without a fitted model. The seven public references informed development. Results on the remaining volumes and the organizers' independent FIB-SEM set are unknown.
