# Licenses and attribution

## SegQ

The [MIT License](LICENSE) covers the SegQ team's original software and documentation. For the fitted model and ranking tables, the grant covers only the team's own contributions. Retain the copyright and permission notice when distributing copies or substantial portions of the software.

The source datasets, third-party libraries and cited publications retain their own terms. Download the datasets separately. This distribution excludes raw microscopy files, dataset archives and the FIB-SEM answer key.

## Microscopy data

### Cryo-FIB-SEM

Casper Berger and Michele Darrow (2026). [Machine Learning for Microscopy Hackathon 3 dataset: Evaluating performance of machine-learning based cryo-FIB lamella segmentation](https://doi.org/10.5281/zenodo.24786597). Zenodo. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

We grouped the public image identifiers into [batches](splits/fibsem.csv), computed features from images and masks, and used 125 public answers to train the [E1 ranker](research/MODEL_CARD.md). The [training manifest](research/four-combined/freeze.json) records the inputs and checksums. SegQ reports aggregate measurements from the public data.

The [README figure](docs/assets/review.jpg), [social preview](docs/assets/social-preview.png), [project summary](submission/SegQ-Summary.pdf) and [video pitch](submission/SegQ-Pitch.mp4) show examples adapted from Berger and Darrow's images and masks under CC BY 4.0. We cropped the images, adjusted contrast and added color overlays, review tiles and annotations. The soundtrack uses excerpts from our team's TU Wien presentation. The [English captions](submission/SegQ-Pitch.en.srt) follow the edited audio.

When sharing material covered by CC BY 4.0, credit the creators, link to the source and license, and indicate any changes. The authors also specify a [challenge rule](challenge.md) prohibiting use of Zenodo 21804785 to identify the corrected masks.

### Cryo-ET

Calina Glynn, Rebecca Csondor, Jake Smith, Avery Pennington, Michael Grange, Matthew Case, Ana Katsini and Dolapo Adebo (2025). [Test segmentations of Synaptic Vesicles from Cryo-ET Images of Mouse Hippocampal Tissue](https://doi.org/10.5281/zenodo.24830753). Zenodo. [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The record links to [Glynn et al. (2025)](https://doi.org/10.1016/j.crmeth.2025.101080).

We ranked the eight candidate filenames for each of [47 volumes](research/volumes/recapture/cryo/submission/) by estimated foreground overlap.

### Placenta synchrotron CT

Dolapo Adebo, Sam Kersley, Avery Pennington and Michele Darrow (2026). [Syncrotron-CT crops of Human Placental Tissue Segmentation Dataset](https://doi.org/10.5281/zenodo.24831145). Zenodo. [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The record is part of [S-BIAD4303](https://doi.org/10.6019/S-BIAD4303).

We ranked the ten candidate filenames for each of [20 volumes](research/volumes/recapture/placenta/submission/) by estimated foreground overlap.

## Software and references

The [package metadata](pyproject.toml) lists the dependencies installed separately for each workflow. Check the licenses and notices shipped with the versions you redistribute, including bundled codecs and numerical libraries. The `volumes` and `all` extras install [connected-components-3d](https://github.com/seung-lab/connected-components-3d). Version 4.1.1 declares LGPL-3.0-or-later and includes `COPYING` and `COPYING.LESSER`.

The [challenge summary](challenge.md) credits the organizers. The [Valency MCP note](research/valency.md) links to the papers that informed our choices. The [citation file](CITATION.cff) records the SegQ authors and the dataset titles and creators as listed on Zenodo.
