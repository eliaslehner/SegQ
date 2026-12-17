# FIB-SEM batch split

The [split manifest](fibsem.csv) follows the order of [Zenodo 24786597](https://zenodo.org/records/24786597). Run `python -m segq.split` after downloading the data to check it. Every candidate and crop of an image stays in the same partition.

| Batches | Images | Role |
| --- | ---: | --- |
| 01–05 | 125 | Training and five held-batch checks for the supervised E1 ranker |
| 06 | 25 | Public validation for E1, E2 and E3 |
| 07 | 19 | Used in earlier comparisons and excluded from the final E1 fit |

The first ten development images fall in the training partition. The public metadata does not establish independence across lamellae or acquisition sessions. The organizers' 169 additional images are outside this split.
