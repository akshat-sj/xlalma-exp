# Main results: mean score by (method × pair-type)

Cell = average over all directions of that pair-type. Δ rows are vs pivot baseline for that pair-type.


## COMET22

| method | same_group | cross_group | all |
| --- | --- | --- | --- |
| pivot | 86.99 | 82.11 | 84.55 |
| single_src | 71.71 | 55.38 | 63.54 |
| single_tgt | 84.25 | 69.43 | 76.84 |
| composed_linear | 84.25 |   -   | 84.25 |
| composed_ties | 84.25 |   -   | 84.25 |
|  |   |   |   |  |
| Δ single_src-pivot | -15.28 | -26.73 |   -   |
| Δ single_tgt-pivot | -2.74 | -12.68 |   -   |
| Δ composed_linear-pivot | -2.74 |   -   |   -   |
| Δ composed_ties-pivot | -2.74 |   -   |   -   |

## BLEU

| method | same_group | cross_group | all |
| --- | --- | --- | --- |
| pivot | 23.57 | 11.79 | 17.68 |
| single_src | 11.96 |  0.17 |  6.07 |
| single_tgt | 21.45 |  7.24 | 14.34 |
| composed_linear | 21.45 |   -   | 21.45 |
| composed_ties | 21.45 |   -   | 21.45 |
|  |   |   |   |  |
| Δ single_src-pivot | -11.61 | -11.62 |   -   |
| Δ single_tgt-pivot | -2.12 | -4.55 |   -   |
| Δ composed_linear-pivot | -2.12 |   -   |   -   |
| Δ composed_ties-pivot | -2.12 |   -   |   -   |