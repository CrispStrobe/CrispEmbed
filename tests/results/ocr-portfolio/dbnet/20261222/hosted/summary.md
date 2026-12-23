# Hosted DET-01 capture

Written by `hosted_summary.py`. *Found* and *strict* are defined in `evaluate.py`. *Rejected* means a
dropped component covers at least half the word. *Other* words were cut up by kept boxes or have no candidate.

## Map parity: native against the original checkpoint

| Page | Limit | Input | Max abs | Cosine | Pixels crossing 0.3 |
|---|---|---|---|---|---|
| Form | 1 | same_input | 0.00076 | 0.99999994 | 0 |
| Form | 1 | mmocr_input | 0.00076 | 0.99999994 | 0 |
| Form | 2 | same_input | 0.00089 | 0.99999997 | 2 |
| Form | 2 | mmocr_input | 0.50970 | 0.97847512 | 1657 |
| Form | none | same_input | 0.00079 | 0.99999998 | 5 |
| Form | none | mmocr_input | 0.52338 | 0.97736717 | 2333 |
| Receipt | 1 | same_input | 0.00129 | 0.99999996 | 7 |
| Receipt | 1 | mmocr_input | 0.00129 | 0.99999996 | 7 |
| Receipt | 2 | same_input | 0.00136 | 0.99999997 | 12 |
| Receipt | 2 | mmocr_input | 0.49318 | 0.99397082 | 4651 |
| Receipt | none | same_input | 0.00136 | 0.99999997 | 12 |
| Receipt | none | mmocr_input | 0.49318 | 0.99397082 | 4651 |

## Words per arm

| Page | Limit | Arm | Boxes | Found | Strict | Lost: rejected | Lost: other | Fragments | Order inversions / pairs |
|---|---|---|---|---|---|---|---|---|---|
| Form | 1 | native | 1 | 2 | 0 | 28 | 6 | 0 | 0 / 0 |
| Form | 1 | score_0.3 | 21 | 27 | 0 | 3 | 6 | 0 | 84 / 344 |
| Form | 1 | no_dilation | 17 | 21 | 3 | 7 | 8 | 0 | 42 / 206 |
| Form | 1 | score_undilated | 21 | 27 | 0 | 3 | 6 | 0 | 84 / 344 |
| Form | 1 | no_dilation_score_0.3 | 23 | 28 | 6 | 0 | 8 | 1 | 84 / 371 |
| Form | 1 | mmocr_post | 22 | 27 | 7 | 0 | 9 | 1 | 75 / 344 |
| Form | 1 | original_map+native | 1 | 2 | 0 | 28 | 6 | 0 | 0 / 0 |
| Form | 1 | original_map+mmocr_post | 22 | 27 | 7 | 0 | 9 | 1 | 75 / 344 |
| Form | 2 | native | 26 | 27 | 4 | 6 | 3 | 0 | 84 / 350 |
| Form | 2 | score_0.3 | 31 | 33 | 5 | 0 | 3 | 0 | 117 / 526 |
| Form | 2 | no_dilation | 31 | 33 | 21 | 0 | 3 | 0 | 117 / 526 |
| Form | 2 | score_undilated | 31 | 33 | 5 | 0 | 3 | 0 | 117 / 526 |
| Form | 2 | no_dilation_score_0.3 | 32 | 33 | 21 | 0 | 3 | 0 | 117 / 526 |
| Form | 2 | mmocr_post | 32 | 31 | 23 | 0 | 5 | 2 | 99 / 463 |
| Form | 2 | original_map+native | 22 | 22 | 4 | 11 | 3 | 0 | 63 / 231 |
| Form | 2 | original_map+mmocr_post | 31 | 32 | 23 | 0 | 4 | 1 | 108 / 494 |
| Form | none | native | 28 | 29 | 9 | 4 | 3 | 0 | 93 / 405 |
| Form | none | score_0.3 | 31 | 33 | 10 | 0 | 3 | 0 | 117 / 526 |
| Form | none | no_dilation | 32 | 33 | 24 | 0 | 3 | 0 | 117 / 527 |
| Form | none | score_undilated | 31 | 33 | 10 | 0 | 3 | 0 | 117 / 526 |
| Form | none | no_dilation_score_0.3 | 32 | 33 | 24 | 0 | 3 | 0 | 117 / 527 |
| Form | none | mmocr_post | 32 | 33 | 27 | 0 | 3 | 0 | 117 / 527 |
| Form | none | original_map+native | 28 | 29 | 6 | 4 | 3 | 0 | 93 / 405 |
| Form | none | original_map+mmocr_post | 33 | 33 | 24 | 0 | 3 | 0 | 117 / 527 |
| Receipt | 1 | native | 31 | 27 | 10 | 33 | 10 | 4 | 0 / 351 |
| Receipt | 1 | score_0.3 | 65 | 47 | 24 | 8 | 15 | 18 | 0 / 1081 |
| Receipt | 1 | no_dilation | 59 | 36 | 35 | 12 | 22 | 23 | 0 / 630 |
| Receipt | 1 | score_undilated | 65 | 48 | 23 | 7 | 15 | 18 | 3 / 1127 |
| Receipt | 1 | no_dilation_score_0.3 | 80 | 44 | 44 | 0 | 26 | 37 | 1 / 945 |
| Receipt | 1 | mmocr_post | 78 | 42 | 45 | 0 | 28 | 37 | 0 / 860 |
| Receipt | 1 | original_map+native | 31 | 27 | 10 | 33 | 10 | 4 | 0 / 351 |
| Receipt | 1 | original_map+mmocr_post | 78 | 42 | 45 | 0 | 28 | 37 | 0 / 860 |
| Receipt | 2 | native | 46 | 39 | 32 | 23 | 8 | 7 | 0 / 741 |
| Receipt | 2 | score_0.3 | 70 | 54 | 47 | 2 | 14 | 16 | 0 / 1431 |
| Receipt | 2 | no_dilation | 58 | 43 | 45 | 12 | 15 | 15 | 0 / 903 |
| Receipt | 2 | score_undilated | 68 | 54 | 47 | 4 | 12 | 14 | 0 / 1431 |
| Receipt | 2 | no_dilation_score_0.3 | 76 | 46 | 55 | 0 | 24 | 30 | 1 / 1035 |
| Receipt | 2 | mmocr_post | 75 | 46 | 53 | 0 | 24 | 29 | 5 / 1035 |
| Receipt | 2 | original_map+native | 43 | 40 | 31 | 26 | 4 | 3 | 0 / 780 |
| Receipt | 2 | original_map+mmocr_post | 79 | 46 | 54 | 0 | 24 | 33 | 0 / 1035 |
| Receipt | none | native | 46 | 39 | 32 | 23 | 8 | 7 | 0 / 741 |
| Receipt | none | score_0.3 | 70 | 54 | 47 | 2 | 14 | 16 | 0 / 1431 |
| Receipt | none | no_dilation | 58 | 43 | 45 | 12 | 15 | 15 | 0 / 903 |
| Receipt | none | score_undilated | 68 | 54 | 47 | 4 | 12 | 14 | 0 / 1431 |
| Receipt | none | no_dilation_score_0.3 | 76 | 46 | 55 | 0 | 24 | 30 | 1 / 1035 |
| Receipt | none | mmocr_post | 75 | 46 | 53 | 0 | 24 | 29 | 5 / 1035 |
| Receipt | none | original_map+native | 43 | 40 | 31 | 26 | 4 | 3 | 0 / 780 |
| Receipt | none | original_map+mmocr_post | 79 | 46 | 54 | 0 | 24 | 33 | 0 / 1035 |

## Recognizer on raw-page crops, case-folded characters

| Page | Limit | Arm | Crops | Missed | Edits | Page loss |
|---|---|---|---|---|---|---|
| Form | - | gold | 36 | 0 | 54 | 54 / 212 |
| Form | 1 | native | 1 | 202 | 1 | 203 / 212 |
| Form | 2 | native | 26 | 56 | 58 | 114 / 212 |
| Form | none | native | 28 | 38 | 59 | 97 / 212 |
| Form | none | original_map+mmocr_post | 32 | 14 | 37 | 51 / 212 |
| Receipt | - | gold | 70 | 0 | 2 | 2 / 338 |
| Receipt | 1 | native | 27 | 184 | 2 | 186 / 338 |
| Receipt | 2 | native | 39 | 100 | 2 | 102 / 338 |
| Receipt | none | native | 39 | 100 | 2 | 102 / 338 |
| Receipt | none | original_map+mmocr_post | 46 | 98 | 8 | 106 / 338 |
