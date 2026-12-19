| precision | device | variant | exact | first divergence | warm ms (sum) | cold ms (sum) | peak RSS MiB | final-output cosine (logits) | worst stage |
|---|---|---|---|---|---|---|---|---|---|
| f32 | cpu | forced | 8/8 | - | 789233 | 789233 | 8872 |  |  |
| r4 | cpu | forced | 8/8 | - | 723434 | 723434 | 1551 |  |  |
| r4 | cpu | default | 6/8 | german@7, layout-page@48 | 716791 | 716791 | 1551 | 0.965312 | german prefill_final_norm(row) 0.092622 |
| v6_dec4e4 | cpu | forced | 8/8 | - | 701833 | 701833 | 1818 |  |  |
| v6_dec4e4 | cpu | default | 5/8 | table@59, german@7, layout-page@180 | 704774 | 704774 | 1818 | 0.954968 | german prefill_final_norm(row) 0.110689 |
| v6_r4 | cpu | forced | 8/8 | - | 697957 | 697957 | 1860 |  |  |
| v6_r4 | cpu | default | 5/8 | table@59, german@7, layout-page@180 | 705228 | 705228 | 1860 | 0.984778 | german prefill_final_norm(row) 0.110808 |
| v8_dec4e4 | cpu | forced | 8/8 | - | 849309 | 849309 | 2108 |  |  |
| v8_dec4e4 | cpu | default | 6/8 | german@7, layout-page@180 | 840763 | 840763 | 2108 | 0.967124 | german prefill_final_norm(row) 0.282751 |
| v8_r4 | cpu | forced | 8/8 | - | 834397 | 834397 | 2151 |  |  |
| v8_r4 | cpu | default | 6/8 | german@7, layout-page@180 | 847791 | 847791 | 2151 | 0.985339 | german prefill_final_norm(row) 0.285596 |
