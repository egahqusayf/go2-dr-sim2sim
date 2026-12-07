| metode | n | Isaac Lab: nominal jatuh % | Isaac Lab: nominal err m/s | Isaac Lab: OOD jatuh % | MuJoCo matched: nominal jatuh % | MuJoCo matched: nominal err m/s | MuJoCo matched: OOD jatuh % | MuJoCo menagerie: nominal jatuh % | MuJoCo menagerie: nominal err m/s | MuJoCo menagerie: OOD jatuh % |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 5 | 0.0 ± 0.0 | 0.087 ± 0.007 | 20.7 ± 2.2 | 4.2 ± 4.6 | 0.106 ± 0.007 | 25.5 ± 2.2 | 31.7 ± 15.7 | 0.477 ± 0.050 | 36.8 ± 6.9 |
| none | 3 | 0.0 ± 0.0 | 0.051 ± 0.003 | 30.1 ± 3.7 | 5.6 ± 2.0 | 0.072 ± 0.007 | 36.4 ± 5.1 | 79.2 ± 3.4 | 0.487 ± 0.026 | 72.8 ± 3.7 |
| narrow | 3 | 0.0 ± 0.0 | 0.046 ± 0.001 | 24.3 ± 1.2 | 1.4 ± 2.0 | 0.064 ± 0.006 | 30.1 ± 1.3 | 58.3 ± 14.8 | 0.417 ± 0.010 | 58.5 ± 9.6 |
| medium | 3 | 0.0 ± 0.0 | 0.055 ± 0.002 | 17.2 ± 2.6 | 4.2 ± 0.0 | 0.073 ± 0.002 | 20.6 ± 2.0 | 45.8 ± 12.3 | 0.474 ± 0.033 | 48.6 ± 8.4 |
| wide | 3 | 0.0 ± 0.0 | 0.058 ± 0.004 | 9.2 ± 1.1 | 0.0 ± 0.0 | 0.073 ± 0.002 | 11.6 ± 0.5 | 27.8 ± 10.4 | 0.396 ± 0.016 | 34.1 ± 5.1 |
| wide-nofriction | 3 | 0.0 ± 0.0 | 0.051 ± 0.003 | 13.3 ± 0.7 | 1.4 ± 2.0 | 0.088 ± 0.003 | 24.3 ± 2.5 | 54.2 ± 9.0 | 0.508 ± 0.024 | 48.6 ± 6.7 |
| wide-nolatency | 3 | 1.4 ± 2.0 | 0.059 ± 0.001 | 11.0 ± 1.3 | 1.4 ± 2.0 | 0.075 ± 0.007 | 8.4 ± 0.7 | 9.7 ± 5.2 | 0.284 ± 0.009 | 23.7 ± 5.9 |
| wide-nomass | 3 | 0.0 ± 0.0 | 0.051 ± 0.003 | 14.6 ± 0.7 | 1.4 ± 2.0 | 0.062 ± 0.007 | 16.3 ± 1.5 | 51.4 ± 11.9 | 0.441 ± 0.033 | 52.6 ± 6.2 |
| wide-nomotor | 3 | 0.0 ± 0.0 | 0.059 ± 0.002 | 9.7 ± 2.0 | 2.8 ± 3.9 | 0.069 ± 0.001 | 11.5 ± 2.4 | 38.9 ± 7.1 | 0.404 ± 0.012 | 41.7 ± 2.3 |
| wide-nopush | 3 | 0.0 ± 0.0 | 0.054 ± 0.005 | 11.4 ± 3.0 | 0.0 ± 0.0 | 0.070 ± 0.008 | 12.8 ± 0.6 | 31.9 ± 11.9 | 0.397 ± 0.018 | 38.6 ± 9.2 |

Jatuh = badan atau kepala menyentuh tanah (> 1 N). Nominal = gesekan 0,8, massa 1,0 (24 perintah tetap). OOD = rata-rata 70 sel non-nominal. mean ± std antar seed. Korelasi Pearson jatuh OOD Isaac vs MuJoCo per checkpoint: MuJoCo matched r = 0.96, MuJoCo menagerie r = 0.78.
