
# N-MNIST

## N-MNIST: Main comparison

Frozen network 1 (training seed 1200): 94.5 % correct on validation, 94.8 % on unseen clips. 30 searches per method, 620 tries each.

| Method | Energy saved % | Energy saved with input layer % | Accuracy lost (points) | Runs losing over 1 point | Average saving during search % | Tries to goal (median) | Never reached |
|---|---:|---:|---:|---:|---:|---:|---:|
| AFDC | 12.0 ± 0.4 | 1.3 ± 0.0 | 0.40 ± 0.10 | 0/30 | 11.4 ± 0.4 | 96 | 0/30 |
| DE | 10.1 ± 1.6 | 1.1 ± 0.2 | 0.28 ± 0.10 | 0/30 | 8.6 ± 1.3 | 1240 | 16/30 |
| PSO | 11.6 ± 0.7 | 1.3 ± 0.1 | 0.40 ± 0.11 | 0/30 | 10.1 ± 0.6 | 286 | 0/30 |
| BO | 11.0 ± 0.7 | 1.2 ± 0.1 | 0.31 ± 0.11 | 0/30 | 10.2 ± 0.6 | 296 | 7/30 |
| SG threshold | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0/30 | 0.0 ± 0.0 | 1240 | 30/30 |
| Thresholds only | 10.7 ± 0.2 | 1.2 ± 0.0 | 0.31 ± 0.12 | 0/30 | 10.6 ± 0.2 | 1240 | 16/30 |
| Threshold and leak not paired | 11.9 ± 0.6 | 1.3 ± 0.1 | 0.41 ± 0.12 | 0/30 | 11.4 ± 0.5 | 92 | 2/30 |
| Penalty instead of Deb's rules | 11.7 ± 0.5 | 1.3 ± 0.1 | 0.35 ± 0.12 | 0/30 | 11.3 ± 0.4 | 80 | 1/30 |
| No foresight (first version) | 11.7 ± 0.6 | 1.3 ± 0.1 | 0.41 ± 0.10 | 0/30 | 10.5 ± 0.5 | 274 | 2/30 |
| No evolution (random children) | 12.1 ± 0.3 | 1.3 ± 0.0 | 0.40 ± 0.10 | 0/30 | 11.4 ± 0.3 | 81 | 0/30 |
| PSO + our foresight | 11.5 ± 0.4 | 1.2 ± 0.0 | 0.41 ± 0.14 | 0/30 | 11.0 ± 0.4 | 136 | 4/30 |
| CMA-ES | 11.9 ± 0.6 | 1.3 ± 0.1 | 0.41 ± 0.10 | 0/30 | 10.3 ± 0.6 | 232 | 3/30 |
| NSGA-II | 8.6 ± 1.1 | 0.9 ± 0.1 | 0.20 ± 0.18 | 0/30 | 7.0 ± 1.6 | 1240 | 30/30 |
| One factor for all thresholds | 8.0 ± 0.0 | 0.9 ± 0.0 | 0.08 ± 0.00 | 0/30 | 8.1 ± 0.0 | 1240 | 30/30 |
| Threshold balancing | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0/30 | 0.0 ± 0.0 | 1240 | 30/30 |

Mean ± sample SD on unseen clips. Goal: within one point of standard PSO's final validation saving with the same seed; a run that never gets there is charged 1240 tries.
One factor for all thresholds and Threshold balancing make no random choice: one search stands for every seed.

| Method | Saving on validation after 100 / 200 / 620 tries % | Floor held | All limits held | Worst accuracy loss | Seconds per search |
|---|---:|---:|---:|---:|---:|
| AFDC | 10.9 / 11.6 / 12.2 | 30/30 | 0/30 | 0.60 | 40 |
| DE | 7.0 / 8.8 / 10.2 | 30/30 | 0/30 | 0.43 | 15 |
| PSO | 9.2 / 10.3 / 11.8 | 30/30 | 0/30 | 0.61 | 16 |
| BO | 9.6 / 10.6 / 11.2 | 30/30 | 0/30 | 0.55 | 23 |
| SG threshold | 0.0 / 0.0 / 0.0 | 30/30 | 0/30 | 0.00 | 87 |
| Thresholds only | 10.6 / 10.8 / 10.9 | 30/30 | 0/30 | 0.52 | 40 |
| Threshold and leak not paired | 11.1 / 11.6 / 12.1 | 30/30 | 0/30 | 0.62 | 39 |
| Penalty instead of Deb's rules | 11.1 / 11.6 / 11.8 | 30/30 | 0/30 | 0.59 | 51 |
| No foresight (first version) | 9.3 / 10.2 / 11.9 | 30/30 | 0/30 | 0.64 | 15 |
| No evolution (random children) | 11.1 / 11.6 / 12.3 | 30/30 | 0/30 | 0.57 | 48 |
| PSO + our foresight | 10.8 / 11.2 / 11.7 | 30/30 | 0/30 | 0.69 | 34 |
| CMA-ES | 8.7 / 10.2 / 12.1 | 30/30 | 0/30 | 0.65 | 21 |
| NSGA-II | 5.5 / 7.1 / 8.7 | 30/30 | 0/30 | 0.59 | 21 |
| One factor for all thresholds | 8.2 / 8.2 / 8.2 | 30/30 | 0/30 | 0.08 | 1 |
| Threshold balancing | 0.0 / 0.0 / 0.0 | 30/30 | 0/30 | 0.00 | 1 |

| Method | Mean fitness | Standard deviation | Best fitness | Gap to best known % | Against AFDC % | Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|
| AFDC | 87.76 | 0.43 | 87.12 | 1.40 | reference | reference |
| DE | 89.77 | 1.66 | 87.70 | 3.72 | +2.29 | 0.0000 |
| PSO | 88.19 | 0.69 | 87.20 | 1.89 | +0.49 | 0.0085 |
| BO | 88.83 | 0.67 | 87.77 | 2.62 | +1.21 | 0.0000 |
| SG threshold | 100.00 | 0.00 | 100.00 | 15.53 | +13.94 | 0.0000 |
| Thresholds only | 89.07 | 0.20 | 88.31 | 2.91 | +1.49 | 0.0000 |
| Threshold and leak not paired | 87.89 | 0.57 | 87.16 | 1.54 | +0.14 | 0.6882 |
| Penalty instead of Deb's rules | 88.15 | 0.48 | 86.95 | 1.84 | +0.44 | 0.0037 |
| No foresight (first version) | 88.13 | 0.62 | 86.87 | 1.82 | +0.41 | 0.0790 |
| No evolution (random children) | 87.71 | 0.26 | 87.29 | 1.34 | -0.06 | 0.6882 |
| PSO + our foresight | 88.31 | 0.44 | 87.23 | 2.02 | +0.62 | 0.0003 |
| CMA-ES | 87.95 | 0.63 | 86.55 | 1.61 | +0.21 | 0.1682 |
| NSGA-II | 91.30 | 1.11 | 89.77 | 5.49 | +4.03 | 0.0000 |
| One factor for all thresholds | 91.82 | 0.00 | 91.82 | 6.08 | +4.62 | 0.0000 |
| Threshold balancing | 100.00 | 0.00 | 100.00 | 15.53 | +13.94 | 0.0000 |

Fitness: energy left on validation in % of the start, counting only tries that keep the accuracy floor and the firing band; lower is better. Best known: the best answer of any run. + is worse than AFDC. p: paired two-sided test over search seeds, Holm-corrected.
Seconds per search are for orientation only: several searches ran at once.

AFDC against each method: wins/ties/losses, Holm-corrected p, effect size (rank-biserial, 0 to 1). The tests cover the luck of the search on this one network. They say nothing about other networks.

| Method | Tries to goal | Saving on validation | Saving on unseen clips | Accuracy lost on unseen clips |
|---|---:|---:|---:|---:|
| *Standard methods* | | | | |
| DE | 30/0/0, p=0.000, r=1.00 | 29/0/1, p=0.000, r=1.00 | 29/0/1, p=0.000, r=1.00 | 6/0/24, p=0.000, r=0.81 |
| PSO | 25/0/5, p=0.001, r=0.73 | 20/0/10, p=0.008, r=0.55 | 21/0/9, p=0.010, r=0.54 | 14/0/16, p=0.869, r=0.04 |
| BO | 26/0/4, p=0.000, r=0.91 | 28/0/2, p=0.000, r=0.94 | 28/0/2, p=0.000, r=0.94 | 7/1/22, p=0.012, r=0.59 |
| SG threshold | 30/0/0, p=0.000, r=1.00 | 30/0/0, p=0.000, r=1.00 | 30/0/0, p=0.000, r=1.00 | 0/0/30, p=0.000, r=1.00 |
| *AFDC with one part taken out* | | | | |
| Thresholds only | 26/0/4, p=0.000, r=0.86 | 30/0/0, p=0.000, r=1.00 | 30/0/0, p=0.000, r=1.00 | 9/0/21, p=0.040, r=0.56 |
| Threshold and leak not paired | 14/0/16, p=0.918, r=0.02 | 16/0/14, p=0.688, r=0.20 | 16/0/14, p=0.667, r=0.20 | 17/2/11, p=0.750, r=0.25 |
| Penalty instead of Deb's rules | 8/4/18, p=0.572, r=0.30 | 24/0/6, p=0.004, r=0.69 | 24/0/6, p=0.003, r=0.70 | 12/0/18, p=0.543, r=0.31 |
| No foresight (first version) | 26/0/4, p=0.002, r=0.74 | 20/0/10, p=0.079, r=0.47 | 20/0/10, p=0.108, r=0.44 | 16/0/14, p=1.000, r=0.07 |
| No evolution (random children) | 12/0/18, p=0.572, r=0.25 | 16/0/14, p=0.688, r=0.10 | 15/0/15, p=0.667, r=0.10 | 18/1/11, p=1.000, r=0.08 |
| *A standard method with our foresight* | | | | |
| PSO + our foresight | 19/0/11, p=0.048, r=0.42 | 25/0/5, p=0.000, r=0.76 | 25/0/5, p=0.000, r=0.76 | 16/2/12, p=0.649, r=0.10 |
| *Standard methods added later* | | | | |
| CMA-ES | 26/0/4, p=0.000, r=0.83 | 18/0/12, p=0.168, r=0.29 | 18/0/12, p=0.241, r=0.25 | 17/2/11, p=0.838, r=0.05 |
| NSGA-II | 30/0/0, p=0.000, r=1.00 | 30/0/0, p=0.000, r=1.00 | 30/0/0, p=0.000, r=1.00 | 5/0/25, p=0.000, r=0.84 |
| One factor for all thresholds | 30/0/0, p=0.000, r=1.00 | 30/0/0, p=0.000, r=1.00 | 30/0/0, p=0.000, r=1.00 | 0/0/30, p=0.000, r=1.00 |
| Threshold balancing | 30/0/0, p=0.000, r=1.00 | 30/0/0, p=0.000, r=1.00 | 30/0/0, p=0.000, r=1.00 | 0/0/30, p=0.000, r=1.00 |

## N-MNIST: Network 2

Frozen network 2 (training seed 1201): 95.0 % correct on validation, 95.3 % on unseen clips. 10 searches per method, 620 tries each.

| Method | Energy saved % | Energy saved with input layer % | Accuracy lost (points) | Runs losing over 1 point | Average saving during search % | Tries to goal (median) | Never reached |
|---|---:|---:|---:|---:|---:|---:|---:|
| AFDC | 26.4 ± 0.2 | 2.7 ± 0.0 | 0.86 ± 0.14 | 1/10 | 25.3 ± 0.3 | 72 | 0/10 |
| DE | 25.5 ± 0.5 | 2.6 ± 0.0 | 0.78 ± 0.11 | 0/10 | 21.8 ± 1.3 | 378 | 0/10 |
| PSO | 25.6 ± 0.4 | 2.6 ± 0.0 | 0.75 ± 0.10 | 0/10 | 23.6 ± 0.6 | 291 | 0/10 |
| BO | 25.8 ± 0.4 | 2.6 ± 0.0 | 0.81 ± 0.16 | 2/10 | 24.0 ± 0.6 | 222 | 0/10 |
| CMA-ES | 26.2 ± 0.4 | 2.6 ± 0.0 | 0.85 ± 0.17 | 1/10 | 24.1 ± 0.3 | 254 | 0/10 |
| NSGA-II | 22.0 ± 1.5 | 2.2 ± 0.2 | 0.58 ± 0.23 | 1/10 | 18.8 ± 2.6 | 1240 | 10/10 |
| One factor for all thresholds | 20.7 ± 0.0 | 2.1 ± 0.0 | 0.34 ± 0.00 | 0/10 | 20.6 ± 0.0 | 1240 | 10/10 |
| Threshold balancing | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0/10 | 0.0 ± 0.0 | 1240 | 10/10 |

Mean ± sample SD on unseen clips. Goal: within one point of standard PSO's final validation saving with the same seed; a run that never gets there is charged 1240 tries.
One factor for all thresholds and Threshold balancing make no random choice: one search stands for every seed.

AFDC against each method: wins/ties/losses, Holm-corrected p, effect size (rank-biserial, 0 to 1). The tests cover the luck of the search on this one network. They say nothing about other networks.

| Method | Tries to goal | Saving on validation | Saving on unseen clips | Accuracy lost on unseen clips |
|---|---:|---:|---:|---:|
| *Standard methods* | | | | |
| DE | 10/0/0, p=0.018, r=1.00 | 10/0/0, p=0.018, r=1.00 | 10/0/0, p=0.018, r=1.00 | 4/1/5, p=0.573, r=0.42 |
| PSO | 10/0/0, p=0.018, r=1.00 | 10/0/0, p=0.018, r=1.00 | 10/0/0, p=0.018, r=1.00 | 1/0/9, p=0.097, r=0.78 |
| BO | 10/0/0, p=0.018, r=1.00 | 9/0/1, p=0.018, r=0.96 | 9/0/1, p=0.018, r=0.96 | 3/0/7, p=0.573, r=0.38 |
| *Standard methods added later* | | | | |
| CMA-ES | 9/0/1, p=0.024, r=0.96 | 7/0/3, p=0.126, r=0.56 | 7/0/3, p=0.262, r=0.42 | 5/0/5, p=1.000, r=0.02 |
| NSGA-II | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 2/0/8, p=0.038, r=0.85 |
| One factor for all thresholds | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.023, r=1.00 |
| Threshold balancing | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.023, r=1.00 |

## N-MNIST: Network 3

Frozen network 3 (training seed 2202): 94.7 % correct on validation, 94.9 % on unseen clips. 10 searches per method, 620 tries each.

| Method | Energy saved % | Energy saved with input layer % | Accuracy lost (points) | Runs losing over 1 point | Average saving during search % | Tries to goal (median) | Never reached |
|---|---:|---:|---:|---:|---:|---:|---:|
| AFDC | 23.5 ± 0.9 | 2.3 ± 0.1 | 0.59 ± 0.09 | 0/10 | 22.7 ± 0.9 | 165 | 3/10 |
| DE | 22.6 ± 1.2 | 2.2 ± 0.1 | 0.45 ± 0.11 | 0/10 | 19.7 ± 0.9 | 1240 | 6/10 |
| PSO | 23.6 ± 0.7 | 2.4 ± 0.1 | 0.65 ± 0.14 | 0/10 | 21.4 ± 0.7 | 344 | 0/10 |
| BO | 23.6 ± 0.8 | 2.3 ± 0.1 | 0.49 ± 0.11 | 0/10 | 22.1 ± 0.6 | 282 | 2/10 |
| CMA-ES | 23.7 ± 1.4 | 2.4 ± 0.1 | 0.61 ± 0.15 | 0/10 | 21.8 ± 1.2 | 209 | 1/10 |
| NSGA-II | 18.9 ± 1.5 | 1.9 ± 0.1 | 0.38 ± 0.17 | 0/10 | 15.2 ± 2.8 | 1240 | 10/10 |
| One factor for all thresholds | 16.3 ± 0.0 | 1.6 ± 0.0 | 0.24 ± 0.00 | 0/10 | 16.4 ± 0.0 | 1240 | 10/10 |
| Threshold balancing | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0/10 | 0.0 ± 0.0 | 1240 | 10/10 |

Mean ± sample SD on unseen clips. Goal: within one point of standard PSO's final validation saving with the same seed; a run that never gets there is charged 1240 tries.
One factor for all thresholds and Threshold balancing make no random choice: one search stands for every seed.

AFDC against each method: wins/ties/losses, Holm-corrected p, effect size (rank-biserial, 0 to 1). The tests cover the luck of the search on this one network. They say nothing about other networks.

| Method | Tries to goal | Saving on validation | Saving on unseen clips | Accuracy lost on unseen clips |
|---|---:|---:|---:|---:|
| *Standard methods* | | | | |
| DE | 7/2/1, p=0.176, r=0.78 | 8/0/2, p=0.124, r=0.75 | 8/0/2, p=0.200, r=0.67 | 1/1/8, p=0.073, r=0.87 |
| PSO | 7/0/3, p=1.000, r=0.02 | 4/0/6, p=1.000, r=0.13 | 4/0/6, p=1.000, r=0.09 | 6/0/4, p=0.284, r=0.40 |
| BO | 4/2/4, p=1.000, r=0.22 | 7/0/3, p=1.000, r=0.13 | 7/0/3, p=1.000, r=0.13 | 2/0/8, p=0.106, r=0.71 |
| *Standard methods added later* | | | | |
| CMA-ES | 6/0/4, p=0.919, r=0.05 | 4/0/6, p=0.760, r=0.13 | 3/0/7, p=0.610, r=0.20 | 5/1/4, p=0.767, r=0.13 |
| NSGA-II | 7/3/0, p=0.089, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 2/0/8, p=0.029, r=0.89 |
| One factor for all thresholds | 7/3/0, p=0.089, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.024, r=1.00 |
| Threshold balancing | 7/3/0, p=0.089, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.024, r=1.00 |

## All networks: energy saved % / points of accuracy lost / median tries to goal

| Method | Network 1 | Network 2 | Network 3 |
|---|---:|---:|---:|
| AFDC | 12.0 / 0.40 / 96 | 26.4 / 0.86 / 72 | 23.5 / 0.59 / 165 |
| DE | 10.1 / 0.28 / 1240 | 25.5 / 0.78 / 378 | 22.6 / 0.45 / 1240 |
| PSO | 11.6 / 0.40 / 286 | 25.6 / 0.75 / 291 | 23.6 / 0.65 / 344 |
| BO | 11.0 / 0.31 / 296 | 25.8 / 0.81 / 222 | 23.6 / 0.49 / 282 |
| CMA-ES | 11.9 / 0.41 / 232 | 26.2 / 0.85 / 254 | 23.7 / 0.61 / 209 |
| NSGA-II | 8.6 / 0.20 / 1240 | 22.0 / 0.58 / 1240 | 18.9 / 0.38 / 1240 |
| One factor for all thresholds | 8.0 / 0.08 / 1240 | 20.7 / 0.34 / 1240 | 16.3 / 0.24 / 1240 |
| Threshold balancing | 0.0 / 0.00 / 1240 | 0.0 / 0.00 / 1240 | 0.0 / 0.00 / 1240 |

## N-MNIST: other limits (network 1, searches 0 to 9)

| Limits | Method | Energy saved % | Accuracy lost (points) | Runs over the accuracy limit | Saving on validation % | Tries to goal (median) | Energy budget met |
|---|---|---:|---:|---:|---:|---:|---:|
| Main comparison | AFDC | 12.0 ± 0.5 | 0.44 ± 0.09 | 0/10 | 12.2 ± 0.5 | 77 | 0/10 |
| Main comparison | DE | 9.5 ± 2.5 | 0.26 ± 0.11 | 0/10 | 9.6 ± 2.5 | 475 | 0/10 |
| Main comparison | PSO | 11.3 ± 0.6 | 0.38 ± 0.14 | 0/10 | 11.5 ± 0.6 | 366 | 0/10 |
| Main comparison | BO | 11.0 ± 0.7 | 0.31 ± 0.12 | 0/10 | 11.1 ± 0.7 | 276 | 0/10 |
| Accuracy limit 0.5 points | AFDC | 8.7 ± 0.5 | 0.04 ± 0.06 | 0/10 | 8.8 ± 0.5 | 137 | 0/10 |
| Accuracy limit 0.5 points | DE | 5.1 ± 1.1 | 0.02 ± 0.15 | 0/10 | 5.2 ± 1.1 | 1240 | 0/10 |
| Accuracy limit 0.5 points | PSO | 8.5 ± 0.5 | 0.07 ± 0.06 | 0/10 | 8.6 ± 0.6 | 272 | 0/10 |
| Accuracy limit 0.5 points | BO | 7.4 ± 1.4 | 0.16 ± 0.19 | 0/10 | 7.5 ± 1.4 | 910 | 0/10 |
| Accuracy limit 2 points | AFDC | 16.0 ± 0.2 | 0.98 ± 0.15 | 0/10 | 16.2 ± 0.2 | 43 | 0/10 |
| Accuracy limit 2 points | DE | 15.4 ± 0.2 | 0.81 ± 0.10 | 0/10 | 15.6 ± 0.2 | 235 | 0/10 |
| Accuracy limit 2 points | PSO | 14.7 ± 1.6 | 0.93 ± 0.15 | 0/10 | 14.9 ± 1.6 | 235 | 0/10 |
| Accuracy limit 2 points | BO | 15.1 ± 0.5 | 0.88 ± 0.12 | 0/10 | 15.3 ± 0.5 | 155 | 0/10 |
| Energy budget 0.6 | AFDC | 12.0 ± 0.5 | 0.44 ± 0.09 | 0/10 | 12.2 ± 0.5 | 104 | 0/10 |
| Energy budget 0.6 | DE | 9.9 ± 0.7 | 0.20 ± 0.13 | 0/10 | 10.0 ± 0.7 | 1240 | 0/10 |
| Energy budget 0.6 | PSO | 11.8 ± 0.7 | 0.39 ± 0.11 | 0/10 | 12.0 ± 0.7 | 279 | 0/10 |
| Energy budget 0.6 | BO | 11.1 ± 0.5 | 0.29 ± 0.10 | 0/10 | 11.2 ± 0.5 | 307 | 0/10 |
| Energy budget 0.9 | AFDC | 12.0 ± 0.5 | 0.44 ± 0.09 | 0/10 | 12.2 ± 0.5 | 56 | 10/10 |
| Energy budget 0.9 | DE | 11.2 ± 0.2 | 0.28 ± 0.08 | 0/10 | 11.4 ± 0.2 | 242 | 10/10 |
| Energy budget 0.9 | PSO | 11.0 ± 0.8 | 0.39 ± 0.06 | 0/10 | 11.1 ± 0.8 | 188 | 9/10 |
| Energy budget 0.9 | BO | 11.5 ± 0.8 | 0.30 ± 0.11 | 0/10 | 11.6 ± 0.8 | 174 | 9/10 |
| No firing-rate check | AFDC | 11.9 ± 0.5 | 0.42 ± 0.08 | 0/10 | 12.1 ± 0.5 | 52 | 0/10 |

Main comparison: accuracy limit 1 point, energy budget 0.75 of the start. The goal is set by PSO, under the same limits where it ran.
AFDC does not use the energy budget, so its rows for other budgets are the searches of the main comparison.
Without the firing-rate check, 0 of 10 returned answers have a layer outside 2-35 %.

# SHD

## SHD: Main comparison

Frozen network 1 (training seed 1200): 58.6 % correct on validation, 77.4 % on unseen clips. 15 searches per method, 620 tries each.

| Method | Energy saved % | Energy saved with input layer % | Accuracy lost (points) | Runs losing over 1 point | Average saving during search % | Tries to goal (median) | Never reached |
|---|---:|---:|---:|---:|---:|---:|---:|
| AFDC | 21.0 ± 0.3 | 12.2 ± 0.2 | 8.23 ± 1.05 | 15/15 | 19.9 ± 0.3 | 59 | 0/15 |
| DE | 18.0 ± 4.5 | 10.5 ± 2.6 | 4.89 ± 3.22 | 13/15 | 12.8 ± 3.7 | 1240 | 8/15 |
| PSO | 20.0 ± 0.6 | 11.6 ± 0.4 | 6.28 ± 2.56 | 14/15 | 15.9 ± 1.5 | 336 | 0/15 |
| BO | 19.2 ± 0.4 | 11.2 ± 0.2 | 6.78 ± 1.25 | 15/15 | 17.2 ± 0.7 | 529 | 5/15 |
| SG threshold | 9.7 ± 0.0 | 5.7 ± 0.0 | -1.01 ± 0.14 | 0/15 | 6.9 ± 0.0 | 1240 | 15/15 |
| Thresholds only | 19.5 ± 0.1 | 11.3 ± 0.1 | 5.26 ± 1.06 | 15/15 | 18.6 ± 0.2 | 311 | 4/15 |
| Threshold and leak not paired | 21.1 ± 0.4 | 12.3 ± 0.2 | 8.21 ± 1.45 | 15/15 | 20.0 ± 0.4 | 45 | 0/15 |
| Penalty instead of Deb's rules | 21.0 ± 0.4 | 12.2 ± 0.2 | 8.53 ± 1.37 | 15/15 | 20.1 ± 0.4 | 41 | 0/15 |
| No foresight (first version) | 20.0 ± 0.7 | 11.7 ± 0.4 | 6.06 ± 2.53 | 15/15 | 16.8 ± 1.2 | 349 | 2/15 |
| No evolution (random children) | 20.6 ± 0.2 | 12.0 ± 0.1 | 8.10 ± 1.21 | 15/15 | 19.6 ± 0.2 | 45 | 0/15 |
| PSO + our foresight | 21.0 ± 0.3 | 12.3 ± 0.2 | 7.92 ± 0.69 | 15/15 | 19.7 ± 0.3 | 79 | 0/15 |
| CMA-ES | 20.0 ± 0.4 | 11.6 ± 0.2 | 7.25 ± 2.10 | 15/15 | 15.8 ± 1.4 | 451 | 0/15 |
| NSGA-II | 13.1 ± 1.3 | 7.6 ± 0.7 | -0.78 ± 1.54 | 2/15 | 8.3 ± 1.4 | 1240 | 15/15 |
| One factor for all thresholds | 11.5 ± 0.0 | 6.7 ± 0.0 | -2.23 ± 0.00 | 0/15 | 11.4 ± 0.0 | 1240 | 15/15 |
| Threshold balancing | 6.1 ± 0.0 | 3.6 ± 0.0 | -1.47 ± 0.00 | 0/15 | 6.0 ± 0.0 | 1240 | 15/15 |

Mean ± sample SD on unseen clips. Goal: within one point of standard PSO's final validation saving with the same seed; a run that never gets there is charged 1240 tries.
One factor for all thresholds and Threshold balancing make no random choice: one search stands for every seed.

| Method | Saving on validation after 100 / 200 / 620 tries % | Floor held | All limits held | Worst accuracy loss | Seconds per search |
|---|---:|---:|---:|---:|---:|
| AFDC | 20.1 / 20.5 / 20.9 | 15/15 | 15/15 | 10.27 | 62 |
| DE | 7.5 / 11.5 / 17.9 | 15/15 | 5/15 | 10.65 | 56 |
| PSO | 11.4 / 16.3 / 19.9 | 15/15 | 9/15 | 8.97 | 56 |
| BO | 15.9 / 17.9 / 19.2 | 15/15 | 0/15 | 9.18 | 64 |
| SG threshold | 3.7 / 6.2 / 9.7 | 15/15 | 0/15 | -0.76 | 90 |
| Thresholds only | 18.9 / 19.1 / 19.3 | 15/15 | 0/15 | 7.93 | 62 |
| Threshold and leak not paired | 20.1 / 20.7 / 21.0 | 15/15 | 15/15 | 11.63 | 61 |
| Penalty instead of Deb's rules | 20.4 / 20.8 / 20.9 | 15/15 | 15/15 | 10.54 | 62 |
| No foresight (first version) | 13.4 / 16.8 / 19.9 | 15/15 | 10/15 | 10.98 | 44 |
| No evolution (random children) | 19.7 / 20.2 / 20.5 | 15/15 | 15/15 | 10.60 | 65 |
| PSO + our foresight | 19.4 / 20.4 / 21.0 | 15/15 | 15/15 | 9.24 | 59 |
| CMA-ES | 11.1 / 16.0 / 19.9 | 15/15 | 6/15 | 10.65 | 56 |
| NSGA-II | 4.7 / 6.8 / 13.0 | 15/15 | 0/15 | 1.63 | 55 |
| One factor for all thresholds | 11.5 / 11.5 / 11.5 | 15/15 | 0/15 | -2.23 | 3 |
| Threshold balancing | 6.1 / 6.1 / 6.1 | 15/15 | 0/15 | -1.47 | 3 |

| Method | Mean fitness | Standard deviation | Best fitness | Gap to best known % | Against AFDC % | Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|
| AFDC | 79.06 | 0.30 | 78.55 | 0.84 | reference | reference |
| DE | 82.13 | 4.49 | 79.78 | 4.75 | +3.88 | 0.0029 |
| PSO | 80.10 | 0.66 | 79.50 | 2.17 | +1.32 | 0.0029 |
| BO | 80.83 | 0.39 | 80.21 | 3.10 | +2.24 | 0.0029 |
| SG threshold | 90.35 | 0.04 | 90.25 | 15.23 | +14.28 | 0.0029 |
| Thresholds only | 80.68 | 0.11 | 80.48 | 2.90 | +2.05 | 0.0036 |
| Threshold and leak not paired | 78.98 | 0.38 | 78.50 | 0.73 | -0.10 | 0.6405 |
| Penalty instead of Deb's rules | 79.06 | 0.41 | 78.40 | 0.84 | +0.00 | 0.7120 |
| No foresight (first version) | 80.11 | 0.69 | 79.14 | 2.18 | +1.34 | 0.0036 |
| No evolution (random children) | 79.47 | 0.19 | 79.08 | 1.36 | +0.52 | 0.0086 |
| PSO + our foresight | 79.04 | 0.33 | 78.51 | 0.82 | -0.02 | 0.9773 |
| CMA-ES | 80.12 | 0.43 | 79.33 | 2.20 | +1.35 | 0.0029 |
| NSGA-II | 87.03 | 1.32 | 84.51 | 11.00 | +10.08 | 0.0029 |
| One factor for all thresholds | 88.50 | 0.00 | 88.50 | 12.88 | +11.94 | 0.0029 |
| Threshold balancing | 93.90 | 0.00 | 93.90 | 19.77 | +18.77 | 0.0029 |

Fitness: energy left on validation in % of the start, counting only tries that keep the accuracy floor and the firing band; lower is better. Best known: the best answer of any run. + is worse than AFDC. p: paired two-sided test over search seeds, Holm-corrected.
Seconds per search are for orientation only: several searches ran at once.

AFDC against each method: wins/ties/losses, Holm-corrected p, effect size (rank-biserial, 0 to 1). The tests cover the luck of the search on this one network. They say nothing about other networks.

| Method | Tries to goal | Saving on validation | Saving on unseen clips | Accuracy lost on unseen clips |
|---|---:|---:|---:|---:|
| *Standard methods* | | | | |
| DE | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 2/0/13, p=0.015, r=0.83 |
| PSO | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 3/0/12, p=0.015, r=0.83 |
| BO | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 3/0/12, p=0.015, r=0.73 |
| SG threshold | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 0/0/15, p=0.003, r=1.00 |
| *AFDC with one part taken out* | | | | |
| Thresholds only | 14/0/1, p=0.004, r=0.97 | 15/0/0, p=0.004, r=1.00 | 15/0/0, p=0.004, r=1.00 | 1/0/14, p=0.004, r=0.98 |
| Threshold and leak not paired | 5/0/10, p=0.757, r=0.27 | 4/0/11, p=0.641, r=0.30 | 5/0/10, p=0.757, r=0.27 | 6/0/9, p=1.000, r=0.23 |
| Penalty instead of Deb's rules | 2/4/9, p=0.087, r=0.76 | 7/0/8, p=0.712, r=0.12 | 7/0/8, p=0.798, r=0.08 | 8/0/7, p=1.000, r=0.23 |
| No foresight (first version) | 15/0/0, p=0.004, r=1.00 | 15/0/0, p=0.004, r=1.00 | 15/0/0, p=0.004, r=1.00 | 2/0/13, p=0.046, r=0.75 |
| No evolution (random children) | 7/0/8, p=0.842, r=0.07 | 13/0/2, p=0.009, r=0.88 | 13/0/2, p=0.006, r=0.92 | 8/0/7, p=1.000, r=0.07 |
| *A standard method with our foresight* | | | | |
| PSO + our foresight | 11/1/3, p=0.038, r=0.64 | 7/0/8, p=0.977, r=0.02 | 7/0/8, p=0.977, r=0.02 | 7/0/8, p=0.293, r=0.32 |
| *Standard methods added later* | | | | |
| CMA-ES | 15/0/0, p=0.003, r=1.00 | 14/0/1, p=0.003, r=0.98 | 14/0/1, p=0.003, r=0.98 | 4/0/11, p=0.083, r=0.52 |
| NSGA-II | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 0/0/15, p=0.003, r=1.00 |
| One factor for all thresholds | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 0/0/15, p=0.003, r=1.00 |
| Threshold balancing | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 0/0/15, p=0.003, r=1.00 |

## SHD: Network 2

Frozen network 2 (training seed 1201): 61.7 % correct on validation, 79.1 % on unseen clips. 10 searches per method, 620 tries each.

| Method | Energy saved % | Energy saved with input layer % | Accuracy lost (points) | Runs losing over 1 point | Average saving during search % | Tries to goal (median) | Never reached |
|---|---:|---:|---:|---:|---:|---:|---:|
| AFDC | 14.1 ± 0.3 | 8.2 ± 0.2 | 1.51 ± 1.14 | 7/10 | 13.0 ± 0.5 | 50 | 0/10 |
| DE | 11.5 ± 2.9 | 6.7 ± 1.7 | 0.91 ± 1.35 | 4/10 | 8.0 ± 2.2 | 534 | 4/10 |
| PSO | 12.7 ± 0.9 | 7.4 ± 0.5 | 0.48 ± 1.58 | 3/10 | 9.5 ± 0.8 | 286 | 0/10 |
| BO | 11.9 ± 0.5 | 6.9 ± 0.3 | -0.18 ± 1.16 | 2/10 | 10.5 ± 0.3 | 362 | 4/10 |
| CMA-ES | 12.6 ± 1.2 | 7.4 ± 0.7 | 0.17 ± 1.77 | 2/10 | 8.7 ± 1.3 | 393 | 3/10 |
| NSGA-II | 8.0 ± 1.5 | 4.7 ± 0.9 | 0.17 ± 1.32 | 2/10 | 5.3 ± 1.4 | 1240 | 10/10 |
| One factor for all thresholds | 6.5 ± 0.0 | 3.8 ± 0.0 | -2.72 ± 0.00 | 0/10 | 6.3 ± 0.0 | 1240 | 10/10 |
| Threshold balancing | 4.1 ± 0.0 | 2.4 ± 0.0 | -1.41 ± 0.00 | 0/10 | 3.9 ± 0.0 | 1240 | 10/10 |

Mean ± sample SD on unseen clips. Goal: within one point of standard PSO's final validation saving with the same seed; a run that never gets there is charged 1240 tries.
One factor for all thresholds and Threshold balancing make no random choice: one search stands for every seed.

AFDC against each method: wins/ties/losses, Holm-corrected p, effect size (rank-biserial, 0 to 1). The tests cover the luck of the search on this one network. They say nothing about other networks.

| Method | Tries to goal | Saving on validation | Saving on unseen clips | Accuracy lost on unseen clips |
|---|---:|---:|---:|---:|
| *Standard methods* | | | | |
| DE | 10/0/0, p=0.018, r=1.00 | 10/0/0, p=0.018, r=1.00 | 10/0/0, p=0.018, r=1.00 | 4/0/6, p=0.370, r=0.36 |
| PSO | 10/0/0, p=0.018, r=1.00 | 9/0/1, p=0.018, r=0.96 | 9/0/1, p=0.018, r=0.96 | 2/0/8, p=0.370, r=0.49 |
| BO | 10/0/0, p=0.018, r=1.00 | 10/0/0, p=0.018, r=1.00 | 10/0/0, p=0.018, r=1.00 | 1/0/9, p=0.024, r=0.96 |
| *Standard methods added later* | | | | |
| CMA-ES | 10/0/0, p=0.024, r=1.00 | 9/0/1, p=0.024, r=0.93 | 9/0/1, p=0.024, r=0.93 | 2/0/8, p=0.038, r=0.82 |
| NSGA-II | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 1/0/9, p=0.038, r=0.85 |
| One factor for all thresholds | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.024, r=1.00 |
| Threshold balancing | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.024, r=1.00 |

## SHD: Network 3

Frozen network 3 (training seed 1202): 59.8 % correct on validation, 80.9 % on unseen clips. 10 searches per method, 620 tries each.

| Method | Energy saved % | Energy saved with input layer % | Accuracy lost (points) | Runs losing over 1 point | Average saving during search % | Tries to goal (median) | Never reached |
|---|---:|---:|---:|---:|---:|---:|---:|
| AFDC | 16.3 ± 1.0 | 9.5 ± 0.6 | -0.07 ± 0.89 | 0/10 | 15.1 ± 0.8 | 40 | 0/10 |
| DE | 13.1 ± 3.5 | 7.6 ± 2.1 | -0.71 ± 1.33 | 1/10 | 9.9 ± 2.9 | 470 | 3/10 |
| PSO | 14.7 ± 0.7 | 8.6 ± 0.4 | -0.67 ± 0.87 | 0/10 | 11.4 ± 0.7 | 326 | 0/10 |
| BO | 14.5 ± 0.6 | 8.5 ± 0.3 | -0.67 ± 1.30 | 1/10 | 12.9 ± 0.6 | 230 | 1/10 |
| CMA-ES | 15.2 ± 0.5 | 8.9 ± 0.3 | -0.85 ± 1.18 | 0/10 | 11.1 ± 1.4 | 334 | 1/10 |
| NSGA-II | 11.6 ± 1.9 | 6.8 ± 1.1 | 0.40 ± 2.19 | 4/10 | 8.6 ± 2.0 | 1240 | 9/10 |
| One factor for all thresholds | 11.1 ± 0.0 | 6.5 ± 0.0 | -1.90 ± 0.00 | 0/10 | 11.0 ± 0.0 | 1240 | 10/10 |
| Threshold balancing | 9.4 ± 0.0 | 5.5 ± 0.0 | -2.28 ± 0.00 | 0/10 | 9.2 ± 0.0 | 1240 | 10/10 |

Mean ± sample SD on unseen clips. Goal: within one point of standard PSO's final validation saving with the same seed; a run that never gets there is charged 1240 tries.
One factor for all thresholds and Threshold balancing make no random choice: one search stands for every seed.

AFDC against each method: wins/ties/losses, Holm-corrected p, effect size (rank-biserial, 0 to 1). The tests cover the luck of the search on this one network. They say nothing about other networks.

| Method | Tries to goal | Saving on validation | Saving on unseen clips | Accuracy lost on unseen clips |
|---|---:|---:|---:|---:|
| *Standard methods* | | | | |
| DE | 9/0/1, p=0.018, r=0.93 | 9/0/1, p=0.024, r=0.96 | 9/0/1, p=0.024, r=0.96 | 2/0/8, p=0.555, r=0.45 |
| PSO | 9/0/1, p=0.018, r=0.96 | 9/0/1, p=0.024, r=0.96 | 9/0/1, p=0.024, r=0.96 | 2/0/8, p=0.555, r=0.49 |
| BO | 10/0/0, p=0.018, r=1.00 | 9/0/1, p=0.024, r=0.96 | 9/0/1, p=0.024, r=0.96 | 3/0/7, p=0.555, r=0.42 |
| *Standard methods added later* | | | | |
| CMA-ES | 9/0/1, p=0.024, r=0.96 | 9/0/1, p=0.025, r=0.82 | 9/0/1, p=0.041, r=0.75 | 2/0/8, p=0.616, r=0.38 |
| NSGA-II | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 6/0/4, p=0.616, r=0.24 |
| One factor for all thresholds | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.024, r=1.00 |
| Threshold balancing | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.024, r=1.00 |

## All networks: energy saved % / points of accuracy lost / median tries to goal

| Method | Network 1 | Network 2 | Network 3 |
|---|---:|---:|---:|
| AFDC | 21.0 / 8.23 / 59 | 14.1 / 1.51 / 50 | 16.3 / -0.07 / 40 |
| DE | 18.0 / 4.89 / 1240 | 11.5 / 0.91 / 534 | 13.1 / -0.71 / 470 |
| PSO | 20.0 / 6.28 / 336 | 12.7 / 0.48 / 286 | 14.7 / -0.67 / 326 |
| BO | 19.2 / 6.78 / 529 | 11.9 / -0.18 / 362 | 14.5 / -0.67 / 230 |
| CMA-ES | 20.0 / 7.25 / 451 | 12.6 / 0.17 / 393 | 15.2 / -0.85 / 334 |
| NSGA-II | 13.1 / -0.78 / 1240 | 8.0 / 0.17 / 1240 | 11.6 / 0.40 / 1240 |
| One factor for all thresholds | 11.5 / -2.23 / 1240 | 6.5 / -2.72 / 1240 | 11.1 / -1.90 / 1240 |
| Threshold balancing | 6.1 / -1.47 / 1240 | 4.1 / -1.41 / 1240 | 9.4 / -2.28 / 1240 |

## SHD: other limits (network 1, searches 0 to 9)

| Limits | Method | Energy saved % | Accuracy lost (points) | Runs over the accuracy limit | Saving on validation % | Tries to goal (median) | Energy budget met |
|---|---|---:|---:|---:|---:|---:|---:|
| Main comparison | AFDC | 21.1 ± 0.3 | 8.02 ± 0.95 | 10/10 | 21.0 ± 0.3 | 62 | 10/10 |
| Main comparison | DE | 19.6 ± 0.6 | 6.17 ± 2.27 | 10/10 | 19.6 ± 0.6 | 560 | 3/10 |
| Main comparison | PSO | 20.0 ± 0.7 | 6.45 ± 2.46 | 9/10 | 19.9 ± 0.8 | 330 | 7/10 |
| Main comparison | BO | 19.3 ± 0.4 | 6.85 ± 1.37 | 10/10 | 19.2 ± 0.4 | 520 | 0/10 |
| No firing-rate check | AFDC | 21.1 ± 0.3 | 8.02 ± 0.95 | 10/10 | 21.0 ± 0.3 | 62 | 10/10 |

Main comparison: accuracy limit 1 point, energy budget 0.8 of the start. The goal is set by PSO, under the same limits where it ran.
Without the firing-rate check, 0 of 10 returned answers have a layer outside 2-35 %.

# DVS128 Gesture

## DVS128 Gesture: Main comparison

Frozen network 1 (training seed 1200): 75.9 % correct on validation, 79.5 % on unseen clips. 15 searches per method, 620 tries each.

| Method | Energy saved % | Energy saved with input layer % | Accuracy lost (points) | Runs losing over 1 point | Average saving during search % | Tries to goal (median) | Never reached |
|---|---:|---:|---:|---:|---:|---:|---:|
| AFDC | 47.1 ± 2.9 | 42.2 ± 2.6 | 6.09 ± 1.58 | 15/15 | 46.9 ± 3.0 | 78 | 0/15 |
| DE | 34.7 ± 5.0 | 31.1 ± 4.5 | 4.10 ± 1.66 | 15/15 | 28.9 ± 4.4 | 539 | 7/15 |
| PSO | 36.1 ± 6.7 | 32.3 ± 6.0 | 3.52 ± 1.59 | 14/15 | 31.3 ± 7.2 | 505 | 0/15 |
| BO | 45.9 ± 1.9 | 41.1 ± 1.7 | 4.63 ± 1.18 | 15/15 | 42.8 ± 3.5 | 179 | 0/15 |
| SG threshold | 4.0 ± 0.2 | 3.6 ± 0.1 | -0.76 ± 0.51 | 0/15 | 3.5 ± 0.1 | 1240 | 15/15 |
| Thresholds only | 26.6 ± 1.6 | 23.9 ± 1.4 | 2.62 ± 1.14 | 14/15 | 26.1 ± 1.3 | 1240 | 14/15 |
| Threshold and leak not paired | 47.8 ± 1.6 | 42.9 ± 1.4 | 5.37 ± 1.71 | 15/15 | 48.4 ± 1.5 | 61 | 0/15 |
| Penalty instead of Deb's rules | 47.5 ± 2.2 | 42.6 ± 2.0 | 5.39 ± 2.38 | 14/15 | 47.4 ± 2.4 | 82 | 0/15 |
| No foresight (first version) | 35.4 ± 6.9 | 31.7 ± 6.2 | 3.19 ± 2.22 | 12/15 | 32.1 ± 6.6 | 1240 | 9/15 |
| No evolution (random children) | 48.2 ± 0.8 | 43.2 ± 0.8 | 5.42 ± 1.82 | 15/15 | 49.1 ± 1.1 | 64 | 0/15 |
| PSO + our foresight | 44.8 ± 2.8 | 40.1 ± 2.5 | 4.31 ± 1.28 | 15/15 | 44.0 ± 2.3 | 108 | 1/15 |
| CMA-ES | 38.4 ± 6.0 | 34.4 ± 5.4 | 3.91 ± 1.36 | 15/15 | 34.5 ± 5.9 | 364 | 5/15 |
| NSGA-II | 23.1 ± 8.6 | 20.7 ± 7.7 | 1.41 ± 1.71 | 10/15 | 16.8 ± 10.0 | 1240 | 13/15 |
| One factor for all thresholds | 12.9 ± 0.0 | 11.6 ± 0.0 | 0.69 ± 0.00 | 0/15 | 13.4 ± 0.0 | 1240 | 15/15 |
| Threshold balancing | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0/15 | 0.0 ± 0.0 | 1240 | 15/15 |

Mean ± sample SD on unseen clips. Goal: within one point of standard PSO's final validation saving with the same seed; a run that never gets there is charged 1240 tries.
One factor for all thresholds and Threshold balancing make no random choice: one search stands for every seed.

| Method | Saving on validation after 100 / 200 / 620 tries % | Floor held | All limits held | Worst accuracy loss | Seconds per search |
|---|---:|---:|---:|---:|---:|
| AFDC | 42.4 / 49.5 / 52.3 | 15/15 | 15/15 | 9.03 | 254 |
| DE | 15.1 / 25.7 / 39.2 | 15/15 | 15/15 | 7.99 | 249 |
| PSO | 23.7 / 31.7 / 40.1 | 15/15 | 15/15 | 5.90 | 248 |
| BO | 31.6 / 42.7 / 51.2 | 15/15 | 15/15 | 6.25 | 259 |
| SG threshold | 2.8 / 3.7 / 4.2 | 15/15 | 0/15 | 0.35 | 595 |
| Thresholds only | 25.2 / 26.6 / 27.9 | 15/15 | 15/15 | 4.86 | 251 |
| Threshold and leak not paired | 46.5 / 51.0 / 53.1 | 15/15 | 15/15 | 9.38 | 252 |
| Penalty instead of Deb's rules | 41.8 / 50.4 / 52.7 | 15/15 | 15/15 | 10.07 | 253 |
| No foresight (first version) | 24.9 / 31.1 / 39.8 | 15/15 | 15/15 | 6.94 | 250 |
| No evolution (random children) | 47.4 / 52.0 / 53.4 | 15/15 | 15/15 | 9.38 | 249 |
| PSO + our foresight | 37.6 / 45.9 / 50.0 | 15/15 | 15/15 | 7.99 | 248 |
| CMA-ES | 25.4 / 34.3 / 43.0 | 15/15 | 15/15 | 5.90 | 251 |
| NSGA-II | 8.8 / 14.5 / 24.9 | 15/15 | 9/15 | 4.51 | 249 |
| One factor for all thresholds | 13.6 / 13.6 / 13.6 | 15/15 | 0/15 | 0.69 | 13 |
| Threshold balancing | 0.0 / 0.0 / 0.0 | 15/15 | 0/15 | 0.00 | 17 |

| Method | Mean fitness | Standard deviation | Best fitness | Gap to best known % | Against AFDC % | Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|
| AFDC | 47.66 | 2.80 | 45.36 | 6.23 | reference | reference |
| DE | 60.81 | 6.05 | 53.21 | 35.52 | +27.58 | 0.0029 |
| PSO | 59.90 | 8.11 | 49.32 | 33.50 | +25.67 | 0.0029 |
| BO | 48.82 | 1.93 | 46.84 | 8.82 | +2.44 | 0.1323 |
| SG threshold | 95.81 | 0.17 | 95.38 | 113.54 | +101.03 | 0.0029 |
| Thresholds only | 72.13 | 1.64 | 69.26 | 60.76 | +51.33 | 0.0036 |
| Threshold and leak not paired | 46.94 | 1.51 | 45.12 | 4.62 | -1.51 | 0.4441 |
| Penalty instead of Deb's rules | 47.30 | 2.13 | 44.87 | 5.41 | -0.76 | 0.9321 |
| No foresight (first version) | 60.23 | 8.15 | 49.49 | 34.23 | +26.36 | 0.0036 |
| No evolution (random children) | 46.57 | 0.84 | 45.23 | 3.80 | -2.28 | 0.3969 |
| PSO + our foresight | 49.96 | 2.84 | 46.87 | 11.35 | +4.82 | 0.0249 |
| CMA-ES | 56.98 | 7.12 | 47.93 | 27.01 | +19.56 | 0.0029 |
| NSGA-II | 75.07 | 9.99 | 49.81 | 67.31 | +57.50 | 0.0029 |
| One factor for all thresholds | 86.42 | 0.00 | 86.42 | 92.61 | +81.32 | 0.0029 |
| Threshold balancing | 100.00 | 0.00 | 100.00 | 122.88 | +109.81 | 0.0029 |

Fitness: energy left on validation in % of the start, counting only tries that keep the accuracy floor and the firing band; lower is better. Best known: the best answer of any run. + is worse than AFDC. p: paired two-sided test over search seeds, Holm-corrected.
Seconds per search are for orientation only: several searches ran at once.

AFDC against each method: wins/ties/losses, Holm-corrected p, effect size (rank-biserial, 0 to 1). The tests cover the luck of the search on this one network. They say nothing about other networks.

| Method | Tries to goal | Saving on validation | Saving on unseen clips | Accuracy lost on unseen clips |
|---|---:|---:|---:|---:|
| *Standard methods* | | | | |
| DE | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 4/0/11, p=0.019, r=0.77 |
| PSO | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 1/0/14, p=0.004, r=0.95 |
| BO | 11/0/4, p=0.021, r=0.68 | 11/0/4, p=0.132, r=0.45 | 11/0/4, p=0.132, r=0.45 | 4/1/10, p=0.019, r=0.77 |
| SG threshold | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 0/0/15, p=0.003, r=1.00 |
| *AFDC with one part taken out* | | | | |
| Thresholds only | 15/0/0, p=0.004, r=1.00 | 15/0/0, p=0.004, r=1.00 | 15/0/0, p=0.004, r=1.00 | 0/1/14, p=0.005, r=1.00 |
| Threshold and leak not paired | 5/0/10, p=0.166, r=0.52 | 4/0/11, p=0.444, r=0.37 | 4/0/11, p=0.546, r=0.38 | 5/2/8, p=0.982, r=0.29 |
| Penalty instead of Deb's rules | 6/2/7, p=0.780, r=0.10 | 7/0/8, p=0.932, r=0.03 | 7/0/8, p=1.000, r=0.00 | 8/0/7, p=0.982, r=0.23 |
| No foresight (first version) | 14/0/1, p=0.004, r=0.98 | 14/0/1, p=0.004, r=0.98 | 14/0/1, p=0.004, r=0.98 | 3/0/12, p=0.015, r=0.86 |
| No evolution (random children) | 4/0/11, p=0.047, r=0.72 | 5/0/10, p=0.397, r=0.45 | 6/0/9, p=0.546, r=0.40 | 4/2/9, p=0.982, r=0.32 |
| *A standard method with our foresight* | | | | |
| PSO + our foresight | 11/0/4, p=0.057, r=0.57 | 12/0/3, p=0.025, r=0.67 | 13/0/2, p=0.018, r=0.70 | 3/0/12, p=0.013, r=0.73 |
| *Standard methods added later* | | | | |
| CMA-ES | 15/0/0, p=0.003, r=1.00 | 14/0/1, p=0.003, r=0.95 | 14/0/1, p=0.003, r=0.95 | 2/0/13, p=0.003, r=0.90 |
| NSGA-II | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 0/1/14, p=0.003, r=1.00 |
| One factor for all thresholds | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 0/0/15, p=0.003, r=1.00 |
| Threshold balancing | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 0/0/15, p=0.003, r=1.00 |

## DVS128 Gesture: Network 2

Frozen network 2 (training seed 950): 90.7 % correct on validation, 93.8 % on unseen clips. 10 searches per method, 620 tries each.

| Method | Energy saved % | Energy saved with input layer % | Accuracy lost (points) | Runs losing over 1 point | Average saving during search % | Tries to goal (median) | Never reached |
|---|---:|---:|---:|---:|---:|---:|---:|
| AFDC | 37.3 ± 2.8 | 34.6 ± 2.6 | 8.06 ± 2.15 | 10/10 | 33.0 ± 2.5 | 108 | 1/10 |
| DE | 29.7 ± 2.9 | 27.6 ± 2.7 | 4.06 ± 1.49 | 10/10 | 22.8 ± 2.5 | 1240 | 6/10 |
| PSO | 30.9 ± 3.0 | 28.7 ± 2.8 | 5.10 ± 1.09 | 10/10 | 26.4 ± 2.4 | 383 | 0/10 |
| BO | 34.3 ± 2.6 | 31.8 ± 2.4 | 5.49 ± 2.05 | 10/10 | 29.5 ± 2.2 | 232 | 1/10 |
| CMA-ES | 31.8 ± 2.9 | 29.5 ± 2.7 | 5.45 ± 2.03 | 10/10 | 26.7 ± 2.5 | 377 | 4/10 |
| NSGA-II | 24.8 ± 3.4 | 23.0 ± 3.1 | 2.95 ± 1.65 | 8/10 | 17.5 ± 3.0 | 1240 | 9/10 |
| One factor for all thresholds | 20.7 ± 0.0 | 19.2 ± 0.0 | 1.04 ± 0.00 | 10/10 | 20.6 ± 0.0 | 1240 | 10/10 |
| Threshold balancing | 21.5 ± 0.0 | 19.9 ± 0.0 | 5.21 ± 0.00 | 10/10 | 21.0 ± 0.0 | 1240 | 10/10 |

Mean ± sample SD on unseen clips. Goal: within one point of standard PSO's final validation saving with the same seed; a run that never gets there is charged 1240 tries.
One factor for all thresholds and Threshold balancing make no random choice: one search stands for every seed.

AFDC against each method: wins/ties/losses, Holm-corrected p, effect size (rank-biserial, 0 to 1). The tests cover the luck of the search on this one network. They say nothing about other networks.

| Method | Tries to goal | Saving on validation | Saving on unseen clips | Accuracy lost on unseen clips |
|---|---:|---:|---:|---:|
| *Standard methods* | | | | |
| DE | 9/0/1, p=0.057, r=0.85 | 9/0/1, p=0.024, r=0.96 | 9/0/1, p=0.024, r=0.96 | 1/0/9, p=0.024, r=0.96 |
| PSO | 9/0/1, p=0.166, r=0.64 | 8/0/2, p=0.029, r=0.89 | 9/0/1, p=0.024, r=0.93 | 1/0/9, p=0.038, r=0.85 |
| BO | 8/0/2, p=0.262, r=0.42 | 8/0/2, p=0.041, r=0.75 | 8/0/2, p=0.032, r=0.78 | 2/1/7, p=0.058, r=0.73 |
| *Standard methods added later* | | | | |
| CMA-ES | 8/1/1, p=0.037, r=0.96 | 9/0/1, p=0.024, r=0.96 | 10/0/0, p=0.024, r=1.00 | 1/0/9, p=0.024, r=0.96 |
| NSGA-II | 9/1/0, p=0.037, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.024, r=1.00 |
| One factor for all thresholds | 9/1/0, p=0.037, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.024, r=1.00 |
| Threshold balancing | 9/1/0, p=0.037, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 1/0/9, p=0.024, r=0.93 |

## All networks: energy saved % / points of accuracy lost / median tries to goal

| Method | Network 1 | Network 2 |
|---|---:|---:|
| AFDC | 47.1 / 6.09 / 78 | 37.3 / 8.06 / 108 |
| DE | 34.7 / 4.10 / 539 | 29.7 / 4.06 / 1240 |
| PSO | 36.1 / 3.52 / 505 | 30.9 / 5.10 / 383 |
| BO | 45.9 / 4.63 / 179 | 34.3 / 5.49 / 232 |
| CMA-ES | 38.4 / 3.91 / 364 | 31.8 / 5.45 / 377 |
| NSGA-II | 23.1 / 1.41 / 1240 | 24.8 / 2.95 / 1240 |
| One factor for all thresholds | 12.9 / 0.69 / 1240 | 20.7 / 1.04 / 1240 |
| Threshold balancing | 0.0 / 0.00 / 1240 | 21.5 / 5.21 / 1240 |

## DVS128 Gesture: other limits (network 1, searches 0 to 9)

| Limits | Method | Energy saved % | Accuracy lost (points) | Runs over the accuracy limit | Saving on validation % | Tries to goal (median) | Energy budget met |
|---|---|---:|---:|---:|---:|---:|---:|
| Main comparison | AFDC | 47.3 ± 2.8 | 6.15 ± 1.26 | 10/10 | 52.5 ± 2.7 | 86 | 10/10 |
| Main comparison | DE | 34.4 ± 5.0 | 4.37 ± 0.94 | 10/10 | 39.0 ± 6.0 | 890 | 10/10 |
| Main comparison | PSO | 38.2 ± 6.2 | 3.92 ± 1.55 | 9/10 | 42.6 ± 7.4 | 404 | 10/10 |
| Main comparison | BO | 45.4 ± 2.2 | 4.83 ± 1.01 | 10/10 | 50.7 ± 2.2 | 200 | 10/10 |
| No firing-rate check | AFDC | 46.8 ± 2.5 | 6.04 ± 1.29 | 10/10 | 52.0 ± 2.5 | 97 | 10/10 |

Main comparison: accuracy limit 1 point, energy budget 0.8 of the start. The goal is set by PSO, under the same limits where it ran.
Without the firing-rate check, 0 of 10 returned answers have a layer outside 2-35 %.

# Fashion-MNIST

## Fashion-MNIST: Main comparison

Frozen network 1 (training seed 2200): 90.4 % correct on validation, 89.1 % on unseen clips. 15 searches per method, 620 tries each.

| Method | Energy saved % | Energy saved with input layer % | Accuracy lost (points) | Runs losing over 1 point | Average saving during search % | Tries to goal (median) | Never reached |
|---|---:|---:|---:|---:|---:|---:|---:|
| AFDC | 28.2 ± 2.1 | 22.9 ± 1.7 | 2.74 ± 0.27 | 15/15 | 25.7 ± 1.3 | 151 | 3/15 |
| DE | 25.3 ± 2.6 | 20.5 ± 2.1 | 2.25 ± 0.49 | 15/15 | 19.5 ± 2.4 | 1240 | 9/15 |
| PSO | 26.3 ± 2.0 | 21.3 ± 1.7 | 2.64 ± 0.33 | 15/15 | 22.1 ± 2.2 | 376 | 0/15 |
| BO | 25.9 ± 3.0 | 21.1 ± 2.5 | 2.24 ± 0.42 | 15/15 | 21.8 ± 2.3 | 612 | 7/15 |
| SG threshold | 7.9 ± 0.2 | 6.4 ± 0.2 | 0.28 ± 0.12 | 0/15 | 5.0 ± 0.1 | 1240 | 15/15 |
| Thresholds only | 28.2 ± 0.8 | 22.9 ± 0.7 | 2.59 ± 0.21 | 15/15 | 26.3 ± 0.7 | 98 | 2/15 |
| Threshold and leak not paired | 27.6 ± 2.5 | 22.4 ± 2.0 | 2.75 ± 0.21 | 15/15 | 25.5 ± 2.1 | 153 | 4/15 |
| Penalty instead of Deb's rules | 26.3 ± 1.6 | 21.4 ± 1.3 | 2.81 ± 0.18 | 15/15 | 24.5 ± 1.0 | 218 | 6/15 |
| No foresight (first version) | 25.3 ± 1.9 | 20.6 ± 1.5 | 2.45 ± 0.29 | 15/15 | 21.9 ± 1.6 | 1240 | 8/15 |
| No evolution (random children) | 30.5 ± 1.3 | 24.7 ± 1.0 | 2.80 ± 0.35 | 15/15 | 27.2 ± 1.0 | 124 | 0/15 |
| PSO + our foresight | 26.7 ± 1.8 | 21.7 ± 1.5 | 2.78 ± 0.24 | 15/15 | 24.9 ± 1.8 | 207 | 5/15 |
| CMA-ES | 27.0 ± 1.9 | 22.0 ± 1.6 | 2.47 ± 0.31 | 15/15 | 21.9 ± 1.7 | 267 | 3/15 |
| NSGA-II | 20.9 ± 2.6 | 17.0 ± 2.1 | 2.08 ± 0.42 | 15/15 | 14.0 ± 3.6 | 1240 | 14/15 |
| One factor for all thresholds | 10.3 ± 0.0 | 8.4 ± 0.0 | 1.33 ± 0.00 | 15/15 | 10.3 ± 0.0 | 1240 | 15/15 |
| Threshold balancing | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0/15 | 0.0 ± 0.0 | 1240 | 15/15 |

Mean ± sample SD on unseen clips. Goal: within one point of standard PSO's final validation saving with the same seed; a run that never gets there is charged 1240 tries.
One factor for all thresholds and Threshold balancing make no random choice: one search stands for every seed.
Input layer: its multiplications are counted as SOPs of the same energy (45 nm estimate, 4.6 against 0.9 pJ).

| Method | Saving on validation after 100 / 200 / 620 tries % | Floor held | All limits held | Worst accuracy loss | Seconds per search |
|---|---:|---:|---:|---:|---:|
| AFDC | 24.1 / 26.0 / 28.2 | 15/15 | 13/15 | 3.16 | 85 |
| DE | 15.8 / 19.3 / 25.3 | 15/15 | 9/15 | 3.16 | 83 |
| PSO | 18.7 / 23.1 / 26.3 | 15/15 | 12/15 | 3.59 | 84 |
| BO | 20.3 / 21.6 / 25.9 | 15/15 | 10/15 | 2.91 | 94 |
| SG threshold | 2.3 / 4.1 / 8.0 | 15/15 | 0/15 | 0.49 | 146 |
| Thresholds only | 25.9 / 26.8 / 28.2 | 15/15 | 15/15 | 3.00 | 91 |
| Threshold and leak not paired | 24.5 / 25.9 / 27.6 | 15/15 | 13/15 | 3.05 | 90 |
| Penalty instead of Deb's rules | 24.1 / 25.0 / 26.3 | 15/15 | 14/15 | 3.16 | 90 |
| No foresight (first version) | 18.7 / 21.8 / 25.4 | 15/15 | 11/15 | 2.91 | 79 |
| No evolution (random children) | 24.1 / 27.2 / 30.5 | 15/15 | 15/15 | 3.60 | 85 |
| PSO + our foresight | 24.6 / 25.6 / 26.8 | 15/15 | 14/15 | 3.27 | 84 |
| CMA-ES | 16.3 / 22.3 / 27.1 | 15/15 | 13/15 | 2.98 | 80 |
| NSGA-II | 5.5 / 12.9 / 21.0 | 15/15 | 1/15 | 2.72 | 80 |
| One factor for all thresholds | 10.4 / 10.4 / 10.4 | 15/15 | 0/15 | 1.33 | 4 |
| Threshold balancing | 0.0 / 0.0 / 0.0 | 15/15 | 0/15 | 0.00 | 5 |

| Method | Mean fitness | Standard deviation | Best fitness | Gap to best known % | Against AFDC % | Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|
| AFDC | 71.78 | 2.13 | 68.47 | 5.65 | reference | reference |
| DE | 74.70 | 2.58 | 70.71 | 9.96 | +4.07 | 0.0071 |
| PSO | 73.71 | 2.05 | 69.99 | 8.50 | +2.70 | 0.0438 |
| BO | 74.05 | 3.01 | 70.40 | 9.01 | +3.17 | 0.0316 |
| SG threshold | 92.01 | 0.20 | 91.70 | 35.43 | +28.19 | 0.0029 |
| Thresholds only | 71.79 | 0.84 | 70.33 | 5.67 | +0.02 | 0.8424 |
| Threshold and leak not paired | 72.40 | 2.52 | 68.37 | 6.58 | +0.87 | 0.6974 |
| Penalty instead of Deb's rules | 73.67 | 1.57 | 70.12 | 8.45 | +2.64 | 0.0405 |
| No foresight (first version) | 74.62 | 1.86 | 71.65 | 9.84 | +3.96 | 0.0067 |
| No evolution (random children) | 69.53 | 1.25 | 67.94 | 2.35 | -3.13 | 0.0197 |
| PSO + our foresight | 73.25 | 1.85 | 68.80 | 7.82 | +2.05 | 0.0938 |
| CMA-ES | 72.95 | 1.96 | 69.66 | 7.37 | +1.63 | 0.1183 |
| NSGA-II | 79.04 | 2.56 | 73.69 | 16.34 | +10.12 | 0.0029 |
| One factor for all thresholds | 89.62 | 0.00 | 89.62 | 31.92 | +24.86 | 0.0029 |
| Threshold balancing | 100.00 | 0.00 | 100.00 | 47.20 | +39.32 | 0.0029 |

Fitness: energy left on validation in % of the start, counting only tries that keep the accuracy floor and the firing band; lower is better. Best known: the best answer of any run. + is worse than AFDC. p: paired two-sided test over search seeds, Holm-corrected.
Seconds per search are for orientation only: several searches ran at once.

AFDC against each method: wins/ties/losses, Holm-corrected p, effect size (rank-biserial, 0 to 1). The tests cover the luck of the search on this one network. They say nothing about other networks.

| Method | Tries to goal | Saving on validation | Saving on unseen clips | Accuracy lost on unseen clips |
|---|---:|---:|---:|---:|
| *Standard methods* | | | | |
| DE | 11/3/1, p=0.010, r=0.97 | 13/0/2, p=0.007, r=0.90 | 13/0/2, p=0.007, r=0.90 | 2/0/13, p=0.032, r=0.72 |
| PSO | 10/0/5, p=0.410, r=0.25 | 11/0/4, p=0.044, r=0.60 | 11/0/4, p=0.044, r=0.60 | 6/0/9, p=0.363, r=0.28 |
| BO | 12/1/2, p=0.056, r=0.68 | 12/0/3, p=0.032, r=0.72 | 12/0/3, p=0.032, r=0.72 | 1/0/14, p=0.003, r=0.98 |
| SG threshold | 12/3/0, p=0.010, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 0/0/15, p=0.003, r=1.00 |
| *AFDC with one part taken out* | | | | |
| Thresholds only | 3/2/10, p=0.427, r=0.47 | 8/0/7, p=0.842, r=0.07 | 9/0/6, p=0.755, r=0.10 | 6/0/9, p=0.805, r=0.38 |
| Threshold and leak not paired | 6/3/6, p=0.906, r=0.05 | 9/0/6, p=0.697, r=0.28 | 9/0/6, p=0.697, r=0.28 | 7/0/8, p=1.000, r=0.00 |
| Penalty instead of Deb's rules | 7/3/5, p=0.734, r=0.31 | 11/0/4, p=0.040, r=0.73 | 11/0/4, p=0.040, r=0.73 | 8/0/7, p=1.000, r=0.22 |
| No foresight (first version) | 12/3/0, p=0.013, r=1.00 | 14/0/1, p=0.007, r=0.95 | 14/0/1, p=0.007, r=0.95 | 4/0/11, p=0.144, r=0.65 |
| No evolution (random children) | 4/0/11, p=0.353, r=0.51 | 2/0/13, p=0.020, r=0.83 | 2/0/13, p=0.017, r=0.85 | 6/0/9, p=1.000, r=0.06 |
| *A standard method with our foresight* | | | | |
| PSO + our foresight | 10/2/3, p=0.093, r=0.54 | 10/0/5, p=0.094, r=0.50 | 10/0/5, p=0.083, r=0.52 | 9/0/6, p=0.755, r=0.10 |
| *Standard methods added later* | | | | |
| CMA-ES | 11/1/3, p=0.209, r=0.39 | 10/0/5, p=0.118, r=0.47 | 10/0/5, p=0.118, r=0.47 | 2/0/13, p=0.029, r=0.65 |
| NSGA-II | 12/2/1, p=0.010, r=0.91 | 14/0/1, p=0.003, r=0.98 | 14/0/1, p=0.003, r=0.98 | 1/0/14, p=0.003, r=0.98 |
| One factor for all thresholds | 12/3/0, p=0.010, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 0/0/15, p=0.003, r=1.00 |
| Threshold balancing | 12/3/0, p=0.010, r=1.00 | 15/0/0, p=0.003, r=1.00 | 15/0/0, p=0.003, r=1.00 | 0/0/15, p=0.003, r=1.00 |

## Fashion-MNIST: Network 2

Frozen network 2 (training seed 1201): 91.5 % correct on validation, 91.0 % on unseen clips. 10 searches per method, 620 tries each.

| Method | Energy saved % | Energy saved with input layer % | Accuracy lost (points) | Runs losing over 1 point | Average saving during search % | Tries to goal (median) | Never reached |
|---|---:|---:|---:|---:|---:|---:|---:|
| AFDC | 28.3 ± 1.7 | 21.6 ± 1.3 | 3.77 ± 0.23 | 10/10 | 25.9 ± 1.0 | 114 | 0/10 |
| DE | 25.9 ± 2.0 | 19.8 ± 1.5 | 3.38 ± 0.47 | 10/10 | 19.1 ± 2.5 | 1240 | 6/10 |
| PSO | 26.4 ± 1.5 | 20.1 ± 1.2 | 3.62 ± 0.48 | 10/10 | 22.5 ± 2.3 | 337 | 0/10 |
| BO | 25.1 ± 2.6 | 19.2 ± 2.0 | 3.42 ± 0.63 | 10/10 | 22.2 ± 1.7 | 908 | 5/10 |
| CMA-ES | 26.7 ± 1.4 | 20.4 ± 1.1 | 3.42 ± 0.26 | 10/10 | 22.5 ± 0.9 | 360 | 3/10 |
| NSGA-II | 19.1 ± 3.4 | 14.6 ± 2.6 | 2.35 ± 0.55 | 10/10 | 13.1 ± 3.7 | 1240 | 10/10 |
| One factor for all thresholds | 12.9 ± 0.0 | 9.8 ± 0.0 | 1.07 ± 0.00 | 10/10 | 12.8 ± 0.0 | 1240 | 10/10 |
| Threshold balancing | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0/10 | 0.0 ± 0.0 | 1240 | 10/10 |

Mean ± sample SD on unseen clips. Goal: within one point of standard PSO's final validation saving with the same seed; a run that never gets there is charged 1240 tries.
One factor for all thresholds and Threshold balancing make no random choice: one search stands for every seed.
Input layer: its multiplications are counted as SOPs of the same energy (45 nm estimate, 4.6 against 0.9 pJ).

AFDC against each method: wins/ties/losses, Holm-corrected p, effect size (rank-biserial, 0 to 1). The tests cover the luck of the search on this one network. They say nothing about other networks.

| Method | Tries to goal | Saving on validation | Saving on unseen clips | Accuracy lost on unseen clips |
|---|---:|---:|---:|---:|
| *Standard methods* | | | | |
| DE | 10/0/0, p=0.018, r=1.00 | 10/0/0, p=0.018, r=1.00 | 10/0/0, p=0.018, r=1.00 | 2/0/8, p=0.200, r=0.67 |
| PSO | 10/0/0, p=0.018, r=1.00 | 10/0/0, p=0.018, r=1.00 | 10/0/0, p=0.018, r=1.00 | 2/0/8, p=0.308, r=0.38 |
| BO | 9/0/1, p=0.018, r=0.96 | 8/0/2, p=0.025, r=0.82 | 8/0/2, p=0.025, r=0.82 | 3/0/7, p=0.253, r=0.56 |
| *Standard methods added later* | | | | |
| CMA-ES | 10/0/0, p=0.023, r=1.00 | 9/0/1, p=0.024, r=0.89 | 9/0/1, p=0.024, r=0.89 | 1/0/9, p=0.025, r=0.82 |
| NSGA-II | 10/0/0, p=0.023, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.024, r=1.00 |
| One factor for all thresholds | 10/0/0, p=0.023, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.024, r=1.00 |
| Threshold balancing | 10/0/0, p=0.023, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.024, r=1.00 |

## Fashion-MNIST: Network 3

Frozen network 3 (training seed 1202): 92.3 % correct on validation, 91.3 % on unseen clips. 10 searches per method, 620 tries each.

| Method | Energy saved % | Energy saved with input layer % | Accuracy lost (points) | Runs losing over 1 point | Average saving during search % | Tries to goal (median) | Never reached |
|---|---:|---:|---:|---:|---:|---:|---:|
| AFDC | 25.3 ± 1.8 | 18.5 ± 1.4 | 2.97 ± 0.27 | 10/10 | 22.6 ± 1.1 | 144 | 1/10 |
| DE | 21.2 ± 3.4 | 15.5 ± 2.5 | 2.42 ± 0.46 | 10/10 | 15.0 ± 2.5 | 1240 | 6/10 |
| PSO | 23.9 ± 2.4 | 17.5 ± 1.7 | 2.77 ± 0.32 | 10/10 | 19.0 ± 1.5 | 402 | 0/10 |
| BO | 19.6 ± 3.6 | 14.4 ± 2.6 | 2.00 ± 0.33 | 10/10 | 16.4 ± 4.9 | 1240 | 9/10 |
| CMA-ES | 24.0 ± 1.7 | 17.6 ± 1.2 | 2.79 ± 0.25 | 10/10 | 16.0 ± 3.9 | 456 | 4/10 |
| NSGA-II | 15.6 ± 2.6 | 11.4 ± 1.9 | 1.94 ± 0.50 | 10/10 | 10.4 ± 2.3 | 1240 | 10/10 |
| One factor for all thresholds | 9.8 ± 0.0 | 7.2 ± 0.0 | 0.93 ± 0.00 | 0/10 | 9.7 ± 0.0 | 1240 | 10/10 |
| Threshold balancing | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0/10 | 0.0 ± 0.0 | 1240 | 10/10 |

Mean ± sample SD on unseen clips. Goal: within one point of standard PSO's final validation saving with the same seed; a run that never gets there is charged 1240 tries.
One factor for all thresholds and Threshold balancing make no random choice: one search stands for every seed.
Input layer: its multiplications are counted as SOPs of the same energy (45 nm estimate, 4.6 against 0.9 pJ).

AFDC against each method: wins/ties/losses, Holm-corrected p, effect size (rank-biserial, 0 to 1). The tests cover the luck of the search on this one network. They say nothing about other networks.

| Method | Tries to goal | Saving on validation | Saving on unseen clips | Accuracy lost on unseen clips |
|---|---:|---:|---:|---:|
| *Standard methods* | | | | |
| DE | 9/1/0, p=0.027, r=1.00 | 9/0/1, p=0.022, r=0.93 | 9/0/1, p=0.018, r=0.96 | 1/0/9, p=0.022, r=0.93 |
| PSO | 9/0/1, p=0.083, r=0.64 | 7/0/3, p=0.126, r=0.56 | 7/0/3, p=0.126, r=0.56 | 3/0/7, p=0.059, r=0.69 |
| BO | 9/1/0, p=0.027, r=1.00 | 10/0/0, p=0.018, r=1.00 | 10/0/0, p=0.018, r=1.00 | 0/0/10, p=0.018, r=1.00 |
| *Standard methods added later* | | | | |
| CMA-ES | 8/1/1, p=0.037, r=0.96 | 7/0/3, p=0.262, r=0.42 | 7/0/3, p=0.262, r=0.42 | 4/0/6, p=0.415, r=0.31 |
| NSGA-II | 9/1/0, p=0.037, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.024, r=1.00 |
| One factor for all thresholds | 9/1/0, p=0.037, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.024, r=1.00 |
| Threshold balancing | 9/1/0, p=0.037, r=1.00 | 10/0/0, p=0.024, r=1.00 | 10/0/0, p=0.024, r=1.00 | 0/0/10, p=0.024, r=1.00 |

## All networks: energy saved % / points of accuracy lost / median tries to goal

| Method | Network 1 | Network 2 | Network 3 |
|---|---:|---:|---:|
| AFDC | 28.2 / 2.74 / 151 | 28.3 / 3.77 / 114 | 25.3 / 2.97 / 144 |
| DE | 25.3 / 2.25 / 1240 | 25.9 / 3.38 / 1240 | 21.2 / 2.42 / 1240 |
| PSO | 26.3 / 2.64 / 376 | 26.4 / 3.62 / 337 | 23.9 / 2.77 / 402 |
| BO | 25.9 / 2.24 / 612 | 25.1 / 3.42 / 908 | 19.6 / 2.00 / 1240 |
| CMA-ES | 27.0 / 2.47 / 267 | 26.7 / 3.42 / 360 | 24.0 / 2.79 / 456 |
| NSGA-II | 20.9 / 2.08 / 1240 | 19.1 / 2.35 / 1240 | 15.6 / 1.94 / 1240 |
| One factor for all thresholds | 10.3 / 1.33 / 1240 | 12.9 / 1.07 / 1240 | 9.8 / 0.93 / 1240 |
| Threshold balancing | 0.0 / 0.00 / 1240 | 0.0 / 0.00 / 1240 | 0.0 / 0.00 / 1240 |

## Fashion-MNIST: other limits (network 1, searches 0 to 9)

| Limits | Method | Energy saved % | Accuracy lost (points) | Runs over the accuracy limit | Saving on validation % | Tries to goal (median) | Energy budget met |
|---|---|---:|---:|---:|---:|---:|---:|
| Main comparison | AFDC | 28.2 ± 2.0 | 2.74 ± 0.32 | 10/10 | 28.2 ± 2.0 | 104 | 9/10 |
| Main comparison | DE | 24.9 ± 2.6 | 2.09 ± 0.44 | 10/10 | 24.9 ± 2.6 | 1240 | 5/10 |
| Main comparison | PSO | 26.0 ± 2.4 | 2.58 ± 0.37 | 10/10 | 26.0 ± 2.4 | 370 | 7/10 |
| Main comparison | BO | 26.0 ± 3.6 | 2.26 ± 0.47 | 10/10 | 26.0 ± 3.6 | 536 | 6/10 |
| Accuracy limit 0.5 points | AFDC | 24.5 ± 1.7 | 2.26 ± 0.30 | 10/10 | 24.5 ± 1.7 | 719 | 3/10 |
| Accuracy limit 0.5 points | DE | 21.6 ± 4.4 | 1.54 ± 0.57 | 10/10 | 21.6 ± 4.4 | 497 | 3/10 |
| Accuracy limit 0.5 points | PSO | 24.2 ± 2.5 | 2.12 ± 0.31 | 10/10 | 24.3 ± 2.5 | 388 | 5/10 |
| Accuracy limit 0.5 points | BO | 23.0 ± 2.4 | 1.71 ± 0.34 | 10/10 | 23.0 ± 2.4 | 916 | 3/10 |
| Accuracy limit 2 points | AFDC | 32.6 ± 1.7 | 3.71 ± 0.22 | 10/10 | 32.6 ± 1.7 | 120 | 10/10 |
| Accuracy limit 2 points | DE | 29.5 ± 1.5 | 3.13 ± 0.53 | 10/10 | 29.5 ± 1.5 | 1240 | 10/10 |
| Accuracy limit 2 points | PSO | 30.6 ± 1.4 | 3.61 ± 0.21 | 10/10 | 30.7 ± 1.4 | 366 | 10/10 |
| Accuracy limit 2 points | BO | 30.7 ± 2.3 | 3.21 ± 0.32 | 10/10 | 30.7 ± 2.3 | 380 | 10/10 |
| Energy budget 0.6 | AFDC | 28.2 ± 2.0 | 2.74 ± 0.32 | 10/10 | 28.2 ± 2.0 | 188 | 0/10 |
| Energy budget 0.6 | DE | 22.7 ± 3.8 | 2.02 ± 0.41 | 10/10 | 22.8 ± 3.8 | 1240 | 0/10 |
| Energy budget 0.6 | PSO | 27.1 ± 2.6 | 2.82 ± 0.37 | 10/10 | 27.1 ± 2.6 | 374 | 0/10 |
| Energy budget 0.6 | BO | 26.4 ± 2.1 | 2.32 ± 0.36 | 10/10 | 26.4 ± 2.1 | 410 | 0/10 |
| Energy budget 0.9 | AFDC | 28.2 ± 2.0 | 2.74 ± 0.32 | 10/10 | 28.2 ± 2.0 | 198 | 10/10 |
| Energy budget 0.9 | DE | 23.8 ± 1.7 | 2.21 ± 0.34 | 10/10 | 23.8 ± 1.7 | 1240 | 10/10 |
| Energy budget 0.9 | PSO | 26.3 ± 2.0 | 2.59 ± 0.26 | 10/10 | 26.3 ± 2.0 | 440 | 10/10 |
| Energy budget 0.9 | BO | 27.9 ± 2.2 | 2.48 ± 0.27 | 10/10 | 27.9 ± 2.2 | 236 | 10/10 |
| No firing-rate check | AFDC | 27.4 ± 2.2 | 2.54 ± 0.37 | 10/10 | 27.5 ± 2.2 | 169 | 9/10 |

Main comparison: accuracy limit 1 point, energy budget 0.75 of the start. The goal is set by PSO, under the same limits where it ran.
AFDC does not use the energy budget, so its rows for other budgets are the searches of the main comparison.
Without the firing-rate check, 0 of 10 returned answers have a layer outside 2-35 %.

Figures: figures/study/
