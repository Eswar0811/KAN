# Patch geometries (corrected equation; mean and 95% interval over twin seeds)

Rule: a block = some cells inside the patch are inactive at T = 60. The old T = 15 label is kept as its own column.

| geometry | radius | centre x | status | old T=15 label | inactive in patch T=60 (share) | seeds | K_own reference | K_own fixed | K_own adjusted | Q_drop whole | Q_gauge | flipped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large_central | 0.32 | 0.5 | block (inactive core at T=60) | conduction_block | 2008 (39%) | 8 | 2.51 [2.06, 2.97] | 21.49 [19.67, 23.30] | 1.77 [1.65, 1.90] | 24.3 [13.0, 35.6] | 49.5 [26.2, 72.7] | 8 of 8 |
| small_central | 0.28 | 0.5 | block (inactive core at T=60) | slowed_conduction | 1268 (32%) | 8 | 3.04 [2.61, 3.46] | 17.98 [16.52, 19.44] | 1.51 [1.37, 1.65] | 20.4 [10.8, 29.9] | 53.0 [28.1, 77.9] | 8 of 8 |
| large_offset | 0.32 | 0.4 | block (inactive core at T=60) | slowed_conduction | 2002 (39%) | 8 | 2.73 [1.96, 3.50] | 15.07 [13.55, 16.58] | 1.61 [1.52, 1.71] | 22.0 [11.9, 32.1] | 42.9 [22.5, 63.3] | 8 of 8 |
| small_offset | 0.29 | 0.43 | block (inactive core at T=60) | slowed_conduction | 1436 (34%) | 8 | 3.06 [2.19, 3.94] | 15.94 [14.33, 17.55] | 1.55 [1.45, 1.65] | 19.5 [10.5, 28.5] | 44.9 [23.4, 66.5] | 8 of 8 |
| r0.20_central | 0.2 | 0.5 | block (inactive core at T=60) | slowed_conduction | 308 (15%) | 1 | 3.55 | 9.01 | 1.14 | 5.7 | 21.7 | 0 of 1 |
| r0.12_central | 0.12 | 0.5 | no block (all cells activate by T=60) | slowed_conduction | 0 (0%) | - | - | - | - | - | - | - |
| r0.20_offset0.4 | 0.2 | 0.4 | block (inactive core at T=60) | slowed_conduction | 302 (15%) | 1 | 4.91 | 9.48 | 1.21 | 4.8 | 19.4 | 0 of 1 |
| r0.32_x0.30 | 0.32 | 0.3 | block (inactive core at T=60) | stimulus_failed_to_propagate | 2012 (39%) | 1 | 4.39 | 7.77 | 0.98 | 7.6 | 17.7 | 1 of 1 |
| r0.32_x0.25 | 0.32 | 0.25 | block (inactive core at T=60) | stimulus_failed_to_propagate | 2008 (41%) | 1 | 4.83 | 6.45 | 0.80 | 6.3 | 17.4 | 1 of 1 |
| r0.28_x0.30 | 0.28 | 0.3 | block (inactive core at T=60) | slowed_conduction | 1282 (32%) | 1 | 4.04 | 7.40 | 0.91 | 5.9 | 19.0 | 0 of 1 |

Single-seed rows (seeds = 1) carry no interval and must not be printed as a range.
