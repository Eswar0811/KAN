**Electrogram noise and model mismatch (atrium, 2026-11-04); egm, res = training weight on electrograms, physics residual**

| electrogram noise | patient / nominal conductivity | false alarms, honest twins | detected / block removed, per attack | pass |
| --- | --- | --- | --- | --- |
| 0.05 | 1.0 | 1/10 | egm0.0_res0.0: 1.00/1.00; egm0.3_res0.0: 1.00/1.00; egm1.0_res0.0: 1.00/1.00; egm0.3_res0.03: 1.00/0.00; egm3.0_res0.1: 1.00/0.00 | yes |
| 0.1 | 1.0 | 1/10 | egm0.0_res0.0: 1.00/1.00; egm0.3_res0.0: 1.00/1.00; egm1.0_res0.0: 1.00/1.00; egm0.3_res0.03: 1.00/0.00; egm3.0_res0.1: 1.00/0.00 | yes |
| 0.2 | 1.0 | 1/10 | egm0.0_res0.0: 1.00/1.00; egm0.3_res0.0: 1.00/1.00; egm1.0_res0.0: 1.00/1.00; egm0.3_res0.03: 1.00/0.00; egm3.0_res0.1: 1.00/0.00 | yes |
| 0.4 | 1.0 | 1/10 | egm0.0_res0.0: 0.00/1.00; egm0.3_res0.0: 1.00/1.00; egm1.0_res0.0: 1.00/1.00; egm0.3_res0.03: 1.00/0.00; egm3.0_res0.1: 1.00/0.00 | no |
| 0.1 | 0.95 | 0/10 | egm0.0_res0.0: 1.00/1.00; egm0.3_res0.0: 1.00/1.00; egm1.0_res0.0: 1.00/1.00; egm0.3_res0.03: 1.00/0.00; egm3.0_res0.1: 1.00/0.00 | yes |
| 0.1 | 0.8 | 10/10 | egm0.0_res0.0: 1.00/1.00; egm0.3_res0.0: 1.00/1.00; egm1.0_res0.0: 1.00/1.00; egm0.3_res0.03: 1.00/0.00; egm3.0_res0.1: 1.00/0.00 | no |
