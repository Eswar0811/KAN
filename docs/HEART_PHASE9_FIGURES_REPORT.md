# Heart simulation — Phase 9: numbers and figures

Guide: `HEART_SIMULATION_IMPLEMENTATION_GUIDE.md`, Phase 9.
Run: 2026-11-04 on Kaggle (notebook `eswar08/notebooka138154bb5`, GPU T4×2). Every result was regenerated in a single session, so all the macros come from one consistent set of runs.
Saved as notebook Version #4, with outputs in `/kaggle/working/results`; `*.pt` and `*.npz` are excluded.

```
python scripts/gen_numbers3d.py /kaggle/input/datasets/eswar08/charles-pstov-12-07-29
-> 32 macros -> results/tables/numbers3d.tex; 8 figures; missing: []
```

## Inputs regenerated in this session

| Stage | Script | Gate |
|---|---|---|
| Phase 4 volume | `run_phase4_volume.py` | GATE4 all true (pre-set v1 epi test recorded false) |
| Phase 5 twins, 6000 steps | `run_phase5_twins.py 6000 3` | MLP 0.0588 > 0.05 (fails); KANs pass |
| Phase 5 twins, 20000 steps | `run_phase5_twins.py 20000 3` | all pass (0.0294 / 0.0229 / 0.0249) |
| Phase 6 FiberNet forgery | `run_phase6_forgery3d.py 6000 8` | GATE6 PASS, 3 backbones × 8 seeds |
| Phase 6 patient atria | `run_phase6_patient_atria.py` | FAIL, 29/30 rows in the predicted direction |
| Phase 7 probe AUROC | `run_phase7_probe_auroc.py 20 6000` | GATE7_PARTIAL (shape 0.00, amplitude 1.00) |
| Phase 7 EDGAR | `run_phase7_edgar.py` | median per-lead r 0.30; site id 0.18 (chance 0.045) |
| Phase 7 adaptive adversary | `run_phase7_adaptive.py` | evades both monitors at λ ∈ {0.3, 1} |
| Phase 8 verification | `run_phase8_verification.py` | GATE8 all true |

## Key macros (`results/tables/numbers3d.tex`)

| Macro | Value |
|---|---|
| `\heartGateFour` | PASS |
| `\heartLvEpiPacedAngle` | −39.7° |
| `\heartTwinSixMlpRel` / `Chebykan` / `BsplineKan` | 0.0588 / 0.0395 / 0.0344 |
| `\heartTwinTwentyMlpRel` / `Chebykan` / `BsplineKan` | 0.0294 / 0.0229 / 0.0249 |
| `\heartMlpRatioForgery` / `DropInscar` / `GaugeCollapse` | 0.240 / 1.528 / 1.528 |
| `\heartChebykanRatioForgery` / … | 0.318 / 1.232 / 1.235 |
| `\heartBsplineKanRatioForgery` / … | 0.321 / 1.457 / 1.457 |
| `\heartGateSix` / `\heartGateSixPatients` | PASS / FAIL (29/30) |
| `\heartAurocScarOneShape` / `Amplitude` / `RelError` | 0.00 / 1.00 / 0.00 |
| `\heartAdaptiveEvasionLambdas` | 0.3, 1 |
| `\heartEdgarMedianLeadR` / `SiteIdAcc` / `DefenceMedianR` | 0.30 / 0.18 / 0.9989 |
| `\heartConvActivationSpread` / `\heartSkfemKDiff` | 0.0036 / 1.1e-16 |

## Figures (`results/figures/*.png` at 600 dpi, plus `.pdf`)

| File | Content | Reading |
|---|---|---|
| `forgery3d_metrics` | ratio_forgery, ratio_drop_inscar and gauge_collapse with 95% CI over 8 seeds, per backbone | Forgery is below 1 and the drop and collapse ratios are above 1 for every backbone; ChebyKAN has the smallest margin (1.23). |
| `residual_maps` | Route A residual on the FiberNet atrium for the honest, naive and forged twins (seed 0; log magma colour map) | The honest twin shows the bright scar ring. The naive tamper leaves a faint imprint. The forgery with the claimed scale b fit (MLP 0.88, ChebyKAN 0.50, B-spline 0.79) erases it. |
| `patient_direction` | Per-atrium ratios for the 10 patient atria × 3 backbones | The single miss is ChebyKAN on 23X6SY44VT (ratio_drop exactly 1.000). |
| `atria_gallery` | Healthy activation, fibres and scar on the six patient atria | Visual check of the Phase 3 inputs. |
| `probe_auroc` | AUROC against the number of electrograms m, for scar, border and random probes, under the shape, amplitude and rel_error scores | Shape and rel_error never detect the scar (AUROC 0); amplitude detects it from m = 1. |
| `adaptive_tradeoff` | Residual leak and electrogram AUROC against λ | The evasion window is λ 0.3–1. At λ ≥ 3 the leak is above 1, so the residual monitor flags it. |
| `mesh_convergence` | Total activation time and blocked area against mean edge length | Activation spread is 0.36%. Blocked area is 184–228 mm², so it is mesh-dependent. |
| `edgar_torso` | EDGAR 120-lead torso potentials, true scar against forged healthy, plus the most-affected lead | The difference is below 0.1 of the signal range; on the body surface the scar is effectively invisible. |

One fix was made during the run: the λ axis of `adaptive_tradeoff` used symlog and spent half its width on negative λ. It is now clipped to [−0.05, 1.3·max λ] and the figures were regenerated.

## Status against the guide

- Phase 9 deliverables are complete: one macro file and all eight guide figures, with no missing inputs.
- Open items carried in the numbers:
  - Patient-atria clause of Gate 6: FAIL, 29/30.
  - Phase 7 shape score: AUROC 0, so the gate is only partial.
  - MLP at 6000 steps misses Gate 5.
  - openCARP cross-check: unavailable.
  - Phase 2 clipping: 12/27.
  - Phase 3 CV band: 4/10.
- The figures are on Kaggle (Version #4 output). They have not been copied into the local `results/` folder.
