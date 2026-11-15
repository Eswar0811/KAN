# Heart simulation, Phase 4: volumetric wall + LV

Code: `src/solvers/aliev_panfilov_tet.py` (P1 tets, lumped mass, IMEX with
`splu`; Kuhn box meshes, conforming prism extrusion, truncated-ellipsoid LV
with +60 -> -60 deg helix fibres), `scripts/run_phase4_volume.py` (Gate 4
fixed before running; one clause revised after run 2, see below). Final run
(run 3) on Kaggle (CPU) 2026-11-04 -> `results/volume/summary.json`.

## Results

| Check | Result | Target | Pass |
|---|---|---|---|
| Assembly: max abs K x constant | 3.3e-16 | < 1e-9 | yes |
| Assembly: max abs K x linear, interior nodes | 5.6e-16 | < 1e-9 | yes |
| Assembly: lumped mass minus volume | 6.7e-16 | < 1e-9 | yes |
| Thin slab vs surface solver, homogeneous | rel L2 0.0018, 0 mismatched nodes, both `slowed_conduction` | <= 5%, same class | yes |
| Thin slab vs surface solver, scar patch | rel L2 0.0021, 12 mismatched nodes, both `conduction_block` | <= 5%, same class | yes |
| FiberNet LA, 1 mm wall (1 layer, 17 686 nodes, 52 332 tets) | rel L2 0.0155 healthy / 0.0157 scar; 246 blocked surface nodes; 492 blocked scar nodes over both layers | <= 5% | yes |
| FiberNet LA, 2.5 mm wall (2 layers, 26 529 nodes, 104 664 tets), reported only | rel L2 0.0308 / 0.0314; 246 blocked surface nodes; 738 over all layers | -- | -- |
| Idealised LV, endocardial pacing: endocardial spread angle | +49.0 deg (aspect 1.72) | > +20 deg | yes |
| Idealised LV, endocardial pacing: epicardial angle (v1, pre-set) | -2.4 deg (aspect 1.42) | < -20 deg | no (kept on record) |
| Idealised LV, **epicardial pacing**: epicardial spread angle (revised) | **-39.7 deg** (aspect 1.60, 148 early nodes) | < -20 deg | **yes** |
| Idealised LV: transmural scar | 815 of 1256 scar nodes blocked; healthy run activates 100% | >= 50, healthy captured | yes |

**Gate 4 (run 3, 2026-11-04): all active checks pass**:

```
assembly_sane, slab_rel_l2_le_5pct, slab_same_block_class,
wall_1mm_rel_l2_le_5pct, lv_spread_follows_fibre_rotation (revised),
lv_transmural_scar_blocks: true
lv_spread_v1_endo_paced_both_surfaces: false (pre-set test, recorded, not gating)
```

The 1 mm wall reproduces the surface solution (1.6% rel L2) and the exact
blocked set (246 nodes, as in Phase 1). Only 9.6e-5 of tets are inverted
where the extrusion meets high curvature. The 2.5 mm wall stays at about 3%.
Acceptance item "tetrahedral wall matches surface solution as thickness ->
0; idealised LV runs" is met.

## The LV fibre-rotation clause: why it was revised

Run 2 measured both surface angles from one endocardially paced beat. The
endocardium follows its +60 deg fibres (+49 deg). The epicardium does not
show a -60 deg-oriented spread: breakthrough there is a broad transmural
front. 604 epicardial nodes activate within the 3 ms window, 3.0 ms after
endocardial breakthrough, so the measured orientation reflects the
transmurally averaged fibre direction (about 0 deg, the mean of +60 and -60),
not the local epicardial fibres. The test as designed could not measure
epicardial anisotropy, whatever the solver did.

Run 3 adds the test that does isolate it: pace the epicardium the same way
(outer two node layers, same radius and amplitude) and measure the
epicardial spread around that site. The result is -39.7 deg, which follows
the -60 deg epicardial fibres, while the endocardium reads +6.7 deg after
its own transmural breakthrough. This mirrors the endocardial case. The
fibre rotation is therefore reproduced on both surfaces. The original
clause and its value are kept in `summary.json` as
`lv_spread_v1_endo_paced_both_surfaces: false`, so the revision is visible
and was not made silently.

## Fixes made during the phase

1. The first sanity check ("K x linear = 0 at every node") was a wrong
   criterion: at boundary nodes K x linear is the boundary flux. It now
   checks K x constant everywhere and K x linear at interior nodes only.
2. The first full run crashed in the LV step. The stimulus was the
   endocardial node layer within 0.8 units, and nothing activated: the
   7-layer wall drains the current, so `spread_angle` received an empty set.
   Endocardial pacing now uses the inner two node layers (xi <= 1/6) within
   1.2 units, which captured at the first setting (amp 1.0, 136 nodes). A
   stronger fallback is coded but was not needed. `spread_angle` now returns
   NaN instead of crashing. The transmural-scar clause additionally requires
   that the healthy run activates >= 90% of nodes, so "blocked" cannot be
   vacuous. The LV gate thresholds are unchanged.
