# Heart simulation, Phase 2: patient LA surfaces (Gate 2)

Guide: `HEART_SIMULATION_IMPLEMENTATION_GUIDE.md`, Phase 2. Run on Kaggle CPU
(notebook `eswar08/notebook31625963a3`, 2026-11-04); numbers transcribed from
that run's `results/la_meshes/summary.json`.

## Data

2018 Atrial Segmentation Challenge training set, 100 LGE-MRI cases with LA
labels, fetched by `scripts/fetch_la2018.py` from the UA-MT repository
(github.com/yulequan/UA-MT, `data/2018LA_Seg_Training Set/<case>/mri_norm2.h5`;
cropped and normalised, ~270 MB, downloaded in ~1 min). These files store no
voxel spacing, so the challenge's documented 0.625 mm isotropic spacing (Xiong
et al. 2021) is used and recorded as `spacing_source`; the guide's "read
spacing from the .nrrd header" rule cannot be followed for this copy.
Sanity check on the assumption: every volume has 88 slices and the LA spans
52-60 of them (33-37 mm antero-posterior); left-right extent incl. PVs
95-111 mm; median LA volume 50 mL (20.7-126.0). The challenge's own
terms apply: research use, cite Xiong et al., do not redistribute.

## Pipeline (`src/data/la_mesh_pipeline.py`)

Marching cubes (repo's `segmentation_to_surface_mesh`, step 1) -> largest
component -> Taubin smoothing (30 iter, pass band 0.05) -> pyacvd clustering to
a 1.0 mm target edge (no subdivision: `subdivide(1)` took > 2 min for one case;
without it ~10 s/case) -> triangle quality, non-manifold and boundary-edge
checks -> `data/processed/miccai_la/<case>/surface.vtk`.

## Gate 2 (first 30 cases)

| Check | Result | Target |
|---|---|---|
| Cases meshed | 30/30, 0 failures | >= 20 |
| Median surface area | **100.2 cm2** (55.98-175.96) | 60-150; FiberNet 87.1 |
| Median mean edge | 1.034 mm | 0.8-1.2 mm (30/30 in range) |
| Non-manifold edges | 0 in 30/30 | 0 |
| 1st-percentile triangle quality > 0.3 | 30/30 | n/a |
| Minimum triangle quality > 0.3 | 27/30 | > 0.3 |
| Closed surface (no boundary edges) | 26/30 | single loop per orifice after clipping |
| **Passing every check** | **25/30** | all retained cases |
| Gallery | `results/la_meshes/gallery.png` (6 cases) | 6 cases |
| PV / MV clipping, boundary labels, pacing landmarks | **not done** | Steps 2.2.4, 2.3 |

Excluded (fail at least one check): `2XL5HSFSE93RMOJDRGR4` (31 boundary edges),
`5BHTH9RHH3PQT913I59W` (142 boundary edges), `5UB5KFD2PK38Z4LS6W80` (qmin
0.224, 67 boundary edges), `6799D6LEBH3NSRV1KH27` (qmin 0.222, 27 boundary
edges), `7FUCNXB39F78WTOP5K71` (qmin 0.293). The holes come from pyacvd's
cluster mesh; hole filling (e.g. pymeshfix) or a slightly finer target would
likely recover them.

**Status:** the numeric parts of Gate 2 pass on the 25 retained cases (>= 20,
median area in range, all retained cases pass quality). Gate 2 is not fully
met: PV/MV clipping with labelled boundary loops and the Bachmann's-bundle /
CS pacing landmarks are not implemented, and the surfaces are closed.

## Outputs

`results/la_meshes/{summary.json, report.md, gallery.png}` and the 30
`surface.vtk` files exist only in the Kaggle draft session; not copied to this
machine.

## Process note

Cells are typed into Kaggle by hand-transcription. One base64 payload was
mistyped twice (an `i` became `o`; tarfile extracted it silently, the second
time gzip's CRC caught it). Files are now sent as plain text via `%%writefile`
and checked against a local SHA-256 before running.
