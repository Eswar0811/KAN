# Phase 7 statements (draft; the authors must confirm every line)

`[AUTHOR: ...]` marks facts that are not in the repository and must not be guessed.

## 1. Ethics and data statement

The study uses simulated data throughout. Two public resources supply anatomy:

> The planar experiments use simulated tissue only. The left-atrial experiments use the public FiberNet atrial model (AGPL-3.0; linked, not redistributed) with simulated activation and a simulated scar. Ten additional atrial shapes were derived from the training set of the 2018 Atrial Segmentation Challenge (late-gadolinium MRI; Xiong et al., 2021), used under the challenge's terms (research use, citation of the challenge paper, no redistribution of the images). Scars and fibre directions on these ten shapes were transferred from the FiberNet atlas; no patient scar was measured. [AUTHOR: the challenge's original ethics approval and consent statement, quoted from its publication; whether your institution requires a waiver or a data-use agreement for this secondary use; the exact licence text of the challenge data.]

Source in the repository: `docs/HEART_PHASE2_LA_MESHES_REPORT.md` ("research use, cite Xiong et al., do not redistribute"), `results/phase4/design.md`.

## 2. FiberNet licence (AGPL-3.0)

- Link to the FiberNet repository in the Data availability section; do not ship `LA_model.vtk`.
- The private Kaggle datasets `kan-corrections-code-v2` to `-v5` contain the mesh. **Remove the mesh before any of them is made public**; none is public now.
- `kaggle/pack_code_for_kaggle.sh` is the script that bundles it; the public release must use a bundle without `data/la_fibernet/`.

## 5. AI-use statement (replace the current one)

> Claude Code (Anthropic) was used to help rerun the experiments, write and test analysis scripts, and draft parts of the manuscript text. The scripts it wrote or changed are `scripts/planar_*`, `scripts/inverse_true_vs_alternative.py`, `scripts/atrium_slow_conduction.py`, `scripts/probe_budget.py`, `scripts/build_paper_numbers.py`, `scripts/annotate_paper_numbers.py`, `scripts/check_paper_numbers.py`, `scripts/phase5_*.py`, `scripts/build_manuscript_draft.py` and the Kaggle notebooks in `kaggle/`. All reported numbers come from `results/paper_numbers.json`, which a script checks for a status and a source file. [AUTHOR: state that the authors read the new scripts, checked the main numbers themselves, and take responsibility for the content; the guide requires you to do this before the statement is true.]

## Still yours (cannot be done from here)

- Phase 7.4: merge `corrections` into `main`, tag a release, archive on Zenodo for a DOI (include the raw result files and, for the 96 slow-family twins, the checkpoints now in a private Kaggle dataset).
- Phase 7.6: send all authors the final file and the list of changed numbers; get written approval.
- Phase 8: check the status of the Journal of Medical and Biological Engineering submission and of JMMB-S-26-02397 and withdraw if open; confirm no ASM/conference version; choose one journal; write the cover letter; submit only after written confirmation.
