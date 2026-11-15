# Baseline freeze — substitute for `git tag v7-baseline`

This repo has no git in this environment (no `git` binary available locally, and the
working copy was unzipped, not cloned). This file is the freeze record the
seven-item guide's Phase 0 calls for, in place of a git tag.

- **Kaggle notebook:** `eswar08/notebooka138154bb5`, **Version #7** (the mismatch-fix
  run). `/kaggle/working/results/` at that version is the baseline result set.
- **Paper:** `paper_asmscj/manuscript.pdf` and `paper_asmscj/PhysicsLegalForgery_ASMScJ.zip`,
  27 pages, as audited in `paper_asmscj/PHASE_AUDIT_AND_NOVELTY.md`.
- **Gates committed at this freeze:** `configs/seven_items_gates.yaml` (this file and
  that one are committed together; nothing in items 1–7 runs before both exist).
- **Frozen:** 2026-11-09.

Item 4 and Item 5 reuse the Version-7 seeds (100–109 for reference/null twins, 0–4
for attack/patient seeds, 0/1 for probe selection) so new runs are comparable to the
baseline; new seeds are only added for genuinely new twins (Item 5's KAN families),
and are recorded in each run's `summary.json`.
