# What is new compared with the sent draft, where it goes, and why it helps

Sent draft: `PINN_Structural_Blind_Spot_Cardiac_Twins_corrected.pdf` (27 pages, Sections 1 to 5, Tables 1 and 2, Figs. 1 to 9, Online Resource 1 with Tables S1 to S6).
New material: the compiled Revision 2 and 2b manuscript (`manuscript/main.tex`, compiled PDF in `results/kaggle_revision2b_compile/`).

Ready-to-paste text for every row below is in `manuscript/additions_for_corrected_draft.tex`. It contains only new text. Nothing in the sent draft is reworded. The one new reference is in `manuscript/additions_references.bib`.

## Already in the sent draft (not added again)

Propositions 1 and 2; the 96 trained twins; the ensemble Kalman baseline (Table S6); ten patient atria with FiberNet tensors and transferred scars; scar size, site and channel variation; Fenton-Karma on the plane; the probe budget (Table 2, Fig. 9, more than 300 remote probes at 1% timing error); lesion EGM probes; the 2018 challenge as its reference [35].

## New items

| # | New item | Source in the compiled manuscript | Where it goes in the sent draft | Why it helps |
|---|---|---|---|---|
| 1 | Seven robustness checks: retraining with physics terms, mesh and time-step convergence, data from a different model, flexible twin with correction fields, Courtemanche cell on the plane, patchy scar, seven clinical maps | Section 2.8 (Methods) | New Section 2.8, after 2.7 | Answers the first objection a reviewer raises: the result is not an artefact of the grid, the training recipe or the cell model |
| 2 | Probe scaling, registration offset, fibre-error re-reading, scars from late-gadolinium images (methods and the three-class rule) | Section 2.9 (Methods) | New Section 2.9, right after the new 2.8 | Defines the exact probe budget, the offset test and the region-missing / timing / hidden classes, so the new results can be checked |
| 3 | Mesh, time-step, other-model, flexible-twin, human-cell, patchy-scar and clinical-map results, with Table 3 | Section 3.7, first part | New Section 3.8, after Table 2 and before Section 4 | Shows the blind spot survives a change of model and mesh (0.40% rises only to 0.48%), and that a more flexible twin narrows it without closing it |
| 4 | Exact probe budget with a likelihood-ratio test: 100 probes at 2.2 ms, 750 at 2 mm, 4 000 at 5 mm | Section 3.7, "Exact probe budget" | New Section 3.9 | Replaces ">300 and none with position error" by a computed budget, and shows position error limits it more than timing error |
| 5 | Flexible twin re-reading: block and slow tissue called a block at nearly the same rate (gap at most 0.05) | Section 3.7 | New Section 3.9, Fig. 10a | Removes a misreading: the fall in "called conducting" is not the twin telling them apart |
| 6 | Lesion probe with a registration offset | Section 3.7 | New Section 3.9, Fig. 10c | Gives the placement error one lesion probe tolerates (10 mm at 10% noise; three probes at 20%) |
| 7 | Scars from late-gadolinium images, three-class counts, threshold sensitivity | Section 3.7 | New Section 3.9, Fig. 10b | The only result on image-derived scars; it shows near-block twins stay hidden and the result rests on one threshold |
| 8 | Discussion paragraph and Limits paragraph for the new checks | Discussion and Limits | Before and after the sent "The study has limits" paragraph | Keeps the claims in step with the new numbers |
| 9 | Ethics and data-availability additions; one new reference (Courtemanche 1998) | Declarations, references | End of the sent Ethics and Data paragraphs; end of the reference list as [39] | Needed because the new checks use the Zenodo clinical maps and a new cell model |

Numbering inside the additions follows the sent draft: new Sections 2.8, 2.9, 3.8, 3.9, Table 3, Fig. 10. Cross-references use the labels `secAdd1` to `secAdd4`, `tabAdd3`, `figAdd1`.

## Things in the sent draft that the new data contradict (not edited, for you to decide)

1. **Abstract and Section 3.7: "with 2 mm of position error none sufficed".** The exact likelihood-ratio budget needs 750 probes at 2 mm and 4 000 at 5 mm. The omnibus test never reaches 95%, so the old statement is true only for that test. The Discussion addition says this explicitly. You may want to add "for the omnibus test" to the abstract.
2. **Conclusion: "more than 300 remote probes".** Still true for the Table 2 rule, but the likelihood-ratio test needs 100 at exact positions.
3. **Section 3.6 and Table S6.** The new flexible-twin finding is that more freedom lowers "called conducting" only by calling slow tissue a block as often.

## Before submission

- The sent draft's reference numbers differ from the repo's keys: `xiong2021` in the additions is the sent draft's [35].
- Courtemanche 1998 in `additions_references.bib` is marked CHECK: confirm volume and pages.
- Four `\AUTHOR{...}` flags remain in the additions (Zenodo data-paper citation and ethics, challenge data version and licence).
- No source `.tex` of the sent draft was found, and it could not be compiled here. The additions were checked only for balanced braces, matched environments and resolved labels; they have not been compiled inside your draft.
