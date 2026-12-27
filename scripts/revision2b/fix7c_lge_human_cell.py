"""Fix 7c (corrected). As 7b with the Courtemanche human atrial cell (ms, mm; fast-axis conductivity 0.2 mm2/ms as in fix 5).
The patient mesh (about 1 mm edges) is refined once to about 0.5 mm: on the unrefined mesh this cell fails to propagate even in
healthy tissue (06SR5R: 532 of 9,096 nodes never activate; refined: all activate, 213 ms). Every row records whether healthy
tissue activated every node; rows where it did not are invalid."""
from rev.lge_run import *
REFINE = int(os.environ.get("REV_REFINE", 1))
T = float(os.environ.get("REV_T", 350))                              # ms of simulated time; 350 in the first 2b run
NAME = "fix7c_lge_human_cell" + (f"_T{T:g}" if "REV_T" in os.environ else "")
save(NAME + os.environ.get("REV_PART", ""), run(CRN, "CRN", refine=REFINE, T=T, dt=0.02, scale_D=0.2, units_ms=1.0))
