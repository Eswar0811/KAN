"""Fix 7b (rerun). Ten patient atria with their own LGE scar, Aliev-Panfilov as in the paper, the patient mesh as built."""
from rev.lge_run import *
save("fix7b_lge_scar" + os.environ.get("REV_PART", ""), run(AP, "AP", refine=0, T=60.0, dt=0.004, scale_D=1.0, units_ms=MS))
