"""Join the per-GPU parts of fix 7c (and 7b if it was split) into one file each."""
import glob
from rev.core import *
for n in ["fix7b_lge_scar", "fix7c_lge_human_cell"] + [x for x in os.environ.get("REV_MERGE", "").split(",") if x]:
    q = "_quick" if QUICK else ""; parts = sorted(glob.glob(str(OUT / f"{n}_part*{q}.json")))
    if parts:
        rows = sum((json.loads(Path(f).read_text()) for f in parts), []); rows.sort(key=lambda r: (r["case"], r.get("k_sd", 0)))
        save(n, rows); print(n, len(parts), "parts,", len(rows), "rows")
