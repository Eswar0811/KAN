"""Fix 5b, re-read. The earlier run scored two things per fibre field and correction setting: how often a REAL block was called
'block', and how often a slowly conducting scar was called 'block'. Compare them, field by field.
If a twin can tell blocked from slow tissue, the first share exceeds the second. Input: the three fix5b_robustness*.json files
(fibre error 15, 10 and 5 degrees; 8 fibre fields x 3 correction settings each), unchanged."""
from rev.core import *
import statistics as st

SRC = Path(os.environ.get("REV_FIX5B", "/kaggle/tmp/fix5b"))
rows = []
for sd, name in ((15, "fix5b_robustness"), (10, "fix5b_robustness_sd10"), (5, "fix5b_robustness_sd5")):
    d = json.loads((SRC / f"{name}.json").read_text())
    for K in sorted({r["correction_fields"] for r in d}):
        sel = [r for r in d if r["correction_fields"] == K]
        for n in (300, 1000, 3000):
            for aware in ("", "_aware"):
                a = [r[f"block_found_{n}{aware}"] for r in sel]; b = [r[f"conducting_called_block_{n}{aware}"] for r in sel]
                gap = [abs(x - y) for x, y in zip(a, b)]
                rows.append(dict(fibre_sd_deg=sd, correction_fields=K, probes=n, mismatch_aware=bool(aware), n_fibre_fields=len(sel),
                                 block_called_block=st.mean(a), slow_called_block=st.mean(b), gap_mean=st.mean(gap), gap_max=max(gap),
                                 per_field=[dict(seed=r["seed"], block=x, slow=y) for r, x, y in zip(sel, a, b)]))
save("fix5b_discrimination", rows)
for r in rows:
    if not r["mismatch_aware"] and r["probes"] == 1000:
        print(f"sd {r['fibre_sd_deg']:2d} K {r['correction_fields']:2d}: block->block {r['block_called_block']:.2f}  slow->block {r['slow_called_block']:.2f}  gap {r['gap_mean']:.2f} (max {r['gap_max']:.2f})")
