"""Revision 2b follow-up. Did fix 7c's 350 ms limit change the human-cell counts? Compares the 600 ms rerun with the
350 ms run (results/kaggle_revision2b), and adds fix 7b at stricter scar thresholds (k = 2.5, 3 SD above the blood pool).
Writes T600_CHECK.md and t600_numbers.json. Exploratory."""
from rev.core import *

IN = Path(os.environ.get("REV_IN", "/kaggle/tmp/in"))
REGION = int(os.environ.get("REV_REGION_NODES", 20)); BS = ("0.05", "0.1", "0.2", "0.4", "0.7")
q_ = "_quick" if QUICK else ""
load = lambda f: json.loads(Path(f).read_text()) if Path(f).exists() else None
old, new = load(IN / "fix7c_lge_human_cell.json"), load(OUT / f"fix7c_lge_human_cell_T600{q_}.json")
b7, b7k = load(IN / "fix7b_lge_scar.json"), load(OUT / f"fix7b_lge_scar_k{q_}.json")


def cat(q, b):
    if q["remote_region_missed"][b] >= REGION: return "region"
    v = q["remote_ms"][b]
    return "timing" if v is not None and v > 2.2 else "hidden"


def counts(rows, k=None):
    v = [q for q in rows if "remote_ms" in q and q["healthy_all_active"] and (k is None or q["k_sd"] == k)]
    return len(v), {b: {c: sum(cat(q, b) == c for q in v) for c in ("region", "timing", "hidden")} for b in BS}


fmt = lambda n, c: f"{n} valid | " + " | ".join(f"{c[b]['region']}/{c[b]['timing']}/{c[b]['hidden']}" for b in BS)
md = ["# Fix 7c at 600 ms, and fix 7b at stricter scar thresholds" + (" (QUICK TEST)" if QUICK else ""), "",
      f"Counts per b are region missing / timing > 2.2 ms / hidden, over valid atria (healthy tissue activates every node). Region = at least {REGION} remote nodes.", "",
      "| run | valid | " + " | ".join(f"b={b}" for b in BS) + " |", "|" + " --- |" * (len(BS) + 2)]
num = {}
for lab, rows, k in (("human cell, 350 ms", old, None), ("human cell, 600 ms", new, None), ("AP, k=2", b7, None), ("AP, k=2.5", b7k, 2.5), ("AP, k=3", b7k, 3.0)):
    if rows:
        n, c = counts(rows, k); md.append(f"| {lab} | {fmt(n, c)} |")
        tag = lab.replace(" ", "").replace(",", "_").replace("=", "")
        num[f"{tag}_valid_atria"] = n
        for b in BS:
            for cc in ("region", "timing", "hidden"): num[f"{tag}_b{b}_{cc}"] = c[b][cc]
md += [""]
if old and new:
    o = {q["case"]: q for q in old if "remote_ms" in q}
    md += ["## Per atrium, human cell: 350 ms -> 600 ms", "",
           "| case | healthy ms | valid | missing-region nodes b=0.05 / 0.1 / 0.4 | remote ms b=0.05 / 0.4 | category b=0.05 / 0.4 |", "| --- | --- | --- | --- | --- | --- |"]
    f2 = lambda x: "-" if x is None else f"{x:.2f}"
    for q in new:
        if "remote_ms" not in q: md.append(f"| {q['case'][:6]} | {q.get('error') or q.get('note')} | | | | |"); continue
        p = o.get(q["case"])
        two = lambda g: f"{g(p) if p else '-'} -> {g(q)}"
        md.append(f"| {q['case'][:6]} | {two(lambda r: '%.0f' % r['healthy_total_ms'])} | "
                  f"{two(lambda r: 'yes' if r['healthy_all_active'] else 'no (%d)' % r['healthy_inactive'])} | "
                  f"{two(lambda r: '/'.join(str(r['remote_region_missed'][b]) for b in ('0.05', '0.1', '0.4')))} | "
                  f"{two(lambda r: f2(r['remote_ms']['0.05']) + ' / ' + f2(r['remote_ms']['0.4']))} | "
                  f"{two(lambda r: cat(r, '0.05') + ' / ' + cat(r, '0.4'))} |")
        if q["healthy_all_active"]: assert q["remote_twin_missed"]["0.4"] <= 5, f"{q['case']}: twin misses nodes the block activates"
    md += ["", "Reading: if the b = 0.05 twin still leaves the walled-off regions unreached at 600 ms, slow tissue at that conductivity fails to",
           "conduct in the human cell (it acts as block, so 'hidden' stands). If it now reaches them, the 350 ms counts were cut short: use the 600 ms row."]
(OUT / "T600_CHECK.md").write_text("\n".join(md)); print("\n".join(md))
(OUT / "t600_numbers.json").write_text(js({k: dict(value=v, status="exploratory", source="results/kaggle_revision2b_t600/") for k, v in num.items()}, indent=1))
