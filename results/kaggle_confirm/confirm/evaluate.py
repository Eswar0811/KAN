"""Calibrate on the development conditions, then open the test conditions once."""
import csv, json, sys, zlib
from confirm.decide import *
from confirm.bank import OUT
def main():
    plan = json.load(open(OUT / "locked_plan.json")); assert plan["sha256"] == PL.digest(), "the plan was changed after it was locked"
    f = OUT / "argo_noise.npz"; bank = dict(np.load(f)) if f.exists() else None; kinds = ["white10", "white20"] + (["argo"] if bank else [])
    R, pr = PL.RULE["repeats"], PL.RULE["probes"]; rows, thr, sites = [], {}, []
    tags = ["fibernet"] + sorted({p.name.split("__")[0] for p in BANKS.glob("pt_*__nominal.npz")})
    need = lambda t: [f"{t}__{c['name']}.npz" for c in (PL.FIBER if t == "fibernet" else PL.PATIENT)]
    missing = [q for t in tags for q in need(t) if not (BANKS / q).exists()]
    if missing: print("INCOMPLETE, still to simulate:", len(missing), missing[:5], flush=True)
    tags = [t for t in tags if all((BANKS / f"{t}__{c['name']}.npz").exists() for c in (PL.FIBER if t == "fibernet" else PL.PATIENT) if c["role"] == "library")]
    for lib in ("single", "ensemble"):
        tw = {}; raw = {}
        for tag in tags:
            suffix = "" if tag == "fibernet" else ", " + tag.split("_")[-1]
            tw[tag] = Twin(tag, lib)
            if lib == "single": sites.append(dict(anatomy=tag, informative=len(tw[tag].good), sites=tw[tag].S, testable=bool(tw[tag].testable)))
            for cd in (PL.FIBER if tag == "fibernet" else PL.PATIENT):
                if PL.role_of(tag, cd) == "library" or not (BANKS / f"{tag}__{cd['name']}.npz").exists(): continue
                z = load(tag, cd["name"]); S = tw[tag].S
                for j, b in enumerate(z["bs"]):
                    is_block = j == 0
                    if PL.role_of(tag, cd) == "dev" and round(float(b), 6) in PL.B_TEST: continue             # held-out b never touch calibration
                    if PL.role_of(tag, cd) != "dev" and not is_block and round(float(b), 6) not in PL.B_TEST: continue
                    silent = float((~np.isfinite(z["act"][z["sites"], j])).mean())
                    if (is_block and silent < PL.RULE["block_min_silent"]) or (not is_block and silent > PL.RULE["conducting_max_silent"]):                 # label by what the tissue did
                        rows.append(dict(library=lib, anatomy=tag, condition=cd["name"] + suffix, role=PL.role_of(tag, cd), b=float(b), note=f"excluded: partly blocked tissue, {silent:.0%} of sites silent")); continue
                    sd = lambda t: np.random.default_rng(zlib.crc32(f"{tag}{cd['name']}{b}{t}".encode()))
                    ref = np.median(np.ptp(z["egm"][j, S * 4:], axis=-1))
                    for k in kinds:
                        r = sd(k); X, rms = noisy(z, j, S, k, r, R, bank); ev = tw[tag].evidence(tw[tag].align(X, z["act"][:, j], r), rms, ref, r, pr)
                        for (m, p), v in ev.items(): raw[tag, cd["name"] + suffix, PL.role_of(tag, cd), round(float(b), 6), m, p, k] = v
                    for (m, p), v in tw[tag].timing(z["act"][:, j], sd("t"), PL.RULE["timing_probes"], R).items(): raw[tag, cd["name"] + suffix, PL.role_of(tag, cd), round(float(b), 6), m, p, "2.2ms"] = v
            print(lib, tag, "done", flush=True)
        for m, p, k in sorted({q[4:] for q in raw}):
            # one threshold per method and probe number, set at 10% white noise (timing: 2.2 ms), used unchanged for all noise types
            cal = [(q[3] == PL.D_STAR, *v) for q, v in raw.items() if q[2] == "dev" and (q[3] == PL.D_STAR or q[3] >= PL.B_NEAR) and q[4:6] == (m, p) and q[6] in ("white10", "2.2ms")]
            th = thr[f"{lib}|{m}|{p}"] = thresholds(cal, PL.RULE["alpha"])
            for q, v in raw.items():
                if q[4:] != (m, p, k): continue
                a = answer(*v, th); blk = q[3] == PL.D_STAR; good = (a == 1) if blk else (a == -1); bad = (a == -1) if blk else (a == 1)
                rows.append(dict(library=lib, anatomy=q[0], condition=q[1], role=q[2], b=q[3], truth="block" if blk else "conducting", method=m, probes=p, noise=k,
                                 correct=float(good.mean()), wrong=float(bad.mean()), undecided=float((a == 0).mean()), evidence_median=float(np.median(v[0]))))
    keys = ["library", "anatomy", "condition", "role", "b", "truth", "method", "probes", "noise", "correct", "wrong", "undecided", "evidence_median", "note"]
    with open(OUT / "results_all.csv", "w", newline="") as h: w = csv.DictWriter(h, keys); w.writeheader(); w.writerows(rows)
    json.dump(thr, open(OUT / "thresholds.json", "w"), indent=1); summarise(rows, thr, sites)
def summarise(rows, thr, sites):
    P = PL.RULE["primary"]; L = ["# Confirmation test: results", "", "Share of repeats; worst = the worst condition and slow-scar value (block, and slow scar with b of 0.1 or more).", ""]; S = {}
    ok = [r for r in rows if "method" in r and (r["truth"] == "block" or r["b"] >= PL.B_NEAR)]; close = [r for r in rows if "method" in r and r not in ok]
    def pick(role, **k): return [r for r in ok if r["role"] == role and all(r[a] == b for a, b in k.items())]
    for role in ("dev", "testA", "testB", "testC", "testD"):
        L += [f"## {role}", "", "| Method | Library | Probes | Noise | Median correct | Worst wrong: block missed | Worst wrong: slow called block | Median undecided |", "|---|---|---|---|---|---|---|---|"]
        for m, p, k in [("timing", 100, "2.2ms"), ("timing", 300, "2.2ms")] + [(m, p, k) for m in ("amplitude", "shape, any site", "shape") for p in PL.RULE["probes"] for k in ("white10", "white20", "argo")]:
            for lib in ("single", "ensemble"):
                q = pick(role, method=m, probes=p, noise=k, library=lib)
                if not q: continue
                w1 = max([r["wrong"] for r in q if r["truth"] == "block"], default=float("nan")); w2 = max([r["wrong"] for r in q if r["truth"] != "block"], default=float("nan"))
                s = dict(median_correct=float(np.median([r["correct"] for r in q])), worst_block_missed=w1, worst_false_block=w2, median_undecided=float(np.median([r["undecided"] for r in q])), n=len(q)); S[f"{role}|{m}|{lib}|{p}|{k}"] = s
                L.append(f"| {m} | {lib} | {p} | {k} | {s['median_correct']:.2f} | {w1:.2f} | {w2:.2f} | {s['median_undecided']:.2f} |")
        L.append("")
    t = [r for r in ok if r["role"].startswith("test") and all(r[a] == P[a] for a in P)]
    if not t: print("no test condition present yet"); (OUT / "RESULTS.md").write_text("\n".join(L)); return
    worst = max(t, key=lambda r: r["wrong"]); med = float(np.median([r["correct"] for r in t]))
    roles = sorted({r["role"] for r in t}); discs = [q["testable"] for q in sites if q["anatomy"].endswith("disc") and not any(d in q["anatomy"] for d in PL.DEV_PATIENTS)]
    go = bool(worst["wrong"] <= .10 and med >= .80 and (not discs or np.mean(discs) >= .5))
    v = f"PRIMARY RULE {'PASSED' if go else 'NOT PASSED'}: median correct {med:.2f}; worst wrong {worst['wrong']:.2f} ({worst['anatomy']}, {worst['condition']}, b={worst['b']}); tests present: {', '.join(roles)}; compact patient lesions testable: {sum(discs)} of {len(discs)}"
    L += ["## Can the lesion be tested? (from the twin alone, before any recording)", "", "| Anatomy and lesion | Informative sites | Sites tried | Testable |", "|---|---|---|---|"] + [f"| {q['anatomy']} | {q['informative']} | {q['sites']} | {'yes' if q['testable'] else 'no'} |" for q in sites] + [""]
    L += ["## Near-block scar (b below 0.1): the resolution limit, not part of the pass rule", "", "| Set | Anatomy | Condition | b | Correct | Called block | Undecided |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['role']} | {r['anatomy']} | {r['condition']} | {r['b']} | {r['correct']:.2f} | {r['wrong']:.2f} | {r['undecided']:.2f} |" for r in close if r["role"].startswith("test") and all(r[a] == P[a] for a in P)] + [""]
    ex = [r for r in rows if "note" in r and r["library"] == "single"]; L += ["## Verdict", "", v, "", f"Runs excluded because the tissue did not behave as labelled: {len(ex)}", ""] + [f"- {r['anatomy']} {r['condition']} b={r['b']}: {r['note']}" for r in ex]
    json.dump(dict(verdict=v, passed=go, plan_sha256=PL.digest(), quick=PL.QUICK, testable=sites, summary=S, thresholds=thr), open(OUT / "summary.json", "w"), indent=1)
    (OUT / "RESULTS.md").write_text("\n".join(L)); print("\n".join(L))
if __name__ == "__main__": main()
