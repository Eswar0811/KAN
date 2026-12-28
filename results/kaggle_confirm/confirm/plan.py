"""The locked plan: every choice that could bias the result is fixed here BEFORE any test result is seen."""
import json, hashlib, os
QUICK = os.environ.get("REV_QUICK", "0") == "1"
D_STAR = 2.5e-4
B_DESIGN = [0.05, 0.1, 0.2, 0.4, 0.7]                       # slow scars the twin's library contains
B_TEST = [0.03, 0.07, 0.15, 0.3, 0.55]                      # slow scars used only for testing
B_NEAR = 0.1                                                 # scars below 10 % of healthy are "near-block": reported apart, not part of the pass rule
if QUICK: B_DESIGN, B_TEST = [0.1, 0.4], [0.15]
# one condition = one way in which the real tissue differs from the twin
def c(name, role, cell="AP", fibre=0, cond=1.0, pace=0, k=8.0, a=0.15, ring=0, height=1.0):
    return dict(name=name, role=role, cell=cell, fibre=fibre, cond=cond, pace=pace, k=k, a=a, ring=ring, height=height)
FIBER = [
    c("nominal", "library"), c("lib_k7", "library", k=7), c("lib_k9", "library", k=9),
    c("lib_a13", "library", a=.13), c("lib_a17", "library", a=.17),
    c("dev_fibre+10", "dev", fibre=10), c("dev_fibre-10", "dev", fibre=-10), c("dev_cond0.85", "dev", cond=.85),
    c("dev_cond1.15", "dev", cond=1.15), c("dev_pace2", "dev", pace=2), c("dev_height2", "dev", height=2.0),
    c("dev_mix", "dev", fibre=10, cond=.85, pace=2, k=9),
    c("A_fibre+20", "testA", fibre=20), c("A_fibre-20", "testA", fibre=-20), c("A_cond0.7", "testA", cond=.7),
    c("A_cond1.4", "testA", cond=1.4), c("A_pace5", "testA", pace=5), c("A_k6", "testA", k=6), c("A_k10", "testA", k=10),
    c("A_a11", "testA", a=.11), c("A_scar+1", "testA", ring=1), c("A_scar-1", "testA", ring=-1),
    c("A_height0.5", "testA", height=.5), c("A_height3", "testA", height=3.0),
    c("A_mix1", "testA", fibre=20, cond=.7, pace=5, k=10, ring=1), c("A_mix2", "testA", fibre=-20, cond=1.4, pace=5, k=6, ring=-1),
    c("dev_human", "dev", cell="CRN"), c("B_human_fibre20", "testB", cell="CRN", fibre=20),
    c("B_human_cond0.7", "testB", cell="CRN", cond=.7), c("dev_human_mix", "dev", cell="CRN", fibre=-20, cond=.7, pace=5, ring=1),
    c("B_human_mix", "testB", cell="CRN", fibre=20, cond=1.3, pace=5, ring=-1)]
# every patient atrium gets two lesions: a compact disc (as large as the FiberNet scar) and the scar seen on its own image
DEV_PATIENTS = ("06SR5RBR", "0RZDK210")                       # seen while the rule was designed, so used only for calibration
DISC_RADIUS_MM = 9.2                                          # area about 267 mm2
PATIENT = [c("nominal", "library"), c("lib_k7", "library", k=7), c("lib_k9", "library", k=9), c("lib_a13", "library", a=.13), c("lib_a17", "library", a=.17),
           c("human", "test", cell="CRN"), c("human_mix", "test", cell="CRN", fibre=20, cond=.7, pace=5)]
if QUICK:
    keep = {"nominal", "lib_k9", "dev_cond0.85", "dev_fibre+10", "A_mix1", "A_k10", "dev_human", "human"}
    FIBER, PATIENT = [x for x in FIBER if x["name"] in keep], [x for x in PATIENT if x["name"] in keep]
def role_of(tag, cd):
    """testC: compact scars on patients; testD: image-based scars; the design patient is development only."""
    if cd["role"] != "test": return cd["role"]
    return "dev" if any(q in tag for q in DEV_PATIENTS) else ("testC" if tag.endswith("disc") else "testD")
RULE = dict(block_min_silent=0.90, conducting_max_silent=0.01, min_predicted_separation=0.08, min_sites=(4 if QUICK else 10), primary=dict(method="shape", library="ensemble", probes=10, noise="white10"), probes=[1, 3, 6, 10], timing_probes=[100, 300],
            timing_sd_ms=2.2, alpha=0.05, clock="offset and speed ratio from 20 remote activation times", lag_ms=40, window_ms=[60, 120], repeats=(100 if QUICK else 500), sites=(24 if QUICK else 120), offset_mm=3.0,
            pass_if="worst wrong-call share <= 10% and median correct share >= 80% over all test conditions on testable lesions, and at least half of the testC lesions testable, for block and for slow scar with b >= 0.1")
def digest():
    s = json.dumps([B_DESIGN, B_TEST, B_NEAR, FIBER, PATIENT, DEV_PATIENTS, DISC_RADIUS_MM, RULE], sort_keys=True); return hashlib.sha256(s.encode()).hexdigest()
if __name__ == "__main__":
    out = os.environ["REV_OUT"]; json.dump(dict(sha256=digest(), b_design=B_DESIGN, b_test=B_TEST, b_near=B_NEAR, fiber=FIBER, patient=PATIENT, rule=RULE), open(out + "/locked_plan.json", "w"), indent=1)
    print("plan locked, sha256", digest()[:16], "|", len(FIBER), "FiberNet conditions,", len(PATIENT), "per patient")
