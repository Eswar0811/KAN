"""Build kaggle/kaggle_revision2_cpu.ipynb from the files in scripts/revision2/. Run: python scripts/revision2/build_notebook.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["core", "fix2_probe_scaling", "fix5b_reread", "fix8_misregistered_probe", "patients", "lge", "fix7b_lge_scar", "fix7c_lge_human_cell", "collect2"]

def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(keepends=True)}
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}

cells = [md("""# Revision 2 (CPU): fixes 2, 7b, 7c, 8 and the fix 5b re-reading

Settings: **Accelerator None**, **Internet on**. Set `QUICK = True` in the next cell for a ~20 minute test; then set it to `False` and **Save Version > Save & Run All (Commit)**.

Outputs in `rev_out.zip`: `fix2_probe_scaling.json`, `fix5b_discrimination.json`, `fix7b_lge_scar.json`, `fix7c_lge_human_cell.json`, `fix8_misregistered_probe.json`, `revision2_numbers.json`, `revision_main_figure.png`, `REVISION2_RESULTS.md`.
Every result is exploratory (designed after earlier results on the same atrium). The patient images are the 2018 Atrial Segmentation Challenge training set (research use; cite Xiong et al. 2021, MedIA 67:101832) and are not redistributed."""),
 code('''# Cell 1: code and data. Set QUICK = True for a short test.
import os, subprocess, sys, pathlib, urllib.request, time
QUICK = False
REPO, OUT, TMP = "/kaggle/tmp/KAN", "/kaggle/working/rev_out", "/kaggle/tmp"
for d in (REPO, "/kaggle/working/rev", OUT, TMP + "/fix5b"): os.makedirs(d, exist_ok=True)
def sh(c, cwd=None): print("$", c[:150]); subprocess.run(c, shell=True, check=True, cwd=cwd)
sh("git init -q && (git remote add origin https://github.com/Eswar0811/KAN.git || true) && "
   "git fetch -q --depth 1 origin 2b6beb0edbbef190581b3370b259dacf22711662 && git checkout -q -f FETCH_HEAD", REPO)
sh(f"{sys.executable} -m pip install -q meshio h5py scikit-image pyacvd pyvista pycpd")
def get(url, dest):
    for i in range(4):
        try: urllib.request.urlretrieve(url, dest); return
        except Exception as e: print("retry", url[-50:], e); time.sleep(5)
    raise RuntimeError("download failed: " + url)
vtk = pathlib.Path(REPO, "data/la_fibernet/LA_model.vtk"); vtk.parent.mkdir(parents=True, exist_ok=True)
get("https://raw.githubusercontent.com/fsahli/FiberNet/master/data/LA_model.vtk", vtk)
RAW = "https://raw.githubusercontent.com/Eswar0811/KAN/main/results/"
get(RAW + "kaggle_rerun2/atrium_slow_conduction/atrium_family.npz", TMP + "/atrium_family.npz")
for n in ("fix5b_robustness", "fix5b_robustness_sd10", "fix5b_robustness_sd5"): get(RAW + f"kaggle_revision/{n}.json", f"{TMP}/fix5b/{n}.json")
open("/kaggle/working/rev/__init__.py", "w").close()
BASE = dict(os.environ, KAN_REPO=REPO, REV_OUT=OUT, REV_QUICK="1" if QUICK else "0", PYTHONPATH="/kaggle/working:" + REPO,
            REV_FAMILY=TMP + "/atrium_family.npz", REV_FIX5B=TMP + "/fix5b", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", REV_DEVICE="cpu")
def run_group(jobs, slots=2):
    """Start jobs in order, `slots` at a time. A failure does not stop the others; its log is kept in rev_out."""
    todo, busy, bad = list(jobs), {}, []
    while todo or busy:
        while todo and len(busy) < slots:
            tag, name, extra = todo.pop(0); log = open(f"{OUT}/{tag}.log", "w")
            busy[tag] = (time.time(), subprocess.Popen([sys.executable, "-m", "rev." + name], cwd="/kaggle/working", env=dict(BASE, **extra), stdout=log, stderr=subprocess.STDOUT))
        for tag in list(busy):
            t0, p = busy[tag]
            if p.poll() is not None:
                print(f"{tag}: {'ok' if p.returncode == 0 else 'FAILED'} ({time.time() - t0:.0f}s)"); busy.pop(tag)
                if p.returncode: bad.append(tag); print(open(f"{OUT}/{tag}.log").read()[-1500:])
        time.sleep(5)
    return bad'''),
 ]
for f in FILES:
    cells.append(code(f"%%writefile /kaggle/working/rev/{f}.py\n" + (HERE / f"{f}.py").read_text()))
cells += [code('''# Run. Group 1: build the patient atria (slow) while the solver-level jobs run next to it.
bad = run_group([("patients", "patients", {}), ("fix8", "fix8_misregistered_probe", {}), ("fix2", "fix2_probe_scaling", {}), ("fix5b_reread", "fix5b_reread", {})])
print("group 1 failed:", bad)'''),
 code('''# Group 2: LGE scars on the patient atria (Aliev-Panfilov, then human atrial cell in single precision)
bad2 = run_group([("fix7b", "fix7b_lge_scar", {}), ("fix7c", "fix7c_lge_human_cell", {"REV_DTYPE": "32"})])
print("group 2 failed:", bad2)'''),
 code('''run_group([("collect2", "collect2", {})], slots=1)
sh("rm -f rev_out.zip && zip -qr rev_out.zip rev_out rev", "/kaggle/working")
print(open(OUT + "/REVISION2_RESULTS.md").read())''')]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = HERE.parents[1] / "kaggle" / "kaggle_revision2_cpu.ipynb"
out.write_text(json.dumps(nb, indent=1)); print("wrote", out, len(cells), "cells")
