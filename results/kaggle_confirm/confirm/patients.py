"""Build the patient atria with the project's own builder and also store where the atlas scar centre falls on each patient."""
import os, runpy
from pathlib import Path
src = Path(os.environ["KAN_REPO"], "scripts/revision2b/patients.py").read_text()
def swap(a, b):
    global src
    assert src.count(a) == 1, a; src = src.replace(a, b)
swap("pace=pace, case=case)", 'pace=pace, case=case, scar_centre=reg["warped"][SC])')
swap("outdir = REPO", '_P, _F, _D, _s, _ = load_la(); _n = np.unique(_F[_s]); SC = int(_n[np.linalg.norm(_P[_n] - _P[_n].mean(0), axis=1).argmin()])\noutdir = REPO')
swap("cases = fetch(NFETCH)", 'cases = sorted(x.name for x in (REPO / "data/la2018").iterdir())[:NFETCH]')
exec(compile(src, "patients_with_scar_centre", "exec"))
