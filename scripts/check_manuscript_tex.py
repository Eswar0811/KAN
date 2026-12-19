"""Structural checks on manuscript/main.tex (LaTeX is not installed here, so the file cannot be compiled locally)."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
t = (ROOT / "manuscript/main.tex").read_text()
body = re.sub(r"(?<!\\)%.*", "", t)
errs = []
if "@@" in t: errs.append("unresolved @@ placeholder")
if body.count("{") != body.count("}"): errs.append(f"brace imbalance {body.count('{')} vs {body.count('}')}")
for env in set(re.findall(r"\\begin\{(\w+\*?)\}", body)):
    if len(re.findall(r"\\begin\{%s\}" % re.escape(env), body)) != len(re.findall(r"\\end\{%s\}" % re.escape(env), body)):
        errs.append(f"environment {env} unbalanced")
labels = set(re.findall(r"\\label\{([^}]+)\}", body))
for r in set(re.findall(r"\\ref\{([^}]+)\}", body)):
    if r not in labels: errs.append(f"\\ref to missing label {r}")
bib = set(re.findall(r"@\w+\{([^,]+),", (ROOT / "manuscript/references.bib").read_text()))
for grp in re.findall(r"\\(?:cite|nocite)\w*\{([^}]+)\}", body):
    for k in grp.split(","):
        if k.strip() not in bib: errs.append(f"citation key not in references.bib: {k.strip()}")
figs = ROOT / "results/phase5/figures"
for g in re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", body):
    if not (figs / f"{g}.pdf").exists(): errs.append(f"figure missing: {g}.pdf")
print("AUTHOR flags:", len(re.findall(r"\\AUTHOR\{", body)))
out = subprocess.run([sys.executable, str(ROOT / "scripts/check_old_values.py"), str(ROOT / "manuscript/main.tex")], capture_output=True, text=True)
print(out.stdout.strip()[-600:], out.stderr.strip()[-300:])
if out.returncode: errs.append("old-value search failed")
print("\n".join("ERROR: " + e for e in errs) or "STRUCTURE OK (not compiled)")
sys.exit(1 if errs else 0)
