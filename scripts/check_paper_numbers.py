"""Fix 0 check: every section of results/paper_numbers.json has a status and a source that is a file in the repository.
Run before each commit:  python scripts/check_paper_numbers.py   (exit 1 on any problem)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUSES = {"primary", "exploratory", "supplement"}
N = json.loads((ROOT / "results/paper_numbers.json").read_text())
bad = []
for k, sec in N.items():
    if k.startswith("_"):
        continue
    if not isinstance(sec, dict):
        bad.append(f"{k}: not a section")
        continue
    if sec.get("status") not in STATUSES:
        bad.append(f"{k}: status {sec.get('status')!r} is not one of {sorted(STATUSES)}")
    sf = sec.get("source_file")
    if not sf:
        bad.append(f"{k}: no source_file")
    elif not (ROOT / sf).is_file():
        bad.append(f"{k}: source file missing: {sf}")
    if "source" in sec and sec["source"] != sf:
        bad.append(f"{k}: 'source' differs from 'source_file'")
if bad:
    print("FAIL")
    print("\n".join(" - " + b for b in bad))
    sys.exit(1)
print(f"OK: {len([k for k in N if not k.startswith('_')])} sections, all with a status and an existing source file")
