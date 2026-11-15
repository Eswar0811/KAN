"""Download the 2018 Atrial Segmentation Challenge training set (100 cases,
cropped + normalised `mri_norm2.h5`) from github.com/yulequan/UA-MT into
data/la2018/<case>/mri_norm2.h5. Skips files already present. ~270 MB.

The challenge data's own terms apply: use for research, cite Xiong et al.
2021 (MedIA 67:101832), do not redistribute.

Usage: python scripts/fetch_la2018.py [max_cases]
"""
from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
API = "https://api.github.com/repos/yulequan/UA-MT/contents/data/2018LA_Seg_Training%20Set"
RAW = "https://raw.githubusercontent.com/yulequan/UA-MT/master/data/2018LA_Seg_Training%20Set/{case}/mri_norm2.h5"


def main(max_cases: int | None = None) -> list[str]:
    cases = sorted(e["name"] for e in json.load(urllib.request.urlopen(API)) if e["type"] == "dir")
    cases = cases[:max_cases] if max_cases else cases
    out = REPO_ROOT / "data" / "la2018"
    for i, case in enumerate(cases):
        dest = out / case / "mri_norm2.h5"
        if dest.exists() and dest.stat().st_size > 0:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(RAW.format(case=urllib.parse.quote(case)), dest)
        print(f"[{i + 1}/{len(cases)}] {case} {dest.stat().st_size / 1e6:.1f} MB", flush=True)
    print(f"{len(cases)} cases in {out}")
    return cases


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
