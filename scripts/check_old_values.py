"""Phase 6, step 7: search text files for values and terms that must not survive the correction.

Usage: python scripts/check_old_values.py FILE [FILE ...]      (text, markdown, tex; for a PDF, extract the text first)
Exit 1 if any hit. Every hit needs a look by eye: a number such as 126 can legitimately appear in a reference.
"""
import re, sys

NUMBERS = ["4854", "2844", "1879", "541-fold", "126", "402-fold", "3250", "145 times", "0.611", "0.958", "0.961",
           "28.1", "27.8", "r = 0.26", "7.5 times", "244-fold", "204-fold", "2.23"]
PHRASES = ["synthetic twin", "structural blind spot", "real left-atrial", "real left atrial"]


def hits(text):
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        for n in NUMBERS:
            if re.search(r"(?<![\d.])" + re.escape(n) + r"(?![\d])", line):
                out.append((i, n, line.strip()[:140]))
        for ph in PHRASES:
            if ph.lower() in line.lower():
                out.append((i, ph, line.strip()[:140]))
    return out


if __name__ == "__main__":
    bad = 0
    for f in sys.argv[1:]:
        h = hits(open(f, errors="ignore").read())
        print(f"{f}: {len(h)} hit(s)")
        for i, n, l in h:
            print(f"  line {i}: [{n}] {l}")
        bad += len(h)
    sys.exit(1 if bad else 0)
