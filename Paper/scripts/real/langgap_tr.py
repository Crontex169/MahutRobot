#!/usr/bin/env python3
"""
LangGap (2603.00592) new tasks of LIBERO-Goal and LIBERO-Spatial ("extended": same scenes, tasks not in training),
with Turkish translations (TranslateGemma + glossary, as para_tr.py). Used as the matcher's refusal test: none of
them is in the checkpoint's task list, so the right answer is a refusal.

Usage (from Paper/, lerobot venv): python scripts/real/langgap_tr.py [--device cpu]
Needs the LangGap repo at /home/deniz/Ortak/ext/langgap (MIT).
Output: data/real/langgap_ext_tr.json  (list of {suite, file, en, tr})
"""

import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from para_tr import tgemma_en2tr  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LANGGAP = "/home/deniz/Ortak/ext/langgap/data/bddl_files"
OUT = os.path.join(ROOT, "data/real/langgap_ext_tr.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    rows = []
    for suite in ("libero_goal", "libero_spatial"):
        for f in sorted(glob.glob(os.path.join(LANGGAP, suite, "extended", "*", "*.bddl"))):
            en = re.search(r"\(:language (.*?)\)", open(f, encoding="utf-8").read()).group(1).strip()
            rows.append({"suite": suite, "file": os.path.relpath(f, LANGGAP), "en": en})
    print(len(rows), "tasks")
    tr = tgemma_en2tr([r["en"] for r in rows], args.device, [], lambda _: None)
    for r, t in zip(rows, tr):
        r["tr"] = t
    json.dump(rows, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
