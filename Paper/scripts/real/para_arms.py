#!/usr/bin/env python3
"""
Instruction files for the Turkish LIBERO-Para fix arms, on the fixed sample of para_sample.py (same episodes):
  PARA_TR2EN   Turkish -> English with NLLB (best translator on the robot, result_tables.md B8)
  PARA_MATCH   Turkish -> nearest training sentence with the LaBSE matcher (best offline matcher), no refusal
Usage (from Paper/, lerobot venv): python scripts/real/para_arms.py [--device cuda]
Output: data/real/para/libero_goal_para_{tr2en,match}.json  {task: [K instructions]}
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from translate_compare import nllb  # noqa: E402
from matcher import EmbedMatcher  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data/real/para")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    tr = json.load(open(os.path.join(D, "libero_goal_para_tr.json"), encoding="utf-8"))
    tasks = list(tr)
    flat = [t for k in tasks for t in tr[k]]
    k = len(tr[tasks[0]])
    regroup = lambda xs: {task: xs[i * k:(i + 1) * k] for i, task in enumerate(tasks)}  # noqa: E731
    dump = lambda name, obj: json.dump(obj, open(os.path.join(D, name), "w", encoding="utf-8"),  # noqa: E731
                                       ensure_ascii=False, indent=1)

    if not os.path.exists(os.path.join(D, "libero_goal_para_match.json")):
        goal = list(json.load(open(os.path.join(ROOT, "data/real/libero_goal_tr.json"), encoding="utf-8")))
        res = EmbedMatcher("labse", args.device).match(flat, goal)
        m = regroup([p for p, _ in res])
        dump("libero_goal_para_match.json", m)
        print("match accuracy on sample:", sum(p == t for t in tasks for p in m[t]) / len(flat))
    if not os.path.exists(os.path.join(D, "libero_goal_para_tr2en.json")):
        out = []
        for i in range(0, len(flat), 32):
            out += [s.strip().strip(".").lower() for s in
                    nllb(flat[i:i + 32], "facebook/nllb-200-distilled-1.3B", args.device)]
        dump("libero_goal_para_tr2en.json", regroup(out))
        print("tr2en done")


if __name__ == "__main__":
    main()
