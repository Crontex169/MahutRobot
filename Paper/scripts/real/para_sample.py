#!/usr/bin/env python3
"""
Fixed LIBERO-Para sample for closed-loop runs: K paraphrases per LIBERO-Goal task, spread evenly over the
paraphrase types (round robin over types, random order inside a type, seed 0). Episode i of a task gets paraphrase i
and init state i, so the runs pair with the K0 n=50 runs (init states 0..49).

Usage (from Paper/): python scripts/real/para_sample.py [--k 40]
  needs data/real/libero_goal_para_tr.json (para_tr.py)
Output: data/real/para/libero_goal_para_{en,tr}.json  {task: [K instructions]}  (arms PARA_EN, PARA_TR)
        data/real/para/libero_goal_para_sample.json  {task: [K rows]}  (file, type, en, tr)
"""

import argparse
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=40)
    args = ap.parse_args()
    assert args.k <= 50, "LIBERO has 50 init states per task"
    rows = json.load(open(os.path.join(ROOT, "data/real/libero_goal_para_tr.json"), encoding="utf-8"))
    rng = random.Random(0)
    sample = {}
    for task in sorted({r["task"] for r in rows}):
        by_type = {}
        for r in rows:
            if r["task"] == task:
                by_type.setdefault(r["type"], []).append(r)
        for v in by_type.values():
            rng.shuffle(v)
        types, picked = sorted(by_type), []
        while len(picked) < args.k:
            for t in types:
                if by_type[t] and len(picked) < args.k:
                    picked.append(by_type[t].pop())
        sample[task] = [{k: r[k] for k in ("file", "type", "en", "tr")} for r in picked]
    out = os.path.join(ROOT, "data/real/para")
    os.makedirs(out, exist_ok=True)
    dump = lambda name, obj: json.dump(obj, open(os.path.join(out, name), "w", encoding="utf-8"),  # noqa: E731
                                       ensure_ascii=False, indent=1)
    dump("libero_goal_para_sample.json", sample)
    dump("libero_goal_para_en.json", {t: [r["en"] for r in v] for t, v in sample.items()})
    dump("libero_goal_para_tr.json", {t: [r["tr"] for r in v] for t, v in sample.items()})
    n_types = len({r["type"] for v in sample.values() for r in v})
    print(f"{len(sample)} tasks x {args.k} paraphrases, {n_types} types")


if __name__ == "__main__":
    main()
