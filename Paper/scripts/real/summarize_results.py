#!/usr/bin/env python3
"""
results/real/libero*/*/eval_info.json -> per-task and overall success table with Wilson 95% CI.

Usage (from Paper/): python3 scripts/real/summarize_results.py
Output: Markdown table on stdout, results/real/libero_summary.csv
"""

import csv
import glob
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, m - h), min(1.0, m + h)


def main():
    assert wilson(0, 10)[0] == 0 and abs(wilson(5, 10)[0] - 0.237) < 0.01
    rows = []
    # results/real/libero/ = main runs; other roots (libero_n50/, libero_s280/) are prefixed with their folder
    for f in sorted(glob.glob(os.path.join(ROOT, "results/real/libero*/*/eval_info.json"))):
        root, name = os.path.basename(os.path.dirname(os.path.dirname(f))), os.path.basename(os.path.dirname(f))
        name = name if root == "libero" else f"{root}/{name}"
        info = json.load(open(f))
        per_task = {t["task_id"]: t["metrics"]["successes"] for t in info["per_task"]}
        k = sum(sum(v) for v in per_task.values())
        n = sum(len(v) for v in per_task.values())
        lo, hi = wilson(k, n)
        rows.append({"run": name, "success": round(k / n, 3), "n": n, "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                     "per_task": " ".join(f"{i}:{sum(per_task[i])}/{len(per_task[i])}" for i in sorted(per_task))})
    if not rows:
        print("no results")
        return
    print("| run | success | 95% CI | n | task_id:successes |\n|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['run']} | {r['success']:.0%} | {r['ci_low']:.0%}–{r['ci_high']:.0%} | {r['n']} | {r['per_task']} |")
    with open(os.path.join(ROOT, "results/real/libero_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
