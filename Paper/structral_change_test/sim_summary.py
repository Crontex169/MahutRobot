#!/usr/bin/env python3
"""
Closed-loop success of the one-word arms vs the original English (K0), paired by task and episode,
next to the offline prediction (mean action_shift of the chosen variants, from sim/arms.csv).

Usage (from Paper/): python3 structral_change_test/sim_summary.py [structral_change_test/results/sim]
Output: table on stdout + <dir>/sim_summary.csv
K0 comes from results/real/libero (same policy, tasks, seed and init states).
"""

import csv
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, m - h), min(1.0, m + h)


def per_task(path):
    with open(path) as f:
        return {t["task_id"]: t["metrics"]["successes"] for t in json.load(f)["per_task"]}


def main():
    assert wilson(0, 10)[0] == 0 and abs(wilson(5, 10)[0] - 0.237) < 0.01
    sim_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results/sim")
    with open(os.path.join(HERE, "sim/arms.csv"), encoding="utf-8") as f:
        pred = {(r["suite"], r["arm"], int(r["task_id"])): float(r["offline_action_shift"]) for r in csv.DictReader(f)}
    rows = []
    for path in sorted(glob.glob(os.path.join(sim_dir, "*_SC_*_s1000/eval_info.json"))):
        name = os.path.basename(os.path.dirname(path))  # smolvla_libero_<suite>_<arm>_s1000
        suite, arm = name.split("_", 2)[2].rsplit("_s", 1)[0].split("_SC_")
        arm = "SC_" + arm
        k0_path = os.path.join(ROOT, f"results/real/libero/smolvla_libero_{suite}_K0_s1000/eval_info.json")
        sc, k0 = per_task(path), per_task(k0_path)
        tasks = sorted(sc)
        assert set(tasks) <= set(k0), f"K0 lacks tasks {set(tasks) - set(k0)} for {suite}"
        pairs = [(a, b) for t in tasks for a, b in zip(k0[t], sc[t])]  # same init state per episode index
        k, n = sum(b for _, b in pairs), len(pairs)
        lo, hi = wilson(k, n)
        rows.append({"suite": suite, "arm": arm, "n": n, "k0_success": round(sum(a for a, _ in pairs) / n, 3),
                     "success": round(k / n, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                     "lost": sum(a and not b for a, b in pairs), "gained": sum(b and not a for a, b in pairs),
                     "offline_shift": round(sum(pred[(suite, arm, t)] for t in tasks) / len(tasks), 3),
                     "per_task": " ".join(f"{t}:{sum(sc[t])}/{len(sc[t])}" for t in tasks)})
    if not rows:
        print("no results")
        return
    print("| suite | arm | K0 | one-word | 95% CI | lost | gained | offline shift | task:successes |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['suite']} | {r['arm']} | {r['k0_success']:.0%} | {r['success']:.0%} | "
              f"{r['ci_low']:.0%}–{r['ci_high']:.0%} | {r['lost']} | {r['gained']} | {r['offline_shift']} | {r['per_task']} |")
    with open(os.path.join(sim_dir, "sim_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
