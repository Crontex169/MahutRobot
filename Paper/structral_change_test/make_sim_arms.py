#!/usr/bin/env python3
"""
Builds the closed-loop (simulator) arms from the offline test: for every task and category, the ONE-word
variant that the offline test ranked most disruptive (highest mean action_shift over scenes and steps).
The simulator then checks whether that predicted disruption really lowers success.

Arms (each instruction differs from the original by exactly one word):
  SC_verb      most disruptive verb swap      (put->place, pick->lift, ...)
  SC_noun      most disruptive noun swap      (stove->cooktop, ramekin->cup, ...)
  SC_function  most disruptive the->a / and->then (expected small: control)
  SC_please    "please" + original            (no task meaning: control)

Usage (from Paper/): python3 structral_change_test/make_sim_arms.py
Output: structral_change_test/sim/<suite>_<arm>.json (original -> variant, read by libero_eval.py)
        structral_change_test/sim/arms.csv (readable list of the chosen sentences)
"""

import csv
import json
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARMS = {"SC_verb": "verb", "SC_noun": "noun", "SC_function": "function", "SC_please": "insertion"}


def main():
    shifts = defaultdict(list)
    with open(os.path.join(HERE, "results/per_variant.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            shifts[(r["suite"], int(r["task_id"]), r["variant"])].append(float(r["action_shift"]))
    with open(os.path.join(HERE, "variants.csv"), encoding="utf-8") as f:
        variants = list(csv.DictReader(f))

    out_dir = os.path.join(HERE, "sim")
    os.makedirs(out_dir, exist_ok=True)
    table = []
    for suite in sorted({v["suite"] for v in variants}):
        for arm, cat in ARMS.items():
            mapping = {}
            for tid in range(10):
                cands = [v for v in variants if v["suite"] == suite and int(v["task_id"]) == tid and v["category"] == cat
                         and shifts[(suite, tid, v["variant"])]]
                if not cands:  # e.g. "open ..." has no verb variant; libero_eval fails loudly if such a task is run
                    continue
                mean = lambda v: sum(shifts[(suite, tid, v["variant"])]) / len(shifts[(suite, tid, v["variant"])])
                best = max(cands, key=mean)
                assert len(best["original"].split()) + (cat == "insertion") == len(best["variant"].split())
                mapping[best["original"]] = best["variant"]
                table.append({"suite": suite, "arm": arm, "task_id": tid, "change": f"{best['old_word']}->{best['new_word']}",
                              "offline_action_shift": round(mean(best), 3), "variant": best["variant"],
                              "original": best["original"]})
            with open(os.path.join(out_dir, f"{suite}_{arm}.json"), "w", encoding="utf-8") as f:
                json.dump(mapping, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "arms.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"{len(table)} task/arm choices -> {os.path.relpath(out_dir, ROOT)}/")


if __name__ == "__main__":
    main()
