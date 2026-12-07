#!/usr/bin/env python3
"""
One-word-change variants of the English LIBERO instructions (libero_goal, libero_spatial).

Each variant changes exactly ONE word of the original instruction (substitution), one word at a time,
every occurrence separately. The only exception is the "insertion" control, which adds the single word
"please" in front and changes nothing else.

Categories:
  verb         put -> place, pick (up) -> lift, ...
  noun         bowl -> dish, stove -> cooktop, ...
  adjective    black -> dark, top (drawer) -> upper, ...
  preposition  in -> inside, on -> upon, next (to) -> close, ...
  function     the -> a, and -> then
  insertion    "please" + original (control: a word with no task meaning)

Usage (from Paper/): python3 structral_change_test/generate_variants.py
Output: structral_change_test/variants.csv (one line per variant; also the input of test_variants.py)
Original instructions come from data/real/<suite>_tr.json keys, which are in LIBERO task_id order.
"""

import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SUITES = ["libero_goal", "libero_spatial"]

# (word, replacement, category, condition on (previous word, next word) or None = always)
# "open" has no one-word synonym, so open-the-drawer tasks get no verb variant.
RULES = [
    ("put", "place", "verb", None),
    ("place", "put", "verb", None),
    ("pick", "lift", "verb", lambda p, n: n == "up"),
    ("turn", "switch", "verb", lambda p, n: n == "on"),
    ("push", "slide", "verb", None),
    ("bowl", "dish", "noun", None),
    ("stove", "cooktop", "noun", None),
    ("cabinet", "cupboard", "noun", None),
    ("plate", "platter", "noun", None),
    ("bottle", "flask", "noun", None),
    ("rack", "shelf", "noun", None),
    ("ramekin", "cup", "noun", None),
    ("cookie", "biscuit", "noun", None),
    ("box", "tin", "noun", None),
    ("table", "desk", "noun", None),
    ("center", "middle", "noun", None),
    ("drawer", "compartment", "noun", None),
    ("black", "dark", "adjective", None),
    ("wooden", "wood", "adjective", None),
    ("middle", "central", "adjective", None),
    ("top", "upper", "adjective", lambda p, n: n == "drawer"),
    ("in", "inside", "preposition", None),
    ("on", "upon", "preposition", lambda p, n: p != "turn" and n != "top"),
    ("next", "close", "preposition", lambda p, n: n == "to"),
    ("to", "toward", "preposition", lambda p, n: p != "next"),
    ("from", "off", "preposition", None),
    ("the", "a", "function", lambda p, n: n != "front"),  # "to a front of" is not English
    ("and", "then", "function", lambda p, n: n in ("put", "place")),  # only between two actions, not "the plate and the ramekin"
]

FIELDS = ["suite", "task_id", "category", "position", "old_word", "new_word", "original", "variant"]


def variants(sentence):
    words = sentence.split()
    out = []
    for i, w in enumerate(words):
        prev, nxt = (words[i - 1] if i else ""), (words[i + 1] if i + 1 < len(words) else "")
        for old, new, cat, cond in RULES:
            if w == old and (cond is None or cond(prev, nxt)):
                v = words[:i] + [new] + words[i + 1:]
                out.append({"category": cat, "position": i, "old_word": old, "new_word": new, "variant": " ".join(v)})
    out.append({"category": "insertion", "position": 0, "old_word": "", "new_word": "please",
                "variant": "please " + sentence})
    return out


def check(row):
    """Exactly one word substituted, or exactly 'please' prepended."""
    a, b = row["original"].split(), row["variant"].split()
    if row["category"] == "insertion":
        assert b == ["please"] + a, row
    else:
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        assert len(a) == len(b) and diff == [row["position"]], row


def main():
    rows = []
    for suite in SUITES:
        with open(os.path.join(ROOT, f"data/real/{suite}_tr.json"), encoding="utf-8") as f:
            originals = list(json.load(f))
        assert len(originals) == 10, suite
        for tid, en in enumerate(originals):
            for v in variants(en):
                row = {"suite": suite, "task_id": tid, "original": en, **v}
                check(row)
                rows.append(row)
    path = os.path.join(HERE, "variants.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: r[k] for k in FIELDS} for r in rows)
    counts = {}
    for r in rows:
        counts[(r["suite"], r["category"])] = counts.get((r["suite"], r["category"]), 0) + 1
    for (s, c), n in sorted(counts.items()):
        print(f"{s:15} {c:12} {n}")
    print(f"{len(rows)} variants -> {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
