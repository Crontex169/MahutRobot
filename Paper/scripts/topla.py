#!/usr/bin/env python3
"""
sonuclar/libero/*/eval_info.json -> görev bazlı ve toplam başarı tablosu (Wilson %95 GA) + margin.

Kullanım (Paper/ içinden): python3 scripts/topla.py
Çıktı: ekrana Markdown tablo, sonuclar/libero_ozet.csv
"""

import csv
import glob
import json
import math
import os

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
    satirlar = []
    for f in sorted(glob.glob(os.path.join(KOK, "sonuclar/libero/*/eval_info.json"))):
        ad = os.path.basename(os.path.dirname(f))
        info = json.load(open(f))
        gorev = {t["task_id"]: t["metrics"]["successes"] for t in info["per_task"]}
        k = sum(sum(v) for v in gorev.values())
        n = sum(len(v) for v in gorev.values())
        lo, hi = wilson(k, n)
        satirlar.append({"kosu": ad, "basari": round(k / n, 3), "n": n, "ga_alt": round(lo, 3), "ga_ust": round(hi, 3),
                         "gorev_basina": " ".join(f"{i}:{sum(gorev[i])}/{len(gorev[i])}" for i in sorted(gorev))})
    if not satirlar:
        print("sonuç yok")
        return
    print("| koşu | başarı | %95 GA | n | görev_id:başarı |\n|---|---|---|---|---|")
    for s in satirlar:
        print(f"| {s['kosu']} | {s['basari']:.0%} | {s['ga_alt']:.0%}–{s['ga_ust']:.0%} | {s['n']} | {s['gorev_basina']} |")
    with open(os.path.join(KOK, "sonuclar/libero_ozet.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)


if __name__ == "__main__":
    main()
