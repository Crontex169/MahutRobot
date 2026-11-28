#!/usr/bin/env python3
"""
Omurga ön testi için Türkçe/İngilizce paralel görsel soru seti üretir.

MahutKol 9 nesneli sahnesinden front kamera görüntüleri alır; sorular ve doğru cevaplar
sahnenin gerçek durumundan (aktif nesneler, konumlar) otomatik çıkarılır.
Front kamera operatör tarafında: görüntü sağı = +y.

Kullanım (lerobot venv, Main_project'te pip install -e . yapılmış olmalı):
    python Paper/scripts/vqa_veri_uret.py --out Paper/veri/vqa --sahne 10
Çıktı: <out>/sahne_XX.png + <out>/sorular.jsonl (sahne başına 5 soru, her biri TR ve EN)
"""

import argparse
import json
import os

import gymnasium as gym
import numpy as np
from PIL import Image

import mahut_kol.envs  # noqa: F401
import mahut_kol.robots  # noqa: F401

RENK = {"red": ("kırmızı", "red"), "green": ("yeşil", "green"), "blue": ("mavi", "blue")}
SEKIL = {"cube": ("küp", "cube"), "cylinder": ("silindir", "cylinder"), "triangular_prism": ("prizma", "prism")}
SAYI_TR = ["sıfır", "bir", "iki", "üç", "dört", "beş"]
SAYI_EN = ["zero", "one", "two", "three", "four", "five"]


def ad(obj_id, dil):
    renk, sekil = obj_id.split("_", 1)
    i = 0 if dil == "tr" else 1
    return f"{RENK[renk][i]} {SEKIL[sekil][i]}"


def sorular(aktif, rng):
    """aktif: {id: (x, y, yaw)}. Dönüş: [(tip, tr, en, cevap_tr, cevap_en)]."""
    ids = list(aktif)
    hepsi = [f"{r}_{s}" for r in RENK for s in SEKIL]
    out = []
    # 1-2. Var/yok: bir var olan, bir olmayan nesne
    for obj, var in ((rng.choice(ids), True), (rng.choice([h for h in hepsi if h not in ids]), False)):
        out.append(("var_mi",
                    f"Görüntüde {ad(obj, 'tr')} var mı? Sadece evet veya hayır yaz.",
                    f"Is there a {ad(obj, 'en')} in the image? Answer only yes or no.",
                    "evet" if var else "hayır", "yes" if var else "no"))
    # 3. Sayma
    n = len(ids)
    out.append(("sayi", "Masada kaç nesne var? Sadece sayıyı yaz.",
                "How many objects are on the table? Answer only with a number.",
                f"{n}|{SAYI_TR[n]}", f"{n}|{SAYI_EN[n]}"))
    # 4. Şekil: rengi tek olan bir nesne seç
    renkler = [i.split("_", 1)[0] for i in ids]
    tekil = [i for i in ids if renkler.count(i.split("_", 1)[0]) == 1] or ids
    obj = rng.choice(tekil)
    r, s = obj.split("_", 1)
    out.append(("sekil", f"{RENK[r][0].capitalize()} nesnenin şekli ne? Küp, silindir veya prizma diye cevap ver.",
                f"What is the shape of the {RENK[r][1]} object? Answer cube, cylinder or prism.",
                SEKIL[s][0], SEKIL[s][1]))
    # 5. Sol/sağ (y farkı belirgin olan çift)
    ciftler = [(a, b) for a in ids for b in ids if a != b and abs(aktif[a][1] - aktif[b][1]) > 0.05]
    a, b = ciftler[rng.randint(len(ciftler))] if ciftler else max(
        ((a, b) for a in ids for b in ids if a != b), key=lambda p: abs(aktif[p[0]][1] - aktif[p[1]][1]))
    sag = aktif[a][1] > aktif[b][1]
    out.append(("sol_sag",
                f"{ad(a, 'tr').capitalize()}, {ad(b, 'tr')} nesnesinin solunda mı sağında mı? Sadece sol veya sağ yaz.",
                f"Is the {ad(a, 'en')} to the left or to the right of the {ad(b, 'en')}? Answer only left or right.",
                "sağ" if sag else "sol", "right" if sag else "left"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Paper/veri/vqa")
    ap.add_argument("--sahne", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    env = gym.make("MahutKol-MultiShapeRelational-v1", obs_mode="rgb", control_mode="pd_joint_pos")
    with open(os.path.join(args.out, "sorular.jsonl"), "w", encoding="utf-8") as f:
        for k in range(args.sahne):
            obs, _ = env.reset(seed=args.seed + k, options={"num_distractors": int(rng.randint(1, 4))})
            img = f"sahne_{k:02d}.png"
            Image.fromarray(obs["sensor_data"]["front"]["rgb"][0].cpu().numpy()).save(os.path.join(args.out, img))
            for tip, tr, en, c_tr, c_en in sorular(env.unwrapped.get_active_object_poses(), rng):
                f.write(json.dumps({"img": img, "tip": tip, "tr": tr, "en": en, "cevap_tr": c_tr, "cevap_en": c_en},
                                   ensure_ascii=False) + "\n")
    env.close()
    print(f"{args.sahne} sahne, {args.sahne * 5} soru -> {args.out}")


if __name__ == "__main__":
    main()
