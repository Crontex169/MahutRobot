#!/usr/bin/env python3
"""
Kapalı çevrim değerlendirme: eğitimde olmayan sahneler, 8 görev, her sahne hem eğitim hem test ifadesiyle.

--dil tr: Türkçe cümle doğrudan | --dil nllb: Türkçenin NLLB İngilizcesi (çeviri yedeği) | --dil en: İngilizce

    python degerlendir.py kos --ckpt <pretrained_model> --dil tr --sahne 5 --cikti sonuc.jsonl [--parca 0 --parca-sayisi 4]
    python degerlendir.py ozet sonuc*.jsonl
"""

import argparse
import json
import math
import random
from collections import Counter

ALAN = {"tr": "tr", "nllb": "tr2en_nllb", "en": "en"}
TOHUM = 90_000_000  # kayıt tohumları 10_000_000'dan başlar
MAX_ADIM = 300


def ortak_sahne(rng):
    """8 komutun hepsinin geçerli olduğu yerleşim: alan 12 cm derin, ön+arka yalnızca x = 0.16'da sığar."""
    while True:
        y = rng.uniform(-0.079, 0.079, 2)
        if abs(y[0] - y[1]) >= 0.126:  # yan hedef (6 cm) ile öteki küp arasında en az 6,5 cm
            return {f"{r}_cube": (0.16, float(v), float(rng.uniform(-0.26, 0.26))) for r, v in zip(("black", "white"), y)}


def kos(args):
    import numpy as np
    import torch

    import iki_kup as ik
    from mahut_kol.evaluation import LeRobotPolicy, ScriptedOraclePolicy

    pol = ScriptedOraclePolicy() if args.ckpt == "kahin" else LeRobotPolicy(args.ckpt, "cuda", {})
    if args.ckpt != "kahin":
        pol.policy.config.n_action_steps = args.eylem
    pol.act_min, pol.act_max = np.full(6, np.inf), np.full(6, -np.inf)  # ana pakette 7 kalmış, eylem 6 boyut
    env = ik.make_env(MAX_ADIM + 1)
    u = env.unwrapped
    isler = [(s, g, b) for s in range(args.sahne) for g in ik.GOREVLER for b in ("train", "test")]
    for n, (s, g, bolum) in enumerate(isler):
        if n // 2 % args.parca_sayisi != args.parca:
            continue
        # takas: sahnenin 8 komutu aynı küp konumu, görünüm ve gürültüyle oynanır; yalnızca cümle değişir
        seed = args.tohum + s * 100 + (50 if args.takas else ik.GOREVLER.index(g))
        c = random.Random(f"{seed}{bolum}").choice([c for c in ik.CUMLELER if c["task"] == g and c["split"] == bolum])
        secenek = ik.komut(g).to_reset_options(0)
        if args.takas:
            secenek["object_poses"] = ortak_sahne(np.random.default_rng(seed))
        obs, _ = env.reset(seed=seed, options=secenek)
        ik.cesitle(u, np.random.default_rng(seed))
        obs = u.get_obs()
        kupler = {k: u.manipulation_objects[f"{k}_cube"] for k in ("black", "white")}
        konum = lambda: {k: v.pose.p[0].cpu().numpy().copy() for k, v in kupler.items()}  # noqa: E731
        bas = konum()
        torch.manual_seed(seed)
        pol.reset(env, c[ALAN[args.dil]])
        basari, kavradi = False, False
        for adim in range(1, MAX_ADIM + 1):
            obs, _, _, _, info = env.step(pol.act(obs, env))
            kavradi |= bool(info["is_grasped"].item())
            if basari := bool(info["success"].item()):
                break
        son = konum()
        yol = {k: float(np.linalg.norm(son[k][:2] - bas[k][:2])) for k in son}
        oynayan = max(yol, key=yol.get) if max(yol.values()) > 0.02 else None
        yon = None
        if oynayan:
            d = (son[oynayan] - son["white" if oynayan == "black" else "black"])[:2]
            yon = max(ik.ROBOT_YONU, key=lambda y: float(np.dot(d, ik.ROBOT_YONU[y])))
        satir = {"gorev": g, "bolum": bolum, "ifade": c["wording"], "cumle": c[ALAN[args.dil]], "seed": seed,
                 "basari": basari, "adim": adim, "kavradi": kavradi, "oynayan": oynayan, "yon": yon}
        with open(args.cikti, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(satir, ensure_ascii=False) + "\n")
    env.close()


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} = %{100 * p:.0f} (%95: {100 * (m - h):.0f}-{100 * (m + h):.0f})"


def ozet(args):
    r = [json.loads(s) for f in args.dosyalar for s in open(f, encoding="utf-8")]
    assert len({(x["seed"], x["bolum"], x["gorev"]) for x in r}) == len(r), "aynı bölüm iki kez var"
    print("toplam     ", wilson(sum(x["basari"] for x in r), len(r)))
    for alan in ("bolum", "gorev"):
        for v in dict.fromkeys(x[alan] for x in sorted(r, key=lambda x: str(x[alan]))):
            y = [x for x in r if x[alan] == v]
            print(f"{v:11s}", wilson(sum(x["basari"] for x in y), len(y)))
    neden = Counter()
    for x in r:
        renk, yon = x["gorev"].split("_")
        neden["başarılı" if x["basari"] else "küp oynamadı" if not x["oynayan"] else "yanlış küp" if x["oynayan"] != renk
              else "yanlış yön" if x["yon"] != yon else "doğru küp ve yön, isabetsiz/bitmemiş"] += 1
    print(dict(neden.most_common()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("kos")
    p.add_argument("--ckpt", required=True, help="pretrained_model klasörü ya da `kahin` (otomatik politika: sahnelerin üst sınırı)")
    p.add_argument("--takas", action="store_true", help="aynı sahnede 8 komutun hepsi: dil gerçekten kullanılıyor mu?")
    p.add_argument("--dil", choices=list(ALAN), required=True)
    p.add_argument("--sahne", type=int, default=5, help="görev başına sahne (her sahne 2 bölüm)")
    p.add_argument("--eylem", type=int, default=15, help="yeniden tahminden önce uygulanan eylem sayısı (en çok 30)")
    p.add_argument("--tohum", type=int, default=TOHUM, help="ayar denemeleri için başka sahneler (ör. 80000000)")
    p.add_argument("--cikti", required=True)
    p.add_argument("--parca", type=int, default=0)
    p.add_argument("--parca-sayisi", type=int, default=1)
    p.set_defaults(f=kos)
    p = sub.add_parser("ozet")
    p.add_argument("dosyalar", nargs="+")
    p.set_defaults(f=ozet)
    a = ap.parse_args()
    a.f(a)
