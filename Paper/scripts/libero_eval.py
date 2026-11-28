#!/usr/bin/env python3
"""
LIBERO kapalı çevrim değerlendirmesi, talimat dili değiştirilerek (Aşama 1: eğitimsiz kollar).

lerobot-eval'i olduğu gibi çalıştırır; yalnızca LiberoEnv'in task_description'ı bir JSON
eşlemesiyle (İngilizce talimat -> yeni talimat) değiştirilir.

Kollar (--kol):
  K0  İngilizce (eşleme yok)
  K1  Türkçe sıfır atış        veri/libero_goal_tr.json
  K2  TR -> EN çeviri           veri/libero_goal_tr2en.json   (scripts/cevir.py üretir)
  K9  yanlış talimat (taban)    veri/libero_goal_tr_yanlis.json (başka görevin Türkçesi)
  K9en yanlış talimat, İngilizce veri/libero_goal_en_yanlis.json
  bos  boş talimat ("")

Kullanım (Paper/ içinden):
  LIBERO_CONFIG_PATH=$PWD/.libero .venv_libero/bin/python scripts/libero_eval.py \
      --kol K1 --policy HuggingFaceVLA/smolvla_libero --suite libero_goal --n 10
Çıktı: sonuclar/libero/<policy>_<suite>_<kol>/ (lerobot eval_info.json + videolar)
"""

import argparse
import json
import os
import sys

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ESLEME = {
    "K0": None,
    "K1": "veri/libero_goal_tr.json",
    "K2": "veri/libero_goal_tr2en.json",
    "K9": "veri/libero_goal_tr_yanlis.json",
    "K9en": "veri/libero_goal_en_yanlis.json",
    "bos": "",
}


def yamala(esleme):
    """LiberoEnv görev talimatını değiştir. esleme None: dokunma, {} : boş talimat."""
    if esleme is None:
        return
    from lerobot.envs import libero as L

    orijinal = L.LiberoEnv._make_envs_task

    def yeni(self, task_suite, task_id=0):
        sonuc = orijinal(self, task_suite, task_id)
        en = self.task_description
        self.task_description = "" if esleme == {} else esleme[en]  # eşlemede yoksa KeyError: sessiz İngilizce kaçağı olmasın
        print(f"[talimat] {en!r} -> {self.task_description!r}", flush=True)
        return sonuc

    L.LiberoEnv._make_envs_task = yeni


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kol", required=True, choices=list(ESLEME))
    ap.add_argument("--policy", default="HuggingFaceVLA/smolvla_libero")
    ap.add_argument("--suite", default="libero_goal")
    ap.add_argument("--n", type=int, default=10, help="görev başına bölüm")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1000)
    args, ekstra = ap.parse_known_args()

    yol = ESLEME[args.kol]
    esleme = None if yol is None else {} if yol == "" else json.load(open(os.path.join(KOK, yol), encoding="utf-8"))
    yamala(esleme)

    cikti = os.path.join(KOK, "sonuclar/libero", f"{args.policy.split('/')[-1]}_{args.suite}_{args.kol}_s{args.seed}")
    sys.argv = [
        "lerobot-eval",
        f"--policy.path={args.policy}",
        "--env.type=libero",
        f"--env.task={args.suite}",
        f"--eval.batch_size={args.batch}",
        f"--eval.n_episodes={args.n}",
        f"--seed={args.seed}",
        f"--output_dir={cikti}",
        "--policy.device=cuda",
        *ekstra,
    ]
    from lerobot.scripts.lerobot_eval import main as eval_main

    eval_main()


if __name__ == "__main__":
    main()
