#!/usr/bin/env python3
"""
X-VLA eğitimi: `lerobot-train` + her örnekte rastgele ifade (bkz. TASARIM.md).

İfade hareketi değiştirmediği için her kare, görevinin 17 eğitim ifadesinden rastgele biriyle görülür.
--dil en: İngilizce + NLLB'nin tr->en çıktıları (çeviri yedeği) | --dil tr: doğrudan Türkçe.

    python egitim.py --dil en --veri <kök> --cikti <yeni klasör> --adim 10000 [--tam]
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dil", choices=["en", "tr"], required=True)
ap.add_argument("--veri", required=True)
ap.add_argument("--cikti", required=True)
ap.add_argument("--adim", type=int, required=True)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--isci", type=int, default=10)
ap.add_argument("--kaydet", type=int, default=None, help="checkpoint sıklığı (varsayılan: yalnızca sonda)")
ap.add_argument("--tam", action="store_true", help="görme ve dil kodlayıcılarını da eğit (varsayılan: donuk)")
ap.add_argument("--baslangic", default="lerobot/xvla-base", help="başlangıç modeli (tr için: eğitilmiş en modeli)")
a = ap.parse_args()

# Ağırlıklar fp32, hesap bf16: saf bf16'da küçük güncellemeler yuvarlanıp kaybolur.
os.environ["ACCELERATE_MIXED_PRECISION"] = "bf16"

import torch  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.scripts.lerobot_train import main  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True

cumleler = json.loads((Path(__file__).resolve().parent / "gorevler.json").read_text(encoding="utf-8"))
alanlar = ("en", "tr2en_nllb") if a.dil == "en" else ("tr",)
secenek: dict[str, list[str]] = {}
for c in cumleler:
    if c["split"] == "train":
        secenek.setdefault(c["task"], []).extend(c[f] for f in alanlar)
gorev = [json.loads(s)["gorev"] for s in open(Path(a.veri) / "mahut_episodes.jsonl", encoding="utf-8")]

_asil = LeRobotDataset.__getitem__


def _getitem(self, i):
    x = _asil(self, i)
    x["task"] = random.choice(secenek[gorev[int(x["episode_index"])]])
    return x


LeRobotDataset.__getitem__ = _getitem

don = "false" if a.tam else "true"
sys.argv = [
    "lerobot-train", f"--policy.path={a.baslangic}", "--policy.push_to_hub=false", "--policy.device=cuda",
    "--policy.action_mode=auto", "--policy.dtype=float32",
    f"--policy.freeze_vision_encoder={don}", f"--policy.freeze_language_encoder={don}",
    f"--policy.scheduler_decay_steps={a.adim}", f"--policy.scheduler_warmup_steps={min(1000, a.adim // 10)}",
    '--rename_map={"observation.images.front": "observation.images.image", '
    '"observation.images.wrist": "observation.images.image2"}',
    "--dataset.repo_id=local/iki_kup", f"--dataset.root={a.veri}", "--dataset.video_backend=pyav",
    f"--batch_size={a.batch}", f"--steps={a.adim}", f"--save_freq={a.kaydet or a.adim}", "--log_freq=50",
    f"--num_workers={a.isci}", "--seed=1000", "--eval_freq=0", "--wandb.enable=false", f"--output_dir={a.cikti}",
]
main()
