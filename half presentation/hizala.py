#!/usr/bin/env python3
"""
Türkçe hizalama: X-VLA'nın dil kodlayıcısına Türkçe öğretir, eylem kısmına dokunmaz.

Öğretmen = eğitilmiş İngilizce modelin (donuk) dil kodlayıcısı, öğrenci = onun kopyası. Aynı görüntüyle
öğrenci(Türkçe cümle) çıktısı öğretmen(aynı görevin İngilizcesi) çıktısına yaklaştırılır. Sonuçtaki model
çevirmensiz, doğrudan Türkçe alır. Yalnızca "train" ifadeleri kullanılır; "test" ifadeleriyle ölçülür.

    python hizala.py --en <en pretrained_model> --veri <kök> --cikti <yeni klasör> [--adim 3000]
"""

import argparse
import copy
import json
import random
import shutil
from pathlib import Path

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--en", required=True)
ap.add_argument("--veri", required=True)
ap.add_argument("--cikti", required=True)
ap.add_argument("--adim", type=int, default=3000)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--devrik", action="store_true", help="devrik (önce referans küp) cümleleri de öğret; bkz. DEVRIK")
a = ap.parse_args()
assert not Path(a.cikti).exists(), f"{a.cikti} zaten var"
random.seed(0)
torch.manual_seed(0)

cfg = PreTrainedConfig.from_pretrained(a.en)
pol = get_policy_class(cfg.type).from_pretrained(a.en, config=cfg).cuda().eval()
pre, _ = make_pre_post_processors(cfg, pretrained_path=a.en)
vlm = pol.model.vlm
pol.requires_grad_(False)
ogretmen = copy.deepcopy(vlm.language_model.model.encoder)
ogrenci = vlm.language_model.model.encoder.requires_grad_(True)

cumleler = json.loads((Path(__file__).resolve().parent / "gorevler.json").read_text(encoding="utf-8"))
hedef = {c["task"]: c["en"] for c in cumleler if c["wording"] == 1}
egitim = [c for c in cumleler if c["split"] == "train"]
test = [c for c in cumleler if c["split"] == "test"]

# Özgün 17 eğitim ifadesinin hepsinde taşınan küp önce söyleniyor; devrik sırayı ancak bunlar öğretir.
# Test ifadesi 8 de devrik: bu seçenekle eğitilen modelde 8, "görülmemiş yapı" değil "görülmemiş cümle" ölçer.
DEVRIK = ("{r} küpün {y} {t} küpü yerleştir", "{r} bloğun {y} {t} bloğu koy", "{r} kutunun {y} {t} kutuyu taşı",
          "{r} küpün {y} {t} küpü bırak", "lütfen {r} küpün {y} {t} olanı koy", "{r} olanın {y} {t} küpü götür")
if a.devrik:
    yon = {"LEFT": "soluna", "RIGHT": "sağına", "FRONT": "önüne", "BACK": "arkasına"}
    renk = {"black": ("siyah", "beyaz"), "white": ("beyaz", "siyah")}
    ek = [{"task": g, "tr": d.format(t=renk[g[:5]][0], r=renk[g[:5]][1], y=yon[g[6:]])} for g in hedef for d in DEVRIK]
    assert not {c["tr"] for c in ek} & {c["tr"] for c in test}, "devrik cümle test ifadesiyle aynı"
    egitim += ek

ds = LeRobotDataset("local/iki_kup", root=a.veri, video_backend="pyav")
ornek = [ds[i] for i in random.sample(range(len(ds)), 512)]


def girdi(kareler, metinler):
    b = {k: torch.stack([x[k] for x in kareler]) for k in ("observation.images.front", "observation.images.wrist", "observation.state")}
    return pol._build_model_inputs(pre({**b, "task": metinler}))


with torch.no_grad():  # görme kodlayıcısı donuk: ön kamera özellikleri bir kez hesaplanır
    gor = torch.cat([vlm._encode_image(girdi(ornek[i:i + 32], [""] * 32)["image_input"][:, 0]) for i in range(0, 512, 32)])


def belirtec(metinler):
    return girdi(ornek[:len(metinler)], metinler)["input_ids"]


tok_tr = {c["tr"]: t for c, t in zip(egitim + test, torch.cat([belirtec([c["tr"]]) for c in egitim + test]))}
tok_en = {g: belirtec([s])[0] for g, s in hedef.items()}


def kodla(kodlayici, goruntu, ids):
    # Gömme tablosu öğrencide eğitilir; öğretmen kendi kopyasını kullanır.
    emb, maske = vlm._merge_input_ids_with_image_features(goruntu, kodlayici.embed_tokens(ids))
    return kodlayici(attention_mask=maske, inputs_embeds=emb)[0]


# kodla() modelin kendi yolunun aynısı mı ve eğitilen gömme tablosu modelin kullandığı tablo mu?
assert vlm.get_input_embeddings().weight is ogrenci.embed_tokens.weight
with torch.no_grad():
    g = girdi(ornek[:4], [hedef["black_LEFT"]] * 4)
    asil = pol.model.forward_vlm(g["input_ids"], g["image_input"], g["image_mask"])["vlm_features"]
    fark = (kodla(ogretmen, gor[:4], g["input_ids"]) - asil).abs().max().item()
    assert fark < 1e-2, f"kodla() modelin kendi yolundan farklı: {fark}"


def olc(liste):
    """Türkçe çıktının en yakın olduğu görev doğru mu (8 seçenek) + göreli hata."""
    dogru, hata = 0, 0.0
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        T = {k: kodla(ogretmen, gor[:4], t.expand(4, -1)).float() for k, t in tok_en.items()}
        for c in liste:
            o = kodla(ogrenci, gor[:4], tok_tr[c["tr"]].expand(4, -1)).float()
            d = {k: (o - t).pow(2).mean().item() for k, t in T.items()}
            dogru += min(d, key=d.get) == c["task"]
            hata += d[c["task"]] / T[c["task"]].var().item() / len(liste)
    return f"{dogru}/{len(liste)} dogru gorev, hata {hata:.3f}"


print("once  egitim", olc(egitim), "| test", olc(test), flush=True)
opt = torch.optim.AdamW(ogrenci.parameters(), lr=a.lr, weight_decay=0.01)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.adim, pct_start=0.05)
for adim in range(1, a.adim + 1):
    c = random.choices(egitim, k=a.batch)
    G = gor[torch.randint(len(gor), (a.batch,))]
    with torch.autocast("cuda", torch.bfloat16):
        with torch.no_grad():
            t = kodla(ogretmen, G, torch.stack([tok_en[x["task"]] for x in c]))
        o = kodla(ogrenci, G, torch.stack([tok_tr[x["tr"]] for x in c]))
    kayip = (o.float() - t.float()).pow(2).mean() / t.float().var()
    opt.zero_grad()
    kayip.backward()
    torch.nn.utils.clip_grad_norm_(ogrenci.parameters(), 1.0)
    opt.step()
    sch.step()
    if adim % 250 == 0:
        print(adim, f"kayip {kayip.item():.4f} | egitim", olc(egitim), "| test", olc(test), flush=True)

shutil.copytree(a.en, a.cikti)
pol.save_pretrained(a.cikti)
print("kaydedildi", a.cikti)
