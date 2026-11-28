#!/usr/bin/env python3
"""
Omurga (VLM) Türkçe ön testi: VLA adaylarının dil omurgası Türkçeyi ne kadar biliyor?

1) Tokenizer şişmesi: aynı talimatın Türkçesi İngilizcesine göre kaç kat fazla token (veri/libero_goal_tr.json).
2) Görsel soru: vqa_veri_uret.py çıktısındaki 50 soruyu TR ve EN sorup doğruluk ve TR-EN açığını ölçer.

YAPMAN GEREKENLER (sırayla, hepsi ~/.venvs/lerobot/bin/python ile, Paper/ içinden):
  1. PaliGemma (π0.5 omurgası) için: https://huggingface.co/google/paligemma-3b-mix-224 sayfasında
     lisansı kabul et, sonra terminalde `huggingface-cli login` (kendi HF token'ın).
  2. Soru setini üret (bir kez; Main_project'te pip install -e . yapılmış olmalı):
        python scripts/vqa_veri_uret.py --out veri/vqa
  3. Testi çalıştır (yerel GPU yeter, Modal gerekmez):
        python scripts/omurga_on_test.py                      # üç model
        python scripts/omurga_on_test.py --sadece-tokenizer   # yalnızca token sayımı, saniyeler
  4. sonuclar/omurga_on_test.csv'yi incele; yanlış cevapları sonuclar/cevaplar.jsonl'de gözle kontrol et
     (puanlama anahtar kelimeyle yapılıyor, "1." gibi kaçamak cevaplar yanlış sayılır).
  Not: lerobot venv'inde jinja2>=3.1 gerekli (sohbet şablonu için).

Ölçüler: sisme = TR token / EN token; vqa_en / vqa_tr = doğruluk; acik = vqa_en - vqa_tr.
Çıktı: sonuclar/omurga_on_test.csv (+ cevaplar.jsonl, eklenerek yazılır)
"""

import argparse
import csv
import json
import os
import re

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# VLA → omurga eşlemesi. PaliGemma Hugging Face'te lisans onayı ister (gated).
MODELLER = {
    "smolvlm": ("SmolVLA", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"),
    "paligemma": ("π0.5", "google/paligemma-3b-mix-224"),
    "qwen3": ("Qwen3-VL tabanlı", "Qwen/Qwen3-VL-2B-Instruct"),
}


def tokenizer_sismesi(model_id):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    ciftler = json.load(open(os.path.join(KOK, "veri/libero_goal_tr.json"), encoding="utf-8"))
    en = sum(len(tok(e, add_special_tokens=False).input_ids) for e in ciftler)
    tr = sum(len(tok(t, add_special_tokens=False).input_ids) for t in ciftler.values())
    return en, tr


def normalize(s):
    s = s.lower().replace("İ", "i").replace("ı", "i")
    return re.sub(r"[^\w\s]", " ", s)


def dogru_mu(cevap, beklenen):
    """beklenen 'a|b' alternatifli olabilir; kelime önek olarak geçmeli (Türkçe ek: 'sağında' ⊃ 'sağ')."""
    kelimeler = normalize(cevap).split()
    return any(k.startswith(normalize(b).strip()) for b in beklenen.split("|") for k in kelimeler)


class Model:
    def __init__(self, model_id):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.id = model_id
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto").eval()

    def sor(self, img, soru, dil):
        import torch

        if "paligemma" in self.id:  # sohbet şablonu yok; "answer <dil>" önekiyle eğitilmiş
            girdi = self.proc(text=f"<image>answer {dil} {soru}", images=img, return_tensors="pt")
        else:
            mesaj = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": soru}]}]
            girdi = self.proc.apply_chat_template(mesaj, add_generation_prompt=True, tokenize=True,
                                                  return_dict=True, return_tensors="pt")
        girdi = girdi.to(self.model.device, dtype=torch.bfloat16)
        with torch.no_grad():
            out = self.model.generate(**girdi, max_new_tokens=16, do_sample=False)
        return self.proc.decode(out[0, girdi["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def vqa(model_id, vqa_dir, log):
    from PIL import Image

    m = Model(model_id)
    sorular = [json.loads(s) for s in open(os.path.join(vqa_dir, "sorular.jsonl"), encoding="utf-8")]
    dogru = {"tr": 0, "en": 0}
    for s in sorular:
        img = Image.open(os.path.join(vqa_dir, s["img"])).convert("RGB")
        for dil in ("tr", "en"):
            c = m.sor(img, s[dil], dil)
            ok = dogru_mu(c, s[f"cevap_{dil}"])
            dogru[dil] += ok
            log.write(json.dumps({"model": model_id, "dil": dil, "tip": s["tip"], "soru": s[dil], "cevap": c,
                                  "beklenen": s[f"cevap_{dil}"], "dogru": ok}, ensure_ascii=False) + "\n")
    return {d: dogru[d] / len(sorular) for d in dogru}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeller", nargs="+", default=list(MODELLER), choices=list(MODELLER))
    ap.add_argument("--sadece-tokenizer", action="store_true")
    ap.add_argument("--vqa-dir", default=os.path.join(KOK, "veri/vqa"))
    ap.add_argument("--out", default=os.path.join(KOK, "sonuclar"))
    args = ap.parse_args()

    assert dogru_mu("Evet.", "evet") and dogru_mu("3 objects", "3|three") and dogru_mu("Sağında.", "sağ") and not dogru_mu("hayır", "evet")
    os.makedirs(args.out, exist_ok=True)
    satirlar = []
    with open(os.path.join(args.out, "cevaplar.jsonl"), "a", encoding="utf-8") as log:
        for k in args.modeller:
            vla, mid = MODELLER[k]
            en, tr = tokenizer_sismesi(mid)
            satir = {"vla": vla, "omurga": mid, "token_en": en, "token_tr": tr, "sisme": round(tr / en, 2)}
            if not args.sadece_tokenizer:
                acc = vqa(mid, args.vqa_dir, log)
                satir |= {"vqa_en": round(acc["en"], 2), "vqa_tr": round(acc["tr"], 2),
                          "acik": round(acc["en"] - acc["tr"], 2)}
            print(satir)
            satirlar.append(satir)
    yol = os.path.join(args.out, "omurga_on_test.csv")
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[-1]))
        w.writeheader()
        w.writerows(satirlar)
    print("->", yol)


if __name__ == "__main__":
    main()
