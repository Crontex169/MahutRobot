#!/usr/bin/env python3
"""
K2 kolu için Türkçe talimatları yerel bir modelle İngilizceye çevirir (internet/API yok).
Ayrıca K9en için İngilizce yanlış-talimat dosyasını (TR yanlış dosyasıyla aynı kaydırma) üretir.

Kullanım (Paper/ içinden): ~/.venvs/lerobot/bin/python scripts/cevir.py [--model Qwen/Qwen3-VL-2B-Instruct]
Çıktı: veri/libero_goal_tr2en.json, veri/libero_goal_en_yanlis.json
"""

import argparse
import json
import os

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    tr = json.load(open(os.path.join(KOK, "veri/libero_goal_tr.json"), encoding="utf-8"))
    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16).to(args.device).eval()
    out = {}
    for en, t in tr.items():
        msg = [{"role": "user", "content": [{"type": "text", "text":
               "Translate this Turkish robot command into English. Reply with only the translation, "
               f"lowercase, no punctuation.\n{t}"}]}]
        x = proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True,
                                     return_tensors="pt").to(args.device)
        with torch.no_grad():
            y = model.generate(**x, max_new_tokens=32, do_sample=False)
        out[en] = proc.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip().strip(".").lower()
        print(f"{t!r} -> {out[en]!r}   (orijinal: {en!r})")
    json.dump(out, open(os.path.join(KOK, "veri/libero_goal_tr2en.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # K9en: TR yanlış dosyasındaki eşlemeyi İngilizceye taşı (aynı görev kaydırması)
    tr_ters = {v: k for k, v in tr.items()}
    yanlis = json.load(open(os.path.join(KOK, "veri/libero_goal_tr_yanlis.json"), encoding="utf-8"))
    en_yanlis = {en: tr_ters[t] for en, t in yanlis.items()}
    assert all(k != v for k, v in en_yanlis.items())
    json.dump(en_yanlis, open(os.path.join(KOK, "veri/libero_goal_en_yanlis.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
