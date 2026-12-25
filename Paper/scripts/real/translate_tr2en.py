#!/usr/bin/env python3
"""
Translates the Turkish instructions back to English with a local model for arm K2 (no internet/API).
Also writes the English wrong-instruction file for K9en (same task shift as the Turkish wrong file).

Usage (from Paper/): python scripts/real/translate_tr2en.py [--suite libero_goal] [--model Qwen/Qwen3-VL-2B-Instruct]
Output: data/real/<suite>_tr2en.json, data/real/<suite>_en_wrong.json
"""

import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--suite", default="libero_goal")
    args = ap.parse_args()
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    tr = json.load(open(os.path.join(ROOT, f"data/real/{args.suite}_tr.json"), encoding="utf-8"))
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
        print(f"{t!r} -> {out[en]!r}   (original: {en!r})")
    json.dump(out, open(os.path.join(ROOT, f"data/real/{args.suite}_tr2en.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # K9en: carry the Turkish wrong-instruction mapping over to English (same task shift)
    tr_inv = {v: k for k, v in tr.items()}
    wrong = json.load(open(os.path.join(ROOT, f"data/real/{args.suite}_tr_wrong.json"), encoding="utf-8"))
    en_wrong = {en: tr_inv[t] for en, t in wrong.items()}
    assert all(k != v for k, v in en_wrong.items())
    json.dump(en_wrong, open(os.path.join(ROOT, f"data/real/{args.suite}_en_wrong.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
