#!/usr/bin/env python3
"""
Turkish pretest of VLM backbones: how well does each candidate VLA's language backbone know Turkish?

1) Tokenizer inflation: how many more tokens the Turkish instruction needs than the English one
   (data/real/libero_goal_tr.json).
2) Visual QA: asks the 50 questions from make_vqa_set.py in TR and EN, measures accuracy and the TR-EN gap.

Steps (all with ~/.venvs/lerobot/bin/python, from Paper/):
  1. For PaliGemma (π0.5 backbone): accept the license at https://huggingface.co/google/paligemma-3b-mix-224,
     then run `huggingface-cli login` with your own HF token.
  2. Build the question set once (Main_project must be installed with pip install -e .):
        python scripts/other/make_vqa_set.py --out data/other/vqa
  3. Run the test (local GPU is enough):
        python scripts/other/backbone_pretest.py                    # all three models
        python scripts/other/backbone_pretest.py --tokenizer-only   # token counts only, seconds
  4. Check results/other/backbone_pretest.csv; inspect wrong answers in backbone_pretest_answers.jsonl
     (keyword scoring, so evasive answers like "1." count as wrong).
  Note: needs jinja2>=3.1 in the lerobot venv (chat templates).

Metrics: inflation = TR tokens / EN tokens; vqa_en / vqa_tr = accuracy; gap = vqa_en - vqa_tr.
Output: results/other/backbone_pretest.csv (+ backbone_pretest_answers.jsonl, appended)
"""

import argparse
import csv
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# VLA -> backbone. PaliGemma is gated on Hugging Face (license acceptance required).
MODELS = {
    "smolvlm": ("SmolVLA", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"),
    "paligemma": ("π0.5", "google/paligemma-3b-mix-224"),
    "qwen3": ("Qwen3-VL based", "Qwen/Qwen3-VL-2B-Instruct"),
}


def tokenizer_inflation(model_id):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    pairs = json.load(open(os.path.join(ROOT, "data/real/libero_goal_tr.json"), encoding="utf-8"))
    en = sum(len(tok(e, add_special_tokens=False).input_ids) for e in pairs)
    tr = sum(len(tok(t, add_special_tokens=False).input_ids) for t in pairs.values())
    return en, tr


def normalize(s):
    s = s.lower().replace("İ", "i").replace("ı", "i")
    return re.sub(r"[^\w\s]", " ", s)


def is_correct(answer, expected):
    """expected may hold alternatives 'a|b'; a word must start with it (Turkish suffixes: 'sağında' starts with 'sağ')."""
    words = normalize(answer).split()
    return any(w.startswith(normalize(e).strip()) for e in expected.split("|") for w in words)


class Model:
    def __init__(self, model_id):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.id = model_id
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto").eval()

    def ask(self, img, question, lang):
        import torch

        if "paligemma" in self.id:  # no chat template; trained with an "answer <lang>" prefix
            inputs = self.proc(text=f"<image>answer {lang} {question}", images=img, return_tensors="pt")
        else:
            msg = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": question}]}]
            inputs = self.proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=True,
                                                   return_dict=True, return_tensors="pt")
        inputs = inputs.to(self.model.device, dtype=torch.bfloat16)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=16, do_sample=False)
        return self.proc.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def vqa(model_id, vqa_dir, log):
    from PIL import Image

    m = Model(model_id)
    qs = [json.loads(line) for line in open(os.path.join(vqa_dir, "questions.jsonl"), encoding="utf-8")]
    correct = {"tr": 0, "en": 0}
    for q in qs:
        img = Image.open(os.path.join(vqa_dir, q["img"])).convert("RGB")
        for lang in ("tr", "en"):
            a = m.ask(img, q[lang], lang)
            ok = is_correct(a, q[f"answer_{lang}"])
            correct[lang] += ok
            log.write(json.dumps({"model": model_id, "lang": lang, "type": q["type"], "question": q[lang], "answer": a,
                                  "expected": q[f"answer_{lang}"], "correct": ok}, ensure_ascii=False) + "\n")
    return {lang: correct[lang] / len(qs) for lang in correct}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--tokenizer-only", action="store_true")
    ap.add_argument("--vqa-dir", default=os.path.join(ROOT, "data/other/vqa"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results/other"))
    args = ap.parse_args()

    assert is_correct("Evet.", "evet") and is_correct("3 objects", "3|three") and is_correct("Sağında.", "sağ") \
        and not is_correct("hayır", "evet")
    os.makedirs(args.out, exist_ok=True)
    rows = []
    with open(os.path.join(args.out, "backbone_pretest_answers.jsonl"), "a", encoding="utf-8") as log:
        for key in args.models:
            vla, mid = MODELS[key]
            en, tr = tokenizer_inflation(mid)
            row = {"vla": vla, "backbone": mid, "tokens_en": en, "tokens_tr": tr, "inflation": round(tr / en, 2)}
            if not args.tokenizer_only:
                acc = vqa(mid, args.vqa_dir, log)
                row |= {"vqa_en": round(acc["en"], 2), "vqa_tr": round(acc["tr"], 2),
                        "gap": round(acc["en"] - acc["tr"], 2)}
            print(row)
            rows.append(row)
    path = os.path.join(args.out, "backbone_pretest.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[-1]))
        w.writeheader()
        w.writerows(rows)
    print("->", path)


if __name__ == "__main__":
    main()
