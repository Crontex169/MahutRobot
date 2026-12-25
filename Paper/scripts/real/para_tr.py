#!/usr/bin/env python3
"""
Turkish LIBERO-Para: labels every LIBERO-Para paraphrase (LIBERO-Goal only) with its original task and
machine-translates it to Turkish with a local model (no internet/API). Default translator: TranslateGemma +
project glossary (NLLB en->tr was tried first and mistranslated "bowl" as jar/tray and "stove" as oven).

Task label = the original LIBERO-Goal task whose BDDL (:goal ...) block is identical to the paraphrase's.
Paraphrase type = file name without the _evalN_verM.bddl suffix (e.g. act_lexical_addition_deletion).

Usage (from Paper/, lerobot venv): python scripts/real/para_tr.py [--device cuda]
Output: data/real/libero_goal_para_tr.json  (list of {file, type, task, en, tr, translator})
"""

import argparse
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PARA = glob.glob("/home/deniz/Ortak/hf_cache/hub/datasets--HAI-Lab--LIBERO-Para/snapshots/*/bddl_files")
GOAL = os.path.join(ROOT, ".venv_libero/lib/python3.10/site-packages/libero/libero/bddl_files/libero_goal")
OUT = os.path.join(ROOT, "data/real/libero_goal_para_tr.json")


def parse(path):
    text = open(path, encoding="utf-8").read()
    lang = re.search(r"\(:language (.*?)\)\s*\n", text).group(1).strip()
    goal = " ".join(re.search(r"\(:goal(.*?)\n  \)", text, re.S).group(1).split())
    return lang, goal


def nllb_en2tr(texts, device, done, save, batch=32):
    """Translates texts[len(done):]; calls save(done) after every batch so a stop loses at most one batch."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    mid = "facebook/nllb-200-distilled-1.3B"
    tok = AutoTokenizer.from_pretrained(mid, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(mid, dtype=torch.bfloat16).to(device).eval()
    out = done
    for i in range(len(done), len(texts), batch):
        x = tok(texts[i:i + batch], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            y = model.generate(**x, forced_bos_token_id=tok.convert_tokens_to_ids("tur_Latn"),
                               num_beams=4, max_new_tokens=96)
        out += tok.batch_decode(y, skip_special_tokens=True)
        save(out)
        print(f"{len(out)}/{len(texts)}  {texts[i]!r} -> {out[i]!r}", flush=True)
    return out


def tgemma_en2tr(texts, device, done, save, batch=8):
    """TranslateGemma en->tr with the project glossary (inverted to en = tr) prepended to the user turn, as in
    translate_compare.py's tgemma_gloss. 4B bf16 does not fit 8 GB: device_map=auto offloads part to CPU."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    mid = "google/translategemma-4b-it"
    proc = AutoProcessor.from_pretrained(mid)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        mid, dtype=torch.bfloat16, device_map="auto" if device == "cuda" else "cpu",
        max_memory={0: "7GiB", "cpu": "24GiB"} if device == "cuda" else None).eval()
    gloss = json.load(open(os.path.join(ROOT, "data/real/tr2en_glossary.json"), encoding="utf-8"))
    head = "Use these fixed term translations (English = Turkish):\n" + "\n".join(
        f"{e} = {t}" for t, e in gloss.items()) + "\n\n"

    def prompt(t):
        msg = [{"role": "user", "content": [{"type": "text", "source_lang_code": "en", "target_lang_code": "tr",
                                             "text": t}]}]
        p = proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
        assert "<start_of_turn>user\n" in p, "unexpected TranslateGemma chat template"
        return p.replace("<start_of_turn>user\n", "<start_of_turn>user\n" + head, 1)

    out = done
    for i in range(len(done), len(texts), batch):
        x = proc.tokenizer([prompt(t) for t in texts[i:i + batch]], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(model.device)
        with torch.no_grad():
            y = model.generate(**x, do_sample=False, max_new_tokens=64)
        out += [d.strip() for d in proc.tokenizer.batch_decode(y[:, x["input_ids"].shape[1]:],
                                                                skip_special_tokens=True)]
        save(out)
        print(f"{len(out)}/{len(texts)}  {texts[i]!r} -> {out[i]!r}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--backend", default="tgemma_gloss", choices=["tgemma_gloss", "nllb"])
    args = ap.parse_args()
    assert len(PARA) == 1, PARA

    goal2task = {}
    for f in glob.glob(os.path.join(GOAL, "*.bddl")):
        goal2task[parse(f)[1]] = os.path.basename(f)[:-5].replace("_", " ")
    assert len(goal2task) == 10, "two LIBERO-Goal tasks share a goal block"
    tasks = set(json.load(open(os.path.join(ROOT, "data/real/libero_goal_tr.json"), encoding="utf-8")))
    assert set(goal2task.values()) == tasks, "BDDL task names differ from data/real/libero_goal_tr.json keys"

    rows = []
    for f in sorted(glob.glob(os.path.join(PARA[0], "*.bddl"))):
        lang, goal = parse(f)
        name = os.path.basename(f)
        rows.append({"file": name, "type": re.sub(r"_eval\d+_ver\d+\.bddl$", "", name),
                     "task": goal2task[goal], "en": lang})
    print(len(rows), "paraphrases")
    part = OUT + f".{args.backend}.partial"
    done = json.load(open(part, encoding="utf-8")) if os.path.exists(part) else []
    if done:
        print("resuming after", len(done))

    def save(tr):
        json.dump(tr, open(part + ".tmp", "w", encoding="utf-8"), ensure_ascii=False)
        os.replace(part + ".tmp", part)  # atomic: a stop mid-write never corrupts the partial file

    fn = tgemma_en2tr if args.backend == "tgemma_gloss" else nllb_en2tr
    for r, t in zip(rows, fn([r["en"] for r in rows], args.device, done, save)):
        r["tr"], r["translator"] = t, args.backend
    json.dump(rows, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.remove(part)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
