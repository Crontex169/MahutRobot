#!/usr/bin/env python3
"""
Compares Turkish -> English translators for arm K2 offline, before any simulation.
Writes only new files; does not touch data/real/<suite>_tr2en.json that libero_eval.py reads.

Backends:
  nllb          facebook/nllb-200-distilled-1.3B, dedicated MT model, no glossary
  tgemma        google/translategemma-4b-it with its official prompt (gated: accept the Gemma license on HF first)
  tgemma_gloss  same model + data/real/tr2en_glossary.json added to the prompt
  google        Google Cloud Translation v2 REST, API key in env GOOGLE_TRANSLATE_API_KEY

Usage (from Paper/, lerobot venv; --device cpu by default so a running eval keeps the GPU):
  python scripts/real/translate_compare.py translate --backend nllb [--suite all] [--device cpu] [--model <hf id>]
  python scripts/real/translate_compare.py score
Output: data/real/tr2en/<suite>_<backend>.json (same format as <suite>_tr2en.json, the winner can replace it)
        results/real/translation/summary.csv, details.csv (details has an empty meaning_ok column for manual review)
The current K2 file (<suite>_tr2en.json, Qwen3-VL-2B) is scored too, as backend "qwen3vl2b".
"""

import argparse
import csv
import json
import os
import re
import urllib.request
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SUITES = ["libero_goal", "libero_spatial", "libero_object", "libero_10"]
BACKENDS = ["nllb", "tgemma", "tgemma_gloss", "google"]  # libero_eval.py makes arm K2_<backend> for each
OUT_DIR = os.path.join(ROOT, "data/real/tr2en")
RES_DIR = os.path.join(ROOT, "results/real/translation")
# NLLB 1.3B-distilled: the 3.3B repo is 17.6 GB of fp32 .bin, too big for the free disk next to TranslateGemma.
DEFAULT_MODEL = {"nllb": "facebook/nllb-200-distilled-1.3B", "tgemma": "google/translategemma-4b-it",
                 "tgemma_gloss": "google/translategemma-4b-it"}


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def glossary():
    return load_json(os.path.join(ROOT, "data/real/tr2en_glossary.json"))


def nllb(texts, model_id, device):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, src_lang="tur_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()
    x = tok(texts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        y = model.generate(**x, forced_bos_token_id=tok.convert_tokens_to_ids("eng_Latn"),
                           num_beams=4, max_new_tokens=64)
    return tok.batch_decode(y, skip_special_tokens=True)


def tgemma(texts, model_id, device, use_glossary):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()
    gloss = "Use these fixed term translations (Turkish = English):\n" + "\n".join(
        f"{t} = {e}" for t, e in glossary().items()) + "\n\n"
    out = []
    for t in texts:
        msg = [{"role": "user", "content": [{"type": "text", "source_lang_code": "tr", "target_lang_code": "en",
                                             "text": t}]}]
        prompt = proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
        if use_glossary:
            # Not an officially supported TranslateGemma input: glossary goes at the start of the user turn,
            # the rest of the official template is kept as is.
            head = "<start_of_turn>user\n"
            assert head in prompt, "unexpected TranslateGemma chat template"
            prompt = prompt.replace(head, head + gloss, 1)
        x = proc.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            y = model.generate(**x, do_sample=False, max_new_tokens=64)
        out.append(proc.tokenizer.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True))
    return out


def google(texts):
    key = os.environ.get("GOOGLE_TRANSLATE_API_KEY")
    if not key:
        raise SystemExit("set GOOGLE_TRANSLATE_API_KEY")
    req = urllib.request.Request(
        "https://translation.googleapis.com/language/translate/v2",
        data=json.dumps({"q": texts, "source": "tr", "target": "en", "format": "text"}).encode(),
        headers={"Content-Type": "application/json", "X-Goog-Api-Key": key})  # key in header, never in the URL
    with urllib.request.urlopen(req, timeout=60) as r:
        return [d["translatedText"] for d in json.load(r)["data"]["translations"]]


def translate(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    model_id = args.model or DEFAULT_MODEL.get(args.backend)
    for suite in SUITES if args.suite == "all" else [args.suite]:
        tr = load_json(os.path.join(ROOT, f"data/real/{suite}_tr.json"))
        texts = list(tr.values())
        if args.backend == "nllb":
            hyp = nllb(texts, model_id, args.device)
        elif args.backend == "google":
            hyp = google(texts)
        else:
            hyp = tgemma(texts, model_id, args.device, args.backend == "tgemma_gloss")
        # Same post-processing as translate_tr2en.py so the file can drop into K2 unchanged.
        out = {en: h.strip().strip(".").lower() for en, h in zip(tr, hyp)}
        path = os.path.join(OUT_DIR, f"{suite}_{args.backend}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        for (en, h), t in zip(out.items(), texts):
            print(f"{'OK ' if norm(h) == norm(en) else '   '}{t!r} -> {h!r}   (original: {en!r})")
        print(f"wrote {os.path.relpath(path, ROOT)}  [{model_id or 'google v2'}]")


def norm(s):
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


def chrf(hyp, ref, n=6, beta=2):
    # shortcut: sentence-level character chrF (sacrebleu CHRF without its corpus pooling); use sacrebleu for paper tables.
    h, r = hyp.replace(" ", ""), ref.replace(" ", "")
    ps, rs = [], []
    for k in range(1, n + 1):
        hg = Counter(h[i:i + k] for i in range(len(h) - k + 1))
        rg = Counter(r[i:i + k] for i in range(len(r) - k + 1))
        m = sum((hg & rg).values())
        if hg:
            ps.append(m / sum(hg.values()))
        if rg:
            rs.append(m / sum(rg.values()))
    p, rc = (sum(ps) / len(ps) if ps else 0.0), (sum(rs) / len(rs) if rs else 0.0)
    return 0.0 if p + rc == 0 else 100 * (1 + beta ** 2) * p * rc / (beta ** 2 * p + rc)


def term_hits(hyp, ref, terms):
    """Glossary terms present in the reference, and how many of them the translation kept."""
    has = lambda term, s: re.search(rf"\b{re.escape(term)}\b", s) is not None
    want = [t for t in terms if has(t, ref)]
    return sum(has(t, hyp) for t in want), len(want)


def score(_args):
    assert chrf("put the bowl", "put the bowl") == 100 and chrf("abc", "xyz") == 0
    assert term_hits("place the case on the oven", "put the bowl on the stove", ["bowl", "stove"]) == (0, 2)
    terms = sorted({norm(e) for e in glossary().values()})
    files = [(f"data/real/{s}_tr2en.json", s, "qwen3vl2b") for s in SUITES]
    for name in sorted(os.listdir(OUT_DIR)) if os.path.isdir(OUT_DIR) else []:
        suite = next((s for s in SUITES if name.startswith(s + "_")), None)
        if suite and name.endswith(".json"):
            files.append((f"data/real/tr2en/{name}", suite, name[len(suite) + 1:-5]))
    rows = []
    for rel, suite, backend in files:
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            continue
        tr = load_json(os.path.join(ROOT, f"data/real/{suite}_tr.json"))
        for en, hyp in load_json(path).items():
            ref, h = norm(en), norm(hyp)
            hit, tot = term_hits(h, ref, terms)
            rows.append({"backend": backend, "suite": suite, "english": en, "turkish": tr[en], "translation": hyp,
                         "exact": int(h == ref), "chrf": round(chrf(h, ref), 1), "terms_hit": hit,
                         "terms_total": tot, "meaning_ok": ""})
    os.makedirs(RES_DIR, exist_ok=True)
    with open(os.path.join(RES_DIR, "details.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for b in dict.fromkeys(r["backend"] for r in rows):
        rs = [r for r in rows if r["backend"] == b]
        tot = sum(r["terms_total"] for r in rs)
        summary.append({"backend": b, "n": len(rs), "suites": " ".join(dict.fromkeys(r["suite"] for r in rs)),
                        "exact_pct": round(100 * sum(r["exact"] for r in rs) / len(rs), 1),
                        "chrf": round(sum(r["chrf"] for r in rs) / len(rs), 1),
                        "term_acc_pct": round(100 * sum(r["terms_hit"] for r in rs) / tot, 1) if tot else ""})
    with open(os.path.join(RES_DIR, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"{'backend':14} {'n':>3} {'exact%':>7} {'chrF':>6} {'terms%':>7}  suites")
    for s in summary:
        print(f"{s['backend']:14} {s['n']:>3} {s['exact_pct']:>7} {s['chrf']:>6} {s['term_acc_pct']:>7}  {s['suites']}")
    print(f"wrote {os.path.relpath(RES_DIR, ROOT)}/summary.csv, details.csv")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("translate")
    t.add_argument("--backend", required=True, choices=BACKENDS)
    t.add_argument("--suite", default="all", choices=["all"] + SUITES)
    t.add_argument("--model", help="override the HF model id (e.g. google/translategemma-12b-it)")
    t.add_argument("--device", default="cpu")
    sub.add_parser("score")
    args = ap.parse_args()
    translate(args) if args.cmd == "translate" else score(args)


if __name__ == "__main__":
    main()
