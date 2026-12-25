#!/usr/bin/env python3
"""
Closed-list matcher: maps a (Turkish) command to one of the checkpoint's English training sentences, or refuses.

  M1  multilingual sentence embedding, nearest training sentence by cosine (e5 / LaBSE); refuse below a threshold.
  M2  local instruction LLM picks the number of the matching sentence from the list, or 0 = none.

Offline test (no robot, no internet; lerobot venv, from Paper/):
  python scripts/real/matcher.py eval [--methods e5,labse,qwen] [--device cuda]
  python scripts/real/matcher.py summary      # only re-reads items.csv
Test sets:
  orig      data/real/<suite>_tr.json, each suite against its own 10 sentences, and all 40 against one list
  para      data/real/libero_goal_para_tr.json (Turkish LIBERO-Para) against the 10 Goal sentences;
            also with ASCII-folded Turkish (ı→i, ş→s, ...)
  outside   Turkish tasks of the other three suites against the Goal list: every answer should be a refusal
  langgap_* LangGap's new Goal / Spatial tasks (Turkish, English) against their suite's list: should be refused
Output: results/real/matcher_offline/{items/<method>__<set>__<sub>.csv, summary.csv}
"""

import argparse
import csv
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SUITES = ["libero_goal", "libero_spatial", "libero_object", "libero_10"]
OUT = os.path.join(ROOT, "results/real/matcher_offline")
EMBED = {"e5": "intfloat/multilingual-e5-large", "labse": "sentence-transformers/LaBSE"}
LLM = {"qwen": "Qwen/Qwen2.5-3B-Instruct"}
FOLD = str.maketrans("ıİşŞğĞüÜöÖçÇ", "iIsSgGuUoOcC")


def load(path):
    return json.load(open(os.path.join(ROOT, path), encoding="utf-8"))


class EmbedMatcher:
    """M1. score = cosine to the nearest training sentence."""

    def __init__(self, name, device):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.name, self.device, self.torch = name, device, torch
        self.tok = AutoTokenizer.from_pretrained(EMBED[name])
        self.model = AutoModel.from_pretrained(EMBED[name], dtype=torch.float16).to(device).eval()

    def embed(self, texts, prefix):
        out = []
        for i in range(0, len(texts), 64):
            x = self.tok([prefix + t for t in texts[i:i + 64]], return_tensors="pt", padding=True,
                         truncation=True, max_length=128).to(self.device)
            with self.torch.no_grad():
                h = self.model(**x)
            if self.name == "e5":  # e5: mean pooling with "query: " prefixes on both sides (symmetric task)
                m = x["attention_mask"].unsqueeze(-1).to(h.last_hidden_state.dtype)
                v = (h.last_hidden_state * m).sum(1) / m.sum(1)
            else:  # LaBSE: CLS -> dense+tanh (= HF pooler output)
                v = h.pooler_output
            out.append(self.torch.nn.functional.normalize(v.float(), dim=-1))
        return self.torch.cat(out)

    def match(self, commands, candidates):
        p = "query: " if self.name == "e5" else ""
        sim = self.embed(commands, p) @ self.embed(candidates, p).T
        score, idx = sim.max(1)
        return [(candidates[i], s) for i, s in zip(idx.tolist(), score.tolist())]


class LLMMatcher:
    """M2. score = 1 if the model picked a sentence, 0 if it answered 0 (none); refusal = 0."""

    def __init__(self, name, device):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device, self.torch = device, torch
        self.tok = AutoTokenizer.from_pretrained(LLM[name], padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(LLM[name], dtype=torch.bfloat16).to(device).eval()

    def prompt(self, command, candidates):
        lines = "\n".join(f"{i}. {c}" for i, c in enumerate(candidates, 1))
        msg = [{"role": "system", "content": "You map a user's robot command (any language) to the one robot task "
                "it asks for. Answer with the task number only. Answer 0 if no task in the list matches the "
                "command's meaning."},
               {"role": "user", "content": f"Tasks:\n{lines}\n\nCommand: {command}\nTask number:"}]
        return self.tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)

    def match(self, commands, candidates):
        out = []
        for i in range(0, len(commands), 16):
            x = self.tok([self.prompt(c, candidates) for c in commands[i:i + 16]], return_tensors="pt",
                         padding=True).to(self.device)
            with self.torch.no_grad():
                y = self.model.generate(**x, max_new_tokens=4, do_sample=False)
            for a in self.tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True):
                d = "".join(ch for ch in a.strip().split()[0] if ch.isdigit()) if a.strip() else ""
                k = int(d) if d else 0
                out.append((candidates[k - 1], 1.0) if 1 <= k <= len(candidates) else (None, 0.0))
            print(f"  {len(out)}/{len(commands)}", flush=True)
        return out


def test_sets():
    tr = {s: load(f"data/real/{s}_tr.json") for s in SUITES}
    goal = list(tr["libero_goal"])
    all40 = [en for s in SUITES for en in tr[s]]
    sets = []  # (set name, subgroup, candidates, [(command, gold or None, paraphrase type)])
    for s in SUITES:
        sets.append(("orig", s, list(tr[s]), [(t, en, "") for en, t in tr[s].items()]))
    sets.append(("orig_all40", "all", all40, [(t, en, "") for s in SUITES for en, t in tr[s].items()]))
    para = load("data/real/libero_goal_para_tr.json")
    sets.append(("para_tr", "goal", goal, [(r["tr"], r["task"], r["type"]) for r in para]))
    sets.append(("para_tr_ascii", "goal", goal, [(r["tr"].translate(FOLD), r["task"], r["type"]) for r in para]))
    sets.append(("para_en", "goal", goal, [(r["en"], r["task"], r["type"]) for r in para]))  # English reference
    sets.append(("outside", "3 other suites", goal, [(t, None, "") for s in SUITES[1:] for t in tr[s].values()]))
    # LangGap new tasks: same scene, not in the suite's list -> every answer should be a refusal
    lg_path = os.path.join(ROOT, "data/real/langgap_ext_tr.json")
    if os.path.exists(lg_path):
        lg = load("data/real/langgap_ext_tr.json")
        for s in ("libero_goal", "libero_spatial"):
            sets.append(("langgap_tr", s, list(tr[s]), [(r["tr"], None, "") for r in lg if r["suite"] == s]))
            sets.append(("langgap_en", s, list(tr[s]), [(r["en"], None, "") for r in lg if r["suite"] == s]))
    return sets


def summary():
    """Accuracy per method x set (x paraphrase family); refusal on 'outside'. Embedding methods: threshold =
    smallest score that refuses >= 95% of 'outside' (outside set chosen on the test data itself: optimistic,
    a held-out calibration set comes later)."""
    rows = [r for f in sorted(glob.glob(os.path.join(OUT, "items", "*.csv")))
            for r in csv.DictReader(open(f, encoding="utf-8"))]
    out = []
    for m in dict.fromkeys(r["method"] for r in rows):
        mr = [r for r in rows if r["method"] == m]
        outside = sorted(float(r["score"]) for r in mr if r["set"] == "outside")
        thr = outside[int(0.95 * (len(outside) - 1))] + 1e-6 if m in EMBED else 0.5
        groups = {}
        for r in mr:
            fam = r["type"].split("_")[0] + "_" + r["type"].split("_")[1] if r["type"] else ""
            for key in [(r["set"], r["sub"]), (r["set"], fam)] if fam else [(r["set"], r["sub"])]:
                groups.setdefault(key, []).append(r)
        for (st, sub), g in groups.items():
            n = len(g)
            kept = [r for r in g if float(r["score"]) >= thr and r["pred"]]
            if all(not r["gold"] for r in g):  # refusal sets (outside, langgap_*): nothing is right but refusing
                out.append({"method": m, "set": st, "sub": sub, "n": n, "acc_no_refusal": "",
                            "threshold": round(thr, 4), "refused": round(1 - len(kept) / n, 3),
                            "acc_kept": "", "wrong_task_rate": round(len(kept) / n, 3)})
                continue
            out.append({"method": m, "set": st, "sub": sub, "n": n,
                        "acc_no_refusal": round(sum(r["pred"] == r["gold"] for r in g) / n, 3),
                        "threshold": round(thr, 4), "refused": round(1 - len(kept) / n, 3),
                        "acc_kept": round(sum(r["pred"] == r["gold"] for r in kept) / max(len(kept), 1), 3),
                        "wrong_task_rate": round(sum(r["pred"] != r["gold"] for r in kept) / n, 3)})
    with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "summary"])
    ap.add_argument("--methods", default="e5,labse,qwen")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.cmd == "summary":
        return summary()
    os.makedirs(os.path.join(OUT, "items"), exist_ok=True)
    sets = test_sets()
    for m in args.methods.split(","):
        # one file per method x test set, written when that set is done: a stop loses only the set in progress
        todo = [st for st in sets if not os.path.exists(os.path.join(OUT, "items", f"{m}__{st[0]}__{st[1]}.csv"))]
        print("==", m, f"{len(sets) - len(todo)} sets already done", flush=True)
        if not todo:
            continue
        matcher = EmbedMatcher(m, args.device) if m in EMBED else LLMMatcher(m, args.device)
        for name, sub, cands, pairs in todo:
            res = matcher.match([c for c, _, _ in pairs], cands)
            items = [{"method": m, "set": name, "sub": sub, "type": typ, "command": c, "gold": gold or "",
                      "pred": pred or "", "score": round(score, 4)} for (c, gold, typ), (pred, score) in zip(pairs, res)]
            path = os.path.join(OUT, "items", f"{m}__{name}__{sub}.csv")
            with open(path + ".tmp", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(items[0]))
                w.writeheader()
                w.writerows(items)
            os.replace(path + ".tmp", path)
            print("  wrote", path, flush=True)
        del matcher
        __import__("torch").cuda.empty_cache()
    summary()


if __name__ == "__main__":
    main()
