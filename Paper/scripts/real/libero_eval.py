#!/usr/bin/env python3
"""
LIBERO closed-loop evaluation with the task instruction replaced (no training involved).

Runs lerobot-eval unchanged; only LiberoEnv's task_description is swapped through a JSON
mapping (original English instruction -> new instruction).

Arms (--arm):
  K0     English, original instruction (no mapping)
  K1     Turkish, zero-shot              data/real/<suite>_tr.json
  K2     TR -> EN machine translation    data/real/<suite>_tr2en.json (made by translate_tr2en.py, Qwen3-VL-2B)
  K2_<b> TR -> EN with translator <b>    data/real/tr2en/<suite>_<b>.json (made by translate_compare.py;
         b = nllb, tgemma, tgemma_gloss, google)
  K9     wrong instruction (baseline)    data/real/<suite>_tr_wrong.json (Turkish of another task)
  K9en   wrong instruction, English      data/real/<suite>_en_wrong.json
  SC_<c> one English word changed        structral_change_test/sim/<suite>_SC_<c>.json (c = verb, noun, function, please)
  PARA_EN / PARA_TR  LIBERO-Para paraphrase (English / Turkish), a different one per episode:
         data/real/para/<suite>_para_{en,tr}.json maps a task to a list; episode i (init state i) gets item i
  empty  empty instruction ("")
  OS     oracle swap: Turkish image-token key/values, English word/state key/values (see patch_model)
  FL<k>  English word embeddings pooled to k = 4, 8, 16 tokens (see patch_model)

Usage (from Paper/):
  LIBERO_CONFIG_PATH=$PWD/.libero MUJOCO_GL=egl .venv_libero/bin/python scripts/real/libero_eval.py \
      --arm K1 --policy HuggingFaceVLA/smolvla_libero --suite libero_goal --n 10
Output: <out-root, default results/real/libero>/<policy>_<suite>_<arm>_s<seed>/ (lerobot eval_info.json + videos)
"""

import argparse
import json
import os
import sys

from translate_compare import BACKENDS

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAPPINGS = {
    "K0": None,
    "K1": "data/real/{suite}_tr.json",
    "K2": "data/real/{suite}_tr2en.json",
    **{f"K2_{b}": f"data/real/tr2en/{{suite}}_{b}.json" for b in BACKENDS},
    # one-word English changes, made by structral_change_test/make_sim_arms.py
    **{f"SC_{c}": f"structral_change_test/sim/{{suite}}_SC_{c}.json" for c in ("verb", "noun", "function", "please")},
    # LIBERO-Para (Goal only): one paraphrase per episode, made by para_sample.py
    "PARA_EN": "data/real/para/{suite}_para_en.json",
    "PARA_TR": "data/real/para/{suite}_para_tr.json",
    "PARA_TR2EN": "data/real/para/{suite}_para_tr2en.json",  # para_arms.py: NLLB TR -> EN
    "PARA_MATCH": "data/real/para/{suite}_para_match.json",  # para_arms.py: LaBSE matcher, nearest training sentence
    "K9": "data/real/{suite}_tr_wrong.json",
    "K9en": "data/real/{suite}_en_wrong.json",
    "empty": "",
}
MODEL_ARMS = ("OS", "FL4", "FL8", "FL16")  # model-side arms, see patch_model; env instruction stays English


def patch_instruction(mapping, pin_init=False):
    """Replace the LiberoEnv task instruction. mapping None: leave as is, {}: empty instruction.
    A list value gives one instruction per episode: episode i gets item i.
    pin_init: episode i loads init state i (as vla_adapter_eval.py), so arms are paired episode by episode.

    LiberoEnv.reset is also called by LiberoEnv.step and by gym's SAME_STEP autoreset when an episode ends,
    and every call advances init_state_id. Only the eval loop's reset passes a seed, so only seeded resets
    count as episode starts."""
    if mapping is None and not pin_init:
        return
    from lerobot.envs import libero as L

    original, original_reset = L.LiberoEnv._make_envs_task, L.LiberoEnv.reset

    def patched(self, task_suite, task_id=0):
        result = original(self, task_suite, task_id)
        en = self.task_description
        # KeyError on a missing entry on purpose: no silent fallback to English
        self.task_description = "" if mapping == {} else mapping[en]
        if isinstance(self.task_description, list):
            self._per_episode, self.task_description = self.task_description, None
            return result
        print(f"[instruction] {en!r} -> {self.task_description!r}", flush=True)
        return result

    def reset(self, seed=None, **kwargs):
        if seed is not None:  # a real episode start (auto-resets after an episode pass no seed)
            ep = self._episode = getattr(self, "_episode", -1) + 1
            assert self._reset_stride == 1, "per-episode pinning assumes --batch 1"
            if pin_init:
                self.init_state_id = ep
            if getattr(self, "_per_episode", None) is not None:
                # IndexError past the list on purpose: more episodes than paraphrases is a setup error
                self.task_description = self._per_episode[ep]
            print(f"[instruction] episode {ep} init {self.init_state_id} -> {self.task_description!r}", flush=True)
        return original_reset(self, seed=seed, **kwargs)

    if mapping is not None:
        L.LiberoEnv._make_envs_task = patched
    L.LiberoEnv.reset = reset


def patch_model(arm, suite):
    """Model-side arms (SmolVLA only). The env keeps the original English instruction.

    OS     oracle swap: the prefix is also run with the Turkish instruction, and its image-token key/values
           replace the English ones; language and state key/values stay English. Turkish can then reach the
           action expert only through the image tokens (which attend to the words in the prefix).
    FL<k>  fixed length: the English word-token embeddings are average-pooled (or stretched) to k tokens before
           the VLM. Tests whether k soft tokens (design B) can carry the instruction.
    """
    if arm not in MODEL_ARMS:
        return
    import torch
    import torch.nn.functional as F
    from lerobot.policies.smolvla import modeling_smolvla as M

    VF = M.VLAFlowMatching
    if arm.startswith("FL"):
        k, orig_prefix = int(arm[2:]), VF.embed_prefix

        def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state=None):
            embs, pad, att = orig_prefix(self, images, img_masks, lang_tokens, lang_masks, state=state)
            assert self.prefix_length <= 0 and lang_masks.all(), "expects no prefix/word padding (one task per batch)"
            n = lang_tokens.shape[1]
            a = embs.shape[1] - n - 1  # prefix = [image block][word tokens][state]
            words = F.adaptive_avg_pool1d(embs[:, a:a + n].transpose(1, 2).float(), k).transpose(1, 2).to(embs.dtype)
            cut = lambda t, mid: torch.cat([t[:, :a], mid, t[:, a + n:]], 1)  # noqa: E731
            return cut(embs, words), cut(pad, pad[:, a:a + 1].expand(-1, k)), cut(att, att[:, a:a + 1].expand(-1, k))

        VF.embed_prefix = embed_prefix
        return

    from transformers import AutoTokenizer

    tr = json.load(open(os.path.join(ROOT, MAPPINGS["K1"].format(suite=suite)), encoding="utf-8"))
    W = M.SmolVLMWithExpertModel
    orig_sample, orig_fwd = VF.sample_actions, W.forward
    stash = {}

    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kw):
        tok = stash.setdefault("tok", AutoTokenizer.from_pretrained(self.config.vlm_model_name))
        en = tok.decode(lang_tokens[0][lang_masks[0]], skip_special_tokens=True).strip()
        assert all(tok.decode(t[m], skip_special_tokens=True).strip() == en for t, m in zip(lang_tokens, lang_masks))
        t = tok([tr[en] + "\n"] * len(lang_tokens), padding="longest", padding_side="right",
                max_length=self.config.tokenizer_max_length, truncation=True, return_tensors="pt")
        ids, mask = t["input_ids"].to(lang_tokens.device), t["attention_mask"].to(lang_masks.device).bool()
        embs, pad, att = self.embed_prefix(images, img_masks, ids, mask, state=state)
        _, kv = orig_fwd(self.vlm_with_expert, attention_mask=M.make_att_2d_masks(pad, att),
                         position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None,
                         inputs_embeds=[embs, None], use_cache=True, fill_kv_cache=True)
        stash["a"], stash["kv"] = embs.shape[1] - ids.shape[1] - 1, kv
        try:
            return orig_sample(self, images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kw)
        finally:
            stash.pop("kv", None)

    def forward(self, *args, **kwargs):
        out = orig_fwd(self, *args, **kwargs)
        if kwargs.get("fill_kv_cache") and "kv" in stash:
            a, kv_tr = stash.pop("a"), stash.pop("kv")
            if "logged" not in stash:  # one-off log: how much Turkish moves the image values, relative, per layer
                stash["logged"] = 1
                rel = [((c["value_states"][:, :a] - kv_tr[i]["value_states"][:, :a]).norm()
                        / c["value_states"][:, :a].norm()).item() for i, c in sorted(out[1].items())]
                print("[OS] image value |EN-TR|/|EN| per layer: " + " ".join(f"{r:.2g}" for r in rel), flush=True)
            for layer, c in out[1].items():
                for key in ("key_states", "value_states"):
                    c[key][:, :a] = kv_tr[layer][key][:, :a]
        return out

    VF.sample_actions, W.forward = sample_actions, forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(MAPPINGS) + list(MODEL_ARMS))
    ap.add_argument("--policy", default="HuggingFaceVLA/smolvla_libero")
    ap.add_argument("--suite", default="libero_goal", choices=["libero_goal", "libero_spatial", "libero_object", "libero_10"])
    ap.add_argument("--n", type=int, default=10, help="episodes per task")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--out-root", default="results/real/libero", help="relative to Paper/")
    ap.add_argument("--pin-init", action="store_true", help="episode i = init state i (pairs arms; batch 1)")
    args, extra = ap.parse_known_args()

    path = MAPPINGS.get(args.arm)
    mapping = None if path is None else {} if path == "" else json.load(open(os.path.join(ROOT, path.format(suite=args.suite)), encoding="utf-8"))
    patch_instruction(mapping, args.pin_init)
    patch_model(args.arm, args.suite)

    out_dir = os.path.join(ROOT, args.out_root,
                           f"{args.policy.split('/')[-1]}_{args.suite}_{args.arm}_s{args.seed}")
    sys.argv = [
        "lerobot-eval",
        f"--policy.path={args.policy}",
        "--env.type=libero",
        f"--env.task={args.suite}",
        f"--eval.batch_size={args.batch}",
        f"--eval.n_episodes={args.n}",
        f"--seed={args.seed}",
        f"--output_dir={out_dir}",
        "--policy.device=cuda",
        *extra,
    ]
    from lerobot.scripts.lerobot_eval import main as eval_main

    eval_main()


if __name__ == "__main__":
    main()
