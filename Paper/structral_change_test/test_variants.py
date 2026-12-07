#!/usr/bin/env python3
"""
Offline one-word-change test: how much does each variant in variants.csv change SmolVLA's output?

No success/failure rollouts. For every task we take real LIBERO observations (the scene at reset, and
optionally a few later steps while the policy follows the ORIGINAL instruction), then feed the same
observation with the original and with each one-word variant, with the same flow-matching noise, and measure:

  action_dist    mean L2 distance between the two predicted 50-step action chunks (normalized action space)
  action_shift   action_dist / wrong_ceiling  (0 = same plan, 1 = as different as another task's instruction)
  img_feat_dist  1 - cosine of the VLM key/value features of the IMAGE tokens (what the action expert reads),
                 mean over layers. Image tokens are the same count in both runs, so they are compared one-to-one;
                 they still change because images and words attend to each other.
  lang_feat_dist 1 - cosine of the mean-pooled key/value features of the WORD tokens, mean over layers.

Baselines per observation (results/baselines.csv):
  noise_floor    original vs original with different noise (change caused by randomness alone)
Every comparison uses the same noise on both sides and is averaged over --noise-seeds seeds.
  wrong_ceiling  original vs each other task's original instruction in the same suite (mean)
  empty          original vs empty instruction ""

Usage (from Paper/; LIBERO venv, GPU ~3.6 GB, run nothing else on the GPU):
  .venv_libero/bin/python structral_change_test/test_variants.py                       # full run
  .venv_libero/bin/python structral_change_test/test_variants.py --tasks 1 --probe-steps 0 --scenes 1   # smoke test
Output: structral_change_test/results/{per_variant,baselines,summary}.csv
"""

import argparse
import copy
import csv
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(ROOT, ".libero"))
os.environ.setdefault("MUJOCO_GL", "egl")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=os.path.join(HERE, "variants.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--policy", default="HuggingFaceVLA/smolvla_libero")
    ap.add_argument("--suites", nargs="+", default=["libero_goal", "libero_spatial"])
    ap.add_argument("--tasks", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--scenes", type=int, default=2, help="LIBERO init states per task (0..n-1, same as eval episodes)")
    ap.add_argument("--probe-steps", nargs="+", type=int, default=[0, 60, 120],
                    help="env steps (following the original instruction) at which variants are compared")
    ap.add_argument("--noise-seeds", type=int, default=3,
                    help="every comparison is averaged over this many matched noise seeds (same seed on both sides)")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def load_variants(path, suites, tasks):
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["suite"] in suites and int(r["task_id"]) in tasks]
    assert rows, "no variants selected"
    return rows


class Probe:
    """Runs the policy on one fixed observation with any instruction; captures the VLM key/value cache."""

    def __init__(self, policy, preprocessor, device):
        import torch

        self.torch, self.policy, self.pre = torch, policy, preprocessor
        cfg = policy.config
        self.noise_shape = (1, cfg.chunk_size, cfg.max_action_dim)
        self.device = device
        self.cap = {}
        model = policy.model
        orig_prefix, orig_fwd = model.embed_prefix, model.vlm_with_expert.forward

        def embed_prefix(images, img_masks, lang_tokens, lang_masks, state=None):
            out = orig_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
            self.cap["n_lang"], self.cap["lang_mask"], self.cap["n_prefix"] = lang_tokens.shape[1], lang_masks, out[0].shape[1]
            return out

        def forward(*a, **k):
            out = orig_fwd(*a, **k)
            if k.get("fill_kv_cache"):
                self.cap["kv"] = out[1]
            return out

        model.embed_prefix, model.vlm_with_expert.forward = embed_prefix, forward

    def noise(self, seed):
        g = self.torch.Generator(device="cpu").manual_seed(seed)
        return self.torch.randn(self.noise_shape, generator=g).to(self.device)

    def run(self, obs, text, seed=0):
        """obs: observation after env_preprocessor, without 'task'. Returns (action chunk, img feats, lang feats)."""
        torch = self.torch
        b = copy.deepcopy(obs)
        b["task"] = [text]
        batch = self.pre(b)
        self.policy.reset()
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(batch, noise=self.noise(seed))[0].float()
        n_img = self.cap["n_prefix"] - self.cap["n_lang"] - 1  # prefix = [image tokens][word tokens][state]
        mask = self.cap["lang_mask"][0].bool()
        img, lang = [], []
        for layer in sorted(self.cap["kv"]):
            kv = torch.cat([self.cap["kv"][layer]["key_states"], self.cap["kv"][layer]["value_states"]], -1)[0].float()
            kv = kv.reshape(kv.shape[0], -1)  # (tokens, heads*dim*2)
            img.append(kv[:n_img].flatten())
            words = kv[n_img:n_img + self.cap["n_lang"]][mask]
            lang.append(words.mean(0) if len(words) else torch.zeros_like(kv[0]))
        return chunk, img, lang


def dists(a, b):
    """(action_dist, img_feat_dist, lang_feat_dist) between two Probe.run results."""
    import torch.nn.functional as F

    act = (a[0] - b[0]).norm(dim=-1).mean().item()
    img = sum(1 - F.cosine_similarity(x, y, dim=0).item() for x, y in zip(a[1], b[1])) / len(a[1])
    lang = sum(1 - F.cosine_similarity(x, y, dim=0).item() for x, y in zip(a[2], b[2])) / len(a[2])
    return act, img, lang


def observations(env, policy, env_pre, pre, post, env_post, original, scenes, probe_steps):
    """Yields (scene, step, obs) at the probe steps, stepping the env with the ORIGINAL instruction."""
    import torch
    from lerobot.envs.utils import preprocess_observation
    from lerobot.utils.constants import ACTION

    last = max(probe_steps)
    for scene in range(scenes):
        raw, _ = env.reset(seed=[1000 + scene])
        policy.reset()
        for step in range(last + 1):
            obs = env_pre(preprocess_observation(raw))
            if step in probe_steps:
                yield scene, step, obs
                policy.reset()
            if step == last:
                break
            b = copy.deepcopy(obs)
            b["task"] = [original]
            with torch.inference_mode():
                action = post(policy.select_action(pre(b)))
            action = env_post({ACTION: action})[ACTION].to("cpu").numpy()
            raw, _, terminated, truncated, _ = env.step(action)
            if terminated.any() or truncated.any():  # task finished early: later probe steps are skipped
                break


def main():
    args = parse_args()
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnv
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    variants = load_variants(args.variants, args.suites, args.tasks)
    originals = {}  # suite -> task_id -> original instruction (all 10, for the wrong-task ceiling)
    with open(args.variants, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            originals.setdefault(r["suite"], {})[int(r["task_id"])] = r["original"]

    policy_cfg = PreTrainedConfig.from_pretrained(args.policy)
    policy_cfg.pretrained_path = Path(args.policy)
    policy_cfg.device = args.device
    env_cfg = LiberoEnv(task=args.suites[0], task_ids=[args.tasks[0]])
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=policy_cfg, pretrained_path=policy_cfg.pretrained_path,
        preprocessor_overrides={"device_processor": {"device": str(policy.config.device)},
                                "rename_observations_processor": {"rename_map": {}}})
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
    probe = Probe(policy, pre, args.device)

    os.makedirs(args.out, exist_ok=True)
    per_rows, base_rows = [], []
    for suite in args.suites:
        for tid in args.tasks:
            rows = [r for r in variants if r["suite"] == suite and int(r["task_id"]) == tid]
            if not rows:
                continue
            original = originals[suite][tid]
            env_cfg = LiberoEnv(task=suite, task_ids=[tid])
            env = make_env(env_cfg, n_envs=1)[suite][tid]
            for scene, step, obs in observations(env, policy, env_pre, pre, post, env_post, original,
                                                 args.scenes, args.probe_steps):
                seeds = range(args.noise_seeds)
                ref = [probe.run(obs, original, seed=s) for s in seeds]
                mean = lambda xs, k: sum(x[k] for x in xs) / len(xs)

                def compare(text):  # same noise on both sides, averaged over seeds
                    ds = [dists(ref[s], probe.run(obs, text, seed=s)) for s in seeds]
                    return tuple(mean(ds, k) for k in range(3))

                # noise floor: same instruction, different noise
                floor = [dists(ref[s], probe.run(obs, original, seed=1000 + s)) for s in seeds]
                wrong = [compare(t) for i, t in originals[suite].items() if i != tid]
                empty = compare("")
                ceil = [mean(wrong, k) for k in range(3)]
                base_rows.append({"suite": suite, "task_id": tid, "scene": scene, "step": step,
                                  "noise_floor_action": round(mean(floor, 0), 4),
                                  "wrong_ceiling_action": round(ceil[0], 4), "empty_action": round(empty[0], 4),
                                  "wrong_ceiling_img": round(ceil[1], 6), "empty_img": round(empty[1], 6),
                                  "wrong_ceiling_lang": round(ceil[2], 6), "empty_lang": round(empty[2], 6)})
                for r in rows:
                    a, i, l = compare(r["variant"])
                    per_rows.append({"suite": suite, "task_id": tid, "scene": scene, "step": step,
                                     "category": r["category"], "old_word": r["old_word"], "new_word": r["new_word"],
                                     "variant": r["variant"], "action_dist": round(a, 4),
                                     "above_noise": int(a > mean(floor, 0)),
                                     "action_shift": round(a / ceil[0], 4), "img_feat_dist": round(i, 6),
                                     "img_shift": round(i / ceil[1], 4), "lang_feat_dist": round(l, 6),
                                     "lang_shift": round(l / ceil[2], 4)})
                print(f"{suite} task {tid} scene {scene} step {step}: {len(rows)} variants, "
                      f"floor {mean(floor, 0):.3f} wrong {ceil[0]:.3f} empty {empty[0]:.3f}", flush=True)
            env.close()
            write(args.out, per_rows, base_rows)  # after every task, so a crash keeps what is done

    summary = write(args.out, per_rows, base_rows)
    print(f"\n{'suite':15} {'category':12} {'n':>4} {'act_shift':>9} {'>noise%':>8} {'img_shift':>9} {'lang_shift':>10}")
    for s in summary:
        print(f"{s['suite']:15} {s['category']:12} {s['n']:>4} {s['action_shift']:>9} {s['above_noise_pct']:>8} "
              f"{s['img_shift']:>9} {s['lang_shift']:>10}")
    print(f"results in {os.path.relpath(args.out, ROOT)}/")


def write(out, per_rows, base_rows):
    def dump(name, rows):
        if rows:
            with open(os.path.join(out, name), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    groups = {}
    for r in per_rows:
        groups.setdefault((r["suite"], r["category"]), []).append(r)
    summary = []
    for (suite, cat), rs in sorted(groups.items()):
        avg = lambda k: round(sum(r[k] for r in rs) / len(rs), 3)
        summary.append({"suite": suite, "category": cat, "n": len(rs), "action_shift": avg("action_shift"),
                        "above_noise_pct": round(100 * avg("above_noise"), 1), "img_shift": avg("img_shift"),
                        "lang_shift": avg("lang_shift")})
    dump("per_variant.csv", per_rows)
    dump("baselines.csv", base_rows)
    dump("summary.csv", summary)
    return summary


if __name__ == "__main__":
    sys.exit(main())
