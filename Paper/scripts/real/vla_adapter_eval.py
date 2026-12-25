#!/usr/bin/env python3
"""
VLA-Adapter LIBERO eval with the task instruction replaced (no training), same arms as libero_eval.py.

Uses the official repo's own eval code (OpenHelix-Team/VLA-Adapter, experiments/robot/libero/run_libero_eval.py:
initialize_model, run_episode, its preprocessing and max steps) and only swaps the instruction passed to run_episode
through the same JSON mappings (MAPPINGS imported from libero_eval.py). Episodes match lerobot-eval with --batch 1:
episode i of a task starts from init state i and the env is seeded with seed + i.

Needs its own venv (torch from the lerobot venv, transformers 4.40.1, tensorflow-cpu 2.15, numpy<2) and the repo on
PYTHONPATH; see results/real/libero/log/ for the exact command. From Paper/:
  LIBERO_CONFIG_PATH=$PWD/.libero MUJOCO_GL=egl PYTHONPATH=<VLA-Adapter repo> <venv>/bin/python \
      scripts/real/vla_adapter_eval.py --arm K1 --suite libero_goal --n 2 --tasks 1,4,6,8,9
  ... --check-init   compare the first observation with lerobot's LiberoEnv (gate A2), no model
Output: <out-root>/vla_adapter_<suite>_<arm>_s<seed>/eval_info.json (lerobot layout, read by summarize_results.py)
"""

import argparse
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from libero_eval import MAPPINGS, ROOT  # noqa: E402

CHECKPOINTS = {"libero_goal": "VLA-Adapter/LIBERO-Goal", "libero_spatial": "VLA-Adapter/LIBERO-Spatial",
               "libero_object": "VLA-Adapter/LIBERO-Object", "libero_10": "VLA-Adapter/LIBERO-Long"}
STATE_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot0_joint_pos")


def load_mapping(arm, suite):
    path = MAPPINGS[arm]
    if path is None:
        return None
    return {} if path == "" else json.load(open(os.path.join(ROOT, path.format(suite=suite)), encoding="utf-8"))


def instruction(mapping, en, ep=0):
    # KeyError on a missing entry on purpose: no silent fallback to English (same as libero_eval.patch_instruction)
    # a list value = one instruction per episode (PARA_* arms), episode ep gets item ep
    text = en if mapping is None else "" if mapping == {} else mapping[en]
    return text[ep] if isinstance(text, list) else text


def check_init(args, task_ids):
    """Gate A2: first observation (after the 10 no-op wait steps) vs lerobot's LiberoEnv, same task/episode/seed."""
    import numpy as np
    from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env
    from libero.libero import benchmark
    from lerobot.envs.libero import LiberoEnv

    suite = benchmark.get_benchmark_dict()[args.suite]()
    worst = 0.0
    for tid in task_ids:
        le = LiberoEnv(suite, task_id=tid, task_suite_name=args.suite, obs_type="pixels_agent_pos")
        env, _ = get_libero_env(suite.get_task(tid), "openvla", resolution=256)
        init = suite.get_task_init_states(tid)
        for ep in range(args.n):
            le.reset(seed=args.seed + ep)  # lerobot: init state id ep, 10 no-op steps
            a = le._env.env._get_observations()
            env.seed(args.seed + ep)
            env.reset()
            env.set_init_state(init[ep])
            for _ in range(10):
                b, *_ = env.step(get_libero_dummy_action("openvla"))
            diff = max(float(np.abs(a[k] - b[k]).max()) for k in STATE_KEYS)
            objs = [k for k in a if k.endswith("_pos") and not k.startswith("robot0")]
            diff_obj = max(float(np.abs(a[k] - b[k]).max()) for k in objs)
            worst = max(worst, diff, diff_obj)
            print(f"[check-init] task {tid} ep {ep}: robot max|diff|={diff:.2e} objects({len(objs)}) max|diff|={diff_obj:.2e}")
        le.close()
        env.close()
    print(f"[check-init] worst {worst:.2e} -> {'SAME' if worst < 1e-4 else 'DIFFERENT'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="K0", choices=list(MAPPINGS))
    ap.add_argument("--suite", default="libero_goal", choices=list(CHECKPOINTS))
    ap.add_argument("--n", type=int, default=2, help="episodes per task")
    ap.add_argument("--tasks", default="1,4,6,8,9")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--checkpoint", default=None, help="local dir; default <repo>/outputs/LIBERO-<Suite>, i.e. "
                    "VLA-Adapter/LIBERO-<Suite> (original, not Pro) downloaded with --local-dir (the repo's loader "
                    "registers the model class only for local paths)")
    ap.add_argument("--out-root", default="results/real/libero", help="relative to Paper/")
    ap.add_argument("--max-steps", type=int, default=None, help="override the repo's per-suite limit (spatial 220)")
    ap.add_argument("--video", action="store_true", help="save the agentview rollout as mp4")
    ap.add_argument("--check-init", action="store_true")
    args = ap.parse_args()
    task_ids = [int(t) for t in args.tasks.split(",")]
    if args.check_init:
        return check_init(args, task_ids)

    import imageio
    from experiments.robot.libero import run_libero_eval as R
    from experiments.robot.libero.libero_utils import get_libero_env
    from libero.libero import benchmark

    if args.max_steps:
        R.TASK_MAX_STEPS[args.suite] = args.max_steps  # str key == TaskSuite str-enum key: updates the same entry
    mapping = load_mapping(args.arm, args.suite)
    out_dir = os.path.join(ROOT, args.out_root, f"vla_adapter_{args.suite}_{args.arm}_s{args.seed}")
    assert not os.path.exists(os.path.join(out_dir, "eval_info.json")), f"{out_dir} exists, not overwriting"
    os.makedirs(out_dir, exist_ok=True)

    # the repo's own README settings for its LIBERO checkpoints; use_pro_version=False for the original models
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(R.__file__)))))
    ckpt = args.checkpoint or os.path.join(repo, "outputs", CHECKPOINTS[args.suite].split("/")[1])
    cfg = R.GenerateConfig(pretrained_checkpoint=ckpt, task_suite_name=args.suite,
                           use_proprio=True, num_images_in_input=2, use_film=False, use_pro_version=False,
                           num_trials_per_task=args.n, seed=args.seed)
    R.validate_config(cfg)
    R.set_seed_everywhere(cfg.seed)
    model, action_head, proprio_projector, noisy_action_projector, processor = R.initialize_model(cfg)
    resize_size = R.get_image_resize_size(cfg)
    suite = benchmark.get_benchmark_dict()[args.suite]()

    # partial.json after every episode: a stop loses only the episode in progress; rerun resumes
    part_path = os.path.join(out_dir, "partial.json")
    part = json.load(open(part_path)) if os.path.exists(part_path) else {}
    per_task, t0 = [], time.time()
    for tid in task_ids:
        env, en = get_libero_env(suite.get_task(tid), cfg.model_family, resolution=cfg.env_img_res)
        print(f"[instruction] {en!r} -> {instruction(mapping, en)!r}"[:300], flush=True)
        init = suite.get_task_init_states(tid)
        done = part.get(str(tid), {"successes": [], "instructions": []})
        successes, texts = done["successes"], done["instructions"]
        if successes:
            print(f"task {tid}: resuming after {len(successes)} episodes", flush=True)
        for ep in range(len(successes), args.n):
            text = instruction(mapping, en, ep)
            env.seed(args.seed + ep)  # as lerobot-eval (batch 1): seed + episode index, init state = episode index
            log = io.StringIO()
            ok, frames = R.run_episode(cfg, env, text, model, resize_size, processor, action_head, proprio_projector,
                                       noisy_action_projector, initial_state=init[ep], log_file=log)
            # run_episode turns any exception into a failed episode; a crash must not count as a policy failure
            assert "Episode error" not in log.getvalue(), log.getvalue()
            successes.append(bool(ok))
            texts.append(text)
            part[str(tid)] = {"successes": successes, "instructions": texts}
            json.dump(part, open(part_path + ".tmp", "w"), ensure_ascii=False)
            os.replace(part_path + ".tmp", part_path)
            print(f"task {tid} ep {ep}: {'success' if ok else 'fail'} ({len(frames)} steps, {time.time() - t0:.0f}s) "
                  f"{text!r}", flush=True)
            if args.video:
                os.makedirs(os.path.join(out_dir, "videos"), exist_ok=True)
                imageio.mimwrite(os.path.join(out_dir, "videos", f"{args.suite}_{tid}_ep{ep}.mp4"), frames, fps=30)
        env.close()
        per_task.append({"task_group": args.suite, "task_id": tid,
                         "instruction": texts if isinstance(mapping and mapping.get(en), list) else texts[0],
                         "metrics": {"successes": successes, "seeds": [args.seed + e for e in range(args.n)]}})

    k = sum(sum(t["metrics"]["successes"]) for t in per_task)
    n = sum(len(t["metrics"]["successes"]) for t in per_task)
    info = {"per_task": per_task,
            "overall": {"pc_success": 100 * k / n, "n_episodes": n, "eval_s": round(time.time() - t0, 1)},
            "config": {"checkpoint": CHECKPOINTS[args.suite] if args.checkpoint is None else ckpt, "arm": args.arm, "suite": args.suite,
                       "num_open_loop_steps": cfg.num_open_loop_steps, "max_steps": R.TASK_MAX_STEPS[args.suite],
                       "center_crop": cfg.center_crop, "use_pro_version": cfg.use_pro_version,
                       "max_memory_allocated_gib": round(__import__("torch").cuda.max_memory_allocated() / 2**30, 2)}}
    json.dump(info, open(os.path.join(out_dir, "eval_info.json"), "w"), indent=1, ensure_ascii=False)
    os.remove(part_path)
    print(f"Overall: {{'pc_success': {info['overall']['pc_success']}, 'n_episodes': {n}}}")


if __name__ == "__main__":
    main()
