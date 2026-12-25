#!/usr/bin/env python3
"""
LIBERO closed-loop eval on Modal: one container per (suite, arm, task), all in parallel.

Each container runs scripts/real/libero_eval.py unchanged (same arms, same seed). Model and LIBERO assets are
baked into the image. Per-job eval_info lands in results/real/libero_modal/<tag>/; jobs already there are skipped
(resumable), so a tag is never overwritten. Videos are not kept.

Policy: PAPER_POLICY env var at launch (default HuggingFaceVLA/smolvla_libero); it is baked into the image.
--group: one container per (suite, arm) running all --tasks in one process (fewer model loads); its eval_info is also
written to results/real/libero/<policy>_<suite>_<arm>_s<seed>/ so summarize_results.py picks it up (never overwritten).
--extra: extra lerobot-eval args, e.g. "--policy.compile_model=false".

Usage (from Paper/, Modal auth is the user's own: `modal setup`):
  ~/.venvs/lerobot/bin/modal run scripts/real/modal_libero.py --arms K0 --suites libero_goal --tasks 1 --n 1 --tag smoke
  ~/.venvs/lerobot/bin/modal run scripts/real/modal_libero.py --arms K0,K1,OS,FL4,FL8,FL16 \
      --suites libero_goal,libero_spatial --tasks 1,4,6,8,9 --n 10 --batch 10 --tag oracle_v1
  PAPER_POLICY=lerobot/pi05_libero_finetuned_v044 ~/.venvs/lerobot/bin/modal run scripts/real/modal_libero.py \
      --arms K0 --suites libero_goal --tasks 1 --n 1 --extra=--policy.compile_model=false --tag pi05_smoke
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

PAPER = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/paper")  # container: /root/modal_libero.py
POLICY = os.environ.get("PAPER_POLICY", "HuggingFaceVLA/smolvla_libero")
# extra HF repos each policy loads at runtime (tokenizer / VLM config), cached in the image
EXTRA_REPOS = {"HuggingFaceVLA/smolvla_libero": ["HuggingFaceTB/SmolVLM2-500M-Instruct"],
               "lerobot/xvla-libero": ["facebook/bart-large"]}
# gated repos are copied from the local HF cache (the user accepted the license there) instead of sending a token
GATED_LOCAL = {"lerobot/pi05_libero_finetuned_v044": ["models--google--paligemma-3b-pt-224"]}
HF_HUB = Path.home() / ".cache/huggingface/hub"
# lerobot extras that PyPI drops (git deps): pi05 needs the patched transformers of lerobot[pi] (v0.4.4 pyproject)
EXTRA_PIP = {"lerobot/pi05_libero_finetuned_v044": [
    "transformers @ git+https://github.com/huggingface/transformers.git@dcddb970176382c0fcf4521b0c0e6fc15894dfe0",
    "scipy>=1.10.1,<1.15"]}
EGL_VENDOR = '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}'

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("libegl1", "libgl1", "libglib2.0-0", "ffmpeg", "git")
    # pinned to the local .venv_libero versions
    .pip_install("lerobot[smolvla]==0.4.4", "hf-libero==0.1.5", "torch==2.6.0", "torchvision==0.21.0",
                 "transformers==4.57.6", "numpy==2.2.6", "mujoco==3.8.1")
    .pip_install(*EXTRA_PIP.get(POLICY, []))
    .env({"LIBERO_CONFIG_PATH": "/root/.libero", "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
          "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/10_nvidia.json", "PAPER_POLICY": POLICY})
    .run_commands(
        f"mkdir -p /usr/share/glvnd/egl_vendor.d && echo '{EGL_VENDOR}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json",
        "mkdir -p /root/.libero && echo n | python -c 'import libero.libero as l; l.get_assets_path()'",
        f"python -c \"from huggingface_hub import snapshot_download as d; "
        + "; ".join(f"d('{r}')" for r in [POLICY, *EXTRA_REPOS.get(POLICY, [])]) + '"',
    )
)
for _d in GATED_LOCAL.get(POLICY, []):
    image = image.add_local_dir(HF_HUB / _d, f"/root/.cache/huggingface/hub/{_d}", copy=True)
image = (
    image.add_local_dir(PAPER / "scripts/real", "/paper/scripts/real", ignore=["__pycache__"])
    .add_local_dir(PAPER / "data/real", "/paper/data/real")
)
app = modal.App("paper-libero-eval", image=image)


@app.function(gpu=["L4", "A10"], cpu=4.0, memory=16384, timeout=3600)
def eval_one(suite: str, arm: str, task: str, n: int, batch: int, seed: int, extra: str = "") -> dict:
    import glob
    import tempfile
    import time

    out, t0 = tempfile.mkdtemp(), time.time()  # fresh per call: Modal reuses warm containers across jobs
    cmd = [sys.executable, "scripts/real/libero_eval.py", "--arm", arm, "--suite", suite, "--policy", POLICY,
           "--n", str(n), "--batch", str(batch), "--seed", str(seed), "--out-root", out, f"--env.task_ids=[{task}]", *extra.split()]
    # HF offline: everything is baked in; gated repos would otherwise fail on the hub check
    r = subprocess.run(cmd, cwd="/paper", capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    log = r.stdout + r.stderr
    tagged = lambda tag: sorted({ln[ln.index(tag):] for ln in log.splitlines() if tag in ln})  # noqa: E731
    pkgs = subprocess.run([sys.executable, "-m", "pip", "list"], capture_output=True, text=True).stdout.splitlines()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    res = {"policy": POLICY, "gpu": gpu.stdout.strip(), "extra": extra, "suite": suite, "arm": arm, "task": task, "n": n, "batch": batch, "seed": seed,
           "wall_s": round(time.time() - t0, 1), "os_log": tagged("[OS]")[:1], "instruction": tagged("[instruction]"),
           "pkgs": [p for p in pkgs if p.split(" ")[0].lower() in ("robosuite", "bddl", "gymnasium", "mujoco", "hf-libero",
                                                                 "lerobot", "torch", "transformers", "numpy")],
           "log_tail": log[-3000:]}
    files = glob.glob(f"{out}/*/eval_info.json")
    if r.returncode or not files:
        return {**res, "error": log[-4000:]}
    return {**res, "eval_info": json.load(open(files[0]))}


def summarize(out: Path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from summarize_results import wilson

    agg = {}
    for f in sorted(out.glob("*_t*.json")):
        d = json.loads(f.read_text())
        s = [bool(x) for t in d["eval_info"]["per_task"] for x in t["metrics"]["successes"]]
        k = agg.setdefault((d["suite"], d["arm"]), {"k": 0, "n": 0, "tasks": []})
        k["k"] += sum(s); k["n"] += len(s); k["tasks"].append(f"{d['task']}:{sum(s)}/{len(s)}")
    rows = ["suite,arm,success_pc,ci_low,ci_high,k,n,tasks"]
    for (suite, arm), v in sorted(agg.items()):
        lo, hi = wilson(v["k"], v["n"])
        rows.append(f"{suite},{arm},{100 * v['k'] / v['n']:.0f},{100 * lo:.0f},{100 * hi:.0f},{v['k']},{v['n']},{' '.join(v['tasks'])}")
    (out / "summary.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


@app.local_entrypoint()
def main(arms: str = "K0", suites: str = "libero_goal", tasks: str = "1,4,6,8,9", n: int = 10, batch: int = 1,
         seed: int = 1000, tag: str = "test", group: bool = False, extra: str = ""):
    out = PAPER / "results/real/libero_modal" / tag
    out.mkdir(parents=True, exist_ok=True)
    task_keys = [tasks] if group else tasks.split(",")
    fname = lambda s, a, t: f"{s}_{a}_t{t.replace(',', '-')}.json"  # noqa: E731
    jobs = [(s, a, t, n, batch, seed, extra) for s in suites.split(",") for a in arms.split(",") for t in task_keys
            if not (out / fname(s, a, t)).exists()]
    print(f"{len(jobs)} jobs -> {out}")
    for r in eval_one.starmap(jobs, return_exceptions=True, order_outputs=False):
        if isinstance(r, Exception) or "error" in r:
            print("FAILED:", r if isinstance(r, Exception) else f"{r['suite']} {r['arm']} t{r['task']}\n{r['error']}")
            continue
        (out / fname(r["suite"], r["arm"], r["task"])).write_text(json.dumps(r, indent=1))
        print(f"{r['suite']} {r['arm']} t{r['task']}: {r['eval_info']['overall']['pc_success']:.0f}% "
              f"({r['wall_s']:.0f}s, {r['gpu']}) {' '.join(r['os_log'])}")
        if group:  # same layout as a local run, for summarize_results.py
            run = PAPER / "results/real/libero" / f"{POLICY.split('/')[-1]}_{r['suite']}_{r['arm']}_s{seed}"
            if not (run / "eval_info.json").exists():
                run.mkdir(parents=True, exist_ok=True)
                (run / "eval_info.json").write_text(json.dumps(r["eval_info"], indent=1))
    summarize(out)
