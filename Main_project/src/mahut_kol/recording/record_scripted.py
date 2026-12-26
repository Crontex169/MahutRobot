#!/usr/bin/env python3
"""
Otomatik (scripted) VLA demo üretici - MultiShapeRelationalTask.

Teleop kayıtlarıyla AYNI şema ve aynı LeRobot veri kümesi; sidecar'da `source: scripted`.
Yalnızca başarılı bölümler kaydedilir. Komutlar dengeli kuyruktan gelir (held-out hariç);
kuyruk durumu ayrı dosyada tutulur (<root>/command_queue_state_scripted.json) ki teleop
kuyruğunun dengesini bozmasın. Kesilirse aynı komutla tekrar çalıştırınca kaldığı yerden
devam eder (veri kümesi ve kuyruk durumu eklemeli).

Örnekler:
    mahut-generate --num-episodes 2000
    mahut-generate --num-episodes 5 --root /tmp/deneme
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

from mahut_kol.commands import BalancedCommandQueue, load_heldout, to_english_instruction
from mahut_kol.envs.multi_shape_task import DEFAULT_MAX_EPISODE_STEPS, DEFAULT_NUM_DISTRACTORS
from mahut_kol.envs.scripted_policy import MultiShapeScriptedPolicy
from mahut_kol.recording import DEFAULT_REPO_ID, DEFAULT_ROOT, FPS, VLADatasetWriter, build_frame, episode_meta
from mahut_kol.recording.session import make_env, run_episode

QUEUE_STATE_SCRIPTED = "command_queue_state_scripted.json"
REPORT_NAME = "scripted_generation_report.jsonl"
LIFTED_OBJECT_Z = 0.04  # nesne merkezi bunun üstündeyse masadan kalkmış sayılır (m)


def classify_failure(policy, res, probes) -> str:
    """Başarısız bölümün nedeni."""
    if res.aborted:
        return f"aborted_{res.aborted}"
    if not probes.get("grasped_after_lift", False):
        return "grasp_failed"
    if not probes.get("grasped_before_place", False):
        return "dropped_in_transport"
    info = res.info or {}
    if not info.get("is_upright", False):
        return "toppled"
    if not info.get("is_placed", False):
        return "placement_miss"
    if not info.get("is_released", False):
        return "not_released"
    if not info.get("is_static", False):
        return "not_settled"
    return "timeout"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num-episodes", type=int, default=100, help="bu çalıştırmada KAYDEDİLECEK başarılı bölüm")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    ap.add_argument("--queue-state", default=None, help=f"varsayılan: <root>/{QUEUE_STATE_SCRIPTED}")
    ap.add_argument("--seed", type=int, default=1, help="kuyruk ve sahne tohum tabanı (teleoptan farklı tutun)")
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_EPISODE_STEPS)
    ap.add_argument("--num-distractors", type=int, default=DEFAULT_NUM_DISTRACTORS)
    ap.add_argument("--include-heldout", action="store_true")
    ap.add_argument("--max-attempts-factor", type=float, default=3.0, help="deneme sınırı = faktör x bölüm")
    ap.add_argument("--no-paraphrase", action="store_true")
    ap.add_argument("--render-backend", default=None, help="ör. 'cpu' (varsayılan: ManiSkill seçimi)")
    return ap.parse_args(argv)


def make_grasp_probe(task, policy):
    """
    Nesnenin kaldırma sonunda ve bırakmadan önce hâlâ tutulup tutulmadığını ölçer.
    Döner: (adım adım dolan sonuç sözlüğü, run_episode için step_cb).
    """
    probes = {}
    lift_end, place_start = policy.phase_end("lift"), policy.phase_end("transport")

    def probe(step, info):
        object_z = float(task.get_manipulated_object().pose.p[0, 2])
        grasped = bool(info["is_grasped"].item()) and object_z > LIFTED_OBJECT_Z
        if step == lift_end:
            probes["grasped_after_lift"] = grasped
        if step == place_start:
            probes["grasped_before_place"] = grasped

    return probes, probe


def build_report(attempts: int, saved: int, reasons: Counter, tried: Counter, succeeded: Counter,
                 dataset_episodes: int) -> dict:
    """`tried` / `succeeded`: (şekil, yön) başına deneme ve başarı sayısı."""
    return {
        "attempts": attempts,
        "saved": saved,
        "success_rate": round(saved / max(attempts, 1), 4),
        "failure_reasons": {k: v for k, v in reasons.items() if k != "success"},
        "success_by_shape_relation": {
            f"{shape}|{relation}": f"{succeeded[(shape, relation)]}/{n}"
            for (shape, relation), n in sorted(tried.items())
        },
        "dataset_episodes": dataset_episodes,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def print_report(report: dict, root: Path) -> None:
    attempts, saved = report["attempts"], report["saved"]
    print("\n📊 Scripted üretim raporu")
    print(f"   deneme {attempts}, kaydedilen {saved}, başarı oranı %{100 * (saved / max(attempts, 1)):.1f}")
    for reason, count in sorted(report["failure_reasons"].items(), key=lambda kv: -kv[1]):
        print(f"   ❌ {reason}: {count}")
    print(f"   şekil|yön başarı: {report['success_by_shape_relation']}")
    print(f"   veri kümesi: {report['dataset_episodes']} bölüm -> {root}")


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.root).expanduser()
    heldout = load_heldout()
    heldout_keys = {c.key for c in heldout}
    queue_path = Path(args.queue_state) if args.queue_state else root / QUEUE_STATE_SCRIPTED

    writer = VLADatasetWriter(root, args.repo_id)
    root.mkdir(parents=True, exist_ok=True)
    queue = BalancedCommandQueue(queue_path, seed=args.seed, include_heldout=args.include_heldout, heldout=heldout)
    print(f"📁 {root} ({'yeni' if writer.created else 'devam'}: {writer.num_episodes} bölüm) | "
          f"kuyruk: {queue.n_committed} kayıt, {queue.n_failures} başarısız deneme")

    env = make_env(args.max_steps, render_backend=args.render_backend)
    task = env.unwrapped
    reasons: Counter = Counter()
    tried: Counter = Counter()
    succeeded: Counter = Counter()
    saved = attempts = 0
    started = time.time()
    max_attempts = int(args.num_episodes * args.max_attempts_factor) + 10
    try:
        while saved < args.num_episodes and attempts < max_attempts:
            cmd = queue.peek()
            seed = args.seed * 10_000_000 + queue.n_committed + queue.n_failures
            attempts += 1
            obs, _ = env.reset(seed=seed, options=cmd.to_reset_options(args.num_distractors))
            instruction = to_english_instruction(cmd, seed=None if args.no_paraphrase else seed)
            policy = MultiShapeScriptedPolicy(task)
            policy.reset(task.agent.robot.get_qpos()[0].cpu().numpy())
            shape_relation = (cmd.manipulated_object.split("_", 1)[1], cmd.relation)
            tried[shape_relation] += 1
            if policy.plan_error:
                reasons[policy.plan_error] += 1
                queue.report_failure(cmd)
                continue

            probes, probe = make_grasp_probe(task, policy)
            res = run_episode(
                env, obs,
                act_fn=policy.act,
                frame_fn=lambda o, a: build_frame(o, a, instruction, cmd),
                max_steps=min(args.max_steps, len(policy)),
                step_cb=probe,
            )
            if not res.success:
                reasons[classify_failure(policy, res, probes)] += 1
                queue.report_failure(cmd)
                continue
            ep = writer.add_episode(
                res.frames,
                episode_meta(
                    cmd, instruction, seed, source="scripted", heldout=cmd.key in heldout_keys,
                    success=True, duration_s=res.steps / FPS, steps=res.steps, fps=FPS,
                    grasp_tilt_deg=round(float(policy.tilt * 180 / math.pi), 1),
                ),
            )
            queue.commit(cmd)
            reasons["success"] += 1
            succeeded[shape_relation] += 1
            saved += 1
            if saved % 10 == 0 or saved == args.num_episodes:
                elapsed = time.time() - started
                print(f"  {saved}/{args.num_episodes} kaydedildi | deneme {attempts} | "
                      f"başarı %{100 * saved / attempts:.0f} | {elapsed / saved:.1f} s/bölüm | son: bölüm {ep}",
                      flush=True)
    except KeyboardInterrupt:
        print("\n⛔ Ctrl+C: kayıtlı bölümler ve kuyruk durumu korunuyor.")
    finally:
        writer.close()
        env.close()

    report = build_report(attempts, saved, reasons, tried, succeeded, writer.num_episodes)
    # Rapor: çalıştırma başına bir satır eklenir (eski raporlar silinmez)
    with open(root / REPORT_NAME, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(report, ensure_ascii=False) + "\n")
    print_report(report, root)


if __name__ == "__main__":
    main()
