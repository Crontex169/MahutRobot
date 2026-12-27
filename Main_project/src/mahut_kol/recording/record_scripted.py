"""
Otomatik (scripted) demo üretici: `mahut-generate`.

    mahut-generate --num-episodes 2000
    mahut-generate --num-episodes 5 --root /tmp/deneme --workers 1

- Teleop kayıtlarıyla aynı şema ve aynı veri kümesi; sidecar'da `source: scripted`. Yalnızca başarılı bölümler kaydedilir.
- Sahneler `--workers` süreçte aynı anda oynanır. Veri kümesine ve komut kuyruğuna yalnızca ana süreç yazar;
  kesilen koşu aynı komutla kaldığı yerden sürer.
- Komutlar dengeli kuyruktan gelir (held-out hariç). Kuyruk durumu teleopunkinden ayrıdır:
  <root>/command_queue_state_scripted.json.
- Kavrama eğimi ve tempo (`--fixed-motion` kapatır), ışık, masa ve kamera (`--fixed-look` kapatır) bölümden bölüme
  değişir; hepsini sahne tohumu belirler.
- Bölümlerin `--push-share` kadarında kol, almadan ve bırakmadan önce yolundan hafifçe itilir; kayda düzeltici hedef
  girer. Kusursuz gösterimlerde olmayan bu durumlar modele sapınca toparlamayı öğretir.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
import signal
import time
from collections import Counter, deque
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
import torch

from mahut_kol.commands import BalancedCommandQueue, Command, load_heldout, to_english_instruction
from mahut_kol.envs.multi_shape_task import DEFAULT_MAX_EPISODE_STEPS, DEFAULT_NUM_DISTRACTORS
from mahut_kol.envs.scripted_policy import MultiShapeScriptedPolicy
from mahut_kol.recording import DEFAULT_REPO_ID, DEFAULT_ROOT, FPS, VLADatasetWriter, build_frame, episode_meta
from mahut_kol.recording.session import EVAL_SEED_BASE, make_env, run_episode

QUEUE_STATE_SCRIPTED = "command_queue_state_scripted.json"
REPORT_NAME = "scripted_generation_report.jsonl"
DEFAULT_WORKERS = min(4, os.cpu_count() or 1)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num-episodes", type=int, default=100, help="bu çalıştırmada KAYDEDİLECEK başarılı bölüm")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="aynı anda oynanan sahne (süreç) sayısı")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    ap.add_argument("--queue-state", default=None, help=f"varsayılan: <root>/{QUEUE_STATE_SCRIPTED}")
    ap.add_argument("--seed", type=int, default=1, help="kuyruk ve sahne tohum tabanı (teleoptan farklı tutun)")
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_EPISODE_STEPS)
    ap.add_argument("--num-distractors", type=int, default=DEFAULT_NUM_DISTRACTORS)
    ap.add_argument("--include-heldout", action="store_true")
    ap.add_argument("--max-attempts-factor", type=float, default=3.0, help="deneme sınırı = faktör x bölüm")
    ap.add_argument("--no-paraphrase", action="store_true")
    ap.add_argument("--fixed-motion", action="store_true",
                    help="kavrama eğimi ve tempo rastgele seçilmesin (her sahnede en dik plan, aynı hız)")
    ap.add_argument("--push-share", type=float, default=0.5,
                    help="kolun yolundan itildiği bölümlerin oranı (0 = hiç; --fixed-motion da kapatır)")
    ap.add_argument("--fixed-look", action="store_true", help="ışık, masa ve kamera hep standart kalsın")
    ap.add_argument("--render-backend", default=None, help="ör. 'cpu' (varsayılan: ManiSkill seçimi)")
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# İşçi süreç: bir sahneyi oynatır
# ---------------------------------------------------------------------------


class Episode(NamedTuple):
    frames: list
    meta: dict
    failure: str | None  # None = başarılı


class Simulator:
    """İşçi süreçte bir kez kurulan ortam."""

    def __init__(self, args):
        self.args = args
        self.env = make_env(args.max_steps, render_backend=args.render_backend)
        self.heldout = {c.key for c in load_heldout()}

    def play(self, cmd: Command, seed: int) -> Episode:
        args, task = self.args, self.env.unwrapped
        look_seed = None if args.fixed_look else seed
        obs, _ = self.env.reset(seed=seed, options=cmd.to_reset_options(args.num_distractors, look_seed=look_seed))
        rng = None if args.fixed_motion else np.random.default_rng(seed)
        pushed = rng is not None and random.Random(seed).random() < args.push_share
        policy = MultiShapeScriptedPolicy(task, rng=rng, pushes=pushed)
        policy.reset(task.agent.robot.get_qpos()[0].cpu().numpy())
        if policy.plan_error:
            return Episode([], {}, policy.plan_error)
        instruction = to_english_instruction(cmd, seed=None if args.no_paraphrase else seed)
        result = run_episode(
            self.env, obs,
            act_fn=policy.act,
            frame_fn=lambda o, a: build_frame(o, a, instruction, cmd),
            max_steps=min(args.max_steps, len(policy)),
            push_fn=policy.push,
        )
        if not result.success:
            return Episode([], {}, result.progress.failure_reason())
        meta = episode_meta(
            cmd, instruction, seed, source="scripted", heldout=cmd.key in self.heldout, success=True,
            duration_s=result.steps / FPS, steps=result.steps, success_step=result.success_step, fps=FPS,
            look_seed=look_seed, grasp_tilt_deg=round(float(np.degrees(policy.tilt)), 1), pace=round(policy.pace, 3),
            pushed=pushed,
        )
        return Episode(result.frames, meta, None)


_simulator: Simulator | None = None


def start_worker(args) -> None:
    global _simulator
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C'yi ana süreç karşılar
    torch.set_num_threads(1)
    _simulator = Simulator(args)


def play_scene(cmd: Command, seed: int) -> Episode:
    return _simulator.play(cmd, seed)


# ---------------------------------------------------------------------------
# Ana süreç: iş dağıtır, sonuçları sırayla kaydeder
# ---------------------------------------------------------------------------


def generate(queue: BalancedCommandQueue, writer: VLADatasetWriter, submit: Callable[[Command, int], Future],
             num_episodes: int, ahead: int, max_attempts: int, results: list) -> None:
    """`num_episodes` bölüm kaydedilene kadar sahne oynatır; aynı anda en çok `ahead` sahne sürer.

    Her denemenin (komut, başarısızlık nedeni | None) çifti `results`a eklenir.
    """
    pending: deque = deque()  # veriliş sırasıyla (komut, iş)
    saved, started = 0, time.time()
    while saved < num_episodes:
        while len(pending) < min(ahead, num_episodes - saved) and len(results) + len(pending) < max_attempts:
            cmd = queue.peek(c for c, _ in pending)
            scene = queue.n_committed + queue.n_failures + len(pending)
            pending.append((cmd, submit(cmd, (queue.seed * 10_000_000 + scene) % EVAL_SEED_BASE)))
        if not pending:
            return  # deneme sınırı doldu
        cmd, job = pending.popleft()
        episode = job.result()
        results.append((cmd, episode.failure))
        if episode.failure:
            queue.report_failure(cmd)
            continue
        writer.add_episode(episode.frames, episode.meta)
        queue.commit(cmd)
        saved += 1
        if saved % 10 == 0 or saved == num_episodes:
            print(f"  {saved}/{num_episodes} kaydedildi | başarı %{100 * saved / len(results):.0f} | "
                  f"{(time.time() - started) / saved:.1f} s/bölüm", flush=True)


def build_report(results: list, dataset_episodes: int) -> dict:
    """`results`: (komut, başarısızlık nedeni | None) çiftleri."""
    tried, succeeded = Counter(), Counter()
    for cmd, failure in results:
        cell = (cmd.manipulated_object.split("_", 1)[1], cmd.relation)
        tried[cell] += 1
        succeeded[cell] += failure is None
    saved = succeeded.total()
    return {
        "attempts": len(results),
        "saved": saved,
        "success_rate": round(saved / max(len(results), 1), 4),
        "failure_reasons": dict(Counter(failure for _, failure in results if failure)),
        "success_by_shape_relation": {f"{s}|{r}": f"{succeeded[s, r]}/{n}" for (s, r), n in sorted(tried.items())},
        "dataset_episodes": dataset_episodes,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def print_report(report: dict, root: Path) -> None:
    print("\n📊 Scripted üretim raporu")
    print(f"   deneme {report['attempts']}, kaydedilen {report['saved']}, "
          f"başarı oranı %{100 * report['success_rate']:.1f}")
    for reason, count in sorted(report["failure_reasons"].items(), key=lambda kv: -kv[1]):
        print(f"   ❌ {reason}: {count}")
    print(f"   şekil|yön başarı: {report['success_by_shape_relation']}")
    print(f"   veri kümesi: {report['dataset_episodes']} bölüm -> {root}")


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.root).expanduser()
    queue_path = Path(args.queue_state) if args.queue_state else root / QUEUE_STATE_SCRIPTED
    writer = VLADatasetWriter(root, args.repo_id)
    queue = BalancedCommandQueue(queue_path, seed=args.seed, include_heldout=args.include_heldout)
    print(f"📁 {root} ({'yeni' if writer.created else 'devam'}: {writer.num_episodes} bölüm) | "
          f"kuyruk: {queue.n_committed} kayıt, {queue.n_failures} başarısız deneme | {args.workers} süreç")

    results: list = []
    max_attempts = int(args.num_episodes * args.max_attempts_factor) + 10
    pool = ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn"), start_worker, (args,))
    try:
        # Süreç sayısından fazla sahne verilir ki biten süreç yazmanın bitmesini beklemesin
        generate(queue, writer, lambda cmd, seed: pool.submit(play_scene, cmd, seed),
                 args.num_episodes, args.workers + 2, max_attempts, results)
    except KeyboardInterrupt:
        print("\n⛔ Ctrl+C: süren sahneler bitince kapanıyor; kayıtlı bölümler korunuyor, aynı komutla sürer.")
    finally:
        pool.shutdown(cancel_futures=True)
        writer.close()

    report = build_report(results, writer.num_episodes)
    with open(root / REPORT_NAME, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(report, ensure_ascii=False) + "\n")
    print_report(report, root)


if __name__ == "__main__":
    main()
