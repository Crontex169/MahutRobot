#!/usr/bin/env python3
"""
Eğitilmiş LeRobot politikasını MahutKol-MultiShapeRelational-v1'de kapalı çevrim değerlendirir.

Kayıt şemasıyla aynı girdiler: observation.images.top + observation.images.wrist (224x224),
observation.state = robot_state (kol eklemleri + kıskaç servo açısı), task = İngilizce talimat (kayıttaki
şablonlar). Komutlar reset(options) ile komut JSON'undan verilir.

Çıktı (terminal + --out JSON):
  1. Nesne ve yön bazında başarı (eğitim komutlarından örneklem)
  2. Held-out komutlarda başarı
  3. Dil duyarlılığı: AYNI sahne (object_poses ile birebir) farklı komutlarla çalıştırılır.
     Politika dili yok sayıyorsa komut değişse de aynı nesneyi aynı yere götürür. Ölçülen:
     her komutta doğru nesneyi hareket ettirme oranı, başarı ve "diğer komutun hedefine
     yerleştirme" (yanlış dil izleme) oranı.
  Eğitim ve held-out için ayrıca geçilen aşamalar (`*_stages`) ve başarısızlık nedenleri (`*_failures`).

Başarı bölüm sonunda ölçülür: politika nesneyi bıraktıktan sonra kolu geri çekerken de çalışır, bu sırada
nesneyi bozarsa bölüm başarısızdır (`disturbed_after_success`). Başarısız bölümlerin videosu raporun
yanındaki `<rapor>_videos/` klasörüne yazılır (`--save-video`).

Örnekler:
    mahut-eval --checkpoint ~/vla_runs/<koşu>/checkpoints/last/pretrained_model
    mahut-eval --checkpoint latest --episodes 40 --heldout-episodes 30 --language-scenes 10
    # Aynı sahneler, değişen ışık/masa/kamerayla: model görüntüdeki değişime ne kadar dayanıklı?
    mahut-eval --checkpoint latest --varied-look
    # Kaydedilen sahneler: model eğitimde gördüğünü bile yapamıyorsa sorun yeni sahneye uymakta değil, öğrenmede
    mahut-eval --checkpoint latest --replay ~/vla_data/mahut_multishape --episodes 20
    # Boru hattı duman testi (model yok): betik kendi oracle'ı ile çalışır
    mahut-eval --policy scripted --episodes 3 --heldout-episodes 2 --language-scenes 1
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from mahut_kol.commands import (
    BalancedCommandQueue,
    Command,
    load_heldout_levels,
    to_english_instruction,
    to_slots,
)
from mahut_kol.commands.onehot import ENV_STATE_KEY, slots_to_onehot
from mahut_kol.envs.episode_progress import EpisodeProgress
from mahut_kol.envs.multi_shape_task import (
    DEFAULT_MAX_EPISODE_STEPS,
    DEFAULT_NUM_DISTRACTORS,
    RELATIONS,
    SUCCESS_XY_TOLERANCE,
    SUCCESS_Z_TOLERANCE,
    compute_relational_target_position,
    is_valid_command,
)
from mahut_kol.recording import FPS, IMAGE_KEYS, SIDECAR_NAME, read_sidecar
from mahut_kol.recording.session import EVAL_SEED_BASE, make_env
from mahut_kol.robots.mahut_robot import ACTION_DIM, robot_state

# Bölüm grupları aynı sahneleri paylaşmasın diye EVAL_SEED_BASE + --seed üstüne eklenir
HELDOUT_SEED_OFFSET = 100_000
LANGUAGE_SEED_OFFSET = 200_000
MOVED_THRESHOLD_M = 0.02  # nesne bundan fazla kaydıysa robot onu hareket ettirmiş sayılır
AFTER_SUCCESS_STEPS = 100  # kolu geri çekmeyen politika için başarıdan sonra en çok bu kadar adım (5 s)


def latest_checkpoint() -> str:
    """`--checkpoint latest`: ~/vla_runs/*/checkpoints/last/pretrained_model içinde en yeni olan."""
    candidates = list(Path("~/vla_runs").expanduser().glob("*/checkpoints/last/pretrained_model"))
    if not candidates:
        raise FileNotFoundError("~/vla_runs altında checkpoint yok (python cloud/mahut_cloud.py download ...)")
    return str(max(candidates, key=lambda p: p.resolve().stat().st_mtime))


# ---------------------------------------------------------------------------
# Politika sarmalayıcıları
# ---------------------------------------------------------------------------


class LeRobotPolicy:
    """lerobot 0.4.4 politika + ön/son işlemciler. Gözlem anahtarları EĞİTİMDEKİ (kayıt şeması) ile aynı.

    * Kamera adı eşlemesi (SmolVLA: top->camera1, wrist->camera2) ve `empty_cameras` doldurması
      checkpoint'teki ön işlemci/yapılandırmadan gelir; burada yeniden uygulanmaz (çift eşleme olmasın).
      `--rename` yalnızca eski checkpoint'lerde ön işlemci eşlemesi eksikse içindir.
    * ACT (dilsiz kıyas): yapılandırmada `observation.environment_state` varsa komutun 5 slotu eğitimdeki
      `commands.onehot.slots_to_onehot` ile 17 boyutlu one-hot'a çevrilip verilir (birebir aynı kod).
    * Dil girdisi (`task`): SmolVLA gibi dil kullanan politikalara İngilizce talimat verilir; ACT yok sayar.
    * Model her bakışta `chunk_size` adımlık plan üretir. `n_action_steps`: planın kaç adımı uygulanıp yeniden
      bakılacağı. `temporal_ensemble` (yalnız ACT): her adımda bakılır, planlar bu katsayıyla ortalanır.
      İkisi de verilmezse checkpoint'teki ayar geçerlidir; yeniden eğitim gerekmez.
    """

    def __init__(self, ckpt: str, device: str | None, rename: dict,
                 n_action_steps: int | None = None, temporal_ensemble: float | None = None):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        cfg = PreTrainedConfig.from_pretrained(ckpt)
        action_dim = cfg.output_features["action"].shape[0]
        if action_dim != ACTION_DIM:
            raise ValueError(f"Model {action_dim} eylemli bir kolla eğitilmiş, şimdiki kolda {ACTION_DIM} eylem var")
        cfg.device = device or cfg.device
        if temporal_ensemble is not None:
            if cfg.type != "act":
                raise ValueError(f"Plan ortalaması yalnız ACT'de var, bu model {cfg.type}")
            cfg.temporal_ensemble_coeff, n_action_steps = temporal_ensemble, 1
        if n_action_steps is not None:
            if not 1 <= n_action_steps <= cfg.chunk_size:
                raise ValueError(f"Model en çok {cfg.chunk_size} adımlık plan üretir, istenen: {n_action_steps}")
            cfg.n_action_steps = n_action_steps
        self.policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg).to(cfg.device).eval()
        overrides = {"device_processor": {"device": str(cfg.device)}}
        if rename:
            overrides["rename_observations_processor"] = {"rename_map": rename}
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=ckpt, preprocessor_overrides=overrides)
        self.device = cfg.device
        self.cfg_type = cfg.type
        self.uses_env_state = ENV_STATE_KEY in cfg.input_features
        self.onehot = None
        self.act_lat: list[float] = []
        self.act_min = np.full(ACTION_DIM, np.inf)
        self.act_max = np.full(ACTION_DIM, -np.inf)
        self.n_nan = 0
        print(f"[politika] tür={cfg.type} cihaz={cfg.device} env_state={self.uses_env_state} "
              f"girdiler={sorted(cfg.input_features)}", flush=True)

    def reset(self, env, instruction, cmd=None):
        self.policy.reset()
        self.instruction = instruction
        if self.uses_env_state:
            if cmd is None:
                raise ValueError("Bu politika yapılandırılmış komut (one-hot) bekliyor ama komut verilmedi")
            self.onehot = torch.as_tensor(slots_to_onehot(to_slots(cmd)))[None]

    def act(self, obs, env):
        images = {cam: obs["sensor_data"][cam]["rgb"] for cam in IMAGE_KEYS.values()}
        return self.predict(images, robot_state(obs["agent"]["qpos"]))

    def predict(self, images: dict, state: torch.Tensor) -> torch.Tensor:
        """Kamera adına göre (1, yükseklik, genişlik, 3) uint8 görüntüler ve (1, kol eklemleri + kıskaç) açılardan eylem."""
        batch = {key: images[cam].permute(0, 3, 1, 2).float() / 255.0 for key, cam in IMAGE_KEYS.items()}
        batch["observation.state"] = state.float()
        batch["task"] = [self.instruction]
        if self.uses_env_state:
            batch[ENV_STATE_KEY] = self.onehot.clone()
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        started = time.time()
        with torch.inference_mode():
            action = self.post(self.policy.select_action(self.pre(batch)))
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        self.act_lat.append(time.time() - started)
        action = action.detach().float().cpu()
        if not torch.isfinite(action).all():
            self.n_nan += 1
        self.act_min = np.minimum(self.act_min, action[0].numpy())
        self.act_max = np.maximum(self.act_max, action[0].numpy())
        return action

    def stats(self) -> dict:
        lat = np.array(self.act_lat) if self.act_lat else np.zeros(1)
        out = {
            "n_action_steps": self.policy.config.n_action_steps,
            "act_calls": len(self.act_lat), "nonfinite_actions": self.n_nan,
            "action_min": self.act_min.round(3).tolist(), "action_max": self.act_max.round(3).tolist(),
            "act_latency_ms_mean": round(float(lat.mean() * 1000), 2),
            "act_latency_ms_p95": round(float(np.percentile(lat, 95) * 1000), 2),
            "act_latency_ms_max": round(float(lat.max() * 1000), 2),
        }
        if str(self.device).startswith("cuda"):
            out["gpu_peak_mem_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            out["gpu_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
        return out


class ScriptedOraclePolicy:
    """Duman testi: dili ve sahneyi bilen scripted politika (model yerine)."""

    def reset(self, env, instruction, cmd=None):
        from mahut_kol.envs.scripted_policy import MultiShapeScriptedPolicy

        task = env.unwrapped
        self.p = MultiShapeScriptedPolicy(task)
        self.p.reset(task.agent.robot.get_qpos()[0].cpu().numpy())

    def act(self, obs, env):
        q = env.unwrapped.agent.robot.get_qpos()[0].cpu().numpy()
        return torch.as_tensor(self.p.act(q))[None]


# ---------------------------------------------------------------------------
# Bölüm çalıştırma
# ---------------------------------------------------------------------------


class Scene(NamedTuple):
    cmd: Command
    seed: int
    look_seed: int | None = None  # None = standart görünüm


def new_scenes(commands, first_seed: int, varied_look: bool) -> list[Scene]:
    seeds = range(first_seed, first_seed + len(commands))
    return [Scene(cmd, seed, seed if varied_look else None) for cmd, seed in zip(commands, seeds)]


def recorded_scenes(root) -> list[Scene]:
    """Veri kümesindeki bölümlerin sahneleri; `--num-distractors` kayıttakiyle aynı olmalı."""
    rows = read_sidecar(Path(root).expanduser() / SIDECAR_NAME)
    if not rows:
        raise FileNotFoundError(f"{root} altında {SIDECAR_NAME} yok ya da boş")
    if any(row.get("source") == "real" for row in rows):
        raise ValueError(f"{root} gerçek kolda kaydedilmiş: sahneleri simülasyonda yeniden kurulamaz")
    return [Scene(Command.from_dict(row["command"]), row["seed"], row.get("look_seed")) for row in rows]


def _object_positions(task, object_ids) -> dict:
    return {k: task.manipulation_objects[k].pose.p[0].cpu().numpy().copy() for k in object_ids}


def explain_failure(reason: str, moved: dict, manipulated: str) -> str:
    """Komuttaki nesne kaldırılmadan başka bir nesne ondan çok kaydıysa neden "wrong_object" olur."""
    most_moved = max(moved, key=moved.get)
    moved_another = most_moved != manipulated and moved[most_moved] > MOVED_THRESHOLD_M
    return "wrong_object" if moved_another and reason in ("not_reached", "grasp_failed") else reason


def _camera_frame(obs) -> np.ndarray:
    """Politikanın gördüğü kameralar yan yana (top | wrist)."""
    return np.hstack([obs["sensor_data"][cam]["rgb"][0].cpu().numpy() for cam in IMAGE_KEYS.values()])


def _save_video(frames: list, directory: Path, name: str) -> str:
    from mani_skill.utils.visualization.misc import images_to_video

    images_to_video(frames, str(directory), name, fps=FPS, verbose=False)
    return str(directory / f"{name}.mp4")


def run(env, policy, scene: Scene, args, object_poses=None) -> dict:
    """Tek bölüm. `object_poses` verilirse sahne birebir o nesne ve pozlarla kurulur."""
    cmd, seed, look_seed = scene
    options = cmd.to_reset_options(args.num_distractors, look_seed=look_seed)
    if object_poses is not None:
        options["object_poses"] = object_poses
        options["distractor_objects"] = [
            k for k in object_poses if k not in (cmd.manipulated_object, cmd.reference_object)
        ]
    obs, _ = env.reset(seed=seed, options=options)
    task = env.unwrapped
    object_ids = [task.manipulated_object_id, task.reference_object_id] + task.distractor_object_ids
    start = _object_positions(task, object_ids)
    instruction = to_english_instruction(cmd, seed=seed if args.paraphrase else None)
    policy.reset(env, instruction, cmd)
    progress = EpisodeProgress(task)
    frames = []
    for _ in range(args.max_steps):
        if args.save_video != "none":
            frames.append(_camera_frame(obs))
        obs, _, _, truncated, info = env.step(policy.act(obs, env))
        progress.update(info)
        if progress.finished or progress.steps_since_success >= AFTER_SUCCESS_STEPS:
            break
        if bool(truncated.item() if hasattr(truncated, "item") else truncated):
            break
    end = _object_positions(task, start)
    moved = {k: float(np.linalg.norm(end[k][:2] - start[k][:2])) for k in start}
    reason = explain_failure(progress.failure_reason(), moved, cmd.manipulated_object)
    video = None
    if args.save_video == "all" or (args.save_video == "failures" and not progress.success):
        video = _save_video(frames, args.video_dir, f"{seed}_{cmd.key.replace('|', '-')}_{reason}")
    return {
        "command": cmd.key, "instruction": instruction, "seed": seed, "look_seed": look_seed,
        "success": progress.success, "outcome": reason, "stages": progress.stages(),
        "steps": progress.steps, "success_step": progress.success_step, "video": video,
        "moved": moved, "end": {k: v.tolist() for k, v in end.items()},
    }


def run_scenes(env, policy, scenes: list[Scene], label: str, args) -> list:
    results = []
    for i, scene in enumerate(scenes):
        result = run(env, policy, scene, args)
        results.append(result)
        mark = "✅" if result["success"] else f"❌ {result['outcome']}:"
        print(f"[{label} {i + 1}/{len(scenes)}] {mark} {result['instruction']}", flush=True)
    return results


# ---------------------------------------------------------------------------
# Dil duyarlılığı testi
# ---------------------------------------------------------------------------


def _target_is_usable(task, poses: dict, reference: str, relation: str) -> bool:
    """Komutun hedefi çalışma alanında mı ve (TOP dışında) başka bir nesneye çok yakın değil mi?"""
    reference_xy = np.array(poses[reference][:2])
    target = compute_relational_target_position(np.r_[reference_xy, 0.0], relation, delta=task.relational_delta)[:2]
    x_min, x_max = task.workspace_x_bounds
    y_min, y_max = task.workspace_y_bounds
    if not (x_min <= target[0] <= x_max and y_min <= target[1] <= y_max):
        return False
    if relation == "TOP":
        return True
    return not any(np.linalg.norm(np.array(poses[other][:2]) - target) < task.min_pairwise_distance
                   for other in poses if other != reference)


def language_variants(env, base: Command, poses: dict, k: int, rng) -> list:
    """Aynı 4 nesneyle, hedefi geçerli ve boş olan farklı komutlar (manipüle nesnesi farklı olanlar öncelikli)."""
    base_ids = (base.manipulated_object, base.reference_object, base.relation)
    candidates = [
        Command(*ids) for ids in itertools.product(poses, poses, RELATIONS)
        if ids != base_ids and is_valid_command(*ids) and _target_is_usable(env.unwrapped, poses, ids[1], ids[2])
    ]
    rng.shuffle(candidates)
    candidates.sort(key=lambda c: c.manipulated_object == base.manipulated_object)  # farklı nesne önce
    return candidates[:k]


def _object_is_at_target_of(cmd: Command, end: dict, delta: float) -> bool:
    """Bölüm sonundaki konumlar `cmd` komutunun hedefini sağlıyor mu?"""
    target = compute_relational_target_position(np.array(end[cmd.reference_object]), cmd.relation, delta=delta)
    position = np.array(end[cmd.manipulated_object])
    return bool(np.linalg.norm(position[:2] - target[:2]) < SUCCESS_XY_TOLERANCE
                and abs(position[2] - target[2]) < SUCCESS_Z_TOLERANCE)


def run_language_scenes(env, policy, args) -> list:
    """Aynı sahneyi farklı komutlarla çalıştırır; her koşuya dil izleme ölçütlerini ekler."""
    rng = np.random.default_rng(args.seed)
    scenes = []
    # Alternatif komutu olmayan sahneler atlandığı için gerekenden fazla aday üretilir
    base_commands = BalancedCommandQueue(seed=args.seed + 7).take(max(args.language_scenes * 3, 1))
    for i, base in enumerate(base_commands):
        if len(scenes) >= args.language_scenes:
            break
        seed = EVAL_SEED_BASE + args.seed + LANGUAGE_SEED_OFFSET + i
        env.reset(seed=seed, options=base.to_reset_options(args.num_distractors))
        poses = env.unwrapped.get_active_object_poses()
        variants = language_variants(env, base, poses, args.variants, rng)
        if not variants:
            continue
        commands = [base] + variants
        runs = []
        for cmd in commands:
            scene = Scene(cmd, seed, seed if args.varied_look else None)
            result = run(env, policy, scene, args, object_poses=poses)
            most_moved = max(result["moved"], key=result["moved"].get)
            result["moved_correct_object"] = (
                most_moved == cmd.manipulated_object and result["moved"][most_moved] > MOVED_THRESHOLD_M
            )
            # Başka bir komutun hedefine koymak, politikanın dili yok saydığının işaretidir
            result["placed_for_other_command"] = not result["success"] and any(
                _object_is_at_target_of(other, result["end"], env.unwrapped.relational_delta)
                for other in commands if other.key != cmd.key
            )
            runs.append(result)
            print(f"[dil sahne {len(scenes) + 1}] {'✅' if result['success'] else '❌'} "
                  f"doğru nesne={'evet' if result['moved_correct_object'] else 'hayır'} {result['instruction']}",
                  flush=True)
        scenes.append({"seed": seed, "poses": poses, "runs": runs})
    return scenes


# ---------------------------------------------------------------------------
# Rapor
# ---------------------------------------------------------------------------


def rate(outcomes) -> str:
    """Başarı oranı ve %95 Wilson aralığı: gerçek oran büyük olasılıkla bu iki yüzdenin arasındadır."""
    n, z = len(outcomes), 1.96
    if n == 0:
        return "0/0"
    p = sum(outcomes) / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + (z / (2 * n)) ** 2) / (1 + z * z / n)
    low, high = 100 * max(center - half, 0), 100 * min(center + half, 1)
    return f"{sum(outcomes)}/{n} (%{100 * p:.0f}, aralık %{low:.0f}-{high:.0f})"


def _success_by(results, group_of) -> dict:
    groups = defaultdict(list)
    for result in results:
        groups[group_of(Command.from_key(result["command"]))].append(result["success"])
    return {group: rate(outcomes) for group, outcomes in sorted(groups.items())}


def _stage_rates(results) -> dict:
    return {stage: rate([r["stages"][stage] for r in results]) for stage in (results[0]["stages"] if results else ())}


def _failure_counts(results) -> dict:
    return dict(Counter(r["outcome"] for r in results if not r["success"]).most_common())


def _group_summary(name: str, results: list) -> dict:
    return {f"{name}_success": rate([r["success"] for r in results]), f"{name}_stages": _stage_rates(results),
            f"{name}_failures": _failure_counts(results)}


def heldout_commands(n: int, seed: int) -> list[Command]:
    """n held-out komut; kademeler sırayla gelir (H1, H2, H3, H1, ...), kademe içi sıra karışıktır."""
    rng = np.random.default_rng(seed)
    levels = [itertools.cycle(rng.permutation(np.array(commands, dtype=object)))
              for commands in load_heldout_levels().values()]
    return [next(levels[i % len(levels)]) for i in range(n)]


def summarize(results: dict) -> dict:
    if "replay" in results:
        return _group_summary("replay", results["replay"])
    train, heldout = results["train"], results["heldout"]
    level_of = {c.key: level for level, commands in load_heldout_levels().items() for c in commands}
    language_runs = [run_result for scene in results["language"] for run_result in scene["runs"]]
    return {
        **_group_summary("train", train),
        "train_by_manipulated_object": _success_by(train, lambda c: c.manipulated_object),
        "train_by_reference_object": _success_by(train, lambda c: c.reference_object),
        "train_by_relation": _success_by(train, lambda c: c.relation),
        "train_by_shape": _success_by(train, lambda c: c.manipulated_object.split("_", 1)[1]),
        **_group_summary("heldout", heldout),
        "heldout_by_level": _success_by(heldout, lambda c: level_of[c.key]),
        "heldout_by_relation": _success_by(heldout, lambda c: c.relation),
        "language_scenes": len(results["language"]),
        "language_success": rate([r["success"] for r in language_runs]),
        "language_correct_object_moved": rate([r["moved_correct_object"] for r in language_runs]),
        "language_placed_for_other_command": rate([r["placed_for_other_command"] for r in language_runs]),
    }


def add_execution_args(ap) -> None:
    """Modelin planını nasıl uygulayacağı; `mahut-run` ile ortak."""
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--n-action-steps", type=int, metavar="N",
                       help="her N adımda bir yeniden bak (varsayılan: eğitimdeki ayar)")
    group.add_argument("--temporal-ensemble", type=float, metavar="KATSAYI",
                       help="yalnız ACT: her adımda bak, planları ortala (ör. 0.01)")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None, help="pretrained_model klasörü ya da 'latest'")
    ap.add_argument("--policy", choices=["lerobot", "scripted"], default="lerobot")
    ap.add_argument("--device", default=os.environ.get("EVAL_DEVICE"))
    add_execution_args(ap)
    ap.add_argument("--rename", action="append", default=[], metavar="KAYNAK=HEDEF",
                    help="gözlem anahtarı yeniden adlandırma (ör. observation.images.top=observation.images.camera1)")
    ap.add_argument("--episodes", type=int, default=45, help="eğitim komutlarından bölüm (dengeli kuyruk)")
    ap.add_argument("--replay", metavar="VERİ_KÖKÜ",
                    help="yeni sahne yerine bu veri kümesinde kayıtlı ilk --episodes sahneyi oynat")
    ap.add_argument("--heldout-episodes", type=int, default=30, help="held-out komutlarından bölüm (üç kademeye eşit)")
    ap.add_argument("--language-scenes", type=int, default=10, help="dil duyarlılığı için sahne sayısı")
    ap.add_argument("--variants", type=int, default=3, help="sahne başına alternatif komut")
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_EPISODE_STEPS)
    ap.add_argument("--num-distractors", type=int, default=DEFAULT_NUM_DISTRACTORS)
    ap.add_argument("--paraphrase", action="store_true", help="kanonik yerine seed'li paraphrase talimat")
    ap.add_argument("--varied-look", action="store_true",
                    help="ışık, masa ve kamera sahneden sahneye değişsin (varsayılan: hep standart görünüm)")
    ap.add_argument("--seed", type=int, default=12345, help="değerlendirme tohumu (kayıt sahneleriyle çakışmaz)")
    ap.add_argument("--render-backend", default=None, help="ör. 'cpu' (varsayılan: ManiSkill seçimi)")
    ap.add_argument("--save-video", choices=["failures", "all", "none"], default="failures",
                    help="hangi bölümlerin kamera videosu kaydedilsin (top | wrist)")
    ap.add_argument("--out", default=None, help="JSON rapor yolu (varsayılan: eval_results/<adım>_<zaman>.json)")
    args = ap.parse_args(argv)
    if args.policy == "lerobot" and not args.checkpoint:
        ap.error("--checkpoint gerekli (ya da duman testi için --policy scripted)")
    return args


def load_policy(args):
    """(politika, rapor adı)"""
    if args.policy == "scripted":
        return ScriptedOraclePolicy(), "scripted_oracle"
    checkpoint = latest_checkpoint() if args.checkpoint == "latest" else args.checkpoint
    checkpoint = os.path.realpath(os.path.expanduser(checkpoint))
    rename = dict(r.split("=", 1) for r in args.rename)
    policy = LeRobotPolicy(checkpoint, args.device, rename, args.n_action_steps, args.temporal_ensemble)
    return policy, os.path.basename(os.path.dirname(checkpoint))


def evaluate(env, policy, args) -> dict:
    """Bölüm grubu -> sonuçlar."""
    if args.replay:
        scenes = recorded_scenes(args.replay)[:args.episodes]
        return {"replay": run_scenes(env, policy, scenes, "kayıt", args)}
    first_seed = EVAL_SEED_BASE + args.seed
    train = BalancedCommandQueue(seed=args.seed).take(args.episodes)
    heldout = heldout_commands(args.heldout_episodes, args.seed)
    train_scenes = new_scenes(train, first_seed, args.varied_look)
    heldout_scenes = new_scenes(heldout, first_seed + HELDOUT_SEED_OFFSET, args.varied_look)
    return {
        "train": run_scenes(env, policy, train_scenes, "eğitim", args),
        "heldout": run_scenes(env, policy, heldout_scenes, "held-out", args),
        "language": run_language_scenes(env, policy, args),
    }


def main(argv=None):
    args = parse_args(argv)
    policy, policy_name = load_policy(args)
    default_out = Path("eval_results") / f"{policy_name}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out = Path(args.out) if args.out else default_out
    args.video_dir = out.with_name(f"{out.stem}_videos")
    env = make_env(args.max_steps, render_backend=args.render_backend)
    started = time.time()
    results = evaluate(env, policy, args)
    env.close()

    look = "recorded" if args.replay else "varied" if args.varied_look else "standard"
    summary = {"policy": policy_name, "look": look, **summarize(results)}
    summary["elapsed_s"] = round(time.time() - started, 1)
    if hasattr(policy, "stats"):
        summary["policy_stats"] = policy.stats()
    print("\n===== ÖZET =====")
    for k, v in summary.items():
        print(f"{k}: {v}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=1, ensure_ascii=False, default=float),
                   encoding="utf-8")
    print(f"📄 Rapor: {out}")


if __name__ == "__main__":
    main()
