#!/usr/bin/env python3
"""
Eğitim giriş noktası: YAML/JSON koşu ayarından `lerobot-train` komutunu kurar, koşu
klasörünü yönetir ve kesilen koşuyu AYNI koşu adıyla checkpoint'ten sürdürür.

Hem Modal konteynerinde (cloud/modal_app.py çağırır) hem yerelde hata ayıklama için çalışır;
Modal'a bağımlı değildir.

Koşu klasörü düzeni (<out_root>/<run_name>/):
    launch.json          koşuyu başlatan launch_id (otomatik yeniden başlatmayı tanımak için)
    train/               lerobot çıktı klasörü (deneme 1)   | checkpoints/<adım>/pretrained_model, last
    train_r2/, ...       checkpoint'siz kesilen denemeden sonra açılan yeni deneme klasörleri
    attempts.jsonl       her denemenin süresi, adım/sn, çıkış kodu
    train.log            tüm denemelerin birleşik logu

Kurallar (veri/çıktı asla silinmez veya ezilmez):
    * Koşu klasörü yoksa: yeni koşu.
    * Koşu klasörü varsa ve launch_id aynıysa (Modal yeniden başlatması: preemption/timeout)
      ya da --resume verildiyse: son checkpoint'ten sürdür.
    * Aksi halde HATA (üzerine yazılmaz).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

LOG_RE = re.compile(r"step:(?P<step>\S+).*?loss:(?P<loss>\S+).*?updt_s:(?P<updt>\S+)\s+data_s:(?P<data>\S+)")
MAX_REPORTED_LOSSES = 40  # attempts.jsonl'a yazılan kayıp eğrisi yaklaşık bu kadar noktaya seyreltilir
REQUIRED_STATE_FILES = ("training_step.json", "rng_state.safetensors", "optimizer_state.safetensors",
                        "optimizer_param_groups.json")


def _human_to_int(text: str) -> int:
    """lerobot adımları '1K', '20K' gibi kısaltır."""
    text = text.strip()
    multiplier = {"K": 1_000, "M": 1_000_000}.get(text[-1:].upper(), 1)
    return int(float(text[:-1] if multiplier != 1 else text) * multiplier)


def load_config(path: str) -> dict:
    text = Path(path).read_text()
    if path.endswith(".json"):
        return json.loads(text)
    import yaml

    return yaml.safe_load(text)


def _is_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def checkpoint_is_complete(ck: Path) -> bool:
    """Checkpoint yazılırken kesilmişse (yarım) geçersiz say.

    Gerekli: pretrained_model/{model.safetensors, train_config.json} ve training_state/ içinde
    training_step.json, rng_state.safetensors, optimizer_state.safetensors, optimizer_param_groups.json;
    ayrıca eğitimde zamanlayıcı kullanılıyorsa (train_config.json'da `scheduler` boş değil)
    scheduler_state.json. (ACT zamanlayıcı kullanmaz, bu dosya onda yoktur.) Dosyalar boş olamaz.
    """
    model_dir, state_dir = ck / "pretrained_model", ck / "training_state"
    train_config = model_dir / "train_config.json"
    required = [model_dir / "model.safetensors", train_config] + [state_dir / f for f in REQUIRED_STATE_FILES]
    try:
        if not all(_is_nonempty_file(path) for path in required):
            return False
        uses_scheduler = json.loads(train_config.read_text()).get("scheduler")
        return not uses_scheduler or _is_nonempty_file(state_dir / "scheduler_state.json")
    except (OSError, ValueError):
        return False


def last_checkpoint_config(run_dir: Path) -> Path | None:
    """Tüm denemelerdeki TAM checkpoint'lerden en büyük adımlısının train_config.json'u.

    `checkpoints/last` sembolik bağına güvenilmez (Volume'da sembolik bağ garanti değil);
    sayısal adlı checkpoint klasörleri taranır, yarım olanlar atlanıp bir öncekine düşülür.
    """
    best = None  # (adım, deneme mtime, yol)
    for attempt_dir in run_dir.glob("train*"):
        for ck in (attempt_dir / "checkpoints").glob("[0-9]*"):
            if checkpoint_is_complete(ck):
                candidate = (int(ck.name), attempt_dir.stat().st_mtime, ck / "pretrained_model" / "train_config.json")
                best = max(best, candidate) if best else candidate
    return best[2] if best else None


def next_attempt_dir(run_dir: Path) -> Path:
    if not (run_dir / "train").exists():
        return run_dir / "train"
    n = 2
    while (run_dir / f"train_r{n}").exists():
        n += 1
    return run_dir / f"train_r{n}"


def build_argv(cfg: dict, data_root: Path, out_dir: Path, run_name: str, resume_cfg: Path | None) -> list[str]:
    """`lerobot-train` argümanları."""
    if resume_cfg is not None:
        # Sürdürürken yapılandırma checkpoint'ten gelir; yalnızca (uzatılabilen) adım sayısı ve
        # kaydetme/log sıklığı CLI ile geçersiz kılınır.
        return [
            f"--config_path={resume_cfg}", "--resume=true", f"--steps={cfg['steps']}",
            f"--save_freq={cfg['save_freq']}", f"--log_freq={cfg['log_freq']}",
        ]
    policy_args = dict(cfg.get("policy_args") or {})
    argv = []
    if cfg["policy"] == "smolvla":
        argv.append(f"--policy.path={policy_args.pop('path', 'lerobot/smolvla_base')}")
    else:
        argv.append(f"--policy.type={cfg['policy']}")
    argv += ["--policy.push_to_hub=false", f"--policy.device={cfg.get('device', 'cuda')}"]
    argv += [f"--policy.{k}={v if isinstance(v, str) else json.dumps(v)}" for k, v in policy_args.items()]
    if cfg.get("rename_map"):
        argv.append(f"--rename_map={json.dumps(cfg['rename_map'])}")
    argv += [
        f"--dataset.repo_id={cfg['repo_id']}", f"--dataset.root={data_root}",
        f"--dataset.video_backend={cfg.get('video_backend', 'pyav')}",
    ]
    if cfg.get("episodes") is not None:
        argv.append(f"--dataset.episodes={json.dumps(list(cfg['episodes']))}")
    argv += [
        f"--batch_size={cfg['batch_size']}", f"--steps={cfg['steps']}", f"--save_freq={cfg['save_freq']}",
        f"--log_freq={cfg['log_freq']}", f"--num_workers={cfg['num_workers']}", f"--seed={cfg.get('seed', 1000)}",
        "--eval_freq=0", f"--wandb.enable={'true' if cfg.get('wandb') else 'false'}",
        f"--output_dir={out_dir}", f"--job_name={run_name}",
    ]
    return argv


def prepare_run(out_root: Path, run_name: str, launch_id: str, resume: bool) -> tuple[Path, Path | None]:
    """(deneme çıktı klasörü, sürdürülecek train_config.json | None). Var olanı ezmez."""
    run_dir = out_root / run_name
    launch_file = run_dir / "launch.json"
    if not run_dir.exists():
        run_dir.mkdir(parents=True)
        launch_file.write_text(json.dumps({"launch_id": launch_id}))
        return run_dir / "train", None

    previous_id = json.loads(launch_file.read_text()).get("launch_id") if launch_file.exists() else None
    auto_restart = previous_id is not None and previous_id == launch_id
    if not (auto_restart or resume):
        raise FileExistsError(
            f"Koşu '{run_name}' zaten var ({run_dir}); üzerine yazılmaz. Yeni bir koşu adı verin "
            "ya da aynı koşuyu sürdürmek için --resume kullanın."
        )
    if not auto_restart:  # kullanıcı sürdürüyor: yeni launch_id'yi geçmişe ekle
        with open(run_dir / "launch_history.jsonl", "a") as fh:
            fh.write(json.dumps({"launch_id": launch_id, "t": time.time(), "resume": True}) + "\n")
        launch_file.write_text(json.dumps({"launch_id": launch_id}))
    resume_cfg = last_checkpoint_config(run_dir)
    if resume_cfg is not None:
        return resume_cfg.parents[3], resume_cfg
    return next_attempt_dir(run_dir), None  # henüz checkpoint yok: yeni deneme klasörü


def run_training(argv: list[str], run_dir: Path) -> dict:
    """lerobot-train alt süreci; çıktıyı train.log'a ekler, adım/sn ölçer."""
    cmd = [sys.executable, "-m", "lerobot.scripts.lerobot_train", *argv]
    started = time.time()
    update_s = data_s = 0.0
    first_step, last_step = None, 0
    losses = []
    with open(run_dir / "train.log", "a", buffering=1) as log:  # koşu sürerken okunabilsin
        log.write(f"\n===== deneme {time.strftime('%F %T')} =====\n{' '.join(cmd)}\n")
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            match = LOG_RE.search(line)
            if not match:
                continue
            try:
                step = _human_to_int(match["step"])
                first_step = step if first_step is None else first_step
                last_step = step
                losses.append((step, float(match["loss"])))
                update_s, data_s = float(match["updt"]), float(match["data"])
            except ValueError:
                pass
        returncode = process.wait()
    step_s = update_s + data_s
    return {
        "returncode": returncode, "wall_s": round(time.time() - started, 1),
        "first_logged_step": first_step, "last_logged_step": last_step,
        "last_updt_s": update_s, "last_data_s": data_s,
        "steps_per_s_from_log": round(1.0 / step_s, 3) if step_s > 0 else None,
        "losses": losses[:: max(1, len(losses) // MAX_REPORTED_LOSSES)] + losses[-1:],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="koşu ayarı YAML/JSON")
    ap.add_argument("--run", required=True, help="benzersiz koşu adı")
    ap.add_argument("--data-root", required=True, help="LeRobot veri kümesi kökü")
    ap.add_argument("--out-root", required=True, help="koşuların yazıldığı kök (Volume bağlama noktası/runs)")
    ap.add_argument("--launch-id", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="yalnızca komutu yazdır")
    ap.add_argument("--set", action="append", default=[], metavar="ANAHTAR=DEĞER", help="ayar geçersiz kılma (JSON değer)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    for override in args.set:
        key, value = override.split("=", 1)
        cfg[key] = json.loads(value)
    out_root, data_root = Path(args.out_root), Path(args.data_root)
    if not (data_root / "meta" / "info.json").exists():
        raise FileNotFoundError(f"veri kümesi yok: {data_root}")
    out_dir, resume_cfg = prepare_run(out_root, args.run, args.launch_id or str(time.time()), args.resume)
    train_argv = build_argv(cfg, data_root, out_dir, args.run, resume_cfg)
    print(f"▶ koşu={args.run} {'SÜRDÜR' if resume_cfg else 'YENİ'} çıktı={out_dir}\n  {' '.join(train_argv)}", flush=True)
    if args.dry_run:
        return 0
    attempt = run_training(train_argv, out_root / args.run)
    attempt.update({"run": args.run, "launch_id": args.launch_id, "resumed": resume_cfg is not None,
                    "out_dir": str(out_dir), "config": cfg, "finished": time.strftime("%FT%T")})
    with open(out_root / args.run / "attempts.jsonl", "a") as fh:
        fh.write(json.dumps(attempt, default=str) + "\n")
    print("SONUÇ", json.dumps({k: v for k, v in attempt.items() if k not in ("losses", "config")}), flush=True)
    return attempt["returncode"]


if __name__ == "__main__":
    sys.exit(main())
