#!/usr/bin/env python3
"""
Modal sarmalayıcısı: veri yükleme, eğitim başlatma, checkpoint indirme.
(Yerel venv: ~/.venvs/lerobot/bin/python; Modal kimlik doğrulaması `modal setup` ile KULLANICIDA.)

    python cloud/mahut_cloud.py check                       # Modal profili + Volume'lar
    python cloud/mahut_cloud.py upload --src ~/vla_data/mahut_smoke_v1 --name mahut_smoke_v1_r1
    python cloud/mahut_cloud.py train  --config configs/training/act.yaml --run act_duman_01 \
           [--dataset mahut_smoke_v1_r1_act] [--steps 300] [--episodes 0-9] [--gpu L4] [--resume]
    python cloud/mahut_cloud.py download --run act_duman_01 [--step 300]
    python cloud/mahut_cloud.py ls [--run act_duman_01]

Silme/üzerine yazma yoktur: var olan veri adı veya koşu adı HATA verir (koşuyu sürdürmek için --resume).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from devir_lib import volume_names  # noqa: E402
from modal_yardim import (  # noqa: E402
    download_dir,
    modal_exe as modal_cli,
    open_volume,
    run_training,
    train_checkpoints,
    vol_list,
)

DATA_VOL, RUNS_VOL = volume_names()  # MAHUT_VOLUME_SUFFIX yalnızca teste özel
UPLOAD_DIRS = ("meta", "data", "videos")           # images/ (geçici kare PNG'leri) yüklenmez
UPLOAD_FILES = ("mahut_episodes.jsonl", "DERIVED_FROM.json")


def listdir(vol_name: str, path: str):
    return vol_list(open_volume(vol_name), path)


def parse_episodes(spec: str | None):
    """"0-3,7" -> [0, 1, 2, 3, 7]"""
    if not spec:
        return None
    episodes = []
    for part in spec.split(","):
        if "-" in part:
            first, last = part.split("-")
            episodes += list(range(int(first), int(last) + 1))
        else:
            episodes.append(int(part))
    return episodes


def cmd_check(args):
    result = subprocess.run([modal_cli(), "profile", "current"], capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit("Modal profili yok. Lütfen kendiniz çalıştırın:  modal setup")
    print("Modal profili:", result.stdout.strip())
    for volume_name in (DATA_VOL, RUNS_VOL):
        print(volume_name, "kökü:", listdir(volume_name, "/"))


def cmd_upload(args):
    src = Path(args.src).expanduser()
    if not (src / "meta" / "info.json").exists():
        sys.exit(f"{src} LeRobot veri kümesi değil")
    if listdir(DATA_VOL, f"/{args.name}"):
        sys.exit(f"Volume '{DATA_VOL}' içinde '{args.name}' zaten var; üzerine yazılmaz. "
                 "Yeni sürümlü ad verin (ör. ..._r2).")
    with open_volume(DATA_VOL).batch_upload(force=False) as batch:
        for name in UPLOAD_DIRS:
            if (src / name).exists():
                batch.put_directory(str(src / name), f"/{args.name}/{name}")
        for name in UPLOAD_FILES:
            if (src / name).exists():
                batch.put_file(str(src / name), f"/{args.name}/{name}")
    print(f"✅ yüklendi: {DATA_VOL}:/{args.name}  ({', '.join(listdir(DATA_VOL, f'/{args.name}'))})")


def _run_config(args) -> dict:
    """YAML ayarları; önce --set, sonra adlı seçenekler üzerine yazar."""
    cfg = yaml.safe_load(Path(args.config).read_text())
    for override in args.set:
        key, value = override.split("=", 1)
        cfg[key] = json.loads(value)
    for key in ("dataset", "steps", "batch_size", "gpu", "save_freq", "timeout_min"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.episodes is not None:
        cfg["episodes"] = parse_episodes(args.episodes)
    if args.repo_id:
        cfg["repo_id"] = args.repo_id
    return cfg


def cmd_train(args):
    cfg = _run_config(args)
    if cfg["timeout_min"] > args.max_timeout_min:
        sys.exit(f"timeout_min={cfg['timeout_min']} > --max-timeout-min={args.max_timeout_min}. "
                 "Uzun koşu için bilerek --max-timeout-min yükseltin (kullanıcı onayı gerekir).")
    if not listdir(DATA_VOL, f"/{cfg['dataset']}"):
        sys.exit(f"Volume '{DATA_VOL}' içinde '{cfg['dataset']}' yok (önce `upload`).")
    exists = bool(listdir(RUNS_VOL, f"/runs/{args.run}"))
    if exists and not args.resume:
        sys.exit(f"Koşu '{args.run}' zaten var; üzerine yazılmaz. Yeni ad verin ya da --resume kullanın.")
    if args.resume and not exists:
        sys.exit(f"--resume verildi ama koşu '{args.run}' yok.")
    print(f"▶ {args.run}: gpu={cfg['gpu']} timeout={cfg['timeout_min']}dk adım={cfg['steps']} veri={cfg['dataset']}")
    sys.exit(run_training(cfg, args.run, uuid.uuid4().hex, args.resume, detach=not args.no_detach))


def cmd_download(args):
    dest = Path(args.dest).expanduser() / args.run
    if dest.exists():
        sys.exit(f"{dest} zaten var; üzerine yazılmaz. Başka --dest verin.")
    remote_run = f"/runs/{args.run}"
    checkpoints = [(step, path) for step, path in train_checkpoints(lambda p: listdir(RUNS_VOL, p), args.run)
                   if args.step in (None, step)]
    if not checkpoints:
        sys.exit(f"{remote_run} altında checkpoint bulunamadı")
    step, remote_checkpoint = checkpoints[0]
    dest.mkdir(parents=True)
    local_checkpoint = dest / "checkpoints" / f"{step:06d}"
    local_checkpoint.parent.mkdir(parents=True)
    folders = ["pretrained_model"] + (["training_state"] if args.with_training_state else [])
    volume = open_volume(RUNS_VOL, create=False)
    for folder in folders:
        n_files = download_dir(volume, f"{remote_checkpoint}/{folder}", local_checkpoint / folder)
        print(f"  {folder}: {n_files} dosya")
    for name in ("train.log", "attempts.jsonl", "launch_history.jsonl"):
        subprocess.run([modal_cli(), "volume", "get", RUNS_VOL, f"{remote_run}/{name}", str(dest / name)],
                       capture_output=True)
    (dest / "checkpoints" / "last").symlink_to(local_checkpoint.name)
    print(f"✅ {dest}\n   değerlendirme: mahut-eval --checkpoint {dest}/checkpoints/last/pretrained_model")


def cmd_ls(args):
    print("\n".join(listdir(RUNS_VOL, f"/runs/{args.run}" if args.run else "/runs") or ["(boş)"]))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = ap.add_subparsers(dest="cmd", required=True)

    commands.add_parser("check").set_defaults(fn=cmd_check)

    upload = commands.add_parser("upload")
    upload.add_argument("--src", required=True)
    upload.add_argument("--name", required=True, help="Volume'daki sürümlü ad")
    upload.set_defaults(fn=cmd_upload)

    train = commands.add_parser("train")
    train.add_argument("--config", required=True)
    train.add_argument("--run", required=True, help="benzersiz koşu adı")
    train.add_argument("--dataset")
    train.add_argument("--repo-id")
    train.add_argument("--steps", type=int)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--save-freq", type=int)
    train.add_argument("--gpu")
    train.add_argument("--timeout-min", type=int)
    train.add_argument("--episodes", help="ör. 0-9 ya da 0,3,5")
    train.add_argument("--set", action="append", default=[], metavar="ANAHTAR=JSON")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--no-detach", action="store_true")
    train.add_argument("--max-timeout-min", type=int, default=30)
    train.set_defaults(fn=cmd_train)

    download = commands.add_parser("download")
    download.add_argument("--run", required=True)
    download.add_argument("--step", type=int, help="varsayılan: en son checkpoint")
    download.add_argument("--dest", default="~/vla_runs")
    download.add_argument("--with-training-state", action="store_true")
    download.set_defaults(fn=cmd_download)

    ls = commands.add_parser("ls")
    ls.add_argument("--run")
    ls.set_defaults(fn=cmd_ls)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
