"""mahut_cloud.py ve devir.py'nin ortak Modal yardımcıları (CLI yolu, eğitim başlatma, checkpoint arama, Volume okuma/indirme).

`modal` yalnızca Volume açılırken içe aktarılır; böylece CLI'lar Modal kurulmadan da yardım metni gösterir.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def modal_exe() -> str:
    """Çalışan venv'deki `modal` CLI'si, yoksa PATH'teki."""
    exe = Path(sys.executable).parent / "modal"
    return str(exe) if exe.exists() else "modal"


def open_volume(name: str, create: bool = True):
    import modal

    return modal.Volume.from_name(name, create_if_missing=create)


def vol_list(vol, path: str) -> list[str]:
    try:
        return [e.path for e in vol.listdir(path)]
    except Exception:  # noqa: BLE001  (yol yok)
        return []


def vol_read(vol, path: str) -> bytes | None:
    try:
        return b"".join(vol.read_file(path))
    except Exception:  # noqa: BLE001
        return None


def train_checkpoints(ls, run: str) -> list[tuple[int, str]]:
    """[(adım, uzak_yol)] büyükten küçüğe, koşunun tüm deneme klasörlerinden. `ls(yol)` uzak klasörü listeler."""
    out = []
    for att in ls(f"/runs/{run}"):
        name = Path(att).name
        if name.startswith("train") and "." not in name:
            out += [(int(Path(ck).name), ck) for ck in ls(f"{att}/checkpoints") if Path(ck).name.isdigit()]
    return sorted(out, reverse=True)


def run_training(cfg: dict, run: str, launch_id: str, resume: bool, detach: bool = True) -> int:
    """`modal run modal_app.py::train_cli`; GPU, süre ve deneme sınırı ortam değişkeniyle geçer. Çıkış kodunu döner."""
    env = dict(os.environ, MAHUT_GPU=str(cfg["gpu"]), MAHUT_TIMEOUT_MIN=str(cfg["timeout_min"]),
               MAHUT_MAX_RETRIES=str(cfg.get("max_retries", 2)))
    cmd = [modal_exe(), "run", *(["--detach"] if detach else []),
           f"{Path(__file__).resolve().parent / 'modal_app.py'}::train_cli",
           "--config-json", json.dumps(cfg), "--run", run, "--launch-id", launch_id, *(["--resume"] if resume else [])]
    return subprocess.run(cmd, env=env).returncode


def download_dir(vol, remote: str, local: Path) -> int:
    """`remote` altındaki tüm dosyaları `local`'a indirir; var olan dosyanın üzerine yazmaz. Dosya sayısını döner."""
    n = 0
    for e in vol.listdir(remote, recursive=True):
        if e.type.name != "FILE":
            continue
        target = local / Path(e.path).relative_to(Path(remote))
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "xb") as fh:
            for chunk in vol.read_file(e.path):
                fh.write(chunk)
        n += 1
    return n
