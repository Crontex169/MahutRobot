#!/usr/bin/env python3
"""
VLA veri kümesi doğrulama ve kapsama raporu (LeRobot v3.0 + mahut_episodes.jsonl).

Kontroller:
  1. Şema: özellikler/şekiller/fps beklenen VLA şemasıyla aynı mı
  2. Kare sayıları: meta bölüm uzunlukları = parquet satırları = sidecar num_frames; indeksler ardışık
  3. NaN/Inf: observation.state ve action
  4. Video okunabilirliği: örneklenen (ya da tüm) bölümlerin ilk/orta/son karesi çözülebiliyor mu
  5. Sidecar tutarlılığı: satır sayısı, episode_index sırası, talimat = bölüm görevi,
     slotlar = komut = parquet'teki command.slots, komut geçerli (TOP+prizma yok)
  6. Kapsama: (manipüle nesne × yön) ve (referans nesne × yön) tabloları (toplam ve kaynağa göre)
  7. Held-out sızıntısı: held-out listesindeki komutlar veri kümesinde var mı

Kullanım:
    mahut-validate [--root ~/vla_data/mahut_multishape]
        [--video-check sample|all|none] [--video-samples 20] [--allow-heldout] [--json rapor.json]
Çıkış kodu: 0 = sorun yok, 1 = hata var.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mahut_kol.commands import (
    Command,
    all_valid_commands,
    coverage_tables,
    load_heldout,
    load_heldout_levels,
    to_slots,
)
from mahut_kol.envs.multi_shape_task import CAMERA_HEIGHT, CAMERA_WIDTH, OBJECT_IDS, RELATIONS
from mahut_kol.recording import (
    DEFAULT_REPO_ID,
    DEFAULT_ROOT,
    IMAGE_KEYS,
    SIDECAR_NAME,
    SLOTS_KEY,
    check_schema,
    read_sidecar,
)
from mahut_kol.robots.mahut_robot import ACTION_DIM

FLAT_IMAGE_STD = 1e-3  # bundan az değişen görüntü (0-1 ölçeğinde) düz renk sayılır


class Report:
    def __init__(self):
        self.errors, self.warnings, self.info = [], [], {}

    def err(self, msg):
        self.errors.append(msg)

    def warn(self, msg):
        self.warnings.append(msg)


def _read_parquets(pattern):
    import pandas as pd

    files = sorted(glob.glob(pattern))
    if not files:
        return None
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def coverage_table(rows, field):
    """{(nesne, yön): sayı}"""
    c = Counter()
    for r in rows:
        cmd = r["command"]
        c[(cmd[field], cmd["relation"])] += 1
    return c


def format_table(counter, title, valid_cells):
    lines = [title, f"{'':24s}" + "".join(f"{r:>7s}" for r in RELATIONS)]
    for o in OBJECT_IDS:
        cells = []
        for rel in RELATIONS:
            if (o, rel) not in valid_cells:
                cells.append(f"{'-':>7s}")
            else:
                cells.append(f"{counter.get((o, rel), 0):7d}")
        lines.append(f"{o:24s}" + "".join(cells))
    vals = [counter.get(c, 0) for c in valid_cells]
    if vals:
        lines.append(f"  en az {min(vals)}, en çok {max(vals)}, boş hücre {sum(v == 0 for v in vals)}/{len(vals)}")
    return "\n".join(lines)


def _check_frames(info: dict, episodes, data, rep: Report) -> None:
    """Meta, bölüm ve kare sayıları birbirini tutuyor mu; indeksler ardışık mı."""
    n_eps = len(episodes)
    if info.get("total_episodes") != n_eps:
        rep.err(f"info.total_episodes={info.get('total_episodes')} != meta bölüm {n_eps}")
    if info.get("total_frames") != len(data):
        rep.err(f"info.total_frames={info.get('total_frames')} != parquet satır {len(data)}")
    if list(episodes["episode_index"]) != list(range(n_eps)):
        rep.err("bölüm indeksleri ardışık değil")
    rows_per_episode = data.groupby("episode_index").size()
    for _, episode in episodes.iterrows():
        ei = int(episode["episode_index"])
        n_rows = int(rows_per_episode.get(ei, 0))
        if n_rows != int(episode["length"]):
            rep.err(f"bölüm {ei}: meta uzunluk {episode['length']} != parquet {n_rows}")
        frame_indices = data.loc[data["episode_index"] == ei, "frame_index"].to_numpy()
        if not np.array_equal(np.sort(frame_indices), np.arange(n_rows)):
            rep.err(f"bölüm {ei}: frame_index ardışık değil")
    if not np.array_equal(np.sort(data["index"].to_numpy()), np.arange(len(data))):
        rep.err("global index ardışık değil")


def _check_finite(data, rep: Report) -> None:
    for column in ("observation.state", "action"):
        values = np.stack(data[column].to_numpy()).astype(np.float64)
        bad = ~np.isfinite(values)
        if bad.any():
            bad_episodes = np.unique(data.loc[bad.any(axis=1), "episode_index"])
            rep.err(f"{column}: {int(bad.sum())} NaN/Inf değer (bölümler {bad_episodes[:10].tolist()})")
        if values.shape[1] != ACTION_DIM:
            rep.err(f"{column} boyutu {values.shape[1]} != {ACTION_DIM}")


def _slots_by_episode(data, rep: Report) -> dict:
    """{bölüm: slotlar}; slotlar bölüm içinde sabit olmalı."""
    if SLOTS_KEY not in data.columns:
        return {}
    slots_by_ep = {}
    for ei, group in data.groupby("episode_index"):
        slots = np.stack(group[SLOTS_KEY].to_numpy())
        if not (slots == slots[0]).all():
            rep.err(f"bölüm {ei}: command.slots bölüm içinde değişiyor")
        slots_by_ep[int(ei)] = slots[0].tolist()
    return slots_by_ep


def _check_arm(rows, rep: Report) -> None:
    """Kümenin tamamı aynı kolla mı toplanmış (parmak izi yalnız yeni bölümlerde var)."""
    arms = {row.get("arm") for row in rows}
    known = sorted(arms - {None})
    if len(known) > 1:
        rep.err(f"birden çok kolun verisi karışmış: {known}")
    elif len(arms) > 1:
        rep.warn("bazı bölümlerde kol bilgisi yok")


def _check_sidecar(rows, episodes, data, rep: Report) -> None:
    """Her sidecar satırı kendi bölümünün komutu, talimatı, slotları ve uzunluğuyla aynı mı."""
    n_eps = len(episodes)
    if len(rows) != n_eps:
        rep.err(f"sidecar satırı {len(rows)} != bölüm {n_eps}")
    slots_by_ep = _slots_by_episode(data, rep)
    tasks_by_ep = {int(e["episode_index"]): list(e["tasks"]) for _, e in episodes.iterrows()}
    for i, row in enumerate(rows):
        ei = row.get("episode_index")
        if ei != i:
            rep.err(f"sidecar satır {i}: episode_index={ei} (beklenen {i})")
            continue
        try:
            command = row["command"]
            cmd = Command.from_dict(command)
        except (KeyError, ValueError) as e:
            rep.err(f"sidecar bölüm {ei}: geçersiz komut ({e})")
            continue
        if i < n_eps and row.get("num_frames") != int(episodes.loc[i, "length"]):
            rep.err(f"sidecar bölüm {ei}: num_frames {row.get('num_frames')} != {int(episodes.loc[i, 'length'])}")
        if tasks_by_ep.get(ei) != [row.get("instruction")]:
            rep.err(f"sidecar bölüm {ei}: talimat '{row.get('instruction')}' != görev {tasks_by_ep.get(ei)}")
        if to_slots(cmd).tolist() != row.get("slots"):
            rep.err(f"sidecar bölüm {ei}: slotlar komutla uyuşmuyor")
        if slots_by_ep.get(ei) is not None and slots_by_ep[ei] != row.get("slots"):
            rep.err(f"bölüm {ei}: parquet command.slots {slots_by_ep[ei]} != sidecar {row.get('slots')}")
        if row.get("source") not in ("teleop", "scripted", "real"):
            rep.warn(f"sidecar bölüm {ei}: bilinmeyen source '{row.get('source')}'")
        if not row.get("success", False):
            rep.warn(f"sidecar bölüm {ei}: success=False")


def _check_video_frame(dataset, ei: int, idx: int, rep: Report) -> None:
    try:
        item = dataset[idx]
        for key in IMAGE_KEYS:
            img = item[key]
            if tuple(img.shape) != (3, CAMERA_HEIGHT, CAMERA_WIDTH) or not np.isfinite(img.numpy()).all():
                rep.err(f"bölüm {ei} kare {idx}: {key} şekil {tuple(img.shape)}")
            elif float(img.std()) < FLAT_IMAGE_STD:
                rep.warn(f"bölüm {ei} kare {idx}: {key} düz renk görüntü")
    except Exception as e:  # noqa: BLE001
        rep.err(f"bölüm {ei} kare {idx}: video okunamadı ({type(e).__name__}: {e})")


def _check_videos(root: Path, repo_id: str, episodes, video_check: str, video_samples: int, rep: Report) -> None:
    """Seçilen bölümlerin ilk, orta ve son karesini çözer."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    try:
        dataset = LeRobotDataset(repo_id, root=root, video_backend="pyav")
    except Exception as e:  # noqa: BLE001
        rep.err(f"LeRobotDataset açılamadı: {e}")
        return
    n_eps = len(episodes)
    episode_ids = list(range(n_eps))
    if video_check == "sample" and n_eps > video_samples:
        episode_ids = sorted(np.random.default_rng(0).choice(n_eps, video_samples, replace=False).tolist())
    for ei in episode_ids:
        first = int(episodes.loc[ei, "dataset_from_index"])
        end = int(episodes.loc[ei, "dataset_to_index"])
        for idx in sorted({first, (first + end) // 2, end - 1}):
            _check_video_frame(dataset, ei, idx, rep)
    rep.info["video_episodes_checked"] = len(episode_ids)


def _collect_coverage(rows, allow_heldout: bool, rep: Report) -> None:
    """(nesne × yön) kapsama tabloları: tümü ve kaynağa göre. Eğitimde komutu olmayan hücre boş sayılmaz."""
    heldout_keys = set() if allow_heldout else {c.key for c in load_heldout()}
    valid_cells = coverage_tables(c for c in all_valid_commands() if c.key not in heldout_keys)
    coverage = {}
    for source in ["all"] + sorted({r.get("source", "?") for r in rows}):
        subset = rows if source == "all" else [r for r in rows if r.get("source") == source]
        coverage[source] = (coverage_table(subset, "manipulated_object"),
                            coverage_table(subset, "reference_object"), len(subset))
    rep.info["coverage"] = coverage
    rep.info["valid_cells"] = tuple(set(cells) for cells in valid_cells)
    rep.info["sources"] = dict(Counter(r.get("source", "?") for r in rows))


def _check_heldout(rows, allow_heldout: bool, rep: Report) -> None:
    level_of = {c.key: level for level, commands in load_heldout_levels().items() for c in commands}
    leaked = defaultdict(list)
    for row in rows:
        command = row["command"]
        key = f"{command['manipulated_object']}|{command['reference_object']}|{command['relation']}"
        if key in level_of:
            leaked[f"{level_of[key]} {key}"].append(row["episode_index"])
        if bool(row.get("heldout")) != (key in level_of):
            rep.err(f"bölüm {row['episode_index']}: heldout bayrağı {row.get('heldout')} ama listede {key in level_of}")
    rep.info["heldout_leak"] = dict(leaked)
    if leaked:
        msg = f"held-out komutları veri kümesinde: {len(leaked)} komut, {sum(map(len, leaked.values()))} bölüm"
        (rep.warn if allow_heldout else rep.err)(msg)


def validate(root: Path, repo_id: str, video_check: str, video_samples: int, allow_heldout: bool) -> Report:
    """Modül açıklamasındaki kontrolleri çalıştırır; bulgular Report'ta toplanır."""
    rep = Report()
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        rep.err(f"meta/info.json yok: {root}")
        return rep
    info = json.loads(info_path.read_text(encoding="utf-8"))
    for problem in check_schema(info.get("features", {}), info.get("fps", -1)):
        rep.err(f"şema: {problem}")

    episodes = _read_parquets(str(root / "meta" / "episodes" / "*" / "*.parquet"))
    data = _read_parquets(str(root / "data" / "*" / "*.parquet"))
    if episodes is None or data is None:
        rep.err("bölüm meta verisi ya da veri parquet'i yok")
        return rep
    episodes = episodes.sort_values("episode_index").reset_index(drop=True)
    rep.info["episodes"] = len(episodes)
    rep.info["frames"] = int(len(data))
    _check_frames(info, episodes, data, rep)
    _check_finite(data, rep)

    rows = read_sidecar(root / SIDECAR_NAME)
    rep.info["sidecar_rows"] = len(rows)
    _check_sidecar(rows, episodes, data, rep)
    _check_arm(rows, rep)
    tasks = _read_parquets(str(root / "meta" / "tasks.parquet"))
    if tasks is not None:
        rep.info["unique_instructions"] = int(len(tasks))

    if video_check != "none" and len(episodes):
        _check_videos(root, repo_id, episodes, video_check, video_samples, rep)
    _collect_coverage(rows, allow_heldout, rep)
    _check_heldout(rows, allow_heldout, rep)
    return rep


def _print_report(root: Path, rep: Report) -> None:
    print(f"📁 {root}")
    print(f"   bölüm {rep.info.get('episodes')}, kare {rep.info.get('frames')}, sidecar {rep.info.get('sidecar_rows')}, "
          f"kaynak {rep.info.get('sources')}, farklı talimat {rep.info.get('unique_instructions')}, "
          f"video kontrol edilen bölüm {rep.info.get('video_episodes_checked', 0)}")
    if "coverage" in rep.info:
        valid_manipulated, valid_reference = rep.info["valid_cells"]
        for source, (manipulated, reference, n) in rep.info["coverage"].items():
            print(f"\n=== Kapsama ({source}, {n} bölüm) ===")
            print(format_table(manipulated, "(manipüle nesne × yön)", valid_manipulated))
            print(format_table(reference, "(referans nesne × yön)", valid_reference))
    print("\n=== Held-out sızıntısı ===")
    print("   yok" if not rep.info.get("heldout_leak") else f"   {rep.info['heldout_leak']}")
    for w in rep.warnings:
        print(f"⚠️  {w}")
    for e in rep.errors:
        print(f"❌ {e}")
    print("\n" + ("✅ Doğrulama başarılı" if not rep.errors else f"❌ {len(rep.errors)} hata"))


def _report_to_json(root: Path, rep: Report) -> str:
    def cells(counter):
        return {f"{obj}|{rel}": count for (obj, rel), count in counter.items()}

    out = {
        "root": str(root), "errors": rep.errors, "warnings": rep.warnings,
        **{k: v for k, v in rep.info.items() if k not in ("coverage", "valid_cells")},
        "coverage": {
            source: {"manipulated_x_relation": cells(manipulated),
                     "reference_x_relation": cells(reference), "episodes": n}
            for source, (manipulated, reference, n) in rep.info.get("coverage", {}).items()
        },
    }
    return json.dumps(out, indent=2, ensure_ascii=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    ap.add_argument("--video-check", choices=["sample", "all", "none"], default="sample")
    ap.add_argument("--video-samples", type=int, default=20)
    ap.add_argument("--allow-heldout", action="store_true", help="held-out sızıntısını hata değil uyarı say")
    ap.add_argument("--json", default=None, help="raporu JSON olarak da yaz")
    args = ap.parse_args(argv)
    root = Path(args.root).expanduser()

    rep = validate(root, args.repo_id, args.video_check, args.video_samples, args.allow_heldout)
    _print_report(root, rep)
    if args.json:
        Path(args.json).write_text(_report_to_json(root, rep), encoding="utf-8")
    return 0 if not rep.errors else 1


if __name__ == "__main__":
    sys.exit(main())
