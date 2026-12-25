#!/usr/bin/env python3
"""
ACT (dilsiz kıyas) için TÜREV veri kümesi: kaynak veri kümesine hiç dokunmadan,
`command.slots` (5 slot) -> `observation.environment_state` (17 boyutlu one-hot) ekler.

Neden türev veri kümesi (eğitim sarmalayıcısı / lerobot yaması yerine):
  * lerobot 0.4.4 `dataset_to_policy_features` yalnızca `observation.environment_state` anahtarını
    ENV girdisi sayar; ACT bunu dışarıdan hazır bir sütun olarak bekler.
  * lerobot-train'i sarmalamak `make_dataset`/`LeRobotDataset.__getitem__` üzerinde monkeypatch
    gerektirirdi (lerobot sürümüne kırılgan). Türev küme ise standart `lerobot-train` ile
    değişiklik OLMADAN eğitilir; sürümlü ad kaynağın hangi anında türetildiğini belgeler.
  * Maliyet: yalnızca veri parquet dosyaları (6+6+5+17 sayı/kare) yeniden yazılır; yalnızca videos/
    sabit bağlantıyla (aynı disk) paylaşılır, değilse kopyalanır; meta ve sidecar dosyaları KOPYALANIR.
    Kaynak asla değiştirilmez.

Hedef kök zaten varsa HATA verir (üzerine yazmaz, silmez).

Örnek:
    mahut-act-dataset \
        --src ~/vla_data/mahut_smoke_v1 --dst ~/vla_data/mahut_smoke_v1_act
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from mahut_kol.commands.onehot import ENV_STATE_KEY, ONEHOT_DIM, slots_to_onehot
from mahut_kol.commands.schema import COLORS, SHAPES, SLOT_NAMES
from mahut_kol.envs.multi_shape_task import RELATIONS
from mahut_kol.recording.writer import SLOTS_KEY

QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}


def _link_or_copy(src: Path, dst: Path, allow_link: bool) -> str:
    """Yalnızca değişmeyen büyük video dosyaları sabit bağlanır (`allow_link`); meta ve sidecar'lar
    KOPYALANIR ki kaynak ile türev aynı inode'u paylaşıp birbirini etkilemesin."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if allow_link:
        try:
            os.link(src, dst)
            return "link"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def _env_stats(values: np.ndarray) -> dict:
    stats = {
        "min": values.min(0).tolist(), "max": values.max(0).tolist(), "mean": values.mean(0).tolist(),
        "std": values.std(0).tolist(), "count": [int(values.shape[0])],
    }
    for name, q in QUANTILES.items():
        stats[name] = np.quantile(values, q, axis=0).tolist()
    return stats


def _read_source_info(src: Path, dst: Path) -> dict:
    """Kaynak ve hedefi denetler, kaynağın info.json içeriğini döner."""
    if not (src / "meta" / "info.json").exists():
        raise FileNotFoundError(f"{src} bir LeRobot veri kümesi değil (meta/info.json yok)")
    if dst.exists():
        raise FileExistsError(f"{dst} zaten var; üzerine yazılmaz. Yeni bir ad verin (ör. ..._act_v2).")
    info = json.loads((src / "meta" / "info.json").read_text())
    if SLOTS_KEY not in info["features"]:
        raise ValueError(f"{SLOTS_KEY} özelliği yok")
    if ENV_STATE_KEY in info["features"]:
        raise ValueError(f"{ENV_STATE_KEY} kaynakta zaten var")
    return info


def _transfer_unchanged_files(src: Path, dst: Path) -> Counter:
    """Yeniden yazılmayan dosyaları taşır; {"link": n, "copy": n} döner."""
    rewritten = (Path("meta/info.json"), Path("meta/stats.json"))
    counts: Counter = Counter()
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if path.is_dir() or rel.parts[0] in ("data", "images") or rel in rewritten:
            continue
        counts[_link_or_copy(path, dst / rel, allow_link=rel.parts[0] == "videos")] += 1
    return counts


def _with_env_state(table: pa.Table, onehot: np.ndarray) -> pa.Table:
    """Tabloya one-hot sütununu ve HF datasets özellik şemasındaki karşılığını ekler."""
    column = pa.FixedSizeListArray.from_arrays(pa.array(onehot.reshape(-1), type=pa.float32()), ONEHOT_DIM)
    table = table.append_column(pa.field(ENV_STATE_KEY, column.type), column)
    metadata = dict(table.schema.metadata or {})
    if b"huggingface" not in metadata:
        return table
    hf_schema = json.loads(metadata[b"huggingface"])
    hf_schema["info"]["features"][ENV_STATE_KEY] = {
        "feature": {"dtype": "float32", "_type": "Value"}, "length": ONEHOT_DIM, "_type": "List"}
    metadata[b"huggingface"] = json.dumps(hf_schema).encode()
    return table.replace_schema_metadata(metadata)


def _write_data_files(src: Path, dst: Path) -> np.ndarray:
    """Veri parquet'lerini one-hot sütunuyla yazar; tüm karelerin one-hot dizisini döner."""
    all_onehot = []
    for path in sorted((src / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        onehot = slots_to_onehot(np.asarray(table.column(SLOTS_KEY).to_pylist(), dtype=np.int64))
        all_onehot.append(onehot)
        out = dst / path.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(_with_env_state(table, onehot), out)
    return np.concatenate(all_onehot)


def _onehot_names() -> list:
    """slots_to_onehot blok sırasıyla aynı düzende sütun adları."""
    slot_values = (COLORS, SHAPES, COLORS, SHAPES, RELATIONS)
    return [f"{slot}_{value}" for slot, values in zip(SLOT_NAMES, slot_values) for value in values]


def build(src: Path, dst: Path) -> dict:
    src, dst = src.expanduser().resolve(), dst.expanduser()
    info = _read_source_info(src, dst)
    dst.mkdir(parents=True)
    counts = _transfer_unchanged_files(src, dst)
    onehot = _write_data_files(src, dst)

    (dst / "meta").mkdir(exist_ok=True)
    info["features"][ENV_STATE_KEY] = {"dtype": "float32", "shape": [ONEHOT_DIM], "names": _onehot_names()}
    (dst / "meta" / "info.json").write_text(json.dumps(info, indent=4))
    stats = json.loads((src / "meta" / "stats.json").read_text())
    stats[ENV_STATE_KEY] = _env_stats(onehot)
    (dst / "meta" / "stats.json").write_text(json.dumps(stats, indent=4))
    (dst / "DERIVED_FROM.json").write_text(json.dumps(
        {"source": str(src), "added": ENV_STATE_KEY, "from": SLOTS_KEY, "frames": len(onehot)}, indent=2))
    return {"dst": str(dst), "frames": len(onehot), "linked": counts["link"], "copied": counts["copy"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    args = ap.parse_args(argv)
    print(build(Path(args.src), Path(args.dst)))


if __name__ == "__main__":
    main()
