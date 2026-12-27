#!/usr/bin/env python3
"""
Açık çevrim (ezber) kontrolü: checkpoint, eğitim verisinin kareleri üzerinde, eylem parçası
(chunk) tahminini gerçek eylemlerle karşılaştırır. Ezber testinde veri/normalizasyon/eylem
eşlemesi hatasını simülasyon çalıştırmadan gösterir.

Girdiler eğitimdekiyle birebir: veri kümesinden gelen kareler (video_backend=pyav) ->
checkpoint'in ön işlemcisi -> politika -> son işlemci. Ölçüt: ilk `--horizon` adımda eklem
başına ortalama mutlak hata (rad) ve "sıfır eylem / ortalama eylem" tabanıyla karşılaştırma.

    python scripts/task/open_loop_check.py --checkpoint ~/vla_runs/act_ezber_01/checkpoints/last/pretrained_model \
        --root ~/vla_data/mahut_smoke_v1_act --episodes 0-9
(ACT checkpoint'i için türev veri kümesi, SmolVLA için ham veri kümesi kullanılır.)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo-id", default="local/ds")
    ap.add_argument("--episodes", default="0-9")
    ap.add_argument("--stride", type=int, default=25, help="her bölümde kaç karede bir örnekle")
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    return ap.parse_args(argv)


def load_predictor(checkpoint: str, device: str):
    """Veri kümesi karesi -> (T, eylem boyutu) eylem parçası tahmini."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(checkpoint, config=cfg).to(device).eval()
    preprocess, postprocess = make_pre_post_processors(
        cfg, pretrained_path=checkpoint, preprocessor_overrides={"device_processor": {"device": device}})

    def predict(item: dict) -> np.ndarray:
        batch = {k: v.unsqueeze(0) for k, v in item.items()
                 if k.startswith("observation.") and isinstance(v, torch.Tensor)}
        batch["task"] = [item["task"]]
        policy.reset()
        with torch.inference_mode():
            chunk = policy.predict_action_chunk(preprocess(batch))  # (1, T, D) normalize edilmiş çıktı
            return postprocess(chunk)[0].float().cpu().numpy()

    return predict


def main(argv=None):
    args = parse_args(argv)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    first, _, last = args.episodes.partition("-")
    episodes = list(range(int(first), int(last or first) + 1))
    dataset = LeRobotDataset(args.repo_id, root=Path(args.root).expanduser(), episodes=episodes, video_backend="pyav")
    checkpoint = os.path.realpath(os.path.expanduser(args.checkpoint))
    predict = load_predictor(checkpoint, args.device)

    episode_index = np.asarray(dataset.hf_dataset["episode_index"])
    all_actions = np.asarray(dataset.hf_dataset["action"])
    mean_action = all_actions.mean(0)
    # Örnek başına, eklem başına ortalama mutlak hata: model, "sıfır eylem" ve "ortalama eylem" tabanı
    model_errors, zero_errors, mean_errors = [], [], []
    for episode in episodes:
        frames = np.flatnonzero(episode_index == episode)
        for i in frames[:: args.stride]:
            if i + args.horizon > frames[-1]:
                continue
            predicted = predict(dataset[int(i)])[: args.horizon]
            actual = all_actions[i: i + args.horizon]
            model_errors.append(np.abs(predicted[:, : actual.shape[-1]] - actual).mean(0))
            zero_errors.append(np.abs(actual).mean(0))
            mean_errors.append(np.abs(actual - mean_action).mean(0))
    model_mae, zero_mae, mean_mae = (np.mean(x, axis=0) for x in (model_errors, zero_errors, mean_errors))
    report = {
        "checkpoint": checkpoint, "samples": len(model_errors), "horizon": args.horizon,
        "mae_per_joint": model_mae.round(4).tolist(), "mae_mean": round(float(model_mae.mean()), 4),
        "baseline_mean_action_mae": round(float(mean_mae.mean()), 4),
        "baseline_zero_mae": round(float(zero_mae.mean()), 4),
        "ratio_model_to_mean_baseline": round(float(model_mae.mean() / mean_mae.mean()), 3),
    }
    print(json.dumps(report, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
