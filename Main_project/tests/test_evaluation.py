"""mahut-eval eğitilmiş (LeRobot) politikayla uçtan uca: küçük, rastgele ağırlıklı ACT checkpoint'i."""

import json

import numpy as np
import torch

from mahut_kol import evaluation as ev
from mahut_kol.commands.onehot import ENV_STATE_KEY, ONEHOT_DIM
from mahut_kol.recording import IMAGE_KEYS
from mahut_kol.robots.mahut_robot import ACTION_DIM


def save_tiny_act(path):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    inputs = {k: PolicyFeature(FeatureType.VISUAL, (3, 224, 224)) for k in IMAGE_KEYS}
    inputs["observation.state"] = PolicyFeature(FeatureType.STATE, (ACTION_DIM,))
    inputs[ENV_STATE_KEY] = PolicyFeature(FeatureType.ENV, (ONEHOT_DIM,))
    action = PolicyFeature(FeatureType.ACTION, (ACTION_DIM,))
    cfg = ACTConfig(
        input_features=inputs, output_features={"action": action}, device="cpu", push_to_hub=False,
        pretrained_backbone_weights=None, chunk_size=4, n_action_steps=4,
        dim_model=32, n_heads=2, dim_feedforward=32, n_encoder_layers=1, latent_dim=8, n_vae_encoder_layers=1,
    )
    stats = {k: {"mean": torch.zeros(f.shape if f.type is not FeatureType.VISUAL else (3, 1, 1)),
                 "std": torch.ones(f.shape if f.type is not FeatureType.VISUAL else (3, 1, 1))}
             for k, f in {**inputs, "action": action}.items()}
    ACTPolicy(cfg).save_pretrained(path)
    for processor in make_pre_post_processors(cfg, dataset_stats=stats):
        processor.save_pretrained(path)


def test_trained_policy_runs_and_reports_action_range(tmp_path):
    ckpt, out = tmp_path / "000001" / "pretrained_model", tmp_path / "rapor.json"
    save_tiny_act(ckpt)
    ev.main(["--checkpoint", str(ckpt), "--device", "cpu", "--episodes", "1", "--heldout-episodes", "1",
             "--language-scenes", "1", "--variants", "1", "--max-steps", "6", "--out", str(out)])
    summary = json.loads(out.read_text(encoding="utf-8"))["summary"]
    stats = summary["policy_stats"]
    assert summary["policy"] == "000001"
    assert stats["act_calls"] == 4 * 6 and stats["nonfinite_actions"] == 0  # eğitim + held-out + dil sahnesinde 2 komut
    lo, hi = np.array(stats["action_min"]), np.array(stats["action_max"])
    assert lo.shape == hi.shape == (ACTION_DIM,)
    assert np.isfinite(lo).all() and (lo <= hi).all()
