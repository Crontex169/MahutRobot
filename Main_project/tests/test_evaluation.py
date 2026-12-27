"""mahut-eval eğitilmiş (LeRobot) politikayla uçtan uca: küçük, rastgele ağırlıklı ACT checkpoint'i."""

import json

import imageio
import numpy as np
import pytest
import torch

from mahut_kol import evaluation as ev
from mahut_kol.commands import Command
from mahut_kol.commands.onehot import ENV_STATE_KEY, ONEHOT_DIM
from mahut_kol.recording import IMAGE_KEYS, SIDECAR_NAME
from mahut_kol.recording.session import EVAL_SEED_BASE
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
             "--language-scenes", "1", "--variants", "1", "--max-steps", "6", "--varied-look", "--out", str(out)])
    report = json.loads(out.read_text(encoding="utf-8"))
    summary = report["summary"]
    # 6 adımda görev bitmez: neden ve başarısız bölümlerin videosu raporda (rastgele ağırlıklar nesneye çarpabilir)
    for group in ("train", "heldout"):
        (result,) = report["results"][group]
        assert result["outcome"] in ("not_reached", "wrong_object", "grasp_failed")
        assert summary[f"{group}_failures"] == {result["outcome"]: 1}
        assert summary[f"{group}_stages"]["success"] == "0/1 (%0)"
    scenes = report["results"]["train"] + report["results"]["heldout"] + report["results"]["language"]
    assert all(scene["seed"] >= EVAL_SEED_BASE for scene in scenes)  # kayıt sahneleriyle çakışmaz
    videos = [r["video"] for r in report["results"]["train"] + report["results"]["heldout"]]
    videos += [r["video"] for scene in report["results"]["language"] for r in scene["runs"]]
    assert len(set(videos)) == 4
    floors = []
    for video in videos:
        frames = imageio.mimread(video, memtest=False)
        assert len(frames) == 6 and frames[0].shape == (224, 448, 3)  # top | wrist
        floors.append(frames[0][:8, :8].mean(axis=(0, 1)))
    # --varied-look: sahneler başka görünümde, aynı sahnenin dil çeşitleri aynı görünümde
    assert summary["look"] == "varied"
    assert np.abs(floors[0] - floors[1]).max() > 8 and np.abs(floors[2] - floors[3]).max() < 4
    stats = summary["policy_stats"]
    assert summary["policy"] == "000001"
    assert stats["act_calls"] == 4 * 6 and stats["nonfinite_actions"] == 0  # eğitim + held-out + dil sahnesinde 2 komut
    lo, hi = np.array(stats["action_min"]), np.array(stats["action_max"])
    assert lo.shape == hi.shape == (ACTION_DIM,)
    assert np.isfinite(lo).all() and (lo <= hi).all()


def test_checkpoint_of_another_arm_is_rejected(tmp_path, monkeypatch):
    save_tiny_act(tmp_path)
    monkeypatch.setattr(ev, "ACTION_DIM", ACTION_DIM + 1)
    with pytest.raises(ValueError, match=f"{ACTION_DIM} eylemli"):
        ev.LeRobotPolicy(str(tmp_path), "cpu", {})


def test_scripted_oracle_passes_every_stage_and_saves_no_video(tmp_path):
    out = tmp_path / "rapor.json"
    ev.main(["--policy", "scripted", "--episodes", "2", "--heldout-episodes", "0", "--language-scenes", "0",
             "--out", str(out)])
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report["summary"]["train_stages"].values()) == {"2/2 (%100)"}
    assert report["summary"]["train_failures"] == {}
    assert report["summary"]["look"] == "standard"
    for result in report["results"]["train"]:
        assert result["steps"] > result["success_step"]  # başarı geri çekilmeden sonra ölçülür
        assert result["video"] is None
    assert [p.name for p in tmp_path.iterdir()] == ["rapor.json"]


def test_replay_plays_only_the_recorded_scenes(tmp_path):
    """Model kendi gördüğü sahneleri bile yapamıyorsa sorun genellemede değil, öğrenmededir."""
    recorded = [{"seed": 7, "look_seed": 7, "command": Command("red_cube", "blue_cylinder", "RIGHT").to_dict()},
                {"seed": 8, "look_seed": None, "command": Command("blue_cube", "red_cube", "TOP").to_dict()},
                {"seed": 9, "look_seed": 9, "command": Command("green_cube", "red_cube", "LEFT").to_dict()}]
    (tmp_path / SIDECAR_NAME).write_text("".join(json.dumps(row) + "\n" for row in recorded))
    out = tmp_path / "rapor.json"
    ev.main(["--policy", "scripted", "--replay", str(tmp_path), "--episodes", "2", "--out", str(out)])
    report = json.loads(out.read_text(encoding="utf-8"))
    assert list(report["results"]) == ["replay"]
    assert [(r["seed"], r["look_seed"]) for r in report["results"]["replay"]] == [(7, 7), (8, None)]
    assert report["summary"]["replay_success"] == "2/2 (%100)"


def test_moving_another_object_is_reported_as_wrong_object():
    moved = {"red_cube": 0.001, "blue_cube": 0.08}
    assert ev.explain_failure("grasp_failed", moved, "red_cube") == "wrong_object"
    assert ev.explain_failure("not_reached", moved, "red_cube") == "wrong_object"
    assert ev.explain_failure("grasp_failed", {"red_cube": 0.03, "blue_cube": 0.01}, "red_cube") == "grasp_failed"
    assert ev.explain_failure("not_reached", {"red_cube": 0.0, "blue_cube": 0.001}, "red_cube") == "not_reached"
    assert ev.explain_failure("placement_miss", moved, "red_cube") == "placement_miss"
    assert ev.explain_failure("success", moved, "red_cube") == "success"
