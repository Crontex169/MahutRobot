"""mahut-eval eğitilmiş (LeRobot) politikayla uçtan uca: küçük, rastgele ağırlıklı ACT checkpoint'i."""

import json

import imageio
import numpy as np
import pytest
import torch

from mahut_kol import evaluation as ev
from mahut_kol.commands import Command, load_heldout_levels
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
        assert summary[f"{group}_stages"]["success"] == "0/1 (%0, aralık %0-79)"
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


def predictions_in(policy, steps):
    """`steps` adımda modelin kaç kez çalıştığı."""
    calls = []
    policy.policy.model.register_forward_hook(lambda *_: calls.append(1))
    policy.reset(None, "", Command("red_cube", "blue_cylinder", "RIGHT"))
    images = {cam: torch.zeros(1, 224, 224, 3, dtype=torch.uint8) for cam in IMAGE_KEYS.values()}
    for _ in range(steps):
        assert policy.predict(images, torch.zeros(1, ACTION_DIM)).shape == (1, ACTION_DIM)
    return len(calls)


def test_model_can_look_more_often_than_it_was_trained_to(tmp_path):
    save_tiny_act(tmp_path)  # 4 adımlık plan, varsayılan olarak tamamı uygulanır
    assert predictions_in(ev.LeRobotPolicy(str(tmp_path), "cpu", {}), 8) == 2
    assert predictions_in(ev.LeRobotPolicy(str(tmp_path), "cpu", {}, n_action_steps=2), 8) == 4
    assert predictions_in(ev.LeRobotPolicy(str(tmp_path), "cpu", {}, temporal_ensemble=0.01), 8) == 8


def test_plan_shorter_than_the_requested_steps_is_rejected(tmp_path):
    save_tiny_act(tmp_path)
    with pytest.raises(ValueError, match="en çok 4"):
        ev.LeRobotPolicy(str(tmp_path), "cpu", {}, n_action_steps=5)


def test_success_rate_shows_how_uncertain_it_is():
    """Wilson aralığı (%95); 3/8 ile 1/8 arasında fark var denemez."""
    assert ev.rate([True] * 3 + [False] * 5) == "3/8 (%38, aralık %14-69)"
    assert ev.rate([True] * 8) == "8/8 (%100, aralık %68-100)"
    assert ev.rate([]) == "0/0"


def test_scripted_oracle_passes_every_stage_and_saves_no_video(tmp_path):
    out = tmp_path / "rapor.json"
    ev.main(["--policy", "scripted", "--episodes", "2", "--heldout-episodes", "0", "--language-scenes", "0",
             "--out", str(out)])
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report["summary"]["train_stages"].values()) == {"2/2 (%100, aralık %34-100)"}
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
    assert report["summary"]["replay_success"] == "2/2 (%100, aralık %34-100)"


def test_replay_refuses_episodes_recorded_on_the_real_arm(tmp_path):
    """Gerçek kolda masayı insan kurar; tohumdan aynı sahne çıkmaz."""
    row = {"seed": 7, "source": "real", "command": Command("red_cube", "blue_cylinder", "RIGHT").to_dict()}
    (tmp_path / SIDECAR_NAME).write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="gerçek kol"):
        ev.recorded_scenes(tmp_path)


def test_heldout_episodes_are_shared_between_the_levels():
    levels = load_heldout_levels()
    level_of = {c.key: level for level, commands in levels.items() for c in commands}
    chosen = ev.heldout_commands(12, seed=0)
    assert [level_of[c.key] for c in chosen] == ["H1", "H2", "H3"] * 4
    assert len({c.key for c in chosen}) == 12
    assert len({c.relation for c in chosen}) >= 4  # listeler yöne göre sıralı, baştan alınsa tek yön gelirdi
    assert len(ev.heldout_commands(300, seed=0)) == 300  # kademedeki komut bitince baştan sürer


def test_moving_another_object_is_reported_as_wrong_object():
    moved = {"red_cube": 0.001, "blue_cube": 0.08}
    assert ev.explain_failure("grasp_failed", moved, "red_cube") == "wrong_object"
    assert ev.explain_failure("not_reached", moved, "red_cube") == "wrong_object"
    assert ev.explain_failure("grasp_failed", {"red_cube": 0.03, "blue_cube": 0.01}, "red_cube") == "grasp_failed"
    assert ev.explain_failure("not_reached", {"red_cube": 0.0, "blue_cube": 0.001}, "red_cube") == "not_reached"
    assert ev.explain_failure("placement_miss", moved, "red_cube") == "placement_miss"
    assert ev.explain_failure("success", moved, "red_cube") == "success"
