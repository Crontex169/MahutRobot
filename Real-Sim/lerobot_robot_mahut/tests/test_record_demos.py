"""mahut-record-real testleri: sürücü, gerçek firmware kodu, kumanda arayüzü ve veri yazıcı birlikte; kart, kameralar
ve kumanda sahtedir. Sahne test_run_policy.py'deki gibi kurulur."""

import json

import numpy as np
import pytest
from fake_board import JOINTS, SimulatedArm, angles

pytest.importorskip("mani_skill")

from mahut_kol.recording import read_sidecar, record_teleop, validate  # noqa: E402
from mahut_kol.robots.kinematics import finger_min_z  # noqa: E402
from mahut_kol.teleop.action_source import ActionSource, ScriptedActionSource  # noqa: E402

from lerobot_robot_mahut import mahut_kol as driver, record_demos  # noqa: E402

COMMAND = "kırmızı küpü mavi silindirin sağına koy"
START = list(driver.START_POSE.values())


@pytest.fixture
def record(board, cameras, calibrated, monkeypatch, tmp_path):
    """`mahut-record-real`i verilen kumandayla çalıştırır; `answers`: bölüm sonundaki "kaydet?" sorusunun cevapları."""

    def run(actions, *args, answers=("",), commands=(COMMAND, COMMAND)):
        answers, commands = list(answers), list(commands)

        def type_answer(prompt=""):
            return answers.pop(0) if "kaydet" in prompt else commands.pop(0) if "komut" in prompt else ""

        monkeypatch.setattr(record_demos, "make_action_source", lambda args: actions)
        monkeypatch.setattr("builtins.input", type_answer)
        record_demos.main(["--id", "kol", "--top", "0", "--wrist", "1", "--root", str(tmp_path / "ds"), "--no-display",
                           "--command-source", "text", "--num-episodes", "1", *args])
        return read_sidecar(tmp_path / "ds" / "mahut_episodes.jsonl")

    return run


def test_saved_demo_is_a_valid_dataset_in_the_simulation_schema(record, tmp_path):
    path = [[a + 0.01 * i for a in START] for i in range(8)]
    (row,) = record(ScriptedActionSource(path), "--max-steps", "8")
    assert (row["source"], row["num_frames"], row["success"]) == ("real", 8, True)
    assert row["command"]["manipulated_object"] == "red_cube" and row["command_input"] == COMMAND
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    data = LeRobotDataset("local/x", root=tmp_path / "ds", video_backend="pyav")
    actions = np.array([data[i]["action"].numpy() for i in range(8)])
    states = np.array([data[i]["observation.state"].numpy() for i in range(8)])
    np.testing.assert_allclose(actions, path, atol=1e-5)
    np.testing.assert_allclose(states[0], START, atol=3e-3)
    np.testing.assert_allclose(states[1:], actions[:-1], atol=3e-3)  # kare, eylemden ÖNCEKİ ölçümü taşır
    top, wrist = (data[0][f"observation.images.{name}"].numpy() for name in ("top", "wrist"))
    assert top[0].mean() > 0.9 > 0.1 > top[2].mean() and wrist[2].mean() > 0.9 > 0.1 > wrist[0].mean()
    assert validate.validate(tmp_path / "ds", "local/x", "all", 0, allow_heldout=False).errors == []


def test_operator_decides_what_is_kept(record):
    class Endless(ActionSource):
        def act(self, qpos):
            return self.target.copy()

    rows = record(Endless(), "--max-steps", "4", answers=["r", ""])
    assert len(rows) == 1 and rows[0]["num_frames"] == 4
    assert len(record(Endless(), "--max-steps", "4", answers=["q"])) == 1  # çıkınca bölüm eklenmez


def test_arm_does_not_follow_the_operator_below_the_table(record, board):
    poses = np.random.default_rng(0).uniform(list(driver.LOWER.values()), list(driver.UPPER.values()), (200, len(JOINTS)))
    reach_down = next(pose for pose in poses if finger_min_z(driver.ARM, pose[:-1]) < -0.02)
    (row,) = record(ScriptedActionSource([START, reach_down, reach_down]), "--max-steps", "3")
    assert angles(board) == pytest.approx(START, abs=2e-3) and row["num_frames"] == 3


def test_heldout_command_is_not_recorded(record, capsys):
    (row,) = record(ScriptedActionSource([START]), "--max-steps", "2",
                    commands=["yeşil silindiri kırmızı küpün sağına koy", COMMAND])
    assert row["command_input"] == COMMAND
    assert "held-out" in capsys.readouterr().out


def test_demo_on_the_simulated_arm_ends_by_itself(record, monkeypatch, tmp_path):
    from mahut_kol.commands import Command
    from mahut_kol.envs.scripted_policy import MultiShapeScriptedPolicy
    from mahut_kol.recording.session import make_env

    env = make_env(obs_mode="state_dict")
    env.reset(seed=3, options=Command("red_cube", "blue_cylinder", "RIGHT").to_reset_options(2))
    task = env.unwrapped
    arm = SimulatedArm(env)
    monkeypatch.setattr(driver.serial, "Serial", lambda *a, **k: arm)
    monkeypatch.setattr(driver.time, "sleep", lambda s: arm.hold(round(s * 20)) if s >= 0.5 else None)

    class Operator(ActionSource):
        def reset(self, qpos):
            self.plan = MultiShapeScriptedPolicy(task)
            self.plan.reset(qpos)

        def act(self, qpos):
            np.testing.assert_allclose(qpos, task.agent.robot.get_qpos()[0].numpy(), atol=2e-3)
            return self.plan.act(qpos)

    operator = Operator()
    (row,) = record(operator)
    assert bool(task.evaluate()["success"])
    assert operator.plan.phase_end("release") < row["num_frames"] < len(operator.plan)
    assert json.loads((tmp_path / "ds/meta/info.json").read_text())["total_frames"] == row["num_frames"]


def test_mahut_record_and_mahut_record_real_share_the_operator_options():
    real = vars(record_demos.parse_args(["--top", "0", "--wrist", "1", "--device", "psmove"]))
    sim = vars(record_teleop.parse_args(["--device", "psmove"]))
    shared = {"device", "command_source", "root", "num_episodes", "max_steps", "control_frame", "phone_port"}
    assert shared <= set(real) & set(sim)
    assert real["root"] != sim["root"]  # gerçek ve simülasyon verisi ayrı kümelerde başlar
