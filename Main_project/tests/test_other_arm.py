"""Ortam, politika ve kayıt şeması başka bir kolla (6 kol eklemi, farklı ölçüler) kod değişmeden çalışmalı."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from synthetic_arm import write_arm

from mahut_kol.robots.kinematics import GRASP_TILTS_DEG, REST_TILT_DEG, MahutKinematics, finger_min_z, solve_grasp_ik

LINKS = (0.12, 0.10, 0.10, 0.05)
SCRIPTS = Path(__file__).parents[1] / "scripts/arm"


def run_task():
    """MAHUT_URDF'teki kolla bir al-bırak; kol import sırasında seçildiğinden ayrı süreçte çalışır."""
    import torch

    from mahut_kol.commands import Command
    from mahut_kol.envs.scripted_policy import MultiShapeScriptedPolicy
    from mahut_kol.recording.session import make_env
    from mahut_kol.recording.writer import vla_features

    env = make_env(600, obs_mode="state_dict")
    env.reset(seed=1, options=Command("red_cube", "green_cylinder", "RIGHT").to_reset_options(2))
    robot = env.unwrapped.agent.robot
    policy = MultiShapeScriptedPolicy(env.unwrapped)
    policy.reset(robot.get_qpos()[0].numpy())
    success = False
    for _ in range(len(policy)):
        info = env.step(torch.as_tensor(policy.act(robot.get_qpos()[0].numpy())))[-1]
        success = success or bool(info["success"])
    print(json.dumps(dict(plan_error=policy.plan_error, success=success, action=vla_features()["action"])))


def test_six_joint_arm_completes_the_task(tmp_path):
    env = {**os.environ, "MAHUT_URDF": write_arm(tmp_path / "arm.urdf", links=LINKS)}
    out = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    result = json.loads(out.stdout.splitlines()[-1])
    names = [f"joint{i}" for i in range(len(LINKS) + 2)] + ["gripper"]
    assert result["action"] == {"dtype": "float32", "shape": [len(names)], "names": names}
    assert result["plan_error"] is None and result["success"]


def test_nearest_rest_pose_is_suggested_for_an_arm_that_cannot_reach_it(tmp_path):
    urdf = write_arm(tmp_path / "arm.urdf", links=(0.07, 0.06, 0.03))
    out = subprocess.run([sys.executable, SCRIPTS / "check_arm.py"], env={**os.environ, "MAHUT_URDF": urdf},
                         capture_output=True, text=True)
    assert out.returncode == 1
    x, y, z = map(float, re.search(r"REST_TCP_POS = \((.+), (.+), (.+)\)", out.stderr).groups())
    K = MahutKinematics(urdf)
    q, ok, _ = K.ik_multi_start((x, y, z), tilt=np.radians(REST_TILT_DEG))
    assert ok and finger_min_z(K, q) > 0.0


def suggest_workspace(urdf):
    script = SCRIPTS / "compute_workspace.py"
    out = subprocess.run([sys.executable, script, "--suggest"], env={**os.environ, "MAHUT_URDF": urdf},
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout


def test_workspace_is_suggested_for_an_arm_that_does_not_reach_todays(tmp_path):
    """Önerilen dikdörtgenin içi, sınırları dahil, üç yükseklikte de erişilebilir olmalı."""
    urdf = write_arm(tmp_path / "arm.urdf", links=(0.16, 0.15, 0.09))
    out = suggest_workspace(urdf)
    x_min, x_max, y_min, y_max = (float(re.search(rf"WORKSPACE_{name} = (-?[0-9.]+)", out)[1])
                                  for name in ("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"))
    assert (x_max - x_min) * (y_max - y_min) > 0.01  # 10 x 10 cm'den büyük
    assert y_min == -y_max  # kol simetrik
    K = MahutKinematics(urdf)
    rng = np.random.default_rng(0)
    points = [(x_min, y_min), (x_min, y_max), (x_max, y_min), (x_max, y_max),
              *rng.uniform((x_min, y_min), (x_max, y_max), (12, 2))]
    for x, y in points:
        for height in (0.017, 0.045, 0.072):
            assert any(solve_grasp_ik(np.array([x, y, height]), np.radians(tilt), K=K)[1] for tilt in GRASP_TILTS_DEG)


def test_fingers_too_long_for_the_table_are_named_as_the_reason(tmp_path):
    out = suggest_workspace(write_arm(tmp_path / "arm.urdf", links=(0.16, 0.15, 0.09), finger_length=0.06))
    assert "WORKSPACE_X_MIN" not in out
    assert re.search(r"parmak uçları kavrama noktasının en az \d+ mm altında", out)


if __name__ == "__main__":
    run_task()
