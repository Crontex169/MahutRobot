"""Ortam, politika ve kayıt şeması başka bir kolla (6 kol eklemi, farklı ölçüler) kod değişmeden çalışmalı."""

import json
import os
import subprocess
import sys

from synthetic_arm import write_arm

LINKS = (0.12, 0.10, 0.10, 0.05)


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


if __name__ == "__main__":
    run_task()
