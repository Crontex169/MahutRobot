"""Fiziksel kavrama benchmark'ı: eğim × yarıçap × şekil; nesne masada, kıskaç kapanır, 6 cm kaldırılır.
Hücre: T = 3 şeklin hepsi tutuldu, sayı = tutulan şekil sayısı, i = IK yok (parmak masaya giriyor ya da erişim yok).
"""
from functools import lru_cache

import gymnasium as gym
import numpy as np
import torch

import mahut_kol.envs  # noqa: F401
from mahut_kol.envs.multi_shape_task import ENV_ID, TABLETOP_HALF_HEIGHT, arm_heading
from mahut_kol.envs.scripted_policy import GRASP_DZ
from mahut_kol.robots.kinematics import DEFAULT_IK_SEEDS, solve_grasp_ik
from mahut_kol.robots.mahut_robot import GRIPPER_CLOSED

SEEDS = DEFAULT_IK_SEEDS[::8]

TILTS = range(0, 61, 10)
RS = np.round(np.arange(0.08, 0.321, 0.04), 2)
SHAPES = ("cube", "cylinder", "triangular_prism")


def setpose(obj, xyz, yaw):
    p = torch.tensor([xyz], dtype=torch.float32)
    q = torch.tensor([[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]], dtype=torch.float32)
    obj.set_pose(type(obj.pose).create_from_pq(p=p, q=q))


@lru_cache(None)
def plan(x, y, tilt_deg, roll):
    G = np.array([x, y, TABLETOP_HALF_HEIGHT + GRASP_DZ])
    for dz in np.arange(0.0, 0.0101, 0.002):  # scripted gibi: parmak masaya değiyorsa kavrama noktasını yükselt
        q, ok = solve_grasp_ik(G + [0, 0, dz], np.radians(tilt_deg), roll=roll, seeds=SEEDS)
        if ok:
            G = G + [0, 0, dz]
            break
    q_up, ok2 = solve_grasp_ik(G + [0, 0, 0.06], np.radians(tilt_deg), q_init=q, roll=roll, seeds=SEEDS)
    return (q, q_up) if ok and ok2 else (None, None)


def trial(env, shape, x, y, tilt_deg, roll):
    u = env.unwrapped
    env.reset(seed=0, options=dict(manipulated_object=f"red_{shape}", reference_object="blue_cube",
                                   relation="FRONT", num_distractors=0))
    obj = u.manipulation_objects[f"red_{shape}"]
    setpose(u.manipulation_objects["blue_cube"], (-0.05, 0.35, TABLETOP_HALF_HEIGHT), 0.0)
    q, q_up = plan(x, y, tilt_deg, roll)
    if q is None:
        return None
    setpose(obj, (x, y, TABLETOP_HALF_HEIGHT), arm_heading(x, y) + roll)
    u.agent.robot.set_qpos(torch.tensor([list(q) + [0.0, 0.0]], dtype=torch.float32))
    for _ in range(5):
        env.step(torch.as_tensor(np.r_[q, 0.0], dtype=torch.float32))
    for _ in range(15):
        env.step(torch.as_tensor(np.r_[q, GRIPPER_CLOSED], dtype=torch.float32))
    z0 = obj.pose.p[0, 2].item()
    for s in np.linspace(0, 1, 20):
        env.step(torch.as_tensor(np.r_[(1 - s) * q + s * q_up, GRIPPER_CLOSED], dtype=torch.float32))
    for _ in range(10):
        env.step(torch.as_tensor(np.r_[q_up, GRIPPER_CLOSED], dtype=torch.float32))
    return (obj.pose.p[0, 2].item() - z0) > 0.05 and bool(u.agent.is_grasping(obj)[0])


def main():
    env = gym.make(ENV_ID, obs_mode="state_dict", control_mode="pd_joint_pos")
    for roll_name, roll in (("roll 0° (parmaklar yatay)", 0.0), ("roll 90° (parmaklar eğim düzleminde)", np.pi / 2)):
        print(f"\n## {roll_name}   (satır: eğim, sütun: r cm; T=3/3, sayı=tutulan şekil, i=IK/masa)")
        print("        " + "".join(f"{r * 100:5.0f}" for r in RS))
        for t in TILTS:
            cells = []
            for r in RS:
                res = [trial(env, s, r, 0.0, t, roll) for s in SHAPES]
                cells.append("i" if res[0] is None else ("T" if all(res) else str(sum(bool(v) for v in res))))
            print(f"  {t:2d}°   " + "".join(f"{c:>5}" for c in cells), flush=True)
    env.close()


if __name__ == "__main__":
    main()
