#!/usr/bin/env python3
"""
G2 kapısı: robot kontrolcüsü doğrulaması.

1. Adım cevabı: her kol eklemine dinlenme duruşundan +0.3 rad adım komutu; 20 Hz kontrol
   adımında %90'a varış süresi, aşım ve 1 sn sonundaki kalıcı hata.
2. Kavrama: her şekil için nesne kavrama noktasına konur, kıskaç kapatılır, kol 6 cm
   kaldırılır; nesne kıskaçla birlikte yükseldi mi, parmaklar temas ediyor mu ve temas açısı
   "bırakıldı" eşiğinden (GRIPPER_RELEASED_RAD) büyük mü.

Kullanım: python3 scripts/arm/check_robot_control.py
"""

import sys

import gymnasium as gym
import numpy as np
import torch

from mahut_kol.envs.multi_shape_task import (
    ENV_ID,
    GRIPPER_RELEASED_RAD,
    ROBOT_REST_QPOS,
    TABLETOP_HALF_HEIGHT,
    arm_heading,
)
from mahut_kol.envs.scripted_policy import GRASP_DZ
from mahut_kol.robots.kinematics import GRASP_TILTS_DEG, solve_grasp_ik
from mahut_kol.robots.mahut_robot import ARM_DOF, ARM_UPPER, GRIPPER_CLOSED, STATE_NAMES, robot_state

STEP = 0.3
SHAPES = ("cube", "cylinder", "triangular_prism")
LIFT_HEIGHT = 0.06
MIN_LIFTED = 0.05  # nesne en az bu kadar yükseldiyse kaldırılmış sayılır (m)


def step_response(env):
    robot = env.unwrapped.agent.robot
    ok = True
    print("Adım cevabı (+0.3 rad, 20 Hz):  eklem | %90 süresi | aşım | 1 sn hata")
    for j in range(ARM_DOF):
        env.reset(seed=0)
        target = robot_state(np.asarray(ROBOT_REST_QPOS, np.float32))
        target[j] += STEP if target[j] + STEP < ARM_UPPER[j] else -STEP
        start = robot.get_qpos()[0, j].item()
        positions = []
        for _ in range(20):  # 20 Hz'de 1 s
            env.step(torch.as_tensor(target))
            positions.append(robot.get_qpos()[0, j].item())
        progress = (np.array(positions) - start) / (target[j] - start)  # 0 = başlangıç, 1 = hedef
        rise_time = (np.argmax(progress >= 0.9) + 1) / 20 if (progress >= 0.9).any() else float("inf")
        error = abs(1 - progress[-1]) * abs(target[j] - start)
        print(f"  {STATE_NAMES[j]} | {rise_time:.2f} s | {max(0, progress.max() - 1) * 100:.1f}% | {np.degrees(error):.2f}°")
        ok = ok and rise_time <= 0.5 and np.degrees(error) < 1.0
    return ok


def place_object(obj, xyz, yaw):
    p = torch.tensor([xyz], dtype=torch.float32)
    q = torch.tensor([[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]], dtype=torch.float32)
    obj.set_pose(type(obj.pose).create_from_pq(p=p, q=q))


def close_and_lift(env, obj, q_grasp, q_lift):
    """Kolu kavrama duruşuna koyar, kıskacı kapatır, q_lift'e kaldırır. Döner: (nesnenin yükselişi m, temas)."""
    agent = env.unwrapped.agent

    def step(q, gripper):
        env.step(torch.as_tensor(np.r_[q, gripper], dtype=torch.float32))

    agent.robot.set_qpos(torch.tensor([list(q_grasp) + [0.0, 0.0]], dtype=torch.float32))
    agent.controller.reset()  # servo iç hedefi de yeni duruştan başlasın, yoksa kolu geri çeker
    for _ in range(5):
        step(q_grasp, 0.0)
    for _ in range(15):
        step(q_grasp, GRIPPER_CLOSED)
    z_before = obj.pose.p[0, 2].item()
    for s in np.linspace(0, 1, 20):
        step((1 - s) * q_grasp + s * q_lift, GRIPPER_CLOSED)
    for _ in range(10):
        step(q_lift, GRIPPER_CLOSED)
    return obj.pose.p[0, 2].item() - z_before, bool(agent.is_grasping(obj)[0])


def plan_lift(grasp_point):
    """Tutup kaldırmanın çözüldüğü ilk eğim: (eğim °, kavrama q, kaldırma q); yoksa None."""
    for tilt_deg in GRASP_TILTS_DEG:
        tilt = np.radians(tilt_deg)
        q_grasp, grasp_ok = solve_grasp_ik(grasp_point, tilt)
        q_lift, lift_ok = solve_grasp_ik(grasp_point + [0, 0, LIFT_HEIGHT], tilt, q_init=q_grasp)
        if grasp_ok and lift_ok:
            return tilt_deg, q_grasp, q_lift
    return None


def grasp(env, shape, seed):
    x, y = 0.16, 0.0
    object_id = f"red_{shape}"
    env.reset(seed=seed, options=dict(
        manipulated_object=object_id, reference_object="blue_cube", relation="FRONT", num_distractors=0,
        object_poses={object_id: (x, y, 0.0), "blue_cube": (0.20, 0.08, 0.0)},
    ))
    task = env.unwrapped
    obj = task.manipulation_objects[object_id]
    plan = plan_lift(np.array([x, y, TABLETOP_HALF_HEIGHT + GRASP_DZ]))
    if plan is None:
        return False, f"IK: GRASP_TILTS_DEG {GRASP_TILTS_DEG} eğimlerinin hiçbiriyle tutulup kaldırılamıyor"
    tilt_deg, q_grasp, q_lift = plan
    # Prizma: bir köşesi kola dönük olsun ki parmaklar iki yüze bassın; küp: yüzler parmaklara dik.
    place_object(obj, (x, y, TABLETOP_HALF_HEIGHT), arm_heading(x, y))
    lifted, held = close_and_lift(env, obj, q_grasp, q_lift)
    gripper = robot_state(task.agent.robot.get_qpos()[0].numpy())[-1]
    msg = f"eğim {tilt_deg}°, Δz={lifted * 1000:.1f} mm, temas={held}, kıskaç={gripper:.2f} rad"
    if held and gripper <= GRIPPER_RELEASED_RAD:
        return False, f"{msg}; GRIPPER_RELEASED_RAD ({GRIPPER_RELEASED_RAD}) temas açısından küçük olmalı"
    return lifted > MIN_LIFTED and held, msg


def main():
    env = gym.make(ENV_ID, obs_mode="state_dict", control_mode="pd_joint_pos")
    ok = step_response(env)
    print("Kavrama (x=0.16, y=0, 6 cm kaldırma):")
    for shape in SHAPES:
        held, msg = grasp(env, shape, seed=0)
        print(f"  {shape:<17} {'TUTTU' if held else 'TUTAMADI'}  {msg}")
        ok = ok and held
    print("SONUÇ:", "GEÇTİ" if ok else "KALDI")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
