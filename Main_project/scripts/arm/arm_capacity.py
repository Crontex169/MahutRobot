#!/usr/bin/env python3
"""
Kolun mekanik/dinamik kapasitesi ve bilek kamerası (XIAO ESP32S3 Sense) yükü.

1) Statik: URDF kütleleriyle yerçekimi torku (SAPIEN compute_passive_force ile sağlanır),
   görev pozlarında ve tüm eklem uzayında; kamera ve nesne nokta yük olarak eklenir.
   TCP'de taşınabilecek en büyük kütle (sürekli / stall tork sınırına göre).
2) Dinamik (--dyn): kol yerçekimi AÇIK (MahutRobot'taki gibi, balance_passive_force=False):
   servolar kolun ağırlığını da taşır. ManiSkill'in kendi varsayılanı kapalıdır; karşılaştırma
   için o durum da koşulur. Kamera kütlesi bilek linkine eklenir. Scripted bölümlerde her fizik
   adımında sürücü torku (PD yasası, kuvvet sınırlı), izleme hatası, hız.

Kullanım:
    python scripts/arm/arm_capacity.py               # statik
    python scripts/arm/arm_capacity.py --dyn 20      # + 20 scripted bölüm × kamera kütleleri
"""
from __future__ import annotations

import argparse
import itertools
import os
import re
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from mahut_kol.envs.multi_shape_task import ENV_ID, WRIST_CAMERA_POS
from mahut_kol.robots.kinematics import TCP_LINK, _axis_angle, get_kinematics, solve_grasp_ik
from mahut_kol.robots.urdf import parse_joints

G = 9.81
# FT5330M (satıcı verileri, 7.4 V): stall 35 kg·cm, sürekli 11.8 kg·cm, 0.192 s/60°. 6 V: 28.8 kg·cm, 0.238 s/60°.
TAU_STALL, TAU_STALL_6V, TAU_CONT = 3.43, 2.82, 1.16
VEL_MAX, VEL_MAX_6V = np.radians(60) / 0.192, np.radians(60) / 0.238
CAM_LOCAL = np.array(WRIST_CAMERA_POS)  # TCP çerçevesinde
OBJ_MASS = 0.035
MOUNTED_CAM_MASS = 0.025  # yük hesabında takılı varsayılan kamera (kg)
CAM_MASSES = (0.0, 0.010, 0.025, 0.050, 0.100)  # kg; XIAO kartı ~5 g + kamera/anten/yuva/kablo


# ---------------------------------------------------------------- statik
def _parse_vector(text):
    return np.array([float(v) for v in text.split()])


def _link_masses(urdf):
    """{link: (kütle, link çerçevesinde kütle merkezi)}"""
    masses = {}
    for link in ET.parse(urdf).getroot().findall("link"):
        inertial = link.find("inertial")
        if inertial is not None:
            masses[link.get("name")] = (float(inertial.find("mass").get("value")),
                                        _parse_vector(inertial.find("origin").get("xyz")))
    return masses


K = get_kinematics()
JOINTS = parse_joints(K.urdf_path)
LINK_MASSES = _link_masses(K.urdf_path)
ROOT_LINK = K.chain[0].parent
WRIST_LINK = K.chain[-1].parent  # kıskacın ve kameranın bağlı olduğu link
PITCH = slice(1, -1)  # yerçekimini taşıyan eklemler: taban yaw'ı ile bilek roll'u arasındakiler


def link_frames(q):
    """({link: (R, p)}, {kol eklemi: (eksen, konum)}), dünya çerçevesinde. Parmaklar 0'da."""
    joint_angles = dict(zip(K.arm_joints, q))
    frames = {ROOT_LINK: (np.eye(3), np.zeros(3))}
    joint_axes = {}
    pending = list(JOINTS)
    while pending:
        for joint in list(pending):
            if joint.parent not in frames:
                continue
            R_parent, p_parent = frames[joint.parent]
            p, R = p_parent + R_parent @ joint.origin_p, R_parent @ joint.origin_R
            if joint.name in joint_angles:
                joint_axes[joint.name] = (R @ joint.axis, p)
                R = R @ _axis_angle(joint.axis, joint_angles[joint.name])
            frames[joint.child] = (R, p)
            pending.remove(joint)
    return frames, joint_axes


def links_moved_by(joint_name):
    """Eklemden sonra gelen (ağırlığı o ekleme binen) linkler."""
    links, todo = set(), [joint.child for joint in JOINTS if joint.name == joint_name]
    while todo:
        link = todo.pop()
        links.add(link)
        todo += [joint.child for joint in JOINTS if joint.parent == link]
    return links


MOVED_LINKS = {name: links_moved_by(name) for name in K.arm_joints}


def grav_torque(q, cam=0.0, obj=0.0):
    """Pozu tutmak için gereken eklem torkları (Nm), kol + kamera + TCP'deki nesne."""
    frames, joint_axes = link_frames(q)
    # (kütle, dünya konumu, bağlı olduğu link)
    loads = [(mass, frames[link][1] + frames[link][0] @ com, link) for link, (mass, com) in LINK_MASSES.items()]
    R_tcp, p_tcp = frames[TCP_LINK]
    loads += [(cam, p_tcp + R_tcp @ CAM_LOCAL, WRIST_LINK), (obj, p_tcp, WRIST_LINK)]
    torque = np.zeros(len(K.arm_joints))
    for i, name in enumerate(K.arm_joints):
        axis, origin = joint_axes[name]
        for mass, position, link in loads:
            if link in MOVED_LINKS[name] and mass:
                torque[i] += np.cross(axis, position - origin) @ np.array([0, 0, mass * G])
    return torque


def unit_load(q, local=(0.0, 0.0, 0.0)):
    """TCP çerçevesinde `local` noktasındaki 1 kg'ın eklem torkları."""
    frames, joint_axes = link_frames(q)
    R_tcp, p_tcp = frames[TCP_LINK]
    position = p_tcp + R_tcp @ local
    return np.array([np.cross(axis, position - origin) @ np.array([0, 0, G])
                     for axis, origin in (joint_axes[name] for name in K.arm_joints)])


def check_against_sapien():
    import gymnasium as gym

    env = gym.make(ENV_ID, obs_mode="state_dict", control_mode="pd_joint_pos")
    env.reset(seed=0)
    articulation = env.unwrapped.agent.robot._objs[0]
    rng = np.random.default_rng(1)
    dof = len(K.arm_joints)
    worst = 0.0
    for _ in range(20):
        q = rng.uniform(-1.4, 1.4, dof)
        articulation.set_qpos(np.r_[q, 0, 0].astype(np.float32))
        reference = articulation.compute_passive_force(gravity=True, coriolis_and_centrifugal=False)[:dof]
        worst = max(worst, np.abs(reference - grav_torque(q)).max())
    env.close()
    print(f"Doğrulama: numpy yerçekimi torku – SAPIEN farkı en çok {worst * 1000:.2f} mNm (20 rastgele poz)")
    assert worst < 5e-3


def task_poses():
    """Görev pozları [(eğim, r, z, q)]: eğim 0-50°, r 0.06-0.40, alma ve taşıma yüksekliği (erişilebilenler)."""
    poses = []
    for tilt in range(0, 51, 10):
        warm_start = None
        for r in np.arange(0.06, 0.401, 0.02):
            for z in (0.017, 0.085):
                q, ok = solve_grasp_ik(np.array([r, 0, z]), np.radians(tilt), q_init=warm_start, K=K)
                if ok:
                    poses.append((tilt, r, z, q))
                    warm_start = q
    return poses


def print_holding_torques(task_qs, all_qs):
    pitch_names = K.arm_joints[PITCH]
    print(f"\nTutma torku, en kötü poz |τ| (Nm), sırasıyla {', '.join(pitch_names)}. Sınır: sürekli 1.16, stall 3.43")
    print(f"{'yük':<28}{'görev pozları':<{7 * len(pitch_names)}}  | tüm eklem uzayı")
    loads = [("yalnız kol", 0, 0), ("+ nesne 35 g", 0, OBJ_MASS)]
    loads += [(f"+ nesne + kamera {int(cam * 1000)} g", cam, OBJ_MASS) for cam in CAM_MASSES[1:]]
    for name, cam, obj in loads:
        task = np.abs([grav_torque(q, cam, obj) for q in task_qs]).max(0)
        full = np.abs([grav_torque(q, cam, obj) for q in all_qs]).max(0)
        task_row, full_row = ("".join(f"{v:7.2f}" for v in torque[PITCH]) for torque in (task, full))
        print(f"{name:<28}{task_row}  |{full_row}")


def max_payload(qs, torque_limit):
    """Pozların hepsinde tork sınırının altında kalan en büyük TCP kütlesi (kg)."""
    payload = np.inf
    for q in qs:
        own_torque = grav_torque(q, MOUNTED_CAM_MASS, 0.0)[PITCH]
        torque_per_kg = unit_load(q)[PITCH]
        with np.errstate(divide="ignore", invalid="ignore"):
            per_joint = np.where(np.abs(torque_per_kg) > 1e-9,
                                 (torque_limit - np.abs(own_torque)) / np.abs(torque_per_kg), np.inf)
        payload = min(payload, per_joint.min())
    return payload


def static_report():
    check_against_sapien()
    poses = task_poses()
    task_qs = [q for *_, q in poses]
    print(f"\nGörev pozları: {len(poses)} (eğim 0-50°, r 0.06-0.40, z alma/taşıma)")
    grid = np.radians(np.arange(-90, 91, 10))
    all_qs = [np.array([0, *middle, 0]) for middle in itertools.product(grid, repeat=len(K.arm_joints) - 2)]
    print_holding_torques(task_qs, all_qs)

    print("\nTCP'de taşınabilecek en büyük kütle (kamera 25 g takılıyken), en kötü poz:")
    for name, limit in (("sürekli 1.16 Nm", TAU_CONT), ("stall×0.5 = 1.72 Nm", TAU_STALL / 2),
                        ("stall 6 V 2.82 Nm", TAU_STALL_6V), ("stall 7.4 V 3.43 Nm", TAU_STALL)):
        task, full = max_payload(task_qs, limit), max_payload(all_qs, limit)
        print(f"  {name:<22} görev pozları: {task * 1000:6.0f} g   tüm uzay (kol yatay uzanmış): {full * 1000:6.0f} g")

    camera_torque = np.abs([unit_load(q, CAM_LOCAL)[PITCH] for q in task_qs]).max(0) * 0.01
    added = ", ".join(f"{name} {torque:.3f}" for name, torque in zip(K.arm_joints[PITCH], camera_torque))
    print(f"\nKameranın her 10 g'ı görev pozlarında en çok: {added} Nm ekler")
    tilt, r, z, _ = max(poses, key=lambda pose: abs(grav_torque(pose[3], MOUNTED_CAM_MASS, OBJ_MASS)[1]))
    print(f"Görevde omuz için en zor poz: eğim {tilt}°, r {r:.2f}, z {z:.3f}")


# ---------------------------------------------------------------- dinamik
def _add_point_mass(inertial, mass, position):
    """<inertial> öğesine nokta kütle ekler (paralel eksen teoremi, yalnız köşegen terimler)."""
    old_mass = float(inertial.find("mass").get("value"))
    old_com = _parse_vector(inertial.find("origin").get("xyz"))
    total = old_mass + mass
    com = (old_mass * old_com + mass * position) / total
    inertial.find("mass").set("value", f"{total:.6f}")
    inertial.find("origin").set("xyz", " ".join(f"{v:.6f}" for v in com))
    inertia = inertial.find("inertia")
    old_offset, new_offset = old_com - com, position - com
    for name, (a, b) in {"ixx": (1, 2), "iyy": (0, 2), "izz": (0, 1)}.items():
        value = (float(inertia.get(name)) + old_mass * (old_offset[a] ** 2 + old_offset[b] ** 2)
                 + mass * (new_offset[a] ** 2 + new_offset[b] ** 2))
        inertia.set(name, f"{value:.9f}")


def cam_urdf(cam):
    """Bilek linkine kamera nokta kütlesi eklenmiş geçici URDF'in yolu (mesh yolları mutlak)."""
    with open(K.urdf_path, encoding="utf-8") as fh:
        urdf_text = fh.read()
    urdf_dir = os.path.dirname(K.urdf_path)
    urdf_text = re.sub(r'filename="([^"]+)"',
                       lambda m: f'filename="{os.path.normpath(os.path.join(urdf_dir, m.group(1)))}"', urdf_text)
    root = ET.fromstring(urdf_text)
    if cam:
        tcp_joint = K.chain[-1]
        position = tcp_joint.origin_p + tcp_joint.origin_R @ CAM_LOCAL  # bilek linki çerçevesinde
        _add_point_mass(root.find(f"link[@name='{WRIST_LINK}']/inertial"), cam, position)
    with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as fh:
        fh.write(ET.tostring(root, encoding="unicode"))
    return fh.name


def make_dyn_env(cam, gravity):
    """Kamera kütlesi ve yerçekimi ayarı değiştirilmiş robotla görev ortamı."""
    import gymnasium as gym
    from mani_skill.agents.registration import register_agent

    from mahut_kol.envs.multi_shape_task import MultiShapeRelationalTask
    from mahut_kol.robots.mahut_robot import MahutRobot

    robot_uid = f"mahut_kol_cap_{int(cam * 1000)}_{int(gravity)}"

    class CapacityRobot(MahutRobot):
        uid = robot_uid
        urdf_path = cam_urdf(cam)

        @property
        def _controller_configs(self):
            configs = super()._controller_configs
            configs["pd_joint_pos"]["balance_passive_force"] = not gravity
            return configs

    register_agent()(CapacityRobot)
    if robot_uid not in MultiShapeRelationalTask.SUPPORTED_ROBOTS:
        MultiShapeRelationalTask.SUPPORTED_ROBOTS.append(robot_uid)
    return gym.make(ENV_ID, obs_mode="state_dict", control_mode="pd_joint_pos", robot_uids=robot_uid)


def dyn_run(cam, n_eps, gravity=True):
    """Scripted bölümlerde her fizik adımının sürücü torku, izleme hatası ve hız özeti."""
    import torch

    from mahut_kol.envs.scripted_policy import MultiShapeScriptedPolicy
    from mahut_kol.robots.mahut_robot import MahutRobot

    env = make_dyn_env(cam, gravity)
    task = env.unwrapped
    robot = task.agent.robot
    stiffness, damping, max_force = MahutRobot.ARM_STIFFNESS, MahutRobot.ARM_DAMPING, MahutRobot.ARM_FORCE
    torques, errors, velocities = [], [], []
    recording = False
    original_hook = task._after_simulation_step

    def record_physics_step():
        original_hook()
        if not recording:
            return
        q, velocity, target = (
            x[0, :len(K.arm_joints)].cpu().numpy() for x in (robot.get_qpos(), robot.get_qvel(), robot.get_drive_targets())
        )
        torques.append(np.clip(stiffness * (target - q) - damping * velocity, -max_force, max_force))
        errors.append(target - q)
        velocities.append(velocity)

    task._after_simulation_step = record_physics_step
    succeeded = ran = 0
    for seed in range(n_eps):
        env.reset(seed=seed, options=dict(num_distractors=2))
        policy = MultiShapeScriptedPolicy(task)
        policy.reset(robot.get_qpos()[0].numpy())
        if policy.plan_error:
            continue
        ran += 1
        for step in range(len(policy)):
            recording = step >= 3  # reset sonrası ilk adımlar (sürücü hedefi sıçraması) ölçülmez
            _, _, _, _, info = env.step(torch.as_tensor(policy.act(robot.get_qpos()[0].numpy())))
            if info["success"].item():
                break
        succeeded += int(info["success"].item())
    env.close()
    torques, errors, velocities = np.array(torques), np.array(errors), np.array(velocities)
    return dict(succ=succeeded, ran=ran, peak=np.abs(torques).max(0), rms=np.sqrt((torques ** 2).mean(0)),
                sat=(np.abs(torques) >= 0.99 * max_force).mean(0), err=np.degrees(np.abs(errors).max(0)),
                err95=np.degrees(np.percentile(np.abs(errors), 95, axis=0)), vel=np.abs(velocities).max(0))


def dyn_report(n):
    from mahut_kol.robots.mahut_robot import MahutRobot

    print(f"\nDinamik: {n} scripted bölüm (2 distractor), 100 Hz fizik, sim tork sınırı {MahutRobot.ARM_FORCE.max()} Nm")
    print(f"Kol yerçekimi AÇIK (ManiSkill varsayılanı kapalı). Değerler {K.arm_joints[0]}..{K.arm_joints[-1]}.")

    def joints(values, decimals=2):
        return " ".join(f"{x:5.{decimals}f}" for x in values)

    for cam, gravity in [(0.0, False)] + [(c, True) for c in (0.0, 0.025, 0.100)]:
        r = dyn_run(cam, n, gravity)
        print(f"\n# kamera {cam * 1000:.0f} g, yerçekimi {'açık' if gravity else 'kapalı (sim varsayılanı)'}: "
              f"başarı {r['succ']}/{r['ran']}")
        print(f"  tepe |τ| Nm      {joints(r['peak'])}")
        print(f"  RMS τ Nm         {joints(r['rms'])}   (sürekli sınır 1.16)")
        print(f"  doyma oranı %    {joints(r['sat'] * 100, 1)}")
        print(f"  izleme hatası °  en çok {joints(r['err'], 1)} | %95 {joints(r['err95'], 2)}")
        print(f"  tepe hız rad/s   {joints(r['vel'])}   (servo {VEL_MAX:.1f} @7.4V, {VEL_MAX_6V:.1f} @6V)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dyn", type=int, default=0, metavar="N", help="N scripted bölümle dinamik test")
    args = ap.parse_args()
    static_report()
    if args.dyn:
        dyn_report(args.dyn)


if __name__ == "__main__":
    main()
