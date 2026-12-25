#!/usr/bin/env python3
"""
Kolun mekanik/dinamik kapasitesi ve bilek kamerası (XIAO ESP32S3 Sense) yükü.

1) Statik: URDF kütleleriyle yerçekimi torku (SAPIEN compute_passive_force ile sağlanır),
   görev pozlarında ve tüm eklem uzayında; kamera ve nesne nokta yük olarak eklenir.
   TCP'de taşınabilecek en büyük kütle (sürekli / stall tork sınırına göre).
2) Dinamik (--dyn): kol yerçekimi AÇIK (MahutRobot'taki gibi, balance_passive_force=False):
   servolar kolun ağırlığını da taşır. ManiSkill'in kendi varsayılanı kapalıdır; karşılaştırma
   için o durum da koşulur. Kamera kütlesi link4'e eklenir. Scripted bölümlerde her fizik
   adımında sürücü torku (PD yasası, kuvvet sınırlı), izleme hatası, hız.

Kullanım:
    python scripts/arm_capacity.py               # statik
    python scripts/arm_capacity.py --dyn 20      # + 20 scripted bölüm × kamera kütleleri
"""
from __future__ import annotations

import argparse
import os
import re
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from mahut_kol.robots.kinematics import (
    DEFAULT_IK_SEEDS, _DEFAULT_URDF, _axis_angle, _parse_urdf, get_kinematics, solve_grasp_ik,
)

G = 9.81
# FT5330M (satıcı verileri, 7.4 V): stall 35 kg·cm, sürekli 11.8 kg·cm, 0.192 s/60°. 6 V: 28.8 kg·cm, 0.238 s/60°.
TAU_STALL, TAU_STALL_6V, TAU_CONT = 3.43, 2.82, 1.16
VEL_MAX, VEL_MAX_6V = np.radians(60) / 0.192, np.radians(60) / 0.238
CAM_LOCAL = np.array([-0.02, 0.0, 0.045])   # TCP çerçevesinde (envs/multi_shape_task.py WRIST_CAMERA_POS)
OBJ_MASS = 0.035
CAM_MASSES = (0.0, 0.010, 0.025, 0.050, 0.100)  # kg; XIAO kartı ~5 g + kamera/anten/yuva/kablo


# ---------------------------------------------------------------- statik
def _links(urdf=_DEFAULT_URDF):
    root = ET.parse(urdf).getroot()
    out = {}
    for l in root.findall("link"):
        i = l.find("inertial")
        if i is not None:
            out[l.get("name")] = (float(i.find("mass").get("value")),
                                  np.array([float(v) for v in i.find("origin").get("xyz").split()]))
    return out


JOINTS = _parse_urdf(_DEFAULT_URDF)
LINKS = _links()
ARM = ("joint0", "joint1", "joint2", "joint3", "joint4")


def link_frames(q):
    """Tüm link dünya pozları + kol eklemlerinin (eksen, konum)u. Parmaklar 0'da."""
    qd = dict(zip(ARM, q))
    T = {"base_link": (np.eye(3), np.zeros(3))}
    ax = {}
    pending = list(JOINTS)
    while pending:
        for j in list(pending):
            if j.parent not in T:
                continue
            R, p = T[j.parent]
            p2, R2 = p + R @ j.origin_p, R @ j.origin_R
            if j.name in qd:
                ax[j.name] = (R2 @ (j.axis / np.linalg.norm(j.axis)), p2)
                R2 = R2 @ _axis_angle(j.axis, qd[j.name])
            T[j.child] = (R2, p2)
            pending.remove(j)
    return T, ax


def downstream(jname):
    ch = {j.name: j.child for j in JOINTS}
    kids, todo = set(), [ch[jname]]
    while todo:
        l = todo.pop()
        kids.add(l)
        todo += [j.child for j in JOINTS if j.parent == l]
    return kids


DOWN = {j: downstream(j) for j in ARM}


def grav_torque(q, cam=0.0, obj=0.0):
    """Pozu tutmak için gereken eklem torkları (Nm), kol + kamera + TCP'deki nesne."""
    T, ax = link_frames(q)
    pts = [(m, T[l][1] + T[l][0] @ c, l) for l, (m, c) in LINKS.items()]
    Rt, pt = T["link_gripper_center"]
    pts += [(cam, pt + Rt @ CAM_LOCAL, "link4"), (obj, pt, "link4")]
    tau = np.zeros(5)
    for i, jn in enumerate(ARM):
        a, o = ax[jn]
        for m, c, l in pts:
            if l in DOWN[jn] and m:
                tau[i] += np.cross(a, c - o) @ np.array([0, 0, m * G])
    return tau


def unit_load(q, local=np.zeros(3)):
    """TCP çerçevesinde `local` noktasındaki 1 kg'ın eklem torkları."""
    T, ax = link_frames(q)
    Rt, pt = T["link_gripper_center"]
    c = pt + Rt @ local
    return np.array([np.cross(ax[j][0], c - ax[j][1]) @ np.array([0, 0, G]) for j in ARM])


def check_against_sapien():
    import gymnasium as gym
    import mahut_kol.envs  # noqa: F401
    env = gym.make("MahutKol-MultiShapeRelational-v1", obs_mode="state_dict", control_mode="pd_joint_pos")
    env.reset(seed=0)
    a = env.unwrapped.agent.robot._objs[0]
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(20):
        q = rng.uniform(-1.4, 1.4, 5)
        a.set_qpos(np.r_[q, 0, 0].astype(np.float32))
        ref = a.compute_passive_force(gravity=True, coriolis_and_centrifugal=False)[:5]
        worst = max(worst, np.abs(ref - grav_torque(q)).max())
    env.close()
    print(f"Doğrulama: numpy yerçekimi torku – SAPIEN farkı en çok {worst * 1000:.2f} mNm (20 rastgele poz)")
    assert worst < 5e-3


def task_poses():
    """Görev pozları: eğim 0-50°, r 0.06-0.40, alma ve taşıma yüksekliği (erişilebilenler)."""
    K, seeds = get_kinematics(), DEFAULT_IK_SEEDS[::8]
    out = []
    for t in range(0, 51, 10):
        q = None
        for r in np.arange(0.06, 0.401, 0.02):
            for z in (0.017, 0.085):
                qq, ok = solve_grasp_ik(np.array([r, 0, z]), np.radians(t), q_init=q, K=K, seeds=seeds)
                if ok:
                    out.append((t, r, z, qq))
                    q = qq
    return out


def static_report():
    check_against_sapien()
    poses = task_poses()
    print(f"\nGörev pozları: {len(poses)} (eğim 0-50°, r 0.06-0.40, z alma/taşıma)")
    grid = np.radians(np.arange(-90, 91, 10))
    allq = [np.array([0, a, b, c, 0]) for a in grid for b in grid for c in grid]

    print("\nTutma torku, en kötü poz |τ| (Nm): j1 omuz, j2 dirsek, j3 bilek pitch. Sınır: sürekli 1.16, stall 3.43")
    print(f"{'yük':<28}{'görev j1':>9}{'j2':>7}{'j3':>7}{'  | tüm uzay j1':>15}{'j2':>7}{'j3':>7}")
    for name, cam, obj in [("yalnız kol", 0, 0), ("+ nesne 35 g", 0, OBJ_MASS)] + \
            [(f"+ nesne + kamera {int(c * 1000)} g", c, OBJ_MASS) for c in CAM_MASSES[1:]]:
        tt = np.abs([grav_torque(q, cam, obj) for _, _, _, q in poses]).max(0)
        ta = np.abs([grav_torque(q, cam, obj) for q in allq]).max(0)
        print(f"{name:<28}{tt[1]:9.2f}{tt[2]:7.2f}{tt[3]:7.2f}{'':>4}{ta[1]:11.2f}{ta[2]:7.2f}{ta[3]:7.2f}")

    print("\nTCP'de taşınabilecek en büyük kütle (kamera 25 g takılıyken), en kötü poz:")
    for lim_name, lim in (("sürekli 1.16 Nm", TAU_CONT), ("stall×0.5 = 1.72 Nm", TAU_STALL / 2),
                          ("stall 6 V 2.82 Nm", TAU_STALL_6V), ("stall 7.4 V 3.43 Nm", TAU_STALL)):
        res = []
        for qs in ([q for *_, q in poses], allq):
            m = np.inf
            for q in qs:
                base = grav_torque(q, 0.025, 0.0)[1:4]
                u = unit_load(q)[1:4]
                with np.errstate(divide="ignore", invalid="ignore"):
                    mm = np.where(np.abs(u) > 1e-9, (lim - np.abs(base)) / np.abs(u), np.inf)
                m = min(m, mm.min())
            res.append(m)
        print(f"  {lim_name:<22} görev pozları: {res[0] * 1000:6.0f} g   tüm uzay (kol yatay uzanmış): {res[1] * 1000:6.0f} g")

    u_cam = np.abs([unit_load(q, CAM_LOCAL)[1:4] for _, _, _, q in poses]).max(0)
    print(f"\nKameranın her 10 g'ı görev pozlarında en çok: j1 {u_cam[0] * 0.01:.3f}, j2 {u_cam[1] * 0.01:.3f}, "
          f"j3 {u_cam[2] * 0.01:.3f} Nm ekler")
    worst = max(poses, key=lambda p: abs(grav_torque(p[3], 0.025, OBJ_MASS)[1]))
    print(f"Görevde omuz için en zor poz: eğim {worst[0]}°, r {worst[1]:.2f}, z {worst[2]:.3f}")


# ---------------------------------------------------------------- dinamik
def cam_urdf(cam):
    """link4'e kamera nokta kütlesi eklenmiş URDF (mesh yolları mutlak)."""
    src = open(_DEFAULT_URDF).read()
    d = os.path.dirname(_DEFAULT_URDF)
    src = re.sub(r'filename="([^"]+)"', lambda m: f'filename="{os.path.normpath(os.path.join(d, m.group(1)))}"', src)
    root = ET.fromstring(src)
    if cam:
        T, _ = link_frames(np.zeros(5))
        j = [j for j in JOINTS if j.name == "joint_gripper_center"][0]
        c_cam = j.origin_p + CAM_LOCAL  # link4 çerçevesinde (TCP aynı yönelimde)
        ine = root.find("link[@name='link4']/inertial")
        m0 = float(ine.find("mass").get("value"))
        c0 = np.array([float(v) for v in ine.find("origin").get("xyz").split()])
        m = m0 + cam
        c = (m0 * c0 + cam * c_cam) / m
        ine.find("mass").set("value", f"{m:.6f}")
        ine.find("origin").set("xyz", " ".join(f"{v:.6f}" for v in c))
        I = ine.find("inertia")  # nokta kütle + paralel eksen (yaklaşık, köşegen)
        for k, (a, b) in {"ixx": (1, 2), "iyy": (0, 2), "izz": (0, 1)}.items():
            I.set(k, f"{float(I.get(k)) + m0 * ((c0 - c)[a] ** 2 + (c0 - c)[b] ** 2) + cam * ((c_cam - c)[a] ** 2 + (c_cam - c)[b] ** 2):.9f}")
    f = tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False)
    f.write(ET.tostring(root, encoding="unicode"))
    f.close()
    return f.name


def dyn_run(cam, n_eps, gravity=True):
    import gymnasium as gym
    import torch

    import mahut_kol.envs  # noqa: F401
    from mahut_kol.envs.multi_shape_task import MultiShapeRelationalTask
    from mahut_kol.envs.scripted_policy import MultiShapeScriptedPolicy
    from mani_skill.agents.registration import register_agent
    from mahut_kol.robots.mahut_robot import MahutRobot

    uid = f"mahut_kol_cap_{int(cam * 1000)}_{int(gravity)}"

    urdf = cam_urdf(cam)

    class _R(MahutRobot):
        @property
        def _controller_configs(self):
            c = super()._controller_configs
            c["pd_joint_pos"]["balance_passive_force"] = not gravity
            return c

    _R.uid, _R.urdf_path = uid, urdf  # register_agent uid'i sınıftan okur
    register_agent()(_R)

    if uid not in MultiShapeRelationalTask.SUPPORTED_ROBOTS:
        MultiShapeRelationalTask.SUPPORTED_ROBOTS.append(uid)
    env = gym.make("MahutKol-MultiShapeRelational-v1", obs_mode="state_dict", control_mode="pd_joint_pos",
                   robot_uids=uid)
    u = env.unwrapped
    K, D, F = MahutRobot.ARM_STIFFNESS, MahutRobot.ARM_DAMPING, MahutRobot.ARM_FORCE
    log, rec = [], [False]
    orig = u._after_simulation_step

    def hook():
        orig()
        if not rec[0]:  # reset sonrası ilk adımlar (sürücü hedefi sıçraması) ölçülmez
            return
        r = u.agent.robot
        q, v, t = (x[0, :5].cpu().numpy() for x in (r.get_qpos(), r.get_qvel(), r.get_drive_targets()))
        log.append((np.clip(K * (t - q) - D * v, -F, F), t - q, v))

    u._after_simulation_step = hook
    succ = ran = 0
    for seed in range(n_eps):
        env.reset(seed=seed, options=dict(num_distractors=2))
        pol = MultiShapeScriptedPolicy(u)
        pol.reset(u.agent.robot.get_qpos()[0].numpy())
        if pol.plan_error:
            continue
        ran += 1
        for k in range(len(pol)):
            rec[0] = k >= 3
            _, _, _, _, info = env.step(torch.as_tensor(pol.act(u.agent.robot.get_qpos()[0].numpy())))
            if info["success"].item():
                break
        succ += int(info["success"].item())
    env.close()
    tau = np.array([l[0] for l in log])
    err = np.array([l[1] for l in log])
    vel = np.array([l[2] for l in log])
    return dict(succ=succ, ran=ran, peak=np.abs(tau).max(0), rms=np.sqrt((tau ** 2).mean(0)),
                sat=(np.abs(tau) >= 0.99 * F).mean(0), err=np.degrees(np.abs(err).max(0)),
                err95=np.degrees(np.percentile(np.abs(err), 95, axis=0)), vel=np.abs(vel).max(0))


def dyn_report(n):
    from mahut_kol.robots.mahut_robot import MahutRobot

    print(f"\nDinamik: {n} scripted bölüm (2 distractor), 100 Hz fizik, sim tork sınırı {MahutRobot.ARM_FORCE} Nm")
    print("Kol yerçekimi AÇIK (ManiSkill varsayılanı kapalı). Değerler j0..j4.")
    for cam, grav in [(0.0, False)] + [(c, True) for c in (0.0, 0.025, 0.100)]:
        r = dyn_run(cam, n, grav)
        f = lambda a, d=2: " ".join(f"{x:5.{d}f}" for x in a)
        print(f"\n# kamera {cam * 1000:.0f} g, yerçekimi {'açık' if grav else 'kapalı (sim varsayılanı)'}: "
              f"başarı {r['succ']}/{r['ran']}")
        print(f"  tepe |τ| Nm      {f(r['peak'])}")
        print(f"  RMS τ Nm         {f(r['rms'])}   (sürekli sınır 1.16)")
        print(f"  doyma oranı %    {f(r['sat'] * 100, 1)}")
        print(f"  izleme hatası °  en çok {f(r['err'], 1)} | %95 {f(r['err95'], 2)}")
        print(f"  tepe hız rad/s   {f(r['vel'])}   (servo {VEL_MAX:.1f} @7.4V, {VEL_MAX_6V:.1f} @6V)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dyn", type=int, default=0, metavar="N", help="N scripted bölümle dinamik test")
    args = ap.parse_args()
    static_report()
    if args.dyn:
        dyn_report(args.dyn)
