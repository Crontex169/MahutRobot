#!/usr/bin/env python3
"""
Yeni kolun Fusion MJCF'inden (Yeni_model/arm_mujoco.xml) ManiSkill URDF'ini ve yanındaki kıskaç
verisini (aynı adlı .json) üretir. İkisi birlikte kolun tek tanımıdır (robots/kinematics.py okur);
tasarıma özgü seçimler bu dosyanın başındaki sabitlerdedir.

MuJoCo modeli derler, q = 0'da her gövdenin dünya pozunu alır ve gövdeleri hareketli
eklemlere göre URDF link'lerinde toplar. Mesh'ler MuJoCo'nun derlediği (metre, gövde
çerçevesine taşınmış) haliyle STL olarak yazılır, böylece geom pozu doğrudan kullanılır.

Dönüşümler:
- Kol sıfır pozda +x'e baksın diye 180° yaw; j1 ekseni (x, y) = (0, 0), zemin z = 0.
- j1..j5 -> joint0..joint4 (link0..link4). j6 (kıskaç servosu) ve 4-çubuk mekanizması URDF'te
  eklem değil: servo6/horn6/disk/kıskaç gövdesi link4'e sabit; taşıyıcılar (g_carriage_l/r +
  parmak + bağlantı kolu) iki prismatik parmak eklemi. Servo açısı -> kayma eşlemesi MuJoCo'da
  (equality kısıtlı 4-çubuk) ölçülüp .json'a yazılır.
  shortcut: bağlantı kolları (g_link) taşıyıcıya sabit, q = 0 açısında görünür; görsel, fizik etkisi yok.
- link4 ve TCP çerçevesi: x = yaklaşma (= joint4 ekseni), y = parmak açılma doğrultusu.
- Kol mesh'leri çarpışma olarak da eklenir (SAPIEN dışbükey zarf alır; MJCF'te kapalıydı).
  Kıskaç alt ağacında MJCF'teki gibi yalnızca görünmez ped kutuları (g_col) çarpışır.

CAD'DEN BİLİNÇLİ SAPMALAR (kullanıcı kararı 2026-11-18; gerçek kıskaç/montaj buna göre yapılmalı):
- GRIPPER_ROLL_DEG = 90: kıskaç (gövde + parmaklar + TCP) bilek roll ekseni etrafında 90°
  döndürülür. MJCF'te j5 = 0'da parmaklar kol düzleminde açılıyordu; yatay kavrama için servo
  limitine (±90°) gitmek gerekiyordu. Döndürülünce j5 = 0'da parmaklar yatay, yaw düzeltmesi
  için ±90° simetrik pay var ve bilek kamerası hep üstte.

Kullanım: python3 scripts/mjcf_to_urdf.py [--mjcf Yeni_model/arm_mujoco.xml]
"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
# MJCF'teki adlar: tasarım yeniden dışa aktarılınca buradan güncellenir
ARM = {"j1": 0, "j2": 1, "j3": 2, "j4": 3, "j5": 4}  # MJCF eklemi -> joint{i}/link{i}; sonuncu bilek roll
FINGERS = {"g_carriage_l": "finger_left", "g_carriage_r": "finger_right"}  # MJCF gövdesi -> URDF eklemi
GRIPPER_SERVO_BODY = "servo6"  # kıskaç alt ağacının kökü
GRIPPER_SERVO_JOINT = "j6"
GRIPPER_SERVO_ACTUATOR = "j6_gripper"
GRIPPER_SLIDE = "g_slide_l"
WRIST = list(ARM)[-1]
TIP_LINK = f"link{ARM[WRIST]}"  # kıskacın bağlandığı kol linki

GRIPPER_ROLL_DEG = 90.0
GRASP_DEPTH = -0.004  # m: kavranan nesnenin merkezi TCP'nin 4 mm gerisinde, parmak ucu masadan ~5.6 mm yukarıda
# FT5330M satıcı verisi, 7.4 V besleme (6 V: 2.82 Nm, 4.4 rad/s)
ARM_EFFORT = 3.43  # Nm (35 kg·cm)
ARM_VELOCITY = 5.45  # rad/s (0.192 s/60°)
# Parmak başına kuvvet sınırı. MJCF'teki 0.1146 Nm servo sınırı 4-çubuk kaldıracıyla ~3-7 N eder; doğrulanmadı.
FINGER_EFFORT = 10.0  # N
FINGER_VELOCITY = 0.2  # m/s


def gripper_map(m, n=13):
    """Kıskaç servosu (rad) -> taşıyıcı kayması (m): kolu sabit tutup 4-çubuğu MuJoCo'da oturtur."""
    d = mujoco.MjData(m)
    arm = [m.joint(name).id for name in ARM]
    slide = m.joint(GRIPPER_SLIDE).id
    servo_rad = np.linspace(*m.jnt_range[m.joint(GRIPPER_SERVO_JOINT).id], n)
    finger_m = []
    for a in servo_rad:
        mujoco.mj_resetData(m, d)
        d.ctrl[m.actuator(GRIPPER_SERVO_ACTUATOR).id] = a
        for _ in range(3000):
            d.qpos[m.jnt_qposadr[arm]] = 0
            d.qvel[m.jnt_dofadr[arm]] = 0
            mujoco.mj_step(m, d)
        finger_m.append(float(f"{d.qpos[m.jnt_qposadr[slide]]:.5e}"))
    # Uçlar tanım gereği eklem limitleridir; çözücü orada ~1 µm artık bırakır.
    finger_m[0], finger_m[-1] = m.jnt_range[slide]
    return servo_rad, finger_m


def rpy(R):
    """R = Rz(y) Ry(p) Rx(r) -> (r, p, y)."""
    p = np.arcsin(-np.clip(R[2, 0], -1, 1))
    if abs(np.cos(p)) > 1e-9:
        return np.arctan2(R[2, 1], R[2, 2]), p, np.arctan2(R[1, 0], R[0, 0])
    return np.arctan2(-R[1, 2], R[1, 1]), p, 0.0


def origin(p, R):
    f = lambda v: " ".join(f"{x:.8g}" for x in v)
    return f'<origin xyz="{f(p)}" rpy="{f(rpy(R))}"/>'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mjcf", default=str(ROOT / "Yeni_model/arm_mujoco.xml"))
    ap.add_argument("--out", default=str(ROOT / "src/mahut_kol/assets/urdf/mahut_kol.urdf"))
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(args.mjcf)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    # Dünya düzeltmesi: x' = W (x - c)
    j1 = m.joint("j1").id
    c = np.array([d.xanchor[j1][0], d.xanchor[j1][1], 0.0])
    W = np.diag([-1.0, -1.0, 1.0])
    P = lambda x: W @ (np.asarray(x) - c)
    Rw = lambda R: W @ np.asarray(R).reshape(3, 3)

    # Kıskaç alt ağacı (gripper, parmaklar, TCP) j5 ekseni etrafında GRIPPER_ROLL_DEG döndürülür
    a4 = W @ d.xaxis[m.joint(WRIST).id]
    o4 = P(d.xanchor[m.joint(WRIST).id])
    k = np.array([[0, -a4[2], a4[1]], [a4[2], 0, -a4[0]], [-a4[1], a4[0], 0]])
    th = np.radians(GRIPPER_ROLL_DEG)
    Rg = np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * k @ k
    g = m.body("gripper").id
    s6 = m.body(GRIPPER_SERVO_BODY).id

    def under(b, root):
        while b > 0 and b != root:
            b = m.body_parentid[b]
        return b == root

    in_gripper = {b for b in range(m.nbody) if under(b, s6)}
    _P, _Rw = P, Rw
    P_body = lambda b, x: o4 + Rg @ (_P(x) - o4) if b in in_gripper else _P(x)  # noqa: E731
    R_body = lambda b, R: Rg @ _Rw(R) if b in in_gripper else _Rw(R)  # noqa: E731

    # Link çerçeveleri (q = 0)
    f4 = R_body(g, d.xmat[g])[:, 0]
    f4 = f4 - (f4 @ a4) * a4
    f4 /= np.linalg.norm(f4)
    R4 = np.stack([a4, f4, np.cross(a4, f4)], axis=1)
    frames = {"base_link": (np.zeros(3), np.eye(3))}
    for jn, i in ARM.items():
        frames[f"link{i}"] = (P(d.xanchor[m.joint(jn).id]), R4 if jn == WRIST else np.eye(3))
    gx = R_body(g, d.xmat[g])
    for b, name in FINGERS.items():
        frames[f"{name}_link"] = (P_body(m.body(b).id, d.xpos[m.body(b).id]), R4)

    def owner(b):
        while b > 0:
            name = m.body(b).name
            if name in FINGERS:
                return f"{FINGERS[name]}_link"
            if name == GRIPPER_SERVO_BODY:
                return TIP_LINK
            for k in range(m.body_jntnum[b]):
                jn = m.joint(m.body_jntadr[b] + k).name
                if jn in ARM:
                    return f"link{ARM[jn]}"
                if jn == GRIPPER_SERVO_JOINT:
                    return TIP_LINK
            b = m.body_parentid[b]
        return "base_link"

    bodies = {}
    for b in range(1, m.nbody):
        if m.body(b).name == "cube":
            continue
        bodies.setdefault(owner(b), []).append(b)

    mesh_dir = Path(args.out).parent.parent / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for old in mesh_dir.glob("*.stl"):  # eski kolun mesh'leri kalmasın
        old.unlink()
    written = {}
    colors = {}
    links_xml = []
    for link, (o, RL) in frames.items():
        parts = []
        # Kütle / atalet (bileşik, link çerçevesinde)
        ms = np.array([m.body_mass[b] for b in bodies[link]])
        cs = np.array([P_body(b, d.xipos[b]) for b in bodies[link]])
        ms = np.maximum(ms, 1e-9)
        M = ms.sum()
        C = (ms[:, None] * cs).sum(0) / M
        I = np.zeros((3, 3))
        for b, mb, cb in zip(bodies[link], ms, cs):
            Ri = R_body(b, d.ximat[b])
            r = cb - C
            I += Ri @ np.diag(m.body_inertia[b]) @ Ri.T + mb * (r @ r * np.eye(3) - np.outer(r, r))
        I = RL.T @ I @ RL
        parts.append(
            f'    <inertial>{origin(RL.T @ (C - o), np.eye(3))}<mass value="{M:.8g}"/>'
            f'<inertia ixx="{I[0,0]:.8g}" ixy="{I[0,1]:.8g}" ixz="{I[0,2]:.8g}" '
            f'iyy="{I[1,1]:.8g}" iyz="{I[1,2]:.8g}" izz="{I[2,2]:.8g}"/></inertial>'
        )
        for gi in range(m.ngeom):
            if m.geom_bodyid[gi] not in bodies[link]:
                continue
            gb = m.geom_bodyid[gi]
            Rgeo = RL.T @ R_body(gb, d.geom_xmat[gi])
            pg = RL.T @ (P_body(gb, d.geom_xpos[gi]) - o)
            rgba = tuple(np.round(m.geom_rgba[gi], 3))
            mat = colors.setdefault(rgba, f"mat{len(colors)}")
            if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[gi]
                v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                fc = m.mesh_face[m.mesh_faceadr[mid] : m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
                h = hashlib.sha1(v.tobytes() + fc.tobytes()).hexdigest()
                if h not in written:  # aynı servo/rulman mesh'leri tek dosya
                    name = m.mesh(mid).name
                    trimesh.Trimesh(v.copy(), fc.copy(), process=False).export(mesh_dir / f"{name}.stl")
                    written[h] = name
                geo = f'<mesh filename="../meshes/{written[h]}.stl"/>'
            elif m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_BOX:
                geo = '<box size="{} {} {}"/>'.format(*(2 * m.geom_size[gi]))
            else:
                raise ValueError(f"Desteklenmeyen geom tipi: {m.geom_type[gi]}")
            pad = m.geom_contype[gi] > 0  # g_col: görünmez tutma yüzeyi
            if not pad:
                parts.append(f'    <visual>{origin(pg, Rgeo)}<geometry>{geo}</geometry><material name="{mat}"/></visual>')
            if pad or gb not in in_gripper:
                parts.append(f"    <collision>{origin(pg, Rgeo)}<geometry>{geo}</geometry></collision>")
        links_xml.append(f'  <link name="{link}">\n' + "\n".join(parts) + "\n  </link>")

    def joint(name, jtype, parent, child, axis=None, lo=None, hi=None, effort=ARM_EFFORT, vel=ARM_VELOCITY):
        po, pR = frames[parent]
        co, cR = frames[child]
        s = f'  <joint name="{name}" type="{jtype}"><parent link="{parent}"/><child link="{child}"/>'
        s += origin(pR.T @ (co - po), pR.T @ cR)
        if axis is not None:
            ax = cR.T @ axis
            s += '<axis xyz="{:.8g} {:.8g} {:.8g}"/>'.format(*ax)
            s += f'<limit lower="{lo:.6g}" upper="{hi:.6g}" effort="{effort}" velocity="{vel}"/>'
        return s + "</joint>"

    joints_xml = []
    parent = "base_link"
    for jn, i in ARM.items():
        jid = m.joint(jn).id
        lo, hi = m.jnt_range[jid]
        joints_xml.append(joint(f"joint{i}", "revolute", parent, f"link{i}", W @ d.xaxis[jid], lo, hi))
        parent = f"link{i}"
    for b, name in FINGERS.items():
        jid = m.body_jntadr[m.body(b).id]
        lo, hi = m.jnt_range[jid]
        axis = gx @ m.jnt_axis[jid]
        joints_xml.append(
            joint(name, "prismatic", TIP_LINK, f"{name}_link", axis, lo, hi, FINGER_EFFORT, FINGER_VELOCITY)
        )
    tcp = P_body(g, d.site_xpos[m.site("tcp").id])
    frames["link_gripper_center"] = (tcp, R4)
    links_xml.append('  <link name="link_gripper_center"/>')
    joints_xml.append(joint("joint_gripper_center", "fixed", TIP_LINK, "link_gripper_center"))

    mats = "\n".join(
        f'  <material name="{n}"><color rgba="{" ".join(map(str, c))}"/></material>' for c, n in colors.items()
    )
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        "<!-- Üretildi: scripts/mjcf_to_urdf.py (Yeni_model/arm_mujoco.xml). Elle düzenleme. -->\n"
        f'<robot name="mahut_kol">\n{mats}\n' + "\n".join(links_xml) + "\n" + "\n".join(joints_xml) + "\n</robot>\n"
    )
    Path(args.out).write_text(xml, encoding="utf-8", newline="\n")
    print(f"{args.out}: {len(frames)} link, {len(joints_xml)} eklem, {len(written)} mesh -> {mesh_dir}")
    print(f"TCP (q=0): {np.round(tcp, 4)}, yaklaşma: {np.round(a4, 3)}, toplam kütle: "
          f"{sum(m.body_mass[b] for v in bodies.values() for b in v):.3f} kg")
    servo_rad, finger_m = gripper_map(m)
    gripper = dict(servo_rad=servo_rad.tolist(), finger_m=finger_m, grasp_depth_m=GRASP_DEPTH)
    json_path = Path(args.out).with_suffix(".json")
    json_path.write_text(json.dumps(dict(gripper=gripper), indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{json_path}: kıskaç 0..{servo_rad[-1]:.4f} rad -> 0..{finger_m[-1] * 1000:.2f} mm")


if __name__ == "__main__":
    main()
