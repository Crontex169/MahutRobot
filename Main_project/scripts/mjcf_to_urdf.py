#!/usr/bin/env python3
"""
Yeni kolun Fusion MJCF'inden (Yeni_model/arm_mujoco.xml) ManiSkill URDF'i üretir.

MuJoCo modeli derler, q = 0'da her gövdenin dünya pozunu alır ve gövdeleri hareketli
eklemlere göre URDF link'lerinde toplar. Mesh'ler MuJoCo'nun derlediği (metre, gövde
çerçevesine taşınmış) haliyle STL olarak yazılır, böylece geom pozu doğrudan kullanılır.

Dönüşümler:
- Kol sıfır pozda +x'e baksın diye 180° yaw; j1 ekseni (x, y) = (0, 0), zemin z = 0.
- j1..j5 -> joint0..joint4 (link0..link4). j6 (kıskaç servosu) ve 4-çubuk mekanizması URDF'te
  eklem değil: servo6/horn6/disk/kıskaç gövdesi link4'e sabit; taşıyıcılar (g_carriage_l/r +
  parmak + bağlantı kolu) iki prismatik parmak eklemi. Servo açısı -> kayma eşlemesi MuJoCo'da
  (equality kısıtlı 4-çubuk) ölçülüp yazdırılır; robots/mahut_robot.py GRIPPER_MAP'e kopyalanır.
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
from pathlib import Path

import mujoco
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
ARM = {"j1": 0, "j2": 1, "j3": 2, "j4": 3, "j5": 4}  # MJCF eklemi -> URDF joint/link numarası
GRIPPER_ROLL_DEG = 90.0
TCP_LINK = "link_gripper_center"
ARM_EFFORT, ARM_VELOCITY = 3.4, 3.0  # Nm, rad/s
FINGER_EFFORT, FINGER_VELOCITY = 20.0, 0.2  # N, m/s
FINGERS = {"g_carriage_l": "finger_left", "g_carriage_r": "finger_right"}  # MJCF gövdesi -> URDF eklemi


def gripper_map(m, n=13):
    """j6 (servo, rad) -> taşıyıcı kayması (m): kolu sabit tutup 4-çubuğu MuJoCo'da oturtur."""
    d = mujoco.MjData(m)
    slide = m.jnt_qposadr[m.joint("g_slide_l").id]
    pairs = []
    for angle in np.linspace(*m.jnt_range[m.joint("j6").id], n):
        mujoco.mj_resetData(m, d)
        d.ctrl[m.actuator("j6_gripper").id] = angle
        for _ in range(3000):
            d.qpos[:5] = 0
            d.qvel[:5] = 0
            mujoco.mj_step(m, d)
        pairs.append((angle, d.qpos[slide]))
    return np.array(pairs)


def rpy(R):
    """R = Rz(y) Ry(p) Rx(r) -> (r, p, y)."""
    p = np.arcsin(-np.clip(R[2, 0], -1, 1))
    if abs(np.cos(p)) > 1e-9:
        return np.arctan2(R[2, 1], R[2, 2]), p, np.arctan2(R[1, 0], R[0, 0])
    return np.arctan2(-R[1, 2], R[1, 1]), p, 0.0


def origin(p, R):
    def fmt(values):
        return " ".join(f"{v:.8g}" for v in values)

    return f'<origin xyz="{fmt(p)}" rpy="{fmt(rpy(R))}"/>'


def joint_xml(name, jtype, parent, child, parent_frame, child_frame, axis=None, limits=None, effort=None, velocity=None):
    """Çerçeveler (konum, dönüş) ve eksen dünya çerçevesinde; eksensiz eklem sabittir."""
    parent_p, parent_R = parent_frame
    child_p, child_R = child_frame
    xml = f'  <joint name="{name}" type="{jtype}"><parent link="{parent}"/><child link="{child}"/>'
    xml += origin(parent_R.T @ (child_p - parent_p), parent_R.T @ child_R)
    if axis is not None:
        xml += '<axis xyz="{:.8g} {:.8g} {:.8g}"/>'.format(*(child_R.T @ axis))
        xml += f'<limit lower="{limits[0]:.6g}" upper="{limits[1]:.6g}" effort="{effort}" velocity="{velocity}"/>'
    return xml + "</joint>"


class CadModel:
    """Derlenmiş MJCF, q = 0'da; pozları URDF dünyasına (yaw düzeltmesi + döndürülmüş kıskaç) çevirir."""

    def __init__(self, path):
        self.m = m = mujoco.MjModel.from_xml_path(path)
        self.d = d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        base = d.xanchor[m.joint("j1").id]
        self.base = np.array([base[0], base[1], 0.0])
        self.W = np.diag([-1.0, -1.0, 1.0])  # x' = W (x - base)

        self.roll_axis = x, y, z = self.W @ d.xaxis[m.joint("j5").id]
        self.roll_origin = self.to_world(d.xanchor[m.joint("j5").id])
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        roll = np.radians(GRIPPER_ROLL_DEG)
        self.gripper_roll = np.eye(3) + np.sin(roll) * cross + (1 - np.cos(roll)) * cross @ cross
        self.in_gripper = {b for b in range(m.nbody) if self._is_under(b, m.body("servo6").id)}

    def _is_under(self, body, root):
        while body > 0 and body != root:
            body = self.m.body_parentid[body]
        return body == root

    def to_world(self, x):
        return self.W @ (np.asarray(x) - self.base)

    def position(self, body, x):
        """`body` gövdesine ait x noktası; kıskaç gövdeleri roll ekseni etrafında döndürülür."""
        p = self.to_world(x)
        return self.roll_origin + self.gripper_roll @ (p - self.roll_origin) if body in self.in_gripper else p

    def rotation(self, body, R):
        R = self.W @ np.asarray(R).reshape(3, 3)
        return self.gripper_roll @ R if body in self.in_gripper else R

    def link_of(self, body):
        """Gövdenin toplandığı URDF bağlantısı: yukarı doğru ilk hareketli eklem belirler."""
        m = self.m
        while body > 0:
            name = m.body(body).name
            if name in FINGERS:
                return f"{FINGERS[name]}_link"
            if name == "servo6":
                return "link4"
            for i in range(m.body_jntnum[body]):
                joint = m.joint(m.body_jntadr[body] + i).name
                if joint in ARM:
                    return f"link{ARM[joint]}"
                if joint == "j6":
                    return "link4"
            body = m.body_parentid[body]
        return "base_link"

    def bodies_by_link(self):
        bodies = {}
        for b in range(1, self.m.nbody):
            if self.m.body(b).name != "cube":
                bodies.setdefault(self.link_of(b), []).append(b)
        return bodies

    def link_frames(self):
        """{bağlantı: (konum, dönüş)}, q = 0, dünya çerçevesinde. TCP dahil değil."""
        m, d = self.m, self.d
        # link4: x = roll ekseni, y = parmak açılma doğrultusunun ona dik bileşeni
        gripper = m.body("gripper").id
        opening = self.rotation(gripper, d.xmat[gripper])[:, 0]
        opening = opening - (opening @ self.roll_axis) * self.roll_axis
        opening /= np.linalg.norm(opening)
        R4 = np.stack([self.roll_axis, opening, np.cross(self.roll_axis, opening)], axis=1)
        frames = {"base_link": (np.zeros(3), np.eye(3))}
        for joint, i in ARM.items():
            frames[f"link{i}"] = (self.to_world(d.xanchor[m.joint(joint).id]), R4 if i == 4 else np.eye(3))
        for body, finger in FINGERS.items():
            b = m.body(body).id
            frames[f"{finger}_link"] = (self.position(b, d.xpos[b]), R4)
        return frames


class MeshWriter:
    """MuJoCo'nun derlediği mesh'leri STL yazar; aynı servo/rulman mesh'i tek dosya olur."""

    def __init__(self, folder):
        self.folder = folder
        self.names = {}  # içerik özeti -> dosya adı

    def write(self, m, mesh_id):
        start, count = m.mesh_vertadr[mesh_id], m.mesh_vertnum[mesh_id]
        vertices = m.mesh_vert[start : start + count]
        start, count = m.mesh_faceadr[mesh_id], m.mesh_facenum[mesh_id]
        faces = m.mesh_face[start : start + count]
        digest = hashlib.sha1(vertices.tobytes() + faces.tobytes()).hexdigest()
        if digest not in self.names:
            name = m.mesh(mesh_id).name
            trimesh.Trimesh(vertices.copy(), faces.copy(), process=False).export(self.folder / f"{name}.stl")
            self.names[digest] = name
        return self.names[digest]


def inertial_xml(cad, bodies, link_p, link_R):
    """Gövdelerin bileşik kütle ve ataleti, bağlantı çerçevesinde."""
    m, d = cad.m, cad.d
    masses = np.maximum(np.array([m.body_mass[b] for b in bodies]), 1e-9)
    centers = np.array([cad.position(b, d.xipos[b]) for b in bodies])
    total = masses.sum()
    center = (masses[:, None] * centers).sum(0) / total
    inertia = np.zeros((3, 3))
    for b, mass, body_center in zip(bodies, masses, centers):
        R = cad.rotation(b, d.ximat[b])
        r = body_center - center
        inertia += R @ np.diag(m.body_inertia[b]) @ R.T + mass * (r @ r * np.eye(3) - np.outer(r, r))
    I = link_R.T @ inertia @ link_R
    return (
        f'    <inertial>{origin(link_R.T @ (center - link_p), np.eye(3))}<mass value="{total:.8g}"/>'
        f'<inertia ixx="{I[0,0]:.8g}" ixy="{I[0,1]:.8g}" ixz="{I[0,2]:.8g}" '
        f'iyy="{I[1,1]:.8g}" iyz="{I[1,2]:.8g}" izz="{I[2,2]:.8g}"/></inertial>'
    )


def geom_xml(cad, geom, link_p, link_R, meshes, materials):
    """Geomun <visual> ve/veya <collision> satırları. `materials` ({rgba: ad}) yeni renkle büyür."""
    m, d = cad.m, cad.d
    body = m.geom_bodyid[geom]
    pose = origin(link_R.T @ (cad.position(body, d.geom_xpos[geom]) - link_p),
                  link_R.T @ cad.rotation(body, d.geom_xmat[geom]))
    if m.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
        shape = f'<mesh filename="../meshes/{meshes.write(m, m.geom_dataid[geom])}.stl"/>'
    elif m.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
        shape = '<box size="{} {} {}"/>'.format(*(2 * m.geom_size[geom]))
    else:
        raise ValueError(f"Desteklenmeyen geom tipi: {m.geom_type[geom]}")
    material = materials.setdefault(tuple(np.round(m.geom_rgba[geom], 3)), f"mat{len(materials)}")
    is_pad = m.geom_contype[geom] > 0  # g_col: görünmez tutma yüzeyi
    lines = []
    if not is_pad:
        lines.append(f'    <visual>{pose}<geometry>{shape}</geometry><material name="{material}"/></visual>')
    if is_pad or body not in cad.in_gripper:
        lines.append(f"    <collision>{pose}<geometry>{shape}</geometry></collision>")
    return lines


def joints_xml(cad, frames):
    m, d = cad.m, cad.d
    joints = []
    parent = "base_link"
    for mjcf_joint, i in ARM.items():
        joint, child = m.joint(mjcf_joint).id, f"link{i}"
        joints.append(joint_xml(f"joint{i}", "revolute", parent, child, frames[parent], frames[child],
                                cad.W @ d.xaxis[joint], m.jnt_range[joint], ARM_EFFORT, ARM_VELOCITY))
        parent = child
    gripper = m.body("gripper").id
    gripper_R = cad.rotation(gripper, d.xmat[gripper])
    for body, finger in FINGERS.items():
        joint, child = m.body_jntadr[m.body(body).id], f"{finger}_link"
        joints.append(joint_xml(finger, "prismatic", "link4", child, frames["link4"], frames[child],
                                gripper_R @ m.jnt_axis[joint], m.jnt_range[joint], FINGER_EFFORT, FINGER_VELOCITY))
    joints.append(joint_xml("joint_gripper_center", "fixed", "link4", TCP_LINK, frames["link4"], frames[TCP_LINK]))
    return joints


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mjcf", default=str(ROOT / "Yeni_model/arm_mujoco.xml"))
    ap.add_argument("--out", default=str(ROOT / "src/mahut_kol/assets/urdf/mahut_kol.urdf"))
    args = ap.parse_args()

    cad = CadModel(args.mjcf)
    m, d = cad.m, cad.d
    frames = cad.link_frames()
    bodies = cad.bodies_by_link()

    mesh_dir = Path(args.out).parent.parent / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for old in mesh_dir.glob("*.stl"):  # eski kolun mesh'leri kalmasın
        old.unlink()
    meshes = MeshWriter(mesh_dir)
    materials = {}
    links = []
    for link, (link_p, link_R) in frames.items():
        lines = [inertial_xml(cad, bodies[link], link_p, link_R)]
        for geom in range(m.ngeom):
            if m.geom_bodyid[geom] in bodies[link]:
                lines += geom_xml(cad, geom, link_p, link_R, meshes, materials)
        links.append(f'  <link name="{link}">\n' + "\n".join(lines) + "\n  </link>")

    tcp = cad.position(m.body("gripper").id, d.site_xpos[m.site("tcp").id])
    frames[TCP_LINK] = (tcp, frames["link4"][1])
    links.append(f'  <link name="{TCP_LINK}"/>')
    joints = joints_xml(cad, frames)

    colors = "\n".join(
        f'  <material name="{name}"><color rgba="{" ".join(map(str, rgba))}"/></material>'
        for rgba, name in materials.items()
    )
    Path(args.out).write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        "<!-- Üretildi: scripts/mjcf_to_urdf.py (Yeni_model/arm_mujoco.xml). Elle düzenleme. -->\n"
        f'<robot name="mahut_kol">\n{colors}\n' + "\n".join(links) + "\n" + "\n".join(joints) + "\n</robot>\n"
    )
    print(f"{args.out}: {len(frames)} link, {len(joints)} eklem, {len(meshes.names)} mesh -> {mesh_dir}")
    print(f"TCP (q=0): {np.round(tcp, 4)}, yaklaşma: {np.round(cad.roll_axis, 3)}, toplam kütle: "
          f"{sum(m.body_mass[b] for v in bodies.values() for b in v):.3f} kg")
    servo_angles, slides = gripper_map(m).T
    print("GRIPPER_MAP (robots/mahut_robot.py'ye kopyala):")
    print("  j6 (rad)  :", np.array2string(servo_angles, precision=4, separator=", ", max_line_width=200))
    print("  kayma (m) :", np.array2string(slides, precision=5, separator=", ", max_line_width=200))


if __name__ == "__main__":
    main()
