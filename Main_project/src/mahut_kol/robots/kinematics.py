"""
MahutKol 5-DoF kol için URDF tabanlı saf numpy kinematiği (FK, Jacobian, IK).

`mahut_kol/assets/urdf/mahut_kol.urdf` zincirini okur; ManiSkill'deki `link_gripper_center` (TCP)
pozuyla birebir aynı sonucu verir (bkz. tests/test_vla_env_rules.py). Telefon teleopu, scripted demo
üretici ve çalışma alanı hesabı aynı çözücüyü paylaşır.

Eklemler: joint0 (taban yaw, +z), joint1-3 (birbirine paralel pitch eksenleri), joint4 (bilek roll).
Kıskacın "yaklaşma" (parmak ucu) yönü joint4 eksenidir: URDF'te bu eksen link4 +x'ine göre
~10 derece eğiktir ve TCP tam bu eksen üzerindedir. joint4 dönünce TCP konumu ve yaklaşma
yönü değişmez, yalnızca parmakların açılma doğrultusu (TCP yerel y) döner.

Serbestlik sayımı: joint1-3 paralel olduğundan kol, joint0 ile döndürülen düşey bir düzlemde
çalışır. joint0-3 (4 serbestlik) = TCP konumu (3) + yaklaşma yönünün düzlem içi eğimi (1).
Yani "tam aşağı bakan" kavrama tam belirli bir problemdir; joint4 kavrama yaw'ını ayarlar.

IK yaklaşımı: Sönümlü en küçük kareler (DLS). Birincil görev 3B konum; ikincil görev
yaklaşma yönü (ağırlıklı, 2 serbestlik) ve isteğe bağlı bilek roll hedefi (joint4,
konum ve yaklaşma yönünü etkilemediği için doğrudan atanır). Side_project/ik_solver.py
içindeki nullspace'li DLS fikri temel alındı; MahutKol'da joint4 ekseni yaklaşma eksenine
paralel olduğundan roll hedefi nullspace yerine doğrudan eklem değeri olarak verilir.
"""

from __future__ import annotations

import itertools
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

_DEFAULT_URDF = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../assets/urdf/mahut_kol.urdf")
)

# Robotun dünya çerçevesindeki taban pozu (ortamların _load_agent'ında kullanılan değer).
ROBOT_BASE_POS = np.array([0.0, 0.0, 0.0])  # taban masa üstünde, joint0 ekseni orijinde

ARM_JOINTS = ("joint0", "joint1", "joint2", "joint3", "joint4")
TCP_LINK = "link_gripper_center"


def _rpy_to_mat(rpy: Sequence[float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _axis_angle(axis: np.ndarray, angle) -> np.ndarray:
    """Eksen-açı dönüşü (Rodrigues). angle: skaler -> (3, 3); (N, 1, 1) -> (N, 3, 3)."""
    x, y, z = axis / np.linalg.norm(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


@dataclass
class _Joint:
    name: str
    type: str
    parent: str
    child: str
    origin_R: np.ndarray
    origin_p: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


def _floats(text: str) -> List[float]:
    return [float(v) for v in text.split()]


def _origin(element: ET.Element) -> Tuple[np.ndarray, np.ndarray]:
    """<origin> öğesinin (dönüş matrisi, öteleme) karşılığı; öğe yoksa birim dönüşüm."""
    origin = element.find("origin")
    if origin is None:
        return _rpy_to_mat([0.0, 0.0, 0.0]), np.zeros(3)
    return _rpy_to_mat(_floats(origin.get("rpy", "0 0 0"))), np.array(_floats(origin.get("xyz", "0 0 0")))


def _parse_urdf(path: str) -> List[_Joint]:
    joints = []
    for element in ET.parse(path).getroot().findall("joint"):
        rotation, translation = _origin(element)
        axis = element.find("axis")
        limit = element.find("limit")
        joints.append(
            _Joint(
                name=element.get("name"),
                type=element.get("type"),
                parent=element.find("parent").get("link"),
                child=element.find("child").get("link"),
                origin_R=rotation,
                origin_p=translation,
                axis=np.array(_floats(axis.get("xyz")) if axis is not None else [1.0, 0.0, 0.0]),
                lower=float(limit.get("lower", 0)) if limit is not None else 0.0,
                upper=float(limit.get("upper", 0)) if limit is not None else 0.0,
            )
        )
    return joints


def _chain(joints: List[_Joint], tip: str) -> List[_Joint]:
    """Tabandan `tip` bağlantısına giden eklemler, sırayla."""
    joint_above = {joint.child: joint for joint in joints}
    chain = []
    link = tip
    while link in joint_above:
        chain.append(joint_above[link])
        link = joint_above[link].parent
    return chain[::-1]


class MahutKinematics:
    """URDF zincirinden TCP ileri/ters kinematiği (dünya çerçevesinde)."""

    def __init__(self, urdf_path: Optional[str] = None, base_pos: Sequence[float] = ROBOT_BASE_POS):
        self.chain = _chain(_parse_urdf(urdf_path or _DEFAULT_URDF), TCP_LINK)
        moving = [joint for joint in self.chain if joint.type != "fixed"]
        names = [joint.name for joint in moving]
        if tuple(names) != ARM_JOINTS:
            raise ValueError(f"Beklenmeyen kinematik zincir: {names}")
        self.base_pos = np.asarray(base_pos, dtype=np.float64)
        self.q_min = np.array([joint.lower for joint in moving])
        self.q_max = np.array([joint.upper for joint in moving])
        roll_joint = moving[-1]
        tcp_joint = self.chain[-1]
        if tcp_joint.type != "fixed" or not np.allclose(tcp_joint.origin_R, np.eye(3)):
            raise ValueError("TCP sabit eklemi dönüşsüz olmalı")
        # TCP çerçevesi link4 ile aynı yönelimde; joint4 ekseni link4 çerçevesinde sabit
        self.roll_axis_local = roll_joint.axis / np.linalg.norm(roll_joint.axis)

    # ------------------------------------------------------------------
    def fk_all(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray]]:
        """TCP pozu + her hareketli eklemin dünya ekseni ve konumu (Jacobian için)."""
        R = np.eye(3)
        p = self.base_pos.copy()
        axes, origins = [], []
        angles = iter(q)
        for joint in self.chain:
            p = p + R @ joint.origin_p
            R = R @ joint.origin_R
            if joint.type != "fixed":
                axes.append(R @ (joint.axis / np.linalg.norm(joint.axis)))
                origins.append(p.copy())
                R = R @ _axis_angle(joint.axis, float(next(angles)))
        return p, R, axes, origins

    def fk_batch(self, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vektörize FK. Q: (N, 5) -> (TCP konumları (N, 3), yaklaşma yönleri (N, 3))."""
        Q = np.asarray(Q, dtype=np.float64)
        n = Q.shape[0]
        R = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        p = np.broadcast_to(self.base_pos, (n, 3)).copy()
        angles = iter(Q.T)
        for joint in self.chain:
            p = p + R @ joint.origin_p
            R = R @ joint.origin_R
            if joint.type != "fixed":
                R = R @ _axis_angle(joint.axis, next(angles)[:, None, None])
        return p, R @ self.roll_axis_local

    def fk(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """(TCP konumu, TCP dönüş matrisi). q: 5 kol eklemi."""
        p, R, _, _ = self.fk_all(q)
        return p, R

    def approach_of(self, R: np.ndarray) -> np.ndarray:
        """Kıskacın parmak ucu yönü (joint4 ekseni, dünya çerçevesinde)."""
        return R @ self.roll_axis_local

    def jacobian(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(konum Jacobian 3x5, açısal Jacobian 3x5, TCP p, TCP R)."""
        p, R, axes, origins = self.fk_all(q)
        Jp = np.stack([np.cross(axis, p - origin) for axis, origin in zip(axes, origins)], axis=1)
        Jw = np.stack(axes, axis=1)
        return Jp, Jw, p, R

    # ------------------------------------------------------------------
    def ik(
        self,
        target_pos: Sequence[float],
        tilt: Optional[float] = None,
        roll: Optional[float] = None,
        q_init: Optional[Sequence[float]] = None,
        n_iters: int = 150,
        damping: float = 1e-3,
        w_rot: float = 0.05,
        pos_tol: float = 1e-3,
        rot_tol_deg: float = 3.0,
        step: float = 1.0,
    ) -> Tuple[np.ndarray, bool, float]:
        """
        DLS IK. Dönüş: (q[5], yakınsadı_mı, konum_hatası_m).

        tilt: yaklaşma yönünün düşeyden (aşağı) açısı, radyan. Önerilen kısıt budur:
            yaklaşma yönünün yatay bileşeni serbesttir; tek skaler kısıt (a_z = -cos(tilt)).
            joint0-3 (4 serbestlik) = konum (3) + tilt (1) -> tam belirli.
        roll: joint4 hedefi (radyan). joint4 TCP konumunu ve yaklaşma yönünü değiştirmez,
            bu yüzden çözümden sonra doğrudan atanır.
        """
        target = np.asarray(target_pos, dtype=np.float64)
        q = np.array(q_init if q_init is not None else DEFAULT_IK_SEEDS[0], dtype=np.float64)[:5]
        q = np.clip(q, self.q_min, self.q_max)
        approach_z_target = None if tilt is None else -np.cos(tilt)
        for _ in range(n_iters):
            Jp, Jw, p, R = self.jacobian(q)
            rows, errors = [Jp], [target - p]
            if approach_z_target is not None:
                approach = self.approach_of(R)
                # d(yaklaşma)/dq_i = w_i x yaklaşma  ->  z bileşeni
                approach_z_gradient = np.cross(Jw.T, approach)[:, 2]
                rows.append(w_rot * approach_z_gradient[None, :])
                errors.append(np.array([w_rot * (approach_z_target - approach[2])]))
            J = np.vstack(rows)[:, :4]  # joint4 konum/yaklaşmayı etkilemez
            error = np.concatenate(errors)
            if np.linalg.norm(error) < 1e-5:
                break
            dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(J.shape[0]), error)
            q[:4] = np.clip(q[:4] + step * dq, self.q_min[:4], self.q_max[:4])
        if roll is not None:
            q[4] = float(np.clip(roll, self.q_min[4], self.q_max[4]))
        p, R = self.fk(q)
        pos_error = float(np.linalg.norm(target - p))
        ok = pos_error < pos_tol
        if tilt is not None:
            reached_tilt = np.arccos(np.clip(-self.approach_of(R)[2], -1, 1))
            ok = ok and abs(reached_tilt - tilt) < np.radians(rot_tol_deg)
        return q, ok, pos_error

    def ik_multi_start(
        self,
        target_pos: Sequence[float],
        q_init: Optional[Sequence[float]] = None,
        seeds: Optional[Sequence[Sequence[float]]] = None,
        **kw,
    ) -> Tuple[np.ndarray, bool, float]:
        """Önce q_init'ten, olmazsa sabit tohumlardan (yaw hedefe çevrilmiş) dener."""
        target = np.asarray(target_pos, dtype=np.float64)
        yaw = float(np.arctan2(target[1] - self.base_pos[1], target[0] - self.base_pos[0]))
        starts = []
        if q_init is not None:
            starts.append(np.asarray(q_init, dtype=np.float64)[:5])
        for seed in seeds or DEFAULT_IK_SEEDS:
            start = np.array(seed, dtype=np.float64)
            start[0] = np.clip(yaw, self.q_min[0], self.q_max[0])
            starts.append(start)
        best = (starts[0], False, np.inf)
        for start in starts:
            q, ok, pos_error = self.ik(target, q_init=start, **kw)
            if ok:
                return q, ok, pos_error
            if pos_error < best[2]:
                best = (q, ok, pos_error)
        return best

    def tilt_of(self, q: Sequence[float]) -> float:
        """Yaklaşma yönünün düşeyden açısı (radyan)."""
        _, R = self.fk(q)
        return float(np.arccos(np.clip(-self.approach_of(R)[2], -1.0, 1.0)))


# Başlangıç duruşları: joint1-3 eklem aralıklarını (±90°) kaba bir ızgarayla kaplar (yerel
# minimumlara karşı çoklu başlangıç). İlk eleman çalışma alanı üstündeki tipik eğik kavrama
# duruşudur (tek başlangıçlı ik() bunu kullanır).
DEFAULT_IK_SEEDS = ((0.0, 0.2, -0.4, -0.5, 0.0),) + tuple(
    (0.0, j1, j2, j3, 0.0)
    for j1 in (-0.9, -0.2, 0.5, 1.2)
    for j2 in (-1.2, -0.4, 0.4, 1.2)
    for j3 in (-1.2, -0.4, 0.4, 1.2)
)

_SHARED_KINEMATICS: Optional[MahutKinematics] = None


def get_kinematics() -> MahutKinematics:
    """Paylaşılan (önbellekli) kinematik nesnesi."""
    global _SHARED_KINEMATICS
    if _SHARED_KINEMATICS is None:
        _SHARED_KINEMATICS = MahutKinematics()
    return _SHARED_KINEMATICS


# ---------------------------------------------------------------------------
# Kavrama noktası tabanlı IK (çalışma alanı hesabı, scripted demolar, teleop)
# ---------------------------------------------------------------------------

# Nesne merkezinin TCP'den parmak yönünde uzaklığı (m); negatif = TCP'nin gerisinde.
GRASP_DEPTH = -0.004
# Kavrama eğimleri (yaklaşma yönünün düşeyle açısı, derece; bkz. scripts/compute_workspace.py).
GRASP_TILTS_DEG = (0, 10, 20, 30)
TABLE_CLEARANCE = 0.002
# joint4 = 0'da parmaklar yatay (kıskaç roll servosuna 90° döndürülmüş monte, bkz.
# scripts/mjcf_to_urdf.py). Kıskaç 180° simetrik olduğundan gereken her parmak yönü
# [-π/2, π/2] içinde bir roll ile sağlanır (bkz. wrap_roll).
GRASP_ROLL = 0.0


def wrap_roll(phi: float) -> float:
    """Roll açısını kıskacın 180° simetrisiyle [-π/2, π/2] aralığına katlar."""
    return float((phi + np.pi / 2) % np.pi - np.pi / 2)


_FINGER_HULLS: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None


def _collision_vertices(collision: ET.Element, urdf_dir: str) -> np.ndarray:
    """<collision> geometrisinin (kutu ya da mesh) dışbükey zarf köşeleri, bağlantı çerçevesinde."""
    box = collision.find("geometry/box")
    if box is not None:
        half_sizes = np.array(_floats(box.get("size"))) / 2
        vertices = np.array(list(itertools.product(*[(-half, half) for half in half_sizes])))
    else:
        import trimesh

        mesh = collision.find("geometry/mesh")
        mesh_path = os.path.normpath(os.path.join(urdf_dir, mesh.get("filename")))
        scale = np.array(_floats(mesh.get("scale", "1 1 1")))
        vertices = trimesh.load(mesh_path, force="mesh").convex_hull.vertices * scale
    rotation, translation = _origin(collision)
    return vertices @ rotation.T + translation


def _finger_hulls() -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Parmak çarpışma mesh'lerinin dışbükey zarf köşeleri link4 (= TCP yönelimi) çerçevesinde,
    parmak eklemi 0 iken; ve parmağın kayma ekseni. SAPIEN de çarpışmada dışbükey zarf kullanır.
    """
    global _FINGER_HULLS
    if _FINGER_HULLS is not None:
        return _FINGER_HULLS
    root = ET.parse(_DEFAULT_URDF).getroot()
    joints = {joint.name: joint for joint in _parse_urdf(_DEFAULT_URDF)}
    hulls = []
    for name in ("finger_left", "finger_right"):
        joint = joints[name]
        slide_axis = joint.origin_R @ (joint.axis / np.linalg.norm(joint.axis))
        for collision in root.find(f"link[@name='{joint.child}']").findall("collision"):
            vertices = _collision_vertices(collision, os.path.dirname(_DEFAULT_URDF))
            hulls.append((vertices @ joint.origin_R.T + joint.origin_p, slide_axis))
    _FINGER_HULLS = hulls
    return hulls


def finger_points_world(K: MahutKinematics, q: Sequence[float], finger_q: float = 0.0) -> np.ndarray:
    """Parmak zarf köşeleri (dünya çerçevesi). link4 ile TCP aynı yönelimde, TCP ofseti çıkarılır."""
    p_tcp, R = K.fk(q)
    tcp_offset = K.chain[-1].origin_p  # link4 -> TCP öteleme (link4 çerçevesinde)
    return np.vstack([
        (vertices + finger_q * slide_axis - tcp_offset) @ R.T + p_tcp
        for vertices, slide_axis in _finger_hulls()
    ])


def finger_min_z(K: MahutKinematics, q: Sequence[float], finger_q: float = 0.0) -> float:
    """Parmakların dünya çerçevesindeki en alçak noktası (masa üstü z = 0)."""
    return float(finger_points_world(K, q, finger_q)[:, 2].min())


def solve_grasp_ik(
    grasp_point: Sequence[float],
    tilt: float,
    q_init: Optional[Sequence[float]] = None,
    roll: Optional[float] = None,
    depth: float = GRASP_DEPTH,
    K: Optional[MahutKinematics] = None,
    seeds: Optional[Sequence[Sequence[float]]] = None,
) -> Tuple[np.ndarray, bool]:
    """
    Kavrama noktası (nesne merkezi) için eklem açıları: TCP = nokta - depth * yaklaşma.
    Yaklaşmanın yatay yönü kol düzlemine bağlı olduğundan sabit nokta yinelemesiyle çözülür.
    Başarı: IK yakınsadı ve parmaklar masaya girmiyor.
    """
    K = K or get_kinematics()
    roll = GRASP_ROLL if roll is None else roll
    grasp_point = np.asarray(grasp_point, dtype=np.float64)
    tcp = grasp_point.copy()
    q = None if q_init is None else np.asarray(q_init, dtype=np.float64)
    for _ in range(5):
        q, _, _ = K.ik_multi_start(tcp, tilt=tilt, roll=roll, q_init=q, seeds=seeds)
        _, R = K.fk(q)
        new_tcp = grasp_point - depth * K.approach_of(R)
        if np.linalg.norm(new_tcp - tcp) < 1e-4:
            break
        tcp = new_tcp
    q, ok, _ = K.ik_multi_start(tcp, tilt=tilt, roll=roll, q_init=q, seeds=seeds)
    ok = ok and finger_min_z(K, q) > TABLE_CLEARANCE
    return q, ok
