"""
Kolun Denavit-Hartenberg (DH) parametreleri, URDF kinematiğinden türetilir (ölçü elle yazılmaz).

Klasik düzen: z_{i-1} ekseni i. eklemin eksenidir ve
    A_i = Rz(q_i + offset_i) · Tz(d_i) · Tx(a_i) · Rx(alpha_i),    TCP = base · A_1 · … · A_n · tool
Klasik kuralın serbest bıraktığı yerlerde seçim:
- Paralel eksenlerde ortak dikme her yere konabilir; d = 0 olacak yer alınır.
- x_i'nin yönü |offset_i| <= 90° olacak biçimde seçilir. Bu yüzden a_i negatif çıkabilir.
- Son çerçeve roll ekseni üzerinde, TCP'dedir; yönü bir önceki çerçeveyle aynıdır. `tool` onu URDF'in TCP
  çerçevesine çeviren sabit dönüşümdür.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Sequence

import numpy as np

from mahut_kol.robots.kinematics import MahutKinematics

PARALLEL_TOL = 1e-6  # rad: bundan küçük açı CAD gürültüsüdür, eksenler paralel sayılır
COINCIDENT_TOL = 1e-9  # m


@dataclass(frozen=True)
class DHRow:
    joint: str
    offset: float  # rad: teta_i = q_i + offset
    d: float  # m
    a: float  # m
    alpha: float  # rad


@dataclass(frozen=True)
class DHModel:
    rows: List[DHRow]
    base: np.ndarray  # dünya -> çerçeve 0
    tool: np.ndarray  # son çerçeve -> TCP

    def frames(self, q: Sequence[float]) -> List[np.ndarray]:
        """Çerçeve 0..n'nin dünyadaki 4x4 pozları."""
        frames = [self.base]
        for row, angle in zip(self.rows, q):
            frames.append(frames[-1] @ dh_matrix(angle + row.offset, row.d, row.a, row.alpha))
        return frames

    def fk(self, q: Sequence[float]) -> np.ndarray:
        """TCP'nin dünyadaki 4x4 pozu."""
        return self.frames(q)[-1] @ self.tool

    def modified_rows(self) -> List[DHRow]:
        """Craig (değiştirilmiş) düzeni: aynı sayılar, a ve alpha bir satır aşağı kayar (a_{i-1}, alpha_{i-1})."""
        before = [(0.0, 0.0)] + [(row.a, row.alpha) for row in self.rows]
        return [replace(row, a=a, alpha=alpha) for row, (a, alpha) in zip(self.rows, before)]


def dh_matrix(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1]])


def dh_model(K: MahutKinematics) -> DHModel:
    p, R, axes, points = (value[0] for value in K._fk(np.zeros((1, len(K.arm_joints)))))
    base = _base_frame(axes[0], points[0], K.base_pos)
    rows, frame = [], base
    for i, joint in enumerate(K.arm_joints):
        x_prev, z, origin = frame[:3, 0], frame[:3, 2], frame[:3, 3]
        if i + 1 < len(axes):
            z_next = axes[i + 1]
            normal, foot = _common_normal(z, origin, z_next, points[i + 1])
        else:  # son çerçeve: eksen aynı, başlangıç noktası TCP hizasında
            z_next = z
            normal, foot = np.zeros(3), origin + (p - origin) @ z * z
        a = np.linalg.norm(normal)
        if a > COINCIDENT_TOL:
            x = normal / a
        else:
            across = np.cross(z, z_next)
            x = x_prev if np.linalg.norm(across) < PARALLEL_TOL else across / np.linalg.norm(across)
        offset = _angle(x_prev, x, z)
        if abs(offset) > np.pi / 2 + PARALLEL_TOL:
            x, a = -x, -a
            offset = _angle(x_prev, x, z)
        rows.append(DHRow(joint, offset, float((foot - origin) @ z), float(a), _angle(z, z_next, x)))
        frame = frame @ dh_matrix(offset, rows[-1].d, rows[-1].a, rows[-1].alpha)
    tcp = np.eye(4)
    tcp[:3, :3], tcp[:3, 3] = R, p
    return DHModel(rows, base, np.linalg.inv(frame) @ tcp)


def _base_frame(z: np.ndarray, point: np.ndarray, base_pos: np.ndarray) -> np.ndarray:
    """Çerçeve 0: ilk eklemin ekseninde, robot tabanının hizasında; x ekseni dünyanın x'ine en yakın yönde."""
    x = np.eye(3)[0] - z[0] * z
    x /= np.linalg.norm(x)
    frame = np.eye(4)
    frame[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    frame[:3, 3] = point + (base_pos - point) @ z * z
    return frame


def _common_normal(z, origin, z_next, point_next):
    """İki eksenin ortak dikmesi: (z'den z_next'e vektör, z_next üzerindeki ayağı)."""
    between = point_next - origin
    cross = np.cross(z, z_next)
    if np.linalg.norm(cross) < PARALLEL_TOL:
        normal = between - between @ z * z
        return normal, origin + normal
    foot = point_next + np.cross(between, z) @ cross / (cross @ cross) * z_next
    return (between @ cross) / (cross @ cross) * cross, foot


def _angle(start: np.ndarray, end: np.ndarray, axis: np.ndarray) -> float:
    """`start`ı `axis` etrafında `end`e götüren açı, (-pi, pi]."""
    angle = np.arctan2(np.cross(start, end) @ axis, start @ end)
    return float(np.pi if angle < -np.pi + PARALLEL_TOL else angle)
