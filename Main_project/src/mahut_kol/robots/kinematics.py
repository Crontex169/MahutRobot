"""
Kolun tek tanımı ve URDF tabanlı saf numpy kinematiği (FK, IK).

Kaynak: `assets/urdf/mahut_kol.urdf` ve yanındaki aynı adlı `.json` (ikisini de scripts/mjcf_to_urdf.py
yazar). Kolu bilmesi gereken her modül (ortam, teleop, kayıt, gerçek kol sürücüsü) buradan okur:
- URDF: eklem zinciri, adlar, limitler, servo torku ve hızı, parmak çarpışma şekilleri, TCP.
- JSON: URDF'in anlatamadığı kıskaç verisi (servo açısı -> parmak kayması tablosu, kavrama derinliği).
MAHUT_URDF ortam değişkeni başka bir URDF gösterirse o kol kullanılır (tasarım denemek için).

Eklem sayısı ve ölçüler serbesttir; kol şu sözleşmeye uymalıdır (uymazsa MahutKinematics hata verir):
- TCP (`link_gripper_center`) çerçevesi: +x yaklaşma (parmak ucu) yönü, +y parmakların açılma doğrultusu.
- Zincirin son hareketli eklemi roll'dur: ekseni TCP'den geçer ve +x'e paraleldir. Böylece roll TCP
  konumunu ve yaklaşma yönünü değiştirmez, yalnızca parmakların açılma doğrultusunu çevirir.
- Roll'dan önce en az 4 eklem vardır: konum (3) + yaklaşma eğimi (1).
- TCP ile aynı linke bağlı, TCP ±y boyunca karşılıklı kayan iki parmak vardır.

IK: sönümlü en küçük kareler (DLS). Görev: kavrama noktasının konumu ve isteğe bağlı eğim. Bütün
başlangıç duruşları tek numpy yığınında birlikte çözülür; ulaşılamayan hedef bu yüzden ucuza elenir.
SAPIEN'deki TCP pozuyla birebir aynıdır (bkz. tests/test_vla_env_rules.py).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_URDF = os.path.abspath(
    os.environ.get("MAHUT_URDF") or os.path.join(os.path.dirname(__file__), "../assets/urdf/mahut_kol.urdf")
)

# Robotun dünya çerçevesindeki taban pozu (ortamların _load_agent'ında kullanılan değer).
ROBOT_BASE_POS = np.array([0.0, 0.0, 0.0])  # taban masa üstünde, joint0 ekseni orijinde

TCP_LINK = "link_gripper_center"

# IK ayarları
IK_ITERS = 150
IK_DAMPING = 1e-3
IK_TILT_WEIGHT = 0.05  # m/rad: eğim hatasının konum hatasına göre ağırlığı
IK_POS_TOL = 1e-3  # m
IK_TILT_TOL = np.radians(3.0)
IK_STALL_ITERS = 25  # hata bu kadar yinelemede %1 bile azalmıyorsa o başlangıç bırakılır
IK_SEED_LEVELS = 4  # çoklu başlangıçta eklem başına ızgara noktası


def _rpy_to_mat(rpy: Sequence[float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _axis_angle(axis: np.ndarray, angle) -> np.ndarray:
    """Birim eksen etrafında dönüş (Rodrigues). angle: skaler -> (3, 3); (N,) -> (N, 3, 3)."""
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = np.asarray(angle, dtype=np.float64)[..., None, None]
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


@dataclass(eq=False)
class _Joint:
    name: str
    type: str
    parent: str
    child: str
    origin_R: np.ndarray
    origin_p: np.ndarray
    axis: np.ndarray  # birim vektör
    lower: float
    upper: float
    effort: float  # Nm (prizmatikte N)
    velocity: float  # rad/s (prizmatikte m/s)


def _floats(text: str) -> List[float]:
    return [float(v) for v in text.split()]


def _origin(element: ET.Element) -> Tuple[np.ndarray, np.ndarray]:
    """<origin> öğesinin (dönüş matrisi, öteleme) karşılığı; öğe yoksa birim dönüşüm."""
    origin = element.find("origin")
    if origin is None:
        return np.eye(3), np.zeros(3)
    return _rpy_to_mat(_floats(origin.get("rpy", "0 0 0"))), np.array(_floats(origin.get("xyz", "0 0 0")))


def _parse_urdf(path: str) -> List[_Joint]:
    joints = []
    for element in ET.parse(path).getroot().findall("joint"):
        rotation, translation = _origin(element)
        axis_element = element.find("axis")
        axis = np.array(_floats(axis_element.get("xyz")) if axis_element is not None else [1.0, 0.0, 0.0])
        limit_element = element.find("limit")
        limits = {} if limit_element is None else limit_element.attrib
        joints.append(
            _Joint(
                name=element.get("name"),
                type=element.get("type"),
                parent=element.find("parent").get("link"),
                child=element.find("child").get("link"),
                origin_R=rotation,
                origin_p=translation,
                axis=axis / np.linalg.norm(axis),
                lower=float(limits.get("lower", 0)),
                upper=float(limits.get("upper", 0)),
                effort=float(limits.get("effort", 0)),
                velocity=float(limits.get("velocity", 0)),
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
    """Bir kolun URDF + JSON tanımı ve TCP ileri/ters kinematiği (dünya çerçevesinde)."""

    def __init__(self, urdf_path: Optional[str] = None, base_pos: Sequence[float] = ROBOT_BASE_POS):
        self.urdf_path = os.path.abspath(urdf_path or DEFAULT_URDF)
        self.base_pos = np.asarray(base_pos, dtype=np.float64)
        joints = _parse_urdf(self.urdf_path)
        self.chain = _chain(joints, TCP_LINK)
        arm = [joint for joint in self.chain if joint.type != "fixed"]
        self.fingers = [joint for joint in joints if joint.type != "fixed" and joint not in arm]
        self._check_contract(arm)

        self.arm_joints = tuple(joint.name for joint in arm)
        self.q_min = np.array([joint.lower for joint in arm])
        self.q_max = np.array([joint.upper for joint in arm])
        self.max_torque = np.array([joint.effort for joint in arm])
        self.max_velocity = np.array([joint.velocity for joint in arm])

        gripper = json.loads(Path(self.urdf_path).with_suffix(".json").read_text(encoding="utf-8"))["gripper"]
        self.gripper_servo_rad = np.array(gripper["servo_rad"])
        self.gripper_finger_m = np.array(gripper["finger_m"])
        self.grasp_depth = float(gripper["grasp_depth_m"])  # nesne merkezinin TCP'den yaklaşma yönünde uzaklığı
        self._check_gripper_map()

    def _check_contract(self, arm: List[_Joint]) -> None:
        """Modül açıklamasındaki sözleşme; IK ve planlayıcı bunlara dayanır."""
        if len(arm) < 5:
            raise ValueError(f"Kolda en az 5 eklem gerekir (4 + roll), bulunan: {[joint.name for joint in arm]}")
        p, R, axes, origins = self._fk(np.zeros((1, len(arm))))
        roll_axis = axes[0, -1]
        if roll_axis @ R[0, :, 0] < 0.9999 or np.linalg.norm(np.cross(roll_axis, p[0] - origins[0, -1])) > 1e-3:
            raise ValueError(f"Son kol eklemi ({arm[-1].name}) TCP'den geçen ve TCP +x'e paralel bir roll olmalı")
        tcp = self.chain[-1]
        finger_mounts = [(joint.type, joint.parent) for joint in self.fingers]
        if tcp.type != "fixed" or finger_mounts != [("prismatic", tcp.parent)] * 2:
            names = [joint.name for joint in self.fingers]
            raise ValueError(f"TCP ile aynı linkte iki prizmatik parmak beklenir: {names}")
        slide_y = [(tcp.origin_R.T @ joint.origin_R @ joint.axis)[1] for joint in self.fingers]
        if min(np.abs(slide_y)) < 0.9999 or slide_y[0] * slide_y[1] > 0:
            raise ValueError("Parmaklar TCP ±y boyunca karşılıklı kaymalı")

    def _check_gripper_map(self) -> None:
        rad, m = self.gripper_servo_rad, self.gripper_finger_m
        if rad.shape != m.shape or np.any(np.diff(rad) <= 0) or np.any(np.diff(m) <= 0):
            raise ValueError("Kıskaç tablosu (servo_rad, finger_m) eşit uzunlukta ve artan olmalı")
        for joint in self.fingers:
            if not np.allclose([m[0], m[-1]], [joint.lower, joint.upper], atol=1e-6):
                raise ValueError(f"Kıskaç tablosunun uçları {joint.name} limitleriyle aynı değil: {m[0]}, {m[-1]}")

    # ------------------------------------------------------------------
    def _fk(self, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Yığın FK, Q (N, n): TCP konumu (N, 3), dönüşü (N, 3, 3), eklem eksenleri ve konumları (N, n, 3)."""
        R = np.broadcast_to(np.eye(3), (len(Q), 3, 3))
        p = np.broadcast_to(self.base_pos, (len(Q), 3))
        axes, origins = [], []
        for joint in self.chain:
            p = p + R @ joint.origin_p
            R = R @ joint.origin_R
            if joint.type != "fixed":
                angle = Q[:, len(axes)]
                axes.append(R @ joint.axis)
                origins.append(p)
                R = R @ _axis_angle(joint.axis, angle)
        return p, R, np.stack(axes, axis=1), np.stack(origins, axis=1)

    def fk_batch(self, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Q: (N, n) -> (TCP konumları (N, 3), yaklaşma yönleri (N, 3))."""
        p, R, _, _ = self._fk(np.asarray(Q, dtype=np.float64))
        return p, R[:, :, 0]

    def fk(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """(TCP konumu, TCP dönüş matrisi). q: kol eklemleri."""
        p, R, _, _ = self._fk(np.asarray(q, dtype=np.float64)[None])
        return p[0], R[0]

    def approach_of(self, R: np.ndarray) -> np.ndarray:
        """Kıskacın parmak ucu yönü (dünya çerçevesinde)."""
        return R[:, 0]

    def tilt_of(self, q: Sequence[float]) -> float:
        """Yaklaşma yönünün düşeyden (aşağı) açısı (radyan)."""
        _, R = self.fk(q)
        return float(np.arccos(np.clip(-self.approach_of(R)[2], -1.0, 1.0)))

    # ------------------------------------------------------------------
    def ik(
        self,
        target_pos: Sequence[float],
        q_init: Sequence[float],
        tilt: Optional[float] = None,
        roll: Optional[float] = None,
        tool: Sequence[float] = (0.0, 0.0, 0.0),
        n_iters: int = IK_ITERS,
    ) -> Tuple[np.ndarray, bool, float]:
        """
        q_init'ten tek başlangıçlı IK. Dönüş: (q, yakınsadı_mı, konum_hatası_m).

        tilt: yaklaşma yönünün düşeyden açısı (radyan); verilmezse yalnızca konum çözülür. Yatay bileşen
            serbesttir, çünkü kolun düzlemi hedefe göre belirlenir.
        roll: roll eklemi hedefi (radyan, limite kırpılır); verilmezse q_init'teki değer kalır.
        tool: hedefe götürülecek nokta, TCP çerçevesinde (m).
        """
        Q, ok, err = self._solve(target_pos, np.asarray(q_init, dtype=np.float64)[None], tilt, roll, tool, n_iters)
        return Q[0], bool(ok[0]), float(err[0])

    def ik_multi_start(
        self,
        target_pos: Sequence[float],
        q_init: Optional[Sequence[float]] = None,
        tilt: Optional[float] = None,
        roll: float = 0.0,
        tool: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> Tuple[np.ndarray, bool, float]:
        """
        Önce q_init'ten; olmazsa eklem uzayını kaplayan başlangıçların hepsinden çözer ve q_init'e (yoksa
        eklem aralığı ortasına) en yakın çözümü döner. Çözüm yoksa en küçük hatalı duruş döner.
        """
        if q_init is not None:
            q, ok, err = self.ik(target_pos, q_init, tilt, roll, tool)
            if ok:
                return q, ok, err
        Q, ok, err = self._solve(target_pos, self._seeds(target_pos), tilt, roll, tool, IK_ITERS)
        if ok.any():
            near = (self.q_min + self.q_max) / 2 if q_init is None else np.asarray(q_init, dtype=np.float64)
            distance = np.linalg.norm(Q[:, :-1] - near[:-1], axis=1)
            i = int(np.argmin(np.where(ok, distance, np.inf)))
        else:
            i = int(np.argmin(err))
        return Q[i], bool(ok[i]), float(err[i])

    def _seeds(self, target_pos: Sequence[float]) -> np.ndarray:
        """
        Başlangıç duruşları: ilk eklem hedefe döner, aradaki eklemler limitleri arasında eşit aralıklı ızgara.
        Kolun tabanın üstünden arkaya katlanarak ulaştığı duruşlar bu yüzden aranmaz.
        """
        levels = (np.arange(IK_SEED_LEVELS) + 0.5) / IK_SEED_LEVELS
        middle = [lo + (hi - lo) * levels for lo, hi in zip(self.q_min[1:-1], self.q_max[1:-1])]
        grid = np.array(list(itertools.product(*middle)))
        bearing = np.arctan2(target_pos[1] - self.base_pos[1], target_pos[0] - self.base_pos[0])
        return np.column_stack([np.full(len(grid), bearing), grid, np.zeros(len(grid))])

    def _solve(self, target_pos, Q, tilt, roll, tool, n_iters) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Q'nun her satırından (N, n) DLS. Dönüş: (duruşlar (N, n), yakınsadı (N,), konum hatası (N,))."""
        target = np.asarray(target_pos, dtype=np.float64)
        tool = np.asarray(tool, dtype=np.float64)
        Q = np.array(Q, dtype=np.float64)
        if roll is not None:
            Q[:, -1] = roll
        Q = np.clip(Q, self.q_min, self.q_max)
        lo, hi = self.q_min[:-1], self.q_max[:-1]

        active = np.arange(len(Q))  # henüz yakınsamamış ve ilerleyen başlangıçlar
        best = np.full(len(Q), np.inf)
        stalled = np.zeros(len(Q), dtype=int)
        for _ in range(n_iters):
            err, J = self._task_error(Q[active], target, tilt, tool)
            norm = np.linalg.norm(err, axis=1)
            improved = norm < 0.99 * best[active]
            best[active] = np.where(improved, norm, best[active])
            stalled[active] = np.where(improved, 0, stalled[active] + 1)
            going = (norm >= 1e-5) & (stalled[active] < IK_STALL_ITERS)
            if not going.any():
                break
            err, J, active = err[going], J[going], active[going]
            JT = J.swapaxes(1, 2)
            damped = J @ JT + IK_DAMPING**2 * np.eye(J.shape[1])
            dq = (JT @ np.linalg.solve(damped, err[..., None]))[..., 0]
            Q[active, :-1] = np.clip(Q[active, :-1] + dq, lo, hi)

        p, R, _, _ = self._fk(Q)
        pos_error = np.linalg.norm(target - (p + R @ tool), axis=1)
        ok = pos_error < IK_POS_TOL
        if tilt is not None:
            ok &= np.abs(np.arccos(np.clip(-R[:, 2, 0], -1, 1)) - tilt) < IK_TILT_TOL
        return Q, ok, pos_error

    def _task_error(self, Q, target, tilt, tool) -> Tuple[np.ndarray, np.ndarray]:
        """Görev hatası (N, k) ve roll dışındaki eklemlere göre Jacobian (N, k, n - 1)."""
        p, R, axes, origins = self._fk(Q)
        axes, origins = axes[:, :-1], origins[:, :-1]
        point = p + R @ tool
        err = target - point
        J = np.cross(axes, point[:, None] - origins)
        if tilt is not None:
            # Tek skaler kısıt: yaklaşma yönünün düşey bileşeni a_z = -cos(tilt); da/dq_i = eksen_i x a
            approach = R[:, :, 0]
            err = np.concatenate([err, IK_TILT_WEIGHT * (-np.cos(tilt) - approach[:, 2:])], axis=1)
            J = np.concatenate([J, IK_TILT_WEIGHT * np.cross(axes, approach[:, None])[..., 2:]], axis=2)
        return err, J.swapaxes(1, 2)

    # ------------------------------------------------------------------
    @cached_property
    def fingerprint(self) -> str:
        """Kolun geometrisi, limitleri ve kıskaç tablosunun özeti: veri kümesinin hangi kolla toplandığını söyler.

        Dosyadan değil, 4 ondalığa (0.1 mm, 1e-4 rad) yuvarlanmış değerlerden hesaplanır; satır sonları ve
        üretecin sayısal gürültüsü özeti değiştirmez.
        """
        values = [self.gripper_servo_rad, self.gripper_finger_m, [self.grasp_depth]]
        for joint in (*self.chain, *self.fingers):
            values += [joint.origin_p, joint.origin_R.ravel(), joint.axis, [joint.lower, joint.upper]]
        rounded = np.rint(np.concatenate(values) * 1e4).astype("<i8")
        return hashlib.sha1(rounded.tobytes()).hexdigest()[:12]

    @cached_property
    def finger_shapes(self) -> List[Tuple[List[np.ndarray], np.ndarray]]:
        """
        Parmak başına (her çarpışma şeklinin köşeleri, kayma ekseni), TCP çerçevesinde ve parmak eklemi 0 iken.
        Mesh'lerde dışbükey zarf alınır; SAPIEN de çarpışmada onu kullanır.
        """
        links = {link.get("name"): link for link in ET.parse(self.urdf_path).getroot().findall("link")}
        tcp = self.chain[-1]
        fingers = []
        for joint in self.fingers:
            in_parent = [
                self._collision_vertices(collision) @ joint.origin_R.T + joint.origin_p
                for collision in links[joint.child].findall("collision")
            ]
            axis = tcp.origin_R.T @ joint.origin_R @ joint.axis
            fingers.append(([(vertices - tcp.origin_p) @ tcp.origin_R for vertices in in_parent], axis))
        return fingers

    @cached_property
    def finger_hulls(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Parmak başına (bütün şekillerinin köşeleri, kayma ekseni); bkz. finger_shapes."""
        return [(np.vstack(shapes), axis) for shapes, axis in self.finger_shapes]

    @cached_property
    def contact_depth(self) -> float:
        """Parmakların nesneye değdiği yerin TCP'den yaklaşma yönünde uzaklığı (m).

        Parmakların en önce kapanan yüzeylerinden kavrama noktasına en yakın olanı. Düz ped kavrama noktasını
        da kapsadığından orada tutar; V biçimli parmak nesneye yalnızca ucuyla değer.
        """
        depths = []
        for shapes, axis in self.finger_shapes:
            front = max((vertices @ axis).max() for vertices in shapes)
            for vertices in shapes:
                face = vertices[vertices @ axis > front - 1e-4, 0]
                if len(face):
                    depths.append(np.clip(self.grasp_depth, face.min(), face.max()))
        return float(min(depths, key=lambda depth: abs(depth - self.grasp_depth)))

    def _collision_vertices(self, collision: ET.Element) -> np.ndarray:
        """Bir <collision> kutusunun ya da mesh zarfının köşeleri, link çerçevesinde."""
        rotation, translation = _origin(collision)
        box = collision.find("geometry/box")
        if box is not None:
            half_sizes = np.array(_floats(box.get("size"))) / 2
            vertices = np.array(list(itertools.product(*[(-half, half) for half in half_sizes])))
        else:
            import trimesh

            mesh = collision.find("geometry/mesh")
            scale = np.array(_floats(mesh.get("scale", "1 1 1")))
            mesh_path = os.path.normpath(os.path.join(os.path.dirname(self.urdf_path), mesh.get("filename")))
            vertices = trimesh.load(mesh_path, force="mesh").convex_hull.vertices * scale
        return vertices @ rotation.T + translation

    @cached_property
    def wide_finger_side(self) -> int:
        """Pedi TCP z boyunca daha geniş olan parmağın tarafı (TCP +y: 1, -y: -1); genişlikler eşitse 0."""
        widths = [np.ptp(vertices[:, 2]) for vertices, _ in self.finger_hulls]
        if abs(widths[0] - widths[1]) < 1e-3:
            return 0
        vertices, _ = self.finger_hulls[int(np.argmax(widths))]
        return int(np.sign(vertices[:, 1].mean()))


@lru_cache(maxsize=1)
def get_kinematics() -> MahutKinematics:
    """DEFAULT_URDF'teki kolun paylaşılan nesnesi."""
    return MahutKinematics()


# ---------------------------------------------------------------------------
# Kavrama noktası tabanlı IK (çalışma alanı hesabı, scripted demolar, teleop)
# ---------------------------------------------------------------------------

# Denenecek kavrama eğimleri (yaklaşma yönünün düşeyle açısı, derece), tercih sırasıyla. Dik kavrama önce
# gelir; uzak noktalar eğim ister. Parmağı masaya sokan eğimler solve_grasp_ik'te elenir.
GRASP_TILTS_DEG = (0, 10, 20, 30)
TABLE_CLEARANCE = 0.002


def finger_points_world(K: MahutKinematics, q: Sequence[float], finger_q: float = 0.0) -> np.ndarray:
    """Parmak zarf köşeleri (dünya çerçevesi), parmak eklemleri finger_q (m) iken."""
    p, R = K.fk(q)
    return np.vstack([(vertices + finger_q * axis) @ R.T + p for vertices, axis in K.finger_hulls])


def finger_min_z(K: MahutKinematics, q: Sequence[float], finger_q: float = 0.0) -> float:
    """Parmakların dünya çerçevesindeki en alçak noktası (masa üstü z = 0)."""
    return float(finger_points_world(K, q, finger_q)[:, 2].min())


def solve_grasp_ik(
    grasp_point: Sequence[float],
    tilt: float,
    q_init: Optional[Sequence[float]] = None,
    roll: float = 0.0,
    side: float = 0.0,
    K: Optional[MahutKinematics] = None,
) -> Tuple[np.ndarray, bool]:
    """
    Kavrama noktasını (nesne merkezi) parmakların arasına getiren eklem açıları.
    side: nesne merkezinin parmakların ortasından TCP +y yönünde kaçıklığı (m).
    Başarı: IK yakınsadı, roll eklem limitinde ve parmaklar masaya girmiyor.

    Kıskaç eğikken nesnenin dik ekseni parmakların değdiği derinlikte (contact_depth) yana kayar ve iki dişli
    parmağın yalnızca bir dişi değer; nesne kalan iki temas noktasının çevresinde döner. Bu yüzden kavrama
    noktası temas yerinin tam üstüne getirilir; parmakların yüksekliği değişmez.
    """
    K = K or get_kinematics()
    q, ok, _ = K.ik_multi_start(grasp_point, q_init, tilt, roll, tool=(K.grasp_depth, side, 0.0))
    if ok and K.contact_depth != K.grasp_depth:
        up = K.fk(q)[1][2]  # dünya düşeyi, TCP çerçevesinde
        height = (K.grasp_depth - K.contact_depth) * up[0]  # kavrama noktasının temas yerinden yüksekliği
        q, ok, _ = K.ik(grasp_point, q, tilt, roll, tool=np.array([K.contact_depth, side, 0.0]) + height * up)
    return q, ok and abs(q[-1] - roll) < 1e-6 and finger_min_z(K, q) > TABLE_CLEARANCE


# ---------------------------------------------------------------------------
# Dinlenme duruşu: simülasyonda bölüm başı, gerçek kolda sürücünün start() hedefi
# ---------------------------------------------------------------------------

# TCP'nin yeri (m) ve kıskacın düşeyden eğimi; eklem değerleri kola göre IK ile bulunur.
REST_TCP_POS = (0.17, 0.0, 0.12)
REST_TILT_DEG = 25.0


def rest_posture(K: Optional[MahutKinematics] = None) -> List[float]:
    """Kol eklemlerinin dinlenme açıları (rad); bilek roll'u 0."""
    q, ok, _ = (K or get_kinematics()).ik_multi_start(REST_TCP_POS, tilt=np.radians(REST_TILT_DEG))
    if not ok:
        raise RuntimeError(
            f"Dinlenme duruşu bu kolla ulaşılamıyor: REST_TCP_POS {REST_TCP_POS}, REST_TILT_DEG {REST_TILT_DEG}. "
            "robots/kinematics.py içinde kolun ulaşabileceği bir duruş seçin."
        )
    return (np.round(q, 2) + 0.0).tolist()  # + 0.0: yuvarlamadan kalan -0.0'ı siler
