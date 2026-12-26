"""
MultiShapeRelationalTask için otomatik (scripted) gösterim politikası.

`pick_cube_task.scripted_actions` mantığının çok şekilli ilişkisel göreve genişletilmiş hali:
yaklaş -> kavra -> kaldır -> hedefin üstüne taşı -> indir -> bırak -> geri çekil -> bekle.

- Kinematik: `mahut_kol.robots.kinematics` (URDF ile birebir FK, eğim kısıtlı DLS IK). Eklem sayısı,
  limitler, servo hızı ve parmak geometrisi oradan gelir; kontrol frekansı ortamdan okunur.
- Eğim: GRASP_TILTS_DEG içinden planın tamamında (alma, taşıma, bırakma) çözülebilen ilk değer; taşıma
  boyunca sabit tutulur, böylece nesne dik bırakılır.
- Kavrama noktası nesne merkezinin biraz üstü. Parmakların açılma yönü bilek roll'u ile nesneye
  hizalanır: küpte yüzlere dik, prizmada bir parmak yan yüzde, öteki karşı köşede.
- Kıskaç (servo açısı, rad): yaklaşmada tam açık, sonra tam kapalı hedef (kuvvet sınırlı), bırakmada tam açık.
- Distractor'lar: taşıma yüksekliği tüm nesnelerin üstünden geçecek kadar; ortam hedef
  noktasını boş tutar.

Kullanım: `policy = MultiShapeScriptedPolicy(env.unwrapped); policy.reset(qpos); a = policy.act(qpos)`.
`policy.plan_error` boş değilse (ör. IK erişilemez) bölüm atlanmalıdır.
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from mahut_kol.envs.multi_shape_task import arm_heading, object_shape
from mahut_kol.envs.prism_mesh import prism_vertices
from mahut_kol.envs.shape_objects import PRISM_BASE_EDGE
from mahut_kol.robots.kinematics import (
    GRASP_TILTS_DEG,
    MahutKinematics,
    finger_min_z,
    get_kinematics,
    solve_grasp_ik,
)
from mahut_kol.robots.mahut_robot import GRIPPER_CLOSED, GRIPPER_OPEN, gripper_to_finger, robot_state

GRASP_DZ = 0.0045  # kavrama noktası = nesne merkezi + 4.5 mm
CARRY_Z_MIN = 0.085  # taşıma: kavrama noktası en az bu yükseklikte (masadaki nesnelerin üstünden geçer)
CARRY_CLEARANCE = 0.03  # taşıma: alma/bırakma noktalarının en az bu kadar üstü
PLACE_DZ = 0.004  # bırakma anında nesne alt yüzü hedefin bu kadar üstünde
PREGRASP_BACK = 0.055  # yaklaşma ekseni boyunca geri çekilme
PREGRASP_UP = 0.02
SPEED = 0.12  # m/s, kavrama noktasının ortalama hızı
JOINT_SPEED_RATIO = 0.8  # planlanan eklem hızının servo hız sınırına oranı
PICK_RAISE_MAX = 0.010  # m

# Prizmanın taban köşeleri nesne çerçevesinde; ağırlık merkezi orijinde
_PRISM_CORNERS = prism_vertices(PRISM_BASE_EDGE)[:3, :2]
PRISM_CORNER_YAWS = np.arctan2(_PRISM_CORNERS[:, 1], _PRISM_CORNERS[:, 0])
# Bir köşe ile karşı yüzün ortası, ağırlık merkezinden köşeye doğru (R - R/2) / 2 uzaktadır (R: köşe yarıçapı)
PRISM_CORNER_OFFSET = float(np.linalg.norm(_PRISM_CORNERS[0])) / 4


class Grasp(NamedTuple):
    """Alma, taşıma ve bırakmada değişmeyen kavrama."""

    tilt: float  # yaklaşma yönünün düşeyden açısı (rad)
    roll: float  # bilek roll'u (rad)
    side: float  # nesne merkezinin parmakların ortasından TCP +y yönünde kaçıklığı (m)


def _yaw_of(q_wxyz: Sequence[float]) -> float:
    w, x, y, z = q_wxyz
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _wrap(a: float) -> float:
    """Açıyı [-π, π) aralığına indirger."""
    return float((a + np.pi) % (2 * np.pi) - np.pi)


class MultiShapeScriptedPolicy:
    name = "scripted"

    def __init__(self, env, kin: Optional[MahutKinematics] = None):
        self.env = env  # unwrapped MultiShapeRelationalTask
        self.K = kin or get_kinematics()
        self.arm_dof = len(self.K.arm_joints)
        self.step_m = SPEED / env.control_freq
        self.max_joint_step = JOINT_SPEED_RATIO * self.K.max_velocity / env.control_freq
        self.plan: List[np.ndarray] = []
        self.phases: List[Tuple[str, int, int]] = []  # (ad, başlangıç, bitiş)
        self.i = 0
        self.plan_error: Optional[str] = None
        self.tilt: Optional[float] = None

    # ------------------------------------------------------------------
    def _state(self):
        e = self.env
        man = e.get_manipulated_object()
        p_obj = man.pose.p[0].cpu().numpy().astype(np.float64)
        yaw = _yaw_of(man.pose.q[0].cpu().numpy())
        tgt = e.get_relational_target_position()[0].cpu().numpy().astype(np.float64)
        return p_obj, yaw, tgt

    def _finger_alignment(self, shape: str, obj_yaw: float, q: Sequence[float]) -> Tuple[float, float]:
        """q duruşundaki kolla nesneyi tutmak için (roll, side); eşdeğer yönlerden en az roll isteyen.

        Prizma bir yüzünden ve karşı köşesinden tutulur, çünkü kenara paralel kapanan parmaklar eğik yüzlere
        basıp nesneyi elde döndürür. Köşe geniş pedli parmağa gelir ve onun dişleri arasına oturur; parmaklar
        simetrikse iki yön de adaydır. Köşe-yüz ortası ağırlık merkezinde olmadığından side sıfır değildir.
        """
        if shape == "cube":
            options = [(obj_yaw + k * np.pi / 2, 0.0) for k in range(4)]
        elif shape == "triangular_prism":
            corner_sides = [self.K.wide_finger_side] if self.K.wide_finger_side else [1, -1]
            options = [
                (obj_yaw + corner_yaw + (0.0 if corner_side > 0 else np.pi), -corner_side * PRISM_CORNER_OFFSET)
                for corner_yaw in PRISM_CORNER_YAWS
                for corner_side in corner_sides
            ]
        else:  # silindir her yönden aynı: parmaklar kol düzlemine dik açılsın
            p, _ = self.K.fk(q)
            options = [(arm_heading(p[0], p[1]) + sign * np.pi / 2, 0.0) for sign in (1, -1)]
        return min(((self._roll_toward(q, yaw), side) for yaw, side in options), key=lambda option: abs(option[0]))

    def _roll_toward(self, q: Sequence[float], yaw: float) -> float:
        """TCP +y'nin yatay izdüşümünü dünya yaw'ı `yaw` olan yöne çeviren roll açısı.

        roll = φ'de +y ekseni = cos φ · y0 + sin φ · z0 (y0, z0: roll = 0'daki TCP eksenleri).
        """
        _, R0 = self.K.fk(np.r_[np.asarray(q)[:-1], 0.0])
        y0, z0 = R0[:2, 1], R0[:2, 2]
        direction = np.array([np.cos(yaw), np.sin(yaw)])
        normal = np.array([-direction[1], direction[0]])
        roll = np.arctan2(-(y0 @ normal), z0 @ normal)
        if (np.cos(roll) * y0 + np.sin(roll) * z0) @ direction < 0:
            roll += np.pi
        return _wrap(roll)

    def _ik(self, G, grasp: Grasp, q_prev) -> Tuple[np.ndarray, bool]:
        return solve_grasp_ik(G, grasp.tilt, q_init=q_prev, roll=grasp.roll, side=grasp.side, K=self.K)

    def _line(self, G0, G1, grasp: Grasp, q_prev, finger, min_steps):
        """Kavrama noktasını G0'dan G1'e düz çizgide götüren eklem hedefleri."""
        G0, G1 = np.asarray(G0), np.asarray(G1)
        n = max(min_steps, int(np.ceil(np.linalg.norm(G1 - G0) / self.step_m)))
        out = []
        q = q_prev
        for k in range(1, n + 1):
            s = k / n
            s = 0.5 - 0.5 * np.cos(np.pi * s)  # yumuşak hız profili
            q, ok = self._ik(G0 + (G1 - G0) * s, grasp, q)
            if not ok:
                return None, q
            out.append(np.r_[q, finger])
        return out, q

    # ------------------------------------------------------------------
    def reset(self, qpos: Sequence[float]) -> None:
        self.i = 0
        self.plan, self.phases, self.plan_error = [], [], None
        q0 = np.asarray(qpos, dtype=np.float64)[: self.arm_dof]
        p_obj, yaw, tgt = self._state()
        shape = object_shape(self.env.manipulated_object_id)
        G_pick = p_obj + [0, 0, GRASP_DZ]
        # hedef: nesne merkezi hedefte olacak şekilde, biraz yukarıdan bırak
        G_place = tgt + [0, 0, GRASP_DZ + PLACE_DZ]

        for tilt_deg in GRASP_TILTS_DEG:
            tilt = np.radians(tilt_deg)
            plan, phases, err = self._build(q0, G_pick, G_place, yaw, shape, tilt)
            if err is None:
                self.plan, self.phases, self.tilt = plan, phases, tilt
                return
        self.plan_error = f"ik_unreachable ({err})"

    def _build(self, q0, G_pick, G_place, yaw, shape, tilt):
        plan: List[np.ndarray] = []
        phases = []

        def add(name, seg):
            # Servo hız sınırı: adımlar arası kol eklemi değişimi max_joint_step'i aşarsa ara adım ekle
            # (IK dal değişimi Kartezyen çizgide tek adımda ~0.35 rad sıçratabiliyor).
            dense, prev = [], plan[-1] if plan else np.r_[q0, GRIPPER_OPEN]
            for t in seg:
                k = int(np.ceil((np.abs(t - prev)[: self.arm_dof] / self.max_joint_step).max()))
                dense += [prev + (t - prev) * (i / k) for i in range(1, k)]
                dense.append(t)
                prev = t
            phases.append((name, len(plan), len(plan) + len(dense)))
            plan.extend(dense)

        # Roll parmak köşesini masaya indirebilir: kavrama noktası en fazla PICK_RAISE_MAX kadar
        # yükseltilerek denenir.
        err = "pick"
        for dz in np.arange(0.0, PICK_RAISE_MAX + 1e-9, 0.002):
            G = G_pick + [0, 0, dz]
            q_free, ok, _ = self.K.ik_multi_start(G, q0, tilt, tool=(self.K.grasp_depth, 0.0, 0.0))
            if not ok:
                continue
            grasp = Grasp(tilt, *self._finger_alignment(shape, yaw, q_free))
            q_pg, ok = self._ik(G, grasp, q_free)
            if ok:
                G_pick = G
                break
            err = "pick_roll_table"
        else:
            return None, None, err
        a = self.K.approach_of(self.K.fk(q_pg)[1])
        G_pre = G_pick - PREGRASP_BACK * a + [0, 0, PREGRASP_UP]
        q_pre, ok = self._ik(G_pre, grasp, q_pg)
        if not ok:
            return None, None, "pregrasp"

        # 1. Dinlenmeden ön-kavrama noktasına (eklem uzayında yumuşak)
        n = 40
        seg = []
        start = np.r_[q0, GRIPPER_OPEN]
        end = np.r_[q_pre, GRIPPER_OPEN]
        for k in range(1, n + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * k / n)
            seg.append(start + (end - start) * s)
        add("approach", seg)
        # 2. Yaklaşma ekseni boyunca nesneye in
        seg, q = self._line(G_pre, G_pick, grasp, q_pre, GRIPPER_OPEN, 15)
        if seg is None:
            return None, None, "descend_pick"
        add("descend_pick", seg + [seg[-1]] * 6)
        # 3. Kapat
        add(
            "close",
            [np.r_[q, f] for f in np.linspace(GRIPPER_OPEN, GRIPPER_CLOSED, 8)] + [np.r_[q, GRIPPER_CLOSED]] * 10,
        )
        # 4. Kaldır
        carry_z = max(CARRY_Z_MIN, G_pick[2] + CARRY_CLEARANCE, G_place[2] + CARRY_CLEARANCE)
        G_lift = np.r_[G_pick[:2], carry_z]
        seg, q = self._line(G_pick, G_lift, grasp, q, GRIPPER_CLOSED, 15)
        if seg is None:
            return None, None, "lift"
        add("lift", seg)
        # 5. Hedefin üstüne taşı
        G_above = np.r_[G_place[:2], carry_z]
        seg, q = self._line(G_lift, G_above, grasp, q, GRIPPER_CLOSED, 20)
        if seg is None:
            return None, None, "transport"
        add("transport", seg + [seg[-1]] * 6)
        # 6. İndir
        seg, q = self._line(G_above, G_place, grasp, q, GRIPPER_CLOSED, 20)
        if seg is None:
            return None, None, "descend_place"
        add("descend_place", seg + [seg[-1]] * 8)
        # 7. Bırak (tam aç)
        add(
            "release",
            [np.r_[q, f] for f in np.linspace(GRIPPER_CLOSED, GRIPPER_OPEN, 6)] + [np.r_[q, GRIPPER_OPEN]] * 8,
        )
        # 8. Geri çekil: yukarı (parmaklar nesneden dikey sıyrılsın), sonra yaklaşma ekseninin tersine
        a = self.K.approach_of(self.K.fk(q)[1])
        G_up = G_place + [0, 0, 0.045]
        seg, q = self._line(G_place, G_up, grasp, q, GRIPPER_OPEN, 12)
        if seg is None:
            return None, None, "retreat"
        G_back = G_up - 0.03 * a + [0, 0, 0.02]
        seg2, q2 = self._line(G_up, G_back, grasp, q, GRIPPER_OPEN, 8)
        if seg2 is not None:
            seg, q = seg + seg2, q2
        add("retreat", seg)
        # 9. Bekle (başarı için nesnenin durağanlaşması gerekir)
        add("hold", [seg[-1]] * 40)
        # Masaya girme son kontrolü
        for t in plan:
            if finger_min_z(self.K, t[: self.arm_dof], float(gripper_to_finger(t[self.arm_dof]))) < 0.0:
                return None, None, "table_collision"
        return [np.asarray(t, dtype=np.float32) for t in plan], phases, None

    def act(self, qpos: Sequence[float]) -> np.ndarray:
        if not self.plan:
            return robot_state(np.asarray(qpos, dtype=np.float32))
        a = self.plan[min(self.i, len(self.plan) - 1)]
        self.i += 1
        return a.copy()

    def phase_end(self, name: str) -> Optional[int]:
        for n, s, e in self.phases:
            if n == name:
                return e
        return None

    def __len__(self) -> int:
        return len(self.plan)
