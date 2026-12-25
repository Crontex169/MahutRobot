"""
MultiShapeRelationalTask için otomatik (scripted) gösterim politikası.

yaklaş -> kavra -> kaldır -> hedefin üstüne taşı -> indir -> bırak -> geri çekil -> bekle.

- Kinematik: `mahut_kol.robots.kinematics` (URDF ile birebir FK, eğim kısıtlı DLS IK).
- Kıskaç düşeyden 0–30° eğik yaklaşır. Eğim hem alma hem bırakma noktasında çözülebilen
  TILT_ORDER_DEG içinden seçilir; taşıma boyunca sabit tutulur, böylece nesne dik bırakılır.
- Şekle göre: kavrama noktası nesne merkezinin biraz üstü; parmak ekseni kol düzlemine dik
  (ortam yaw'ı buna göre hizalı spawn eder, ± 15° gürültü). Prizmada taban kenarı parmak
  eksenine paralel. Kalan yaw sapması bilek roll'u (joint4) ile kesin olarak telafi edilir
  (use_roll=True varsayılan; eğik yaklaşımda parmak ekseni yataydan biraz sapar).
  joint4 = 0'da parmaklar yatay; kıskaç 180° simetrik (wrap_roll).
- Kıskaç (servo açısı, rad): yaklaşmada tam açık, kapatmada 2.094 (kuvvet sınırlı), bırakmada tam açık.
- Distractor'lar: taşıma yüksekliği tüm nesnelerin üstünden geçecek kadar; ortam hedef
  noktasını boş tutar.

Kullanım: `policy = MultiShapeScriptedPolicy(env.unwrapped); policy.reset(qpos); a = policy.act(qpos)`.
`policy.plan_error` boş değilse (ör. IK erişilemez) bölüm atlanmalıdır.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from mahut_kol.envs.multi_shape_task import arm_heading, object_shape, yaw_from_quat
from mahut_kol.robots.kinematics import (
    GRASP_ROLL,
    GRASP_TILTS_DEG,
    TABLE_CLEARANCE,
    MahutKinematics,
    finger_min_z,
    get_kinematics,
    solve_grasp_ik,
    wrap_roll,
)
from mahut_kol.robots.mahut_robot import ARM_MAX_VEL, GRIPPER_CLOSED, GRIPPER_OPEN, gripper_to_finger, robot_state

FINGER_PREGRASP = GRIPPER_OPEN  # tam açık yaklaş (27 mm)
FINGER_CLOSE = GRIPPER_CLOSED   # kapat (kuvvet sınırlı; 25 mm nesneye uç V'sinde temas ~0.1-0.3 rad)
FINGER_RELEASE = GRIPPER_OPEN   # bırakma: < GRIPPER_RELEASED_RAD
GRASP_DZ = 0.0045         # kavrama noktası = nesne merkezi + 4.5 mm
CARRY_Z_MIN = 0.085       # taşıma: kavrama noktası en az bu yükseklikte (nesne altı ~6.8 cm,
                          # 25 mm'lik nesnelerin ~4.3 cm üstünden geçer)
CARRY_CLEARANCE = 0.03    # taşıma: alma/bırakma noktalarının en az bu kadar üstü
PLACE_DZ = 0.004          # bırakma anında nesne alt yüzü hedefin bu kadar üstünde
PREGRASP_BACK = 0.055     # yaklaşma ekseni boyunca geri çekilme
PREGRASP_UP = 0.02
SPEED = 0.006             # m / kontrol adımı (20 Hz -> 12 cm/s)
TILT_ORDER_DEG = GRASP_TILTS_DEG
PICK_RAISE_MAX = 0.010    # m; parmak köşesi masaya değiyorsa kavrama noktası en çok bu kadar yükseltilir
PICK_RAISE_STEP = 0.002
RETREAT_UP = 0.045        # bırakınca önce dikey sıyrılma, sonra RETREAT_BACK kadar geri ve biraz yukarı
RETREAT_BACK = 0.03
RETREAT_BACK_UP = 0.02
MAX_JOINT_STEP = 0.8 * ARM_MAX_VEL / 20  # rad / kontrol adımı (20 Hz), servo hızının %80'i

# Aşama süreleri (kontrol adımı, 20 Hz). *_MIN_STEPS: kısa mesafede bile en az bu kadar adım;
# *_SETTLE_STEPS: hareketin sonunda servo gecikmesinin kapanması için aynı hedefte bekleme.
APPROACH_STEPS = 40
DESCEND_PICK_MIN_STEPS, DESCEND_PICK_SETTLE_STEPS = 15, 6
CLOSE_STEPS, CLOSE_SETTLE_STEPS = 8, 10
LIFT_MIN_STEPS = 15
TRANSPORT_MIN_STEPS, TRANSPORT_SETTLE_STEPS = 20, 6
DESCEND_PLACE_MIN_STEPS, DESCEND_PLACE_SETTLE_STEPS = 20, 8
RELEASE_STEPS, RELEASE_SETTLE_STEPS = 6, 8
RETREAT_UP_MIN_STEPS, RETREAT_BACK_MIN_STEPS = 12, 8
HOLD_STEPS = 40           # başarı için nesnenin durağanlaşması gerekir


def _wrap(angle: float, period: float) -> float:
    """Açıyı [-period/2, period/2) aralığına indirger."""
    return float((angle + period / 2) % period - period / 2)


def _limit_joint_step(segment: List[np.ndarray], previous: np.ndarray) -> List[np.ndarray]:
    """Servo hız sınırı: iki hedef arası kol eklemi değişimi MAX_JOINT_STEP'i aşarsa ara adım ekler.

    IK dal değişimi Kartezyen çizgide tek adımda ~0.35 rad sıçratabiliyor.
    """
    dense = []
    for target in segment:
        n = int(np.ceil(np.abs(target[:5] - previous[:5]).max() / MAX_JOINT_STEP))
        dense += [previous + (target - previous) * (i / n) for i in range(1, n)]
        dense.append(target)
        previous = target
    return dense


def _move_gripper(q: np.ndarray, start: float, end: float, steps: int, settle_steps: int) -> List[np.ndarray]:
    """Kol sabitken kıskacı start'tan end'e götürür, sonra settle_steps adım bekler."""
    return [np.r_[q, angle] for angle in np.linspace(start, end, steps)] + [np.r_[q, end]] * settle_steps


class MultiShapeScriptedPolicy:
    name = "scripted"

    def __init__(self, env, kin: Optional[MahutKinematics] = None, use_roll: bool = True):
        self.env = env  # unwrapped MultiShapeRelationalTask
        self.K = kin or get_kinematics()
        self.use_roll = use_roll
        self.plan: List[np.ndarray] = []
        self.phases: List[Tuple[str, int, int]] = []  # (ad, başlangıç, bitiş)
        self.i = 0
        self.plan_error: Optional[str] = None
        self.tilt: Optional[float] = None

    # ------------------------------------------------------------------
    def _state(self):
        """(nesne konumu, nesne yaw'ı, hedef konum)"""
        pose = self.env.get_manipulated_object().pose
        obj_pos = pose.p[0].cpu().numpy().astype(np.float64)
        yaw = yaw_from_quat(pose.q[0].cpu().numpy())
        target = self.env.get_relational_target_position()[0].cpu().numpy().astype(np.float64)
        return obj_pos, yaw, target

    def _roll_for(self, shape: str, obj_yaw: float, q: Sequence[float]) -> float:
        """Parmak ekseninin yatay izdüşümünü nesne yüzlerine dik hizalayan joint4 açısı.

        Küp: parmak ekseni bir yüz normaline (yaw mod 90°); prizma: taban kenarına (yerel x,
        yaw mod 120°) paralel. Roll TCP konumunu/yaklaşmayı değiştirmez; joint4 = φ'de parmak
        ekseni = cos φ · y0 + sin φ · z0 (y0, z0: joint4 = 0'daki TCP eksenleri).
        """
        if not self.use_roll or shape == "cylinder":
            return GRASP_ROLL
        p, R0 = self.K.fk(np.r_[np.asarray(q)[:4], 0.0])
        base = arm_heading(p[0], p[1]) + np.pi / 2  # GRASP_ROLL'deki parmak yönü
        period = np.pi / 2 if shape == "cube" else 2 * np.pi / 3
        finger_yaw = base + _wrap(obj_yaw - base, period)  # kapanma ekseninin istenen yönü
        normal = np.array([-np.sin(finger_yaw), np.cos(finger_yaw), 0.0])
        return wrap_roll(float(np.arctan2(-(R0[:, 1] @ normal), R0[:, 2] @ normal)))

    def _ik(self, G, tilt, q_prev, roll) -> Tuple[np.ndarray, bool]:
        return solve_grasp_ik(G, tilt, q_init=q_prev, roll=roll, K=self.K)

    def _line(self, G0, G1, tilt, q_prev, roll, finger, min_steps):
        """Kavrama noktasını G0'dan G1'e düz çizgide götüren eklem hedefleri: (hedefler ya da None, son q)."""
        n = max(min_steps, int(np.ceil(np.linalg.norm(G1 - G0) / SPEED)))
        targets = []
        q = q_prev
        for k in range(1, n + 1):
            s = k / n
            s = 0.5 - 0.5 * np.cos(np.pi * s)  # yumuşak hız profili
            q, ok = self._ik(G0 + (G1 - G0) * s, tilt, q, roll)
            if not ok:
                return None, q
            targets.append(np.r_[q, finger])
        return targets, q

    # ------------------------------------------------------------------
    def reset(self, qpos: Sequence[float]) -> None:
        self.i = 0
        self.plan, self.phases, self.plan_error = [], [], None
        q0 = np.asarray(qpos, dtype=np.float64)[:5]
        obj_pos, yaw, target = self._state()
        shape = object_shape(self.env.manipulated_object_id)
        G_pick = obj_pos + [0, 0, GRASP_DZ]
        # hedef: nesne merkezi hedefte olacak şekilde, biraz yukarıdan bırak
        G_place = target + [0, 0, GRASP_DZ + PLACE_DZ]

        for tilt_deg in TILT_ORDER_DEG:
            tilt = np.radians(tilt_deg)
            plan, phases, error = self._build(q0, G_pick, G_place, yaw, shape, tilt)
            if error is None:
                self.plan, self.phases, self.tilt = plan, phases, tilt
                return
        self.plan_error = f"ik_unreachable ({error})"

    def _find_pick(self, q0, G_pick, yaw, shape, tilt):
        """(kavrama noktası, eklem açıları, None) ya da (None, None, neden).

        Roll telafisi parmak köşesini masaya indirebilir: kavrama noktası en fazla
        PICK_RAISE_MAX kadar yükseltilerek denenir.
        """
        error = "pick"
        for dz in np.arange(0.0, PICK_RAISE_MAX + 1e-9, PICK_RAISE_STEP):
            G_raised = G_pick + [0, 0, dz]
            q, ok = self._ik(G_raised, tilt, q0, GRASP_ROLL)
            if not ok:
                continue
            q[4] = self._roll_for(shape, yaw, q)
            if finger_min_z(self.K, q) > TABLE_CLEARANCE:
                return G_raised, q, None
            error = "pick_roll_table"
        return None, None, error

    def _retreat(self, G_place, tilt, q, roll):
        """Yukarı (parmaklar nesneden dikey sıyrılsın), sonra yaklaşma ekseninin tersine. Erişilemezse None."""
        approach = self.K.approach_of(self.K.fk(q)[1])
        G_up = G_place + [0, 0, RETREAT_UP]
        up, q = self._line(G_place, G_up, tilt, q, roll, FINGER_RELEASE, RETREAT_UP_MIN_STEPS)
        if up is None:
            return None
        G_back = G_up - RETREAT_BACK * approach + [0, 0, RETREAT_BACK_UP]
        back, _ = self._line(G_up, G_back, tilt, q, roll, FINGER_RELEASE, RETREAT_BACK_MIN_STEPS)
        return up + (back or [])  # geri kısmı erişilemezse yukarı çekilmek yeter

    def _build(self, q0, G_pick, G_place, yaw, shape, tilt):
        """(plan, aşamalar, None) ya da (None, None, erişilemeyen aşama). G_*: kavrama noktası (m)."""
        rest = np.r_[q0, FINGER_PREGRASP]
        plan: List[np.ndarray] = []
        phases = []

        def add(name, segment):
            start = len(plan)
            plan.extend(_limit_joint_step(segment, plan[-1] if plan else rest))
            phases.append((name, start, len(plan)))

        G_pick, q_pick, error = self._find_pick(q0, G_pick, yaw, shape, tilt)
        if error:
            return None, None, error
        roll = q_pick[4]  # taşımada nesne kıskaçla birlikte döner; roll sonuna kadar sabit
        approach = self.K.approach_of(self.K.fk(q_pick)[1])
        G_pre = G_pick - PREGRASP_BACK * approach + [0, 0, PREGRASP_UP]
        q_pre, ok = self._ik(G_pre, tilt, q_pick, roll)
        if not ok:
            return None, None, "pregrasp"
        carry_z = max(CARRY_Z_MIN, G_pick[2] + CARRY_CLEARANCE, G_place[2] + CARRY_CLEARANCE)
        G_lift = np.r_[G_pick[:2], carry_z]
        G_above = np.r_[G_place[:2], carry_z]

        # Ön-kavrama noktasına eklem uzayında yumuşak geçiş
        pregrasp = np.r_[q_pre, FINGER_PREGRASP]
        add("approach", [rest + (pregrasp - rest) * (0.5 - 0.5 * np.cos(np.pi * k / APPROACH_STEPS))
                         for k in range(1, APPROACH_STEPS + 1)])

        line, q = self._line(G_pre, G_pick, tilt, q_pre, roll, FINGER_PREGRASP, DESCEND_PICK_MIN_STEPS)
        if line is None:
            return None, None, "descend_pick"
        add("descend_pick", line + [line[-1]] * DESCEND_PICK_SETTLE_STEPS)

        add("close", _move_gripper(q, FINGER_PREGRASP, FINGER_CLOSE, CLOSE_STEPS, CLOSE_SETTLE_STEPS))

        line, q = self._line(G_pick, G_lift, tilt, q, roll, FINGER_CLOSE, LIFT_MIN_STEPS)
        if line is None:
            return None, None, "lift"
        add("lift", line)

        line, q = self._line(G_lift, G_above, tilt, q, roll, FINGER_CLOSE, TRANSPORT_MIN_STEPS)
        if line is None:
            return None, None, "transport"
        add("transport", line + [line[-1]] * TRANSPORT_SETTLE_STEPS)

        line, q = self._line(G_above, G_place, tilt, q, roll, FINGER_CLOSE, DESCEND_PLACE_MIN_STEPS)
        if line is None:
            return None, None, "descend_place"
        add("descend_place", line + [line[-1]] * DESCEND_PLACE_SETTLE_STEPS)

        add("release", _move_gripper(q, FINGER_CLOSE, FINGER_RELEASE, RELEASE_STEPS, RELEASE_SETTLE_STEPS))

        line = self._retreat(G_place, tilt, q, roll)
        if line is None:
            return None, None, "retreat"
        add("retreat", line)
        add("hold", [line[-1]] * HOLD_STEPS)

        if any(finger_min_z(self.K, target[:5], float(gripper_to_finger(target[5]))) < 0.0 for target in plan):
            return None, None, "table_collision"
        return [np.asarray(target, dtype=np.float32) for target in plan], phases, None

    def act(self, qpos: Sequence[float]) -> np.ndarray:
        if not self.plan:
            return robot_state(np.asarray(qpos, dtype=np.float32))
        action = self.plan[min(self.i, len(self.plan) - 1)]
        self.i += 1
        return action.copy()

    def phase_end(self, name: str) -> Optional[int]:
        for phase, _start, end in self.phases:
            if phase == name:
                return end
        return None

    def __len__(self) -> int:
        return len(self.plan)
