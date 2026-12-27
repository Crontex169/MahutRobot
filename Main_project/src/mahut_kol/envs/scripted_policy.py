"""
MultiShapeRelationalTask için otomatik (scripted) gösterim politikası.

yaklaş -> kavra -> kaldır -> hedefin üstüne taşı -> indir -> bırak -> geri çekil -> bekle.

- Kinematik: `mahut_kol.robots.kinematics` (URDF ile birebir FK, eğim kısıtlı DLS IK). Eklem sayısı,
  limitler, servo hızı ve parmak geometrisi oradan gelir; kontrol frekansı ortamdan okunur.
- Eğim: TILT_ORDER_DEG içinden planın tamamında (alma, taşıma, bırakma) çözülebilen ilk değer; taşıma
  boyunca sabit tutulur, böylece nesne dik bırakılır.
- Çeşitlilik: `rng` verilirse eğimler rastgele sırayla denenir ve kol hareketlerinin temposu PACE_RANGE'den
  seçilir; verilmezse aynı sahnede hep aynı plan çıkar.
- İtme: `pushes=True` ise kol, almadan ve bırakmadan önce birer kez yolundan çıkarılır. `act` yine doğru hedefi
  verir, `push` onu kola gidecek itilmiş hedefe çevirir; kayda doğru hedef girince model sapınca düzeltmeyi öğrenir.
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

from mahut_kol.envs.multi_shape_task import arm_heading, object_shape, yaw_from_quat
from mahut_kol.envs.prism_mesh import prism_vertices
from mahut_kol.robots.kinematics import (
    GRASP_TILTS_DEG,
    MahutKinematics,
    finger_min_z,
    get_kinematics,
    solve_grasp_ik,
)
from mahut_kol.robots.mahut_robot import GRIPPER_CLOSED, GRIPPER_OPEN, gripper_to_finger, robot_state

FINGER_PREGRASP = GRIPPER_OPEN  # tam açık yaklaş
FINGER_CLOSE = GRIPPER_CLOSED   # kapat (kuvvet sınırlı; parmaklar nesneye değince durur)
FINGER_RELEASE = GRIPPER_OPEN   # bırakma: < GRIPPER_RELEASED_RAD
GRASP_DZ = 0.0045         # kavrama noktası = nesne merkezi + 4.5 mm
CARRY_Z_MIN = 0.085       # taşıma: kavrama noktası en az bu yükseklikte (masadaki nesnelerin üstünden geçer)
CARRY_CLEARANCE = 0.03    # taşıma: alma/bırakma noktalarının en az bu kadar üstü
PLACE_DZ = 0.004          # bırakma anında nesne alt yüzü hedefin bu kadar üstünde
SPEED = 0.12              # m/s, kavrama noktasının ortalama hızı
JOINT_SPEED_RATIO = 0.8   # planlanan eklem hızının servo hız sınırına oranı
PACE_RANGE = (0.75, 1.25)  # `rng` ile seçilen tempo; 1 = SPEED ve aşağıdaki süreler
TILT_ORDER_DEG = GRASP_TILTS_DEG
PICK_RAISE_MAX = 0.010    # m; parmak köşesi masaya değiyorsa kavrama noktası en çok bu kadar yükseltilir
PICK_RAISE_STEP = 0.002
RETREAT_UP = 0.045        # bırakınca önce dikey sıyrılma, sonra RETREAT_BACK kadar geri ve biraz yukarı
RETREAT_BACK = 0.03
RETREAT_BACK_UP = 0.02
PUSH_MAX_RAD = 0.15       # itme: kol eklemi başına en çok
PUSH_MAX_M = 0.02         # itme: TCP en çok bu kadar kayar
PUSH_STEPS = 30           # itmenin başlayıp bitmesi (1.5 s)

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


# Prizmanın taban köşeleri nesne çerçevesinde; ağırlık merkezi orijinde
_PRISM_CORNERS = prism_vertices()[:3, :2]
PRISM_CORNER_YAWS = np.arctan2(_PRISM_CORNERS[:, 1], _PRISM_CORNERS[:, 0])
# Bir köşe ile karşı yüzün ortası, ağırlık merkezinden köşeye doğru (R - R/2) / 2 uzaktadır (R: köşe yarıçapı)
PRISM_CORNER_OFFSET = float(np.linalg.norm(_PRISM_CORNERS[0])) / 4


class Unreachable(Exception):
    """Kol bu eğimle planı tamamlayamıyor; mesaj, takıldığı aşamanın adıdır."""


class Grasp(NamedTuple):
    """Alma, taşıma ve bırakmada değişmeyen kavrama (nesne kıskaçla birlikte döner)."""

    tilt: float  # yaklaşma yönünün düşeyden açısı (rad)
    roll: float  # bilek roll'u (rad)
    side: float  # nesne merkezinin parmakların ortasından TCP +y yönünde kaçıklığı (m)


def _wrap(angle: float) -> float:
    """Açıyı [-π, π) aralığına indirger."""
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def _smooth(s: float) -> float:
    """0..1 ilerlemeyi yumuşak başlayıp duran hıza çevirir."""
    return 0.5 - 0.5 * np.cos(np.pi * s)


def _move_gripper(q: np.ndarray, start: float, end: float, steps: int) -> List[np.ndarray]:
    """Kol sabitken kıskacı start'tan end'e götürür."""
    return [np.r_[q, angle] for angle in np.linspace(start, end, steps)]


class MultiShapeScriptedPolicy:
    name = "scripted"

    def __init__(self, env, kin: Optional[MahutKinematics] = None, rng: Optional[np.random.Generator] = None,
                 pushes: bool = False):
        self.env = env  # unwrapped MultiShapeRelationalTask
        self.K = kin or get_kinematics()
        self.rng = rng
        self.with_pushes = pushes  # rng ister
        self.pace = 1.0
        self.arm_dof = len(self.K.arm_joints)
        self.step_m = SPEED / env.control_freq
        self.max_joint_step = JOINT_SPEED_RATIO * self.K.max_velocity / env.control_freq  # rad, eklem başına
        self.plan: List[np.ndarray] = []
        self.phases: List[Tuple[str, int, int]] = []  # (ad, başlangıç, bitiş)
        self.pushes = np.zeros((0, self.arm_dof + 1))  # adım adım kola gidecek hedefe eklenen sapma (rad)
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

    def _line(self, stage: str, G0, G1, grasp: Grasp, q, finger, min_steps) -> Tuple[List[np.ndarray], np.ndarray]:
        """Kavrama noktasını G0'dan G1'e düz çizgide götüren eklem hedefleri ve son duruş."""
        n = int(np.ceil(max(min_steps, np.linalg.norm(G1 - G0) / self.step_m) / self.pace))
        targets = []
        for k in range(1, n + 1):
            q, ok = self._ik(G0 + (G1 - G0) * _smooth(k / n), grasp, q)
            if not ok:
                raise Unreachable(stage)
            targets.append(np.r_[q, finger])
        return targets, q

    def _limit_joint_step(self, segment: List[np.ndarray], previous: np.ndarray) -> List[np.ndarray]:
        """Servo hız sınırı: iki hedef arası kol eklemi değişimi max_joint_step'i aşarsa ara adım ekler.

        IK dal değişimi Kartezyen çizgide tek adımda ~0.35 rad sıçratabiliyor.
        """
        dense = []
        for target in segment:
            n = int(np.ceil((np.abs(target - previous)[: self.arm_dof] / self.max_joint_step).max()))
            dense += [previous + (target - previous) * (i / n) for i in range(1, n)]
            dense.append(target)
            previous = target
        return dense

    # ------------------------------------------------------------------
    def reset(self, qpos: Sequence[float]) -> None:
        self.i = 0
        self.plan, self.phases, self.plan_error = [], [], None
        q0 = np.asarray(qpos, dtype=np.float64)[: self.arm_dof]
        obj_pos, yaw, target = self._state()
        shape = object_shape(self.env.manipulated_object_id)
        G_pick = obj_pos + [0, 0, GRASP_DZ]
        # hedef: nesne merkezi hedefte olacak şekilde, biraz yukarıdan bırak
        G_place = target + [0, 0, GRASP_DZ + PLACE_DZ]

        tilts = TILT_ORDER_DEG
        if self.rng is not None:
            tilts = self.rng.permutation(TILT_ORDER_DEG)
            self.pace = float(self.rng.uniform(*PACE_RANGE))
        for tilt_deg in tilts:
            tilt = np.radians(tilt_deg)
            try:
                self.plan, self.phases = self._build(q0, G_pick, G_place, yaw, shape, tilt)
            except Unreachable as e:
                error = e
            else:
                self.tilt = tilt
                self.pushes = self._plan_pushes()
                return
        self.plan_error = f"ik_unreachable ({error})"

    def _plan_pushes(self) -> np.ndarray:
        """Nesneye yaklaşırken ve onu taşırken birer itme; ikisi de inişin ortasından önce biter."""
        pushes = np.zeros((len(self.plan), self.arm_dof + 1))
        if not self.with_pushes:
            return pushes
        spans = {name: (start, end) for name, start, end in self.phases}
        for first, last in (("approach", "descend_pick"), ("transport", "descend_place")):
            begin, end = spans[first][0], sum(spans[last]) // 2
            steps = min(PUSH_STEPS, end - begin)
            begin = int(self.rng.integers(begin, end - steps + 1))
            window = np.arange(begin, begin + steps)
            path = np.array(self.plan)[window, : self.arm_dof]
            shape = np.sin(np.pi * np.arange(1, steps + 1) / (steps + 1))[:, None] ** 2
            push = self.rng.uniform(-PUSH_MAX_RAD, PUSH_MAX_RAD, self.arm_dof)
            shift = max((self.K.fk(q + push)[0] - self.K.fk(q)[0] for q in path), key=np.linalg.norm)
            if shift[2] < 0:  # masaya ve nesnelere doğru değil, yukarı
                push = -push
            pushes[window, : self.arm_dof] = shape * push * min(1.0, PUSH_MAX_M / np.linalg.norm(shift))
        return pushes

    def _find_pick(self, q0, G_pick, yaw, shape, tilt) -> Tuple[np.ndarray, Grasp, np.ndarray]:
        """(kavrama noktası, kavrama, eklem açıları).

        Roll parmak köşesini masaya indirebilir: kavrama noktası en fazla PICK_RAISE_MAX kadar
        yükseltilerek denenir.
        """
        reached = False
        for dz in np.arange(0.0, PICK_RAISE_MAX + 1e-9, PICK_RAISE_STEP):
            G_raised = G_pick + [0, 0, dz]
            q_free, ok, _ = self.K.ik_multi_start(G_raised, q0, tilt, tool=(self.K.grasp_depth, 0.0, 0.0))
            if not ok:
                continue
            reached = True
            grasp = Grasp(tilt, *self._finger_alignment(shape, yaw, q_free))
            q, ok = self._ik(G_raised, grasp, q_free)
            if ok:
                return G_raised, grasp, q
        raise Unreachable("pick_roll_table" if reached else "pick")

    def _retreat(self, G_place, grasp: Grasp, q) -> List[np.ndarray]:
        """Yukarı (parmaklar nesneden dikey sıyrılsın), sonra yaklaşma ekseninin tersine."""
        approach = self.K.approach_of(self.K.fk(q)[1])
        G_up = G_place + [0, 0, RETREAT_UP]
        G_back = G_up - RETREAT_BACK * approach + [0, 0, RETREAT_BACK_UP]
        up, q = self._line("retreat", G_place, G_up, grasp, q, FINGER_RELEASE, RETREAT_UP_MIN_STEPS)
        try:
            back, _ = self._line("retreat", G_up, G_back, grasp, q, FINGER_RELEASE, RETREAT_BACK_MIN_STEPS)
        except Unreachable:
            return up  # yukarı çekilmek yeter
        return up + back

    def _build(self, q0, G_pick, G_place, yaw, shape, tilt) -> Tuple[List[np.ndarray], List[Tuple[str, int, int]]]:
        """(plan, aşamalar). G_*: kavrama noktası (m). Bir aşama erişilemezse Unreachable."""
        rest = np.r_[q0, FINGER_PREGRASP]
        plan: List[np.ndarray] = []
        phases = []

        def add(name, targets, settle_steps=0):
            start = len(plan)
            plan.extend(self._limit_joint_step(targets, plan[-1] if plan else rest))
            plan.extend([targets[-1]] * settle_steps)
            phases.append((name, start, len(plan)))

        G_pick, grasp, q_pick = self._find_pick(q0, G_pick, yaw, shape, tilt)
        carry_z = max(CARRY_Z_MIN, G_pick[2] + CARRY_CLEARANCE, G_place[2] + CARRY_CLEARANCE)
        G_lift = np.r_[G_pick[:2], carry_z]
        G_above = np.r_[G_place[:2], carry_z]
        q, ok = self._ik(G_lift, grasp, q_pick)
        if not ok:
            raise Unreachable("pregrasp")

        # Nesnenin tam üstüne eklem uzayında yumuşak geçiş, sonra dikey iniş: açık parmak uçları nesneye
        # yalnızca ~1 mm pay bırakır; eğik inişte bilek dönükken bir uç nesneye çarpıp onu devirir
        pregrasp = np.r_[q, FINGER_PREGRASP]
        steps = round(APPROACH_STEPS / self.pace)
        add("approach", [rest + (pregrasp - rest) * _smooth(k / steps) for k in range(1, steps + 1)])

        def move(name, start, end, finger, min_steps, settle_steps=0):
            nonlocal q
            targets, q = self._line(name, start, end, grasp, q, finger, min_steps)
            add(name, targets, settle_steps)

        move("descend_pick", G_lift, G_pick, FINGER_PREGRASP, DESCEND_PICK_MIN_STEPS, DESCEND_PICK_SETTLE_STEPS)
        add("close", _move_gripper(q, FINGER_PREGRASP, FINGER_CLOSE, CLOSE_STEPS), CLOSE_SETTLE_STEPS)
        move("lift", G_pick, G_lift, FINGER_CLOSE, LIFT_MIN_STEPS)
        move("transport", G_lift, G_above, FINGER_CLOSE, TRANSPORT_MIN_STEPS, TRANSPORT_SETTLE_STEPS)
        move("descend_place", G_above, G_place, FINGER_CLOSE, DESCEND_PLACE_MIN_STEPS, DESCEND_PLACE_SETTLE_STEPS)
        add("release", _move_gripper(q, FINGER_CLOSE, FINGER_RELEASE, RELEASE_STEPS), RELEASE_SETTLE_STEPS)
        add("retreat", self._retreat(G_place, grasp, q))
        add("hold", [plan[-1]] * HOLD_STEPS)

        for target in plan:
            if finger_min_z(self.K, target[: self.arm_dof], float(gripper_to_finger(target[self.arm_dof]))) < 0.0:
                raise Unreachable("table_collision")
        return [np.asarray(target, dtype=np.float32) for target in plan], phases

    def act(self, qpos: Sequence[float]) -> np.ndarray:
        if not self.plan:
            return robot_state(np.asarray(qpos, dtype=np.float32))
        action = self.plan[min(self.i, len(self.plan) - 1)]
        self.i += 1
        return action.copy()

    def push(self, action: np.ndarray) -> np.ndarray:
        """`act`in son verdiği hedefin kola gidecek, itilmiş hâli."""
        return action + self.pushes[min(self.i, len(self.plan)) - 1].astype(np.float32)

    def phase_end(self, name: str) -> Optional[int]:
        for phase, _start, end in self.phases:
            if phase == name:
                return end
        return None

    def __len__(self) -> int:
        return len(self.plan)
