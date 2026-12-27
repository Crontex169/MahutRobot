"""
MultiShapeRelationalTask: MahutKol (5-DoF + paralel kıskaç) için çok şekilli ilişkisel
yerleştirme görevi (ManiSkill 3 / SAPIEN).

Özellikler:
- Nesne havuzu: 9 nesne (3 şekil x 3 renk) bir kez yüklenir; aktif olmayanlar z = -10 m'ye
  park edilir ve çarpışmaları kapatılır (PhysX zemin fırlatmasını önlemek için).
- Her bölümde: 1 manipüle nesne, 1 referans nesne, `num_distractors` adet distractor
  (kayıtta 2 -> toplam 4 aktif nesne).
- Çakışmasız yerleşim (rejection sampling, merkezler arası >= MIN_PAIRWISE_DISTANCE).
  Hedef noktası her zaman çalışma alanı içinde ve boş tutulur.
- Yön tanımları (dünya ekseni; robot tabanı orijinde, +x'e bakar; "top" kamerası masaya
  operatörün gözünden, yukarıdan bakar: görüntünün sağı = +y, üstü = robota doğru):
    FRONT: (x - Δ, y, z)   referansın robota bakan tarafı
    BACK:  (x + Δ, y, z)   referansın operatöre/kameraya bakan tarafı
    LEFT:  (x, y - Δ, z)   görüntüde referansın solu
    RIGHT: (x, y + Δ, z)   görüntüde referansın sağı
    TOP:   (x, y, z + h)   referansın üstü (referans üçgen prizma ise geçersiz)
  Δ = 0.06 m, h = 0.025 m.
- Başarı: nesne hedefte (xy toleransı + z toleransı + dik) VE bırakılmış (kıskaç açık, temas
  yok) VE ardışık SETTLE_STEPS kontrol adımı boyunca durağan.
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import sapien
import torch
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs import Pose
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.types import SceneConfig, SimConfig

from mahut_kol.envs.look import SceneLook
from mahut_kol.envs.shape_objects import (
    DEFAULT_PARKING_Z,
    OBJECT_COLORS,
    OBJECT_SHAPES,
    build_manipulation_objects,
    disable_actor_collision,
    enable_actor_collision,
)
from mahut_kol.robots.kinematics import ROBOT_BASE_POS, rest_posture
from mahut_kol.robots.mahut_robot import robot_state

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------

ENV_ID = "MahutKol-MultiShapeRelational-v1"
RELATIONS = ("FRONT", "BACK", "LEFT", "RIGHT", "TOP")
OBJECT_IDS = tuple(f"{color}_{shape}" for color in OBJECT_COLORS for shape in OBJECT_SHAPES)

# Hedef mesafesi (eski kolda 35 mm nesnelerle seçildi; 25 mm nesnelerde açık kıskaç pedi
# referansa ~13 mm pay bırakır).
DEFAULT_RELATIONAL_DELTA = 0.06   # metre
DEFAULT_OBJECT_HEIGHT = 0.025     # metre (25 mm)
TABLETOP_HALF_HEIGHT = 0.0125     # metre (masa üstündeki nesne merkezinin z'si)

# Başarı toleransları (gerekçe):
# - Komşu iki yön hedefi (ör. RIGHT ve FRONT) arası mesafe Δ·√2 = 0.085 m. Başarı daireleri
#   örtüşmesin diye yarıçap < 0.042 m olmalı.
# - Hedefe r kadar uzaktaki nesne referans merkezine en az Δ - r uzaktadır. İki 25 mm nesne
#   iç içe geçmesin diye Δ - r >= 0.025 -> r <= 0.035 m; 0.025 m ile 1 cm pay kalır.
# - r = 0.025 m'de bir nesne yalnızca kendi yönünün ±asin(0.025/0.06) ≈ ±25° dilimindeyse
#   başarılı sayılır; iki yönün ortasında (45°) duran nesne hiçbir yön için başarılı değildir.
SUCCESS_XY_TOLERANCE = 0.025      # metre
SUCCESS_Z_TOLERANCE = 0.012       # metre (TOP'ta referansın üstünde, diğerlerinde masada)
UPRIGHT_COS_THRESHOLD = float(np.cos(np.radians(20.0)))  # dik durma eşiği

# "Bırakıldı" tanımı: kıskaç nesneye temas açısından daha açık ve temas yok. Kıskaç servo açısı
# 0 = açık, 2.094 = kapalı. Parmak uçları açıkken 27 mm; 25 mm nesne uç V'sinde 0.09-0.28 rad'da
# temas eder (scripts/arm/check_robot_control.py), bu yüzden eşik neredeyse tam açık.
GRIPPER_RELEASED_RAD = 0.05
# "Durağan" tanımı: nesne hızları eşik altında, ardışık SETTLE_STEPS kontrol adımı (20 Hz).
STATIC_LIN_VEL = 0.02             # m/s
STATIC_ANG_VEL = 0.5              # rad/s
SETTLE_STEPS = 3

# Nesne merkezleri arası en küçük mesafe. Açık kıskacın pedleri nesne merkezinden ~0.035 m'ye
# uzanır, komşu 25 mm nesnenin yarısıyla ~0.048 m eder. 0.065 m hem çakışmayı
# önler hem kavrama sırasında komşu nesneye sürtünme payı bırakır. Hedef noktası da (TOP hariç)
# aynı mesafeyle boş tutulur. Δ = 0.06 < 0.065 olduğu için referansın komşusu yalnızca hedef
# olabilir; distractor hedefle referans arasına giremez.
MIN_PAIRWISE_DISTANCE = 0.065     # metre

# Çalışma alanı (nesne merkezleri ve hedefler için, metre). GRASP_TILTS_DEG eğimlerinden en az biriyle
# kavrama, referans üstüne bırakma ve taşıma yüksekliklerinin üçünün de çözüldüğü, parmakların masaya
# girmediği hücrelerden seçilen dikdörtgen (scripts/arm/compute_workspace.py). Görev tanımıdır ama kolun
# erişimine bağlıdır: yeni kolda hâlâ geçerli olup olmadığını scripts/arm/check_arm.py söyler.
WORKSPACE_X_MIN = 0.10
WORKSPACE_X_MAX = 0.22
WORKSPACE_Y_MIN = -0.14
WORKSPACE_Y_MAX = 0.14

# Bölüm başı: gerçek kolun başlangıç duruşuyla aynı, kıskaç tam açık (parmaklar 0 m)
ROBOT_REST_QPOS = [*rest_posture(), 0.0, 0.0]

# Nesnelerin başlangıç yaw'ı: kavranabilir yönelim + gürültü. Küp 90°, prizma 120° simetrik;
# kolun o noktadaki yönüne hizalanır (parmak ekseni kol düzlemine diktir). Silindir serbest.
SPAWN_YAW_NOISE_DEG = 15.0
DEFAULT_NUM_DISTRACTORS = 2
LAYOUT_TOLERANCE = 1e-6  # metre; hazır sahne (object_poses) denetiminde yuvarlama payı

# Bölüm uzunluğu (20 Hz'de 30 sn). gym.make(..., max_episode_steps=N) ile değiştirilebilir.
DEFAULT_MAX_EPISODE_STEPS = 600

# PhysX konum yinelemesi. ManiSkill varsayılanı (15) sürtünmeyi yakınsatmaya yetmiyor: kıskaçtaki nesne taşınırken
# yavaşça kayıp dönüyor (küpte 50°'ye varan dönme). 50'de dönme birkaç derece, adım süresi ~1 ms fazla.
SOLVER_POSITION_ITERATIONS = 50

# ---------------------------------------------------------------------------
# Kameralar - gerçek kameralar takılınca yalnızca burası değişir (denetim: mahut-run --camera-check)
# ---------------------------------------------------------------------------
CAMERA_WIDTH = 224
CAMERA_HEIGHT = 224
# Tepe kamerası: masanın üstünde, düşeyden 30° operatöre doğru kaydırılmış. Tam yukarıdan bakınca bazı kollar
# alınan nesneyi örtüyor (docs/VLA_GOREV_TANIMLARI.md, "Kameralar"). Yeni kolda check_arm.py denetler.
TOP_CAMERA_NAME = "top"
TOP_CAMERA_EYE = (0.40, 0.0, 0.46)
TOP_CAMERA_TARGET = (0.15, 0.0, 0.03)
TOP_CAMERA_FOV_DEG = 45.0
# Bilek kamerası: link_gripper_center'a (TCP) monte, kıskacın üst tarafında, parmak uçlarına bakar.
# Poz TCP çerçevesinde (x = parmak yönü, z = kıskacın üst tarafı). Kamera ekseni: +x ileri, +z yukarı.
WRIST_CAMERA_NAME = "wrist"
WRIST_CAMERA_POS = (-0.02, 0.0, 0.045)
WRIST_CAMERA_PITCH_DEG = 35.0     # +x'ten aşağı (TCP -z yönüne) eğim
WRIST_CAMERA_FOV_DEG = 80.0


# ---------------------------------------------------------------------------
# Komut geçerliliği
# ---------------------------------------------------------------------------


def object_shape(object_id: str) -> str:
    """'blue_triangular_prism' -> 'triangular_prism'."""
    return object_id.split("_", 1)[1]


def validate_command(manipulated_object: str, reference_object: str, relation: str) -> None:
    """Geçersiz komutta açık Türkçe mesajla ValueError fırlatır."""
    if manipulated_object not in OBJECT_IDS:
        raise ValueError(f"Bilinmeyen manipüle nesne '{manipulated_object}'. Geçerli: {OBJECT_IDS}")
    if reference_object not in OBJECT_IDS:
        raise ValueError(f"Bilinmeyen referans nesne '{reference_object}'. Geçerli: {OBJECT_IDS}")
    if relation not in RELATIONS:
        raise ValueError(f"Bilinmeyen yön '{relation}'. Geçerli: {RELATIONS}")
    if manipulated_object == reference_object:
        raise ValueError(
            f"Manipüle nesne ile referans nesne aynı olamaz ('{manipulated_object}')."
        )
    if relation == "TOP" and object_shape(reference_object) == "triangular_prism":
        raise ValueError(
            f"Üçgen prizmanın üstüne nesne konulamaz: referans '{reference_object}' bir üçgen "
            "prizma ve yön TOP. Prizmanın tepesi sivri olduğundan nesne üstünde duramaz; "
            "başka bir yön (FRONT/BACK/LEFT/RIGHT) ya da başka bir referans seçin."
        )


def is_valid_command(manipulated_object: str, reference_object: str, relation: str) -> bool:
    try:
        validate_command(manipulated_object, reference_object, relation)
        return True
    except ValueError:
        return False


def valid_command_combinations() -> List[Tuple[str, str, str]]:
    """Tüm geçerli (manipüle, referans, yön) üçlüleri: 9*8*5 - 24 = 336."""
    return [
        command
        for command in itertools.product(OBJECT_IDS, OBJECT_IDS, RELATIONS)
        if is_valid_command(*command)
    ]


# ---------------------------------------------------------------------------
# İlişkisel hedef hesaplayıcı
# ---------------------------------------------------------------------------

# yön -> (dünya ekseni, işaret)
_REL_OFFSET_SIGN = {"FRONT": (0, -1.0), "BACK": (0, 1.0), "LEFT": (1, -1.0), "RIGHT": (1, 1.0)}


def compute_relational_target_position(
    ref_pos: Union[Sequence[float], np.ndarray, torch.Tensor],
    relation: str,
    delta: float = DEFAULT_RELATIONAL_DELTA,
    height: float = DEFAULT_OBJECT_HEIGHT,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Referans konumuna (x, y, z) göre hedef konumu. Tek vektör (3,) ya da yığın (B, 3).

    - FRONT: (x - delta, y, z)   - BACK: (x + delta, y, z)
    - LEFT:  (x, y - delta, z)   - RIGHT: (x, y + delta, z)
    - TOP:   (x, y, z + height)
    """
    relation = relation.upper()
    if relation not in RELATIONS:
        raise ValueError(f"Unknown relation '{relation}'. Must be one of {RELATIONS}")
    if isinstance(ref_pos, torch.Tensor):
        target = ref_pos.clone()
    else:
        target = np.array(ref_pos, dtype=np.float32)
    if relation == "TOP":
        target[..., 2] += height
    else:
        axis, sign = _REL_OFFSET_SIGN[relation]
        target[..., axis] += sign * delta
    return target


def compute_all_relational_target_positions(
    ref_pos: Union[Sequence[float], np.ndarray, torch.Tensor],
    delta: float = DEFAULT_RELATIONAL_DELTA,
    height: float = DEFAULT_OBJECT_HEIGHT,
) -> Dict[str, Union[np.ndarray, torch.Tensor]]:
    """5 yönün hepsi için hedefler."""
    return {
        rel: compute_relational_target_position(ref_pos, rel, delta=delta, height=height)
        for rel in RELATIONS
    }


def arm_heading(x: float, y: float) -> float:
    """Kolun (x, y) noktasına uzanırken joint0 yönü (radyan, dünya z etrafında)."""
    # Kol düzlemi joint0 ekseninden geçer (yanal kaçıklık yok).
    return float(np.arctan2(y - ROBOT_BASE_POS[1], x - ROBOT_BASE_POS[0]))


def yaw_from_quat(q_wxyz: Sequence[float]) -> float:
    w, x, y, z = q_wxyz
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _sample_spawn_yaw(rng: np.random.RandomState, shape: str, x: float, y: float, yaw_noise: float) -> float:
    """Kolun (x, y)'deki yönüne göre kavranabilir yaw + gürültü; silindirde fark etmez."""
    if shape == "cylinder":
        return float(rng.uniform(0, 2 * np.pi))
    heading = arm_heading(x, y)
    if shape == "cube":
        symmetry = np.pi / 2
    else:  # prizma: taban kenarı radyale dik (yerel +x radyale dik -> +90°)
        symmetry = 2 * np.pi / 3
        heading += np.pi / 2
    return float(heading + rng.randint(4) * symmetry + rng.uniform(-yaw_noise, yaw_noise))


# ---------------------------------------------------------------------------
# Ortam
# ---------------------------------------------------------------------------


@register_env(ENV_ID, max_episode_steps=DEFAULT_MAX_EPISODE_STEPS)
@register_env("MultiShapeRelationalTask-v0", max_episode_steps=DEFAULT_MAX_EPISODE_STEPS)
class MultiShapeRelationalTask(BaseEnv):
    """
    MahutKol için çok şekilli ilişkisel yerleştirme ortamı.

    reset(options=...) anahtarları:
      manipulated_object, reference_object, relation : komut (birlikte verilmeli ya da hiç)
      num_distractors (varsayılan 2), distractor_objects (isteğe bağlı açık liste),
      yaw_noise_deg (varsayılan SPAWN_YAW_NOISE_DEG),
      object_poses {nesne_id: (x, y, yaw)} (isteğe bağlı: sahneyi aynen kur; değerlendirme için),
      look_seed (isteğe bağlı: ışık, masa ve kamera bu tohuma göre değişir; bkz. envs/look.py)
    Komut verilmezse 336 geçerli kombinasyondan biri (bölüm RNG'si ile) seçilir.
    """

    SUPPORTED_ROBOTS = ["mahut_kol"]
    SUPPORTED_REWARD_MODES = ["sparse", "none"]

    workspace_x_bounds: Tuple[float, float] = (WORKSPACE_X_MIN, WORKSPACE_X_MAX)
    workspace_y_bounds: Tuple[float, float] = (WORKSPACE_Y_MIN, WORKSPACE_Y_MAX)
    table_z: float = TABLETOP_HALF_HEIGHT
    min_pairwise_distance: float = MIN_PAIRWISE_DISTANCE
    relational_delta: float = DEFAULT_RELATIONAL_DELTA
    object_height: float = DEFAULT_OBJECT_HEIGHT

    def __init__(self, *args, robot_uids: str = "mahut_kol", **kwargs):
        self.manipulated_object_id: Optional[str] = None
        self.reference_object_id: Optional[str] = None
        self.distractor_object_ids: List[str] = []
        self.current_relation: str = "FRONT"
        self._static_steps: Optional[torch.Tensor] = None
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self) -> SimConfig:
        return SimConfig(scene_config=SceneConfig(solver_position_iterations=SOLVER_POSITION_ITERATIONS))

    # ------------------------------------------------------------------
    # Kameralar
    # ------------------------------------------------------------------
    @property
    def _default_sensor_configs(self) -> List[CameraConfig]:
        # Görüntünün üstü robota doğru (-x); tam yukarıdan bakan bir kamerada da tanımlı kalır
        top_pose = sapien_utils.look_at(eye=list(TOP_CAMERA_EYE), target=list(TOP_CAMERA_TARGET), up=[-1, 0, 0])
        pitch = np.radians(WRIST_CAMERA_PITCH_DEG)
        # Kamera +x ekseni TCP +x'ten aşağı (TCP -z) doğru eğik: y ekseni etrafında +pitch
        wrist_pose = sapien.Pose(
            p=list(WRIST_CAMERA_POS), q=[np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0]
        )
        return [
            CameraConfig(
                TOP_CAMERA_NAME, top_pose, CAMERA_WIDTH, CAMERA_HEIGHT,
                np.deg2rad(TOP_CAMERA_FOV_DEG), 0.01, 100,
            ),
            CameraConfig(
                WRIST_CAMERA_NAME, wrist_pose, CAMERA_WIDTH, CAMERA_HEIGHT,
                np.deg2rad(WRIST_CAMERA_FOV_DEG), 0.005, 100, mount=self.agent.tcp,
            ),
        ]

    @property
    def _default_human_render_camera_configs(self) -> CameraConfig:
        pose = sapien_utils.look_at(eye=[0.55, -0.40, 0.45], target=[0.15, -0.02, 0.04])
        return CameraConfig("render_camera", pose, 512, 512, np.deg2rad(55), 0.01, 100)

    # ------------------------------------------------------------------
    # Sahne
    # ------------------------------------------------------------------
    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=ROBOT_BASE_POS.tolist()))

    def _load_scene(self, options: dict):
        self._look: Optional[SceneLook] = None
        self.table_scene = TableSceneBuilder(self)
        self.table_scene.build()
        self.manipulation_objects: Dict[str, Actor] = build_manipulation_objects(self.scene)

    # ------------------------------------------------------------------
    # Yerleşim örnekleme
    # ------------------------------------------------------------------
    def _reference_bounds(self, relation: str) -> Tuple[float, float, float, float]:
        """Hedef çalışma alanında kalacak şekilde referansın örneklenebileceği dikdörtgen."""
        x0, x1 = self.workspace_x_bounds
        y0, y1 = self.workspace_y_bounds
        if relation == "FRONT":
            x0 += self.relational_delta
        elif relation == "BACK":
            x1 -= self.relational_delta
        elif relation == "LEFT":
            y0 += self.relational_delta
        elif relation == "RIGHT":
            y1 -= self.relational_delta
        if x0 > x1 or y0 > y1:
            raise ValueError(f"Çalışma alanı '{relation}' hedefi için çok küçük")
        return x0, x1, y0, y1

    def _sample_free_points(
        self, rng: np.random.RandomState, count: int, obstacles: List[np.ndarray], max_attempts: int
    ) -> Optional[List[np.ndarray]]:
        """Engellerden ve birbirinden yeterince uzak `count` nokta; biri için yer bulunamazsa None."""
        x0, x1 = self.workspace_x_bounds
        y0, y1 = self.workspace_y_bounds
        points: List[np.ndarray] = []
        for _ in range(count):
            for _ in range(max_attempts):
                candidate = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
                if all(np.linalg.norm(candidate - other) >= self.min_pairwise_distance for other in obstacles + points):
                    points.append(candidate)
                    break
            else:
                return None
        return points

    def sample_layout(
        self,
        rng: np.random.RandomState,
        relation: str,
        num_others: int,
        max_layout_attempts: int = 200,
        max_object_attempts: int = 100,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Bir sahne için (referans_xy, hedef_xy, diğer_xy[num_others]) örnekler.
        diğer_xy[0] manipüle nesne, gerisi distractor. Kurallar:
        - Hedef çalışma alanı içinde (referans buna göre kısıtlı bölgeden seçilir).
        - Tüm nesneler birbirinden >= min_pairwise_distance.
        - Manipüle nesne ve distractor'lar hedef noktasından da >= min_pairwise_distance
          (hedef boş; manipüle nesne bölüm başında hedefte olmasın). Çakışma olursa
          distractor'lar yeniden örneklenir; olmazsa referans da yeniden seçilir.
        """
        x0, x1, y0, y1 = self._reference_bounds(relation)
        for _ in range(max_layout_attempts):
            ref = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
            target = compute_relational_target_position(
                np.r_[ref, 0.0], relation, delta=self.relational_delta
            )[:2]
            obstacles = [ref] if relation == "TOP" else [ref, target]
            others = self._sample_free_points(rng, num_others, obstacles, max_object_attempts)
            if others is not None:
                return ref, target, np.array(others).reshape(num_others, 2)
        raise RuntimeError("Çakışmasız yerleşim bulunamadı; çalışma alanı/nesne sayısını kontrol edin.")

    def _fixed_layout(self, fixed: Dict[str, Sequence[float]], active_keys: List[str]) -> np.ndarray:
        """
        options["object_poses"] = {nesne_id: (x, y, yaw)}: sahneyi aynen kurar (değerlendirmede
        aynı sahneyi farklı komutlarla çalıştırmak için). Kümede tam olarak aktif nesneler olmalı;
        hedef çalışma alanında ve boş olmalı, aksi halde ValueError.
        """
        if set(fixed) != set(active_keys):
            raise ValueError(f"object_poses nesneleri {sorted(fixed)} != aktif nesneler {sorted(active_keys)}")
        points = np.array([[float(fixed[k][0]), float(fixed[k][1])] for k in active_keys])
        reference_id, ref = active_keys[1], points[1]
        target = compute_relational_target_position(
            np.r_[ref, 0.0], self.current_relation, delta=self.relational_delta
        )[:2]
        x0, x1 = self.workspace_x_bounds
        y0, y1 = self.workspace_y_bounds
        tol = LAYOUT_TOLERANCE
        if not (x0 - tol <= target[0] <= x1 + tol and y0 - tol <= target[1] <= y1 + tol):
            raise ValueError(f"Bu sahnede {self.current_relation} hedefi çalışma alanı dışında: {target}")
        if self.current_relation == "TOP":
            return points
        for object_id, point in zip(active_keys, points):
            if object_id != reference_id and np.linalg.norm(point - target) < self.min_pairwise_distance - tol:
                raise ValueError(f"Bu sahnede hedef dolu ('{object_id}' hedefe çok yakın)")
        return points

    # ------------------------------------------------------------------
    # Bölüm başlatma
    # ------------------------------------------------------------------
    def _choose_command(self, rng: np.random.RandomState, options: dict) -> Tuple[str, str, str]:
        fields = ("manipulated_object", "reference_object", "relation")
        given = {k: options[k] for k in fields if k in options}
        if "relation" in given:
            given["relation"] = given["relation"].upper()
        if len(given) == len(fields):
            command = tuple(given[k] for k in fields)
            validate_command(*command)
            return command
        # Kısmi komut: verilen alanlara uyan geçerli kombinasyonlardan seç
        combos = [
            command for command in valid_command_combinations()
            if all(given.get(k, value) == value for k, value in zip(fields, command))
        ]
        if not combos:
            # Boş alanlar geçerli değerlerle doldurulur ki asıl hatalı alanın mesajı görünsün
            validate_command(*({"manipulated_object": "red_cube", "reference_object": "green_cube",
                                "relation": "TOP", **options}[k] for k in fields))
            raise ValueError("Geçerli komut bulunamadı: " + ", ".join(str(options.get(k, "?")) for k in fields))
        return combos[rng.randint(len(combos))]

    def _choose_distractors(self, rng: np.random.RandomState, options: dict) -> List[str]:
        candidates = [
            k for k in self.manipulation_objects if k not in (self.manipulated_object_id, self.reference_object_id)
        ]
        if options.get("distractor_objects") is not None:
            distractors = list(options["distractor_objects"])
            invalid = [d for d in distractors if d not in candidates]
            if invalid:
                raise ValueError(f"Geçersiz distractor(lar): {invalid}")
            return distractors
        count = int(options.get("num_distractors", DEFAULT_NUM_DISTRACTORS))
        count = max(0, min(count, len(candidates)))
        return [candidates[i] for i in rng.choice(len(candidates), count, replace=False)]

    def _sample_spawn_poses(
        self, env_idx: torch.Tensor, active_keys: List[str], options: dict
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aktif nesnelerin (konum (b, n, 3), yaw (b, n)) başlangıç pozları."""
        yaw_noise = np.radians(float(options.get("yaw_noise_deg", SPAWN_YAW_NOISE_DEG)))
        fixed = options.get("object_poses")
        xyz = torch.zeros((len(env_idx), len(active_keys), 3))
        xyz[..., 2] = self.table_z
        yaws = torch.zeros((len(env_idx), len(active_keys)))
        for i, env_i in enumerate(env_idx.tolist()):
            rng = self._batched_episode_rng[env_i]
            if fixed is not None:
                points = self._fixed_layout(fixed, active_keys)
                object_yaws = [float(fixed[key][2]) for key in active_keys]
            else:
                ref, _target, others = self.sample_layout(rng, self.current_relation, len(active_keys) - 1)
                points = np.vstack([others[:1], ref[None], others[1:]])
                object_yaws = [
                    _sample_spawn_yaw(rng, object_shape(key), x, y, yaw_noise)
                    for key, (x, y) in zip(active_keys, points)
                ]
            xyz[i, :, :2] = torch.as_tensor(points, dtype=torch.float32)
            for j, yaw in enumerate(object_yaws):
                yaws[i, j] = yaw
        return xyz, yaws

    def _place_object(self, object_id: str, position: torch.Tensor, quat: Optional[torch.Tensor] = None) -> None:
        """Nesneyi durağan olarak yerleştirir."""
        actor = self.manipulation_objects[object_id]
        zero_vel = torch.zeros((len(position), 3), device=self.device)
        actor.set_pose(Pose.create_from_pq(p=position, q=quat))
        actor.set_linear_velocity(zero_vel)
        actor.set_angular_velocity(zero_vel)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        options = options or {}
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)

            # Tüm paralel ortamlar aynı komutu ve nesne kimliklerini kullanır
            command_rng = self._batched_episode_rng[int(env_idx[0])]
            self.manipulated_object_id, self.reference_object_id, self.current_relation = (
                self._choose_command(command_rng, options)
            )
            self.distractor_object_ids = self._choose_distractors(command_rng, options)
            active_keys = [self.manipulated_object_id, self.reference_object_id] + self.distractor_object_ids

            parking = torch.tensor([0.0, 0.0, DEFAULT_PARKING_Z], device=self.device).repeat(b, 1)
            for key, actor in self.manipulation_objects.items():
                if key not in active_keys:
                    disable_actor_collision(actor)
                    self._place_object(key, parking)

            xyz, yaws = self._sample_spawn_poses(env_idx, active_keys, options)
            for j, key in enumerate(active_keys):
                enable_actor_collision(self.manipulation_objects[key])
                yaw = yaws[:, j]
                quat = torch.stack(
                    [torch.cos(yaw / 2), torch.zeros(b), torch.zeros(b), torch.sin(yaw / 2)], dim=1
                )
                self._place_object(key, xyz[:, j], quat)

            self.agent.reset(torch.tensor(ROBOT_REST_QPOS, dtype=torch.float32).repeat(b, 1))
            if self._static_steps is None or self._static_steps.shape[0] != self.num_envs:
                self._static_steps = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
            self._static_steps[env_idx] = 0
        self._apply_look(options.get("look_seed"))

    def _apply_look(self, look_seed: Optional[int]) -> None:
        if self._look is None and look_seed is not None:
            self._look = SceneLook(self)
        if self._look is not None:
            self._look.apply(look_seed)

    # ------------------------------------------------------------------
    # Yardımcılar
    # ------------------------------------------------------------------
    def get_manipulated_object(self) -> Optional[Actor]:
        if self.manipulated_object_id:
            return self.manipulation_objects[self.manipulated_object_id]
        return None

    def get_reference_object(self) -> Optional[Actor]:
        if self.reference_object_id:
            return self.manipulation_objects[self.reference_object_id]
        return None

    def get_active_object_poses(self) -> Dict[str, Tuple[float, float, float]]:
        """Aktif nesnelerin {id: (x, y, yaw)} pozları (ilk paralel ortam). object_poses ile geri kurulur."""
        poses = {}
        for key in [self.manipulated_object_id, self.reference_object_id] + self.distractor_object_ids:
            pose = self.manipulation_objects[key].pose
            x, y, _ = pose.p[0].cpu().numpy()
            poses[key] = (float(x), float(y), yaw_from_quat(pose.q[0].cpu().numpy()))
        return poses

    def get_command(self) -> Dict[str, str]:
        """Geçerli bölümün komutu (CommandParser JSON alanlarıyla aynı adlar)."""
        return {
            "manipulated_object": self.manipulated_object_id,
            "reference_object": self.reference_object_id,
            "relation": self.current_relation,
        }

    def get_relational_target_position(self, relation: Optional[str] = None) -> torch.Tensor:
        """Referansa göre hedef konum, (b, 3)."""
        ref_obj = self.get_reference_object()
        if ref_obj is None:
            raise RuntimeError("Reference object not initialized.")
        rel = relation if relation is not None else self.current_relation
        return compute_relational_target_position(
            ref_obj.pose.p, rel, delta=self.relational_delta, height=self.object_height
        )

    def get_all_relational_target_positions(self) -> Dict[str, torch.Tensor]:
        ref_obj = self.get_reference_object()
        if ref_obj is None:
            raise RuntimeError("Reference object not initialized.")
        return compute_all_relational_target_positions(
            ref_obj.pose.p, delta=self.relational_delta, height=self.object_height
        )

    def _is_upright(self, actor: Actor, shape: str) -> torch.Tensor:
        q = actor.pose.q  # wxyz
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        # Yerel eksenlerin dünya z bileşenleri (dönüş matrisinin 3. satırı)
        zx = 2 * (x * z - w * y)
        zy = 2 * (y * z + w * x)
        zz = 1 - 2 * (x * x + y * y)
        if shape == "cube":
            # Küp hangi yüzü üstünde durursa dursun diktir
            most_vertical = torch.max(torch.stack([zx.abs(), zy.abs(), zz.abs()], dim=1), dim=1).values
            return most_vertical > UPRIGHT_COS_THRESHOLD
        return zz > UPRIGHT_COS_THRESHOLD

    def _after_control_step(self):
        super()._after_control_step()
        obj = self.get_manipulated_object()
        if obj is None or self._static_steps is None:
            return
        static = obj.is_static(lin_thresh=STATIC_LIN_VEL, ang_thresh=STATIC_ANG_VEL)
        self._static_steps = torch.where(
            static, self._static_steps + 1, torch.zeros_like(self._static_steps)
        )

    # ------------------------------------------------------------------
    # Değerlendirme ve gözlem
    # ------------------------------------------------------------------
    def evaluate(self) -> Dict[str, torch.Tensor]:
        manip = self.get_manipulated_object()
        if manip is None:
            return {"success": torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)}
        target = self.get_relational_target_position()
        p = manip.pose.p
        dist = torch.linalg.norm(p - target, dim=-1)
        xy_dist = torch.linalg.norm(p[:, :2] - target[:, :2], dim=-1)
        dz = (p[:, 2] - target[:, 2]).abs()
        upright = self._is_upright(manip, object_shape(self.manipulated_object_id))
        is_placed = (xy_dist < SUCCESS_XY_TOLERANCE) & (dz < SUCCESS_Z_TOLERANCE) & upright
        gripper = robot_state(self.agent.robot.get_qpos())[:, -1]
        is_grasped = self.agent.is_grasping(manip)
        is_released = (gripper < GRIPPER_RELEASED_RAD) & ~is_grasped
        static_steps = (
            self._static_steps
            if self._static_steps is not None
            else torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        )
        is_static = static_steps >= SETTLE_STEPS
        return {
            "success": is_placed & is_released & is_static,
            "is_placed": is_placed,
            "is_upright": upright,
            "is_released": is_released,
            "is_grasped": is_grasped,
            "is_static": is_static,
            "distance_to_target": dist,
            "xy_distance_to_target": xy_dist,
        }

    def _get_obs_extra(self, info: dict) -> Dict[str, Any]:
        obs = {}
        if getattr(self.agent, "tcp", None) is not None:
            obs["tcp_pose"] = self.agent.tcp.pose.raw_pose
        manip_obj = self.get_manipulated_object()
        ref_obj = self.get_reference_object()
        if manip_obj is not None:
            obs["manipulated_pose"] = manip_obj.pose.raw_pose
        if ref_obj is not None:
            obs["reference_pose"] = ref_obj.pose.raw_pose
            obs["target_position"] = self.get_relational_target_position()
        return obs
