"""
PS Move poz tahmini: kameradaki ışıklı küreden konum, IMU'dan yönelim. Donanıma dokunmaz.

Operatör çerçevesi WebXR telefonla aynıdır: +X sağ, +Y yukarı, +Z kullanıcıya doğru. Kumandanın
gövde eksenleri, ekrana doğru yatay tutulurken bu çerçeveyle çakışır: küre -Z, tuşlar +Y yönünde.

psmoveapi'nin kendi füzyonu bilerek kullanılmaz (256b629 sürümünde görüldü): `psmove_fusion` 75 derecelik
görüş açısını radyan sanan glm'e veriyor, manyetometresiz IMU filtresinde de yerçekimi düzeltmesinin
koşulu ters olduğundan eğim yalnızca jiroskopla ilerleyip kayıyor.
"""

from __future__ import annotations

from typing import NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

SPHERE_RADIUS_M = 0.0225
# PS Eye'ın köşegen görüş açısı: mercek mavi noktadayken (geniş) 75°, kırmızı noktadayken 56°
CAMERA_FOV_DEG = 75.0

MIN_SPHERE_AREA_PX = 40
MIN_BLINK_BRIGHTNESS = 40       # yanık ve sönük kare arasındaki en küçük parlaklık farkı (0-255)
HUE_RANGE = 10                  # OpenCV ton birimi (0-180)
MIN_CIRCLE_FILL = 0.75          # alan / çevreleyen daire; altı, kısmen kapalı küre demektir

UP = np.array([0.0, 1.0, 0.0])
GRAVITY_GAIN = 1.0              # 1/s; jiroskop kaymasını ivmeölçerle düzeltme hızı


class SphereColor(NamedTuple):
    """Kürenin kameradaki rengi (OpenCV HSV medyanı)."""

    hue: float
    saturation: float
    value: float


class SphereImage(NamedTuple):
    """Kürenin görüntüdeki izi (piksel)."""

    u: float
    v: float
    area: float


def _round_blob(mask: np.ndarray) -> Optional[Tuple[SphereImage, np.ndarray]]:
    """Maskedeki en büyük leke küre gibi yuvarlaksa ve kadrajda kesilmiyorsa (iz, dolu maske)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contour)
    if x == 0 or y == 0 or x + w == mask.shape[1] or y + h == mask.shape[0]:
        return None
    # Aşırı pozlanan orta kısım maskede delik bırakabilir; dolu alan kullanılır
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [contour], -1, 255, cv2.FILLED)
    m = cv2.moments(filled[y:y + h, x:x + w], binaryImage=True)
    radius = cv2.minEnclosingCircle(contour)[1] + 0.5  # kontur piksel merkezlerinden geçer
    if m["m00"] < MIN_SPHERE_AREA_PX or m["m00"] < MIN_CIRCLE_FILL * np.pi * radius**2:
        return None
    return SphereImage(x + m["m10"] / m["m00"], y + m["m01"] / m["m00"], m["m00"]), filled


def measure_color(dark: np.ndarray, lit: np.ndarray) -> Optional[SphereColor]:
    """LED sönükken ve yanarken çekilen iki BGR kareden kürenin rengi; yanıp sönen küre yoksa None."""
    brighter = cv2.subtract(lit, dark).max(axis=2)
    if brighter.max() < MIN_BLINK_BRIGHTNESS:
        return None
    blob = _round_blob((brighter > brighter.max() / 2).astype(np.uint8) * 255)
    if blob is None:
        return None
    core = cv2.erode(blob[1], np.ones((3, 3), np.uint8)) > 0
    pixels = cv2.cvtColor(lit, cv2.COLOR_BGR2HSV)[core]
    return SphereColor(*np.median(pixels, axis=0)) if len(pixels) else None


def find_sphere(frame: np.ndarray, color: SphereColor) -> Optional[SphereImage]:
    """BGR karede bu renkteki küre; yoksa, kesikse ya da kısmen kapalıysa None."""
    # Yarı parlaklık eşiği: kenar pikselleri yarı dolu olduğunda sayılır, alan yansız kalır
    low = (max(color.hue - HUE_RANGE, 0), color.saturation / 2, color.value / 2)
    high = (min(color.hue + HUE_RANGE, 179), 255, 255)
    blob = _round_blob(cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), low, high))
    return blob[0] if blob else None


def sphere_position(sphere: SphereImage, frame_shape: Sequence[int], tilt_deg: float = 0.0) -> np.ndarray:
    """
    Kürenin merkezi, operatör çerçevesinde (m; kamera başlangıç noktası). Kamera operatöre bakar,
    `tilt_deg` kadar aşağı eğiktir. Uzaklık izin alanından: alan = π f² R² / (Z² cos θ).
    """
    height, width = frame_shape[:2]
    focal = np.hypot(width, height) / 2 / np.tan(np.radians(CAMERA_FOV_DEG) / 2)
    ray = np.array([(sphere.u - (width - 1) / 2) / focal, (sphere.v - (height - 1) / 2) / focal, 1.0])
    depth = focal * SPHERE_RADIUS_M * np.sqrt(np.pi * np.linalg.norm(ray) / sphere.area)
    image_right, image_down, forward = depth * ray
    t = np.radians(tilt_deg)
    down = image_down * np.cos(t) + forward * np.sin(t)
    toward_user = forward * np.cos(t) - image_down * np.sin(t)
    return np.array([-image_right, -down, toward_user])


class OrientationFilter:
    """Jiroskop integrali + ivmeölçerle yavaş eğim düzeltmesi. Yön (yaw) serbestçe kayar."""

    def __init__(self):
        self.rotation: Optional[Rotation] = None  # gövde -> operatör çerçevesi

    def update(self, gyro: Sequence[float], accel: Sequence[float], dt: float) -> None:
        """gyro: rad/s, accel: g; ikisi de gövde eksenlerinde. Duran kumandada accel yukarı bakar."""
        strength = float(np.linalg.norm(accel))
        up = np.asarray(accel, dtype=float) / max(strength, 1e-6)
        if self.rotation is None:
            self.rotation = Rotation.align_vectors([UP], [up])[0]
            return
        rotation = self.rotation * Rotation.from_rotvec(np.asarray(gyro, dtype=float) * dt)
        if abs(strength - 1.0) < 0.1:  # sert harekette ivmeölçer yerçekimini göstermez
            error = np.cross(rotation.apply(up), UP)
            rotation = Rotation.from_rotvec(GRAVITY_GAIN * dt * error) * rotation
        self.rotation = rotation


def clutch_rotation(current: Rotation, anchor: Rotation) -> np.ndarray:
    """
    Debriyajdan beri dönüş, telefon eşleyicisinin `delta_euler` düzeninde (rad): [burnun kalkması, 0,
    kendi ekseni etrafında dönme (+Z)]. Yalnızca çapaya göre ölçülür; yaw kayması etkilemez.
    """
    relative = anchor.inv() * current  # = burnun yön değiştirmesi (swing) * kendi ekseninde dönme (twist)
    _, _, z, w = relative.as_quat()
    twist = 2 * np.arctan2(z, w)
    twist = (twist + np.pi) % (2 * np.pi) - np.pi
    swing = relative * Rotation.from_euler("z", -twist)

    pointing = -anchor.as_matrix()[:, 2]
    right = np.cross(pointing, UP)
    if np.linalg.norm(right) < 0.3:  # neredeyse dik tutuluyor: yatay "sağ" gövdeden alınır
        right = anchor.as_matrix()[:, 0]
    lift = anchor.apply(swing.as_rotvec()) @ (right / np.linalg.norm(right))
    return np.array([lift, 0.0, twist])
