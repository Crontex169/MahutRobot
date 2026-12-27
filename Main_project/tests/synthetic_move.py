"""
Donanımsız PS Move denemesi: gerçek geometriyle çizilen kamera görüntüsü ve sahte kumanda.

Küre her piksel için ışın-küre kesişimiyle çizilir (takip kodunun yaklaşık formülü kullanılmaz);
sensör okumaları da kumandanın gerçek pozundan türetilir. Operatör çerçevesi WebXR ile aynıdır:
+X sağ, +Y yukarı, +Z kullanıcıya doğru; kumandanın küresi gövde -Z yönündedir.
"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from mahut_kol.teleop.psmove_tracking import CAMERA_FOV_DEG, SPHERE_RADIUS_M

HEIGHT, WIDTH = 480, 640
FOCAL_PX = np.hypot(WIDTH, HEIGHT) / 2 / np.tan(np.radians(CAMERA_FOV_DEG) / 2)
FPS = 60.0


def operator_to_camera(p, tilt_deg=0.0):
    """Kamera operatöre bakar: görüntünün sağı operatörün solu. tilt > 0: kamera aşağı bakıyor."""
    right, up, toward_user = p
    t = np.radians(tilt_deg)
    down, forward = -up, toward_user
    return np.array([-right, down * np.cos(t) - forward * np.sin(t), forward * np.cos(t) + down * np.sin(t)])


def draw_sphere(image, center, rgb, oversample=4):
    """Kameradaki küreyi kenar yumuşatmalı çizer (alt piksel ışınlarının küreyi kesme oranı)."""
    n = oversample
    middle = center[:2] / center[2] * FOCAL_PX + [(WIDTH - 1) / 2, (HEIGHT - 1) / 2]
    reach = 2 * SPHERE_RADIUS_M / center[2] * FOCAL_PX + 2  # izin iki katı: köşede uzayan elips de sığar
    u0, v0 = np.maximum(np.floor(middle - reach), 0).astype(int)
    u1, v1 = np.minimum(np.ceil(middle + reach), [WIDTH, HEIGHT]).astype(int)
    if u0 >= u1 or v0 >= v1:
        return
    us = (np.arange(u0 * n, u1 * n) + 0.5) / n - 0.5 - (WIDTH - 1) / 2
    vs = (np.arange(v0 * n, v1 * n) + 0.5) / n - 0.5 - (HEIGHT - 1) / 2
    x, y = np.meshgrid(us / FOCAL_PX, vs / FOCAL_PX)
    along = x * center[0] + y * center[1] + center[2]
    hit = along**2 >= (x**2 + y**2 + 1) * (center @ center - SPHERE_RADIUS_M**2)
    coverage = hit.reshape(v1 - v0, n, u1 - u0, n).mean(axis=(1, 3))[..., None]
    region = image[v0:v1, u0:u1]
    region[:] = (1 - coverage) * region + coverage * np.array(rgb[::-1], dtype=float)


def render(spheres, noise=3.0, rng=None, background=12.0):
    """[(kamera konumu, rgb)] -> bulanık ve gürültülü BGR görüntü."""
    image = np.full((HEIGHT, WIDTH, 3), background)
    image[300:420, 60:200] = (20, 25, 70)  # loş kırmızı bir eşya
    for center, rgb in spheres:
        if any(rgb):
            draw_sphere(image, np.asarray(center, dtype=float), 0.88 * np.array(rgb))
    image = cv2.GaussianBlur(image, (0, 0), 0.8)
    rng = rng or np.random.default_rng(0)
    return np.clip(image + noise * rng.standard_normal(image.shape, dtype=np.float32), 0, 255).astype(np.uint8)


class FakeMove:
    """`psmove_device.MoveController` arayüzü; pozu testten verilir."""

    def __init__(self, serial="sahte", position=(0.0, 0.0, 0.7)):
        self.serial = serial
        self.position = np.array(position, dtype=float)
        self.rotation = Rotation.identity()
        self.buttons = 0
        self.trigger = 0.0
        self.battery = "dolu"
        self.leds = (0, 0, 0)
        self.rumble = 0
        self.connected = True
        self.visible = True
        self._sampled_rotation = self.rotation

    def poll(self):
        """Bir kare süresince iki yarım örnek: jiroskop (rad/s) ve ivmeölçer (g), gövde eksenlerinde."""
        if not self.connected:
            return []
        gyro = (self._sampled_rotation.inv() * self.rotation).as_rotvec() * FPS
        self._sampled_rotation = self.rotation
        return [(gyro, self.rotation.inv().apply([0.0, 1.0, 0.0]))] * 2

    def set_leds(self, rgb):
        self.leds = tuple(rgb)

    def set_rumble(self, value):
        self.rumble = value

    def close(self):
        pass


class FakeCamera:
    """`read()` her çağrıda kumandaların o anki yerini çizer ve sahte saati bir kare ilerletir."""

    def __init__(self, moves, tilt_deg=0.0):
        self.moves = moves
        self.tilt_deg = tilt_deg
        self.time = 0.0
        self.rng = np.random.default_rng(1)

    def clock(self):
        return self.time

    def read(self):
        self.time += 1.0 / FPS
        return render([(operator_to_camera(m.position, self.tilt_deg), m.leds) for m in self.moves if m.visible],
                      rng=self.rng)

    def close(self):
        pass
