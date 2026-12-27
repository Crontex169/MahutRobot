"""
Kayıt operatör arayüzü (pygame / terminal) ve hedef bölge işareti.

İşaret yalnızca operatör ekranına çizilir, sahneye eklenmez: kaydedilen gözlemler işaretsiz kalır.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, List, Optional, Set

import numpy as np

from mahut_kol.envs.multi_shape_task import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    FRONT_CAMERA_NAME,
    SUCCESS_XY_TOLERANCE,
    WRIST_CAMERA_NAME,
)

# ---------------------------------------------------------------------------
# Hedef bölge işareti (yalnızca operatör ekranı)
# ---------------------------------------------------------------------------

CAMERAS = (FRONT_CAMERA_NAME, WRIST_CAMERA_NAME)  # pencerede soldan sağa
TEXT_AREA_HEIGHT = 90  # görüntülerin altındaki talimat/durum alanı (piksel)

Overlay = Dict[str, List[np.ndarray]]  # kamera adı -> [poligon (N, 2) piksel, merkez (1, 2) piksel]


def goal_region_world(env, n: int = 32) -> Optional[np.ndarray]:
    """
    Kabul bölgesinin dünya noktaları (n, 3): hedefin oturma yüzeyinde (masa ya da TOP'ta
    referansın üstü), yarıçapı SUCCESS_XY_TOLERANCE olan daire. Son satır merkezdir.
    """
    task = env.unwrapped
    try:
        target = task.get_relational_target_position()[0].cpu().numpy().astype(np.float64)
    except Exception:
        return None
    surface_z = target[2] - float(getattr(task, "object_height", 0.0)) / 2.0 + 0.001
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([target[0] + SUCCESS_XY_TOLERANCE * np.cos(angles),
                     target[1] + SUCCESS_XY_TOLERANCE * np.sin(angles),
                     np.full(n, surface_z)], axis=1)
    return np.vstack([ring, [target[0], target[1], surface_z]])


def project_points(params: Dict[str, Any], pts: np.ndarray) -> Optional[np.ndarray]:
    """OpenCV kamerası: dünya noktaları -> piksel (N, 2); kameranın arkasındaysa None."""

    def _np(x):
        x = x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)
        return x[0] if x.ndim == 3 else x

    extrinsic, intrinsic = _np(params["extrinsic_cv"]), _np(params["intrinsic_cv"])
    pts_cam = (extrinsic[:, :3] @ pts.T + extrinsic[:, 3:4]).T
    if np.any(pts_cam[:, 2] <= 1e-4):
        return None
    uv = (intrinsic @ pts_cam.T).T
    return uv[:, :2] / uv[:, 2:3]


def goal_overlay(env, cameras=CAMERAS) -> Overlay:
    """
    Hedef bölgenin kamera görüntülerindeki pikselleri. Bu işaret SAHNEYE EKLENMEZ, yalnızca
    pygame penceresine çizilir: kaydedilen gözlemler işaretsiz kalır (aksi halde politika
    işarete bakmayı öğrenir ve gerçek kullanımda işaret olmadığı için başarısız olurdu).
    """
    pts = goal_region_world(env)
    if pts is None:
        return {}
    params = env.unwrapped.get_sensor_params()
    out: Overlay = {}
    for cam in cameras:
        if cam in params:
            uv = project_points(params[cam], pts)
            if uv is not None:
                out[cam] = [uv[:-1], uv[-1:]]
    return out


# ---------------------------------------------------------------------------
# Operatör arayüzü
# ---------------------------------------------------------------------------


class TerminalUI:
    """Ekransız arayüz: talimatı yazdırır, onayı input() ile alır."""

    def show_instruction(self, text: str, extra: str = "") -> None:
        print(f"\n🗣️  TALİMAT: {text}  {extra}", flush=True)

    def update(self, obs, status: str, success: bool, overlay: Optional[Overlay] = None) -> Set[str]:
        return set()

    def confirm(self, prompt: str, device_events: Optional[Callable[[], Set[str]]] = None) -> str:
        """Kararı klavyeden bekler; `device_events` (kumanda tuşları) burada dinlenmez, input() bloklar."""
        try:
            ans = input(f"{prompt} [Enter=kaydet / r=at ve yeniden dene / q=çık]: ").strip().lower()
        except EOFError:
            return "quit"
        return {"": "save", "r": "discard", "q": "quit"}.get(ans, "discard")

    def close(self) -> None:
        pass


class PygameUI:
    """
    Pencere: front + wrist kamera görüntüsü, talimat ve durum. Tuşlar:
    Enter = kaydet (başarı sonrası), R = at ve yeniden dene, Q/Esc = çık.
    Klavye teleopu (GamepadKeyboardActionSource) da bu pencerenin odağını kullanır.
    """

    def __init__(self, scale: int = 3, control_camera: Optional[str] = None):
        # Telefon hareketinin göre olduğu kamera ("front" | "wrist"); None = etiket yok
        self.control_camera = control_camera
        # SDL varsayılan olarak SIGINT/SIGTERM'i yakalayıp pencereye QUIT olayı gönderir; bu da
        # betiğin "çıkılıyor" deyip sessizce kapanmasına yol açıyordu. Sinyaller Python'da kalsın.
        os.environ.setdefault("SDL_NO_SIGNAL_HANDLERS", "1")
        import pygame

        self.pg = pygame
        pygame.init()
        self.scale = scale
        window_size = (CAMERA_WIDTH * scale * 2, CAMERA_HEIGHT * scale + TEXT_AREA_HEIGHT)
        self.screen = pygame.display.set_mode(window_size)
        pygame.display.set_caption("MahutKol VLA kayıt")
        self.font = pygame.font.SysFont("dejavusans", 20)
        self.small = pygame.font.SysFont("dejavusans", 16)
        self.instruction = ""

    def show_instruction(self, text: str, extra: str = "") -> None:
        self.instruction = text
        print(f"\n🗣️  TALİMAT: {text}  {extra}", flush=True)

    def _events(self) -> Set[str]:
        ev = set()
        for e in self.pg.event.get():
            if e.type == self.pg.QUIT:
                print("[Arayüz] Pencere kapatıldı (QUIT).", flush=True)
                ev.add("quit")
            elif e.type == self.pg.KEYDOWN:
                if e.key in (self.pg.K_RETURN, self.pg.K_KP_ENTER):
                    ev.add("save")
                elif e.key == self.pg.K_r:
                    ev.add("discard")
                elif e.key in (self.pg.K_q, self.pg.K_ESCAPE):
                    print(f"[Arayüz] '{self.pg.key.name(e.key)}' tuşu: çıkış.", flush=True)
                    ev.add("quit")
        return ev

    def update(self, obs, status: str, success: bool, overlay: Optional[Overlay] = None) -> Set[str]:
        pg = self.pg
        self.screen.fill((20, 20, 24))
        side = CAMERA_WIDTH * self.scale
        for i, cam in enumerate(CAMERAS):
            img = obs["sensor_data"][cam]["rgb"][0].cpu().numpy()
            surf = pg.surfarray.make_surface(np.transpose(img, (1, 0, 2)))
            surf = pg.transform.scale(surf, (side, side))
            if overlay and cam in overlay:
                self._draw_goal(surf, overlay[cam], img.shape[1], img.shape[0], success)
            self.screen.blit(surf, (i * side, 0))
            self._draw_control_label(cam, i * side, side)
        text_y = CAMERA_HEIGHT * self.scale + 8
        text_color = (80, 230, 120) if success else (235, 235, 235)
        self.screen.blit(self.font.render(self.instruction, True, text_color), (10, text_y))
        self.screen.blit(self.small.render(status, True, (170, 170, 190)), (10, text_y + 32))
        hint = "R: at ve yeniden dene   Q: çık"
        if success:
            hint = "BAŞARILI - kolu uzaklaştır; kayıt durunca Enter: kaydet, R: at"
        self.screen.blit(self.small.render(hint, True, text_color), (10, text_y + 56))
        pg.display.flip()
        return self._events()

    def _draw_control_label(self, cam: str, x0: int, side: int) -> None:
        """
        İki kamerada sağ-sol ve ileri-geri birbirinin tersidir; operatör yanlış görüntüye bakınca
        kontrol ters sanılıyordu. Yalnızca pencereye çizilir, kayda girmez.
        """
        if self.control_camera is None:
            return
        pg = self.pg
        active = cam == self.control_camera
        color = (60, 220, 110) if active else (235, 170, 60)
        text = "KONTROL BU GÖRÜNTÜYE GÖRE" if active else "SADECE BAKIŞ - YÖNLER TERS"
        label = self.small.render(text, True, (0, 0, 0))
        pg.draw.rect(self.screen, color, (x0 + 6, 6, label.get_width() + 12, label.get_height() + 6))
        self.screen.blit(label, (x0 + 12, 9))
        if active:
            pg.draw.rect(self.screen, color, (x0, 0, side, side), width=4)

    def _draw_goal(self, surf, polys, w: int, h: int, success: bool) -> None:
        """Kabul bölgesi: yarı saydam yeşil daire + kenar + merkez noktası (yalnızca ekranda).
        Başarıda kenar beyaz ve kalın. Koyu daire ahşap masada seçilmiyordu."""
        pg = self.pg
        sx, sy = surf.get_width() / w, surf.get_height() / h
        ring = [(float(x * sx), float(y * sy)) for x, y in polys[0]]
        cx, cy = float(polys[1][0][0] * sx), float(polys[1][0][1] * sy)
        layer = pg.Surface(surf.get_size(), pg.SRCALPHA)
        pg.draw.polygon(layer, (60, 230, 110, 140 if success else 90), ring)
        edge = (255, 255, 255, 255) if success else (40, 220, 90, 255)
        pg.draw.polygon(layer, edge, ring, width=4 if success else 3)
        pg.draw.circle(layer, (255, 255, 255, 220), (cx, cy), 3)
        surf.blit(layer, (0, 0))

    def confirm(self, prompt: str, device_events: Optional[Callable[[], Set[str]]] = None) -> str:
        """Pencereden ya da teleop cihazından karar bekler: "save", "discard" ya da "quit"."""
        print(f"{prompt}  (pencerede Enter=kaydet, R=at, Q=çık; PS Move'da ✕=kaydet, ○=at)", flush=True)
        while True:
            ev = self._events() | (device_events() if device_events else set())
            if "reset" in ev:  # telefondaki "Sıfırla"
                ev.add("discard")
            for k in ("save", "discard", "quit"):
                if k in ev:
                    return k
            time.sleep(0.02)

    def close(self) -> None:
        self.pg.quit()
