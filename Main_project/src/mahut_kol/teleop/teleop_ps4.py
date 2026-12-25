"""
MahutKol PS4 Kontrolcüsü (DualShock 4) ve Gamepad Teleoperasyon Modülü.

Bu modül, PS4 gamepad analog ve tetik verilerini MahutKol robotunun
eklem uzayı artımsal (delta pos) eylemlerine dönüştürür.
5-DOF kol + 2 parmak kıskaç (7 aksiyon boyutu).
"""

import os
from typing import Dict, List

import numpy as np

# Arka plan joystick olaylarını destekle
os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"

TRIGGER_THRESHOLD = 0.05  # bunun altındaki L2/R2 basışı yok sayılır
RESET_BUTTONS = {2, 3, 9}  # 2 = Üçgen, 9 = Options

class MahutPS4Controller:
    """
    MahutKol için PS4 / Gamepad teleoperasyon denetleyicisi.
    """

    def __init__(
        self,
        deadzone: float = 0.12,
        arm_scale: float = 0.25,
        gripper_scale: float = 0.5,
    ):
        self.deadzone = deadzone
        self.arm_scale = arm_scale
        self.gripper_scale = gripper_scale
        self.joystick = None
        self._pygame_initialized = False

    def _deadzone(self, val: float) -> float:
        """Analog çubuk için ölü bölge filtresi uygular."""
        if abs(val) < self.deadzone:
            return 0.0
        sign = 1.0 if val > 0 else -1.0
        return sign * (abs(val) - self.deadzone) / (1.0 - self.deadzone)

    def compute_action_from_inputs(
        self,
        lx: float,
        ly: float,
        rx: float,
        ry: float,
        l2: float,
        r2: float,
        droll: float = 0.0,
    ) -> np.ndarray:
        """
        Ham girdi değerlerinden 7 boyutlu eklem aksiyonu hesaplar:
        [joint0, joint1, joint2, joint3, joint4, finger_left, finger_right]
        """
        # 5 Kol eklemi:
        # joint0 (Taban Yaw): Sol stick X (- sol, + sağ)
        # joint1 (Omuz Pitch): Sol stick Y (ileri itince -ly pozitiftir)
        # joint2 (Dirsek Pitch): Sağ stick Y (ileri itince -ry pozitiftir)
        # joint3 (Bilek Pitch): Sağ stick X (sağa itince rx pozitiftir)
        # joint4 (Bilek Roll): D-Pad X (- sol, + sağ) veya droll
        j0 = float(-self._deadzone(lx) * self.arm_scale)
        j1 = float(-self._deadzone(ly) * self.arm_scale)
        j2 = float(-self._deadzone(ry) * self.arm_scale)
        j3 = float(self._deadzone(rx) * self.arm_scale)
        j4 = float(self._deadzone(droll) * self.arm_scale)

        # Tutucu (Prismatic):
        # 0 = açık; sınırlama clip_action'da (action_source.py).
        # R2 tetiği basıldıkça kapatır (+delta).
        # L2 tetiği basıldıkça açar (-delta).
        close_amount = float(r2) if float(r2) > TRIGGER_THRESHOLD else 0.0
        open_amount = float(l2) if float(l2) > TRIGGER_THRESHOLD else 0.0
        grip_delta = float((close_amount - open_amount) * self.gripper_scale)

        return np.array([j0, j1, j2, j3, j4, grip_delta, grip_delta], dtype=np.float32)

    def is_reset_requested(
        self,
        pressed_buttons: List[int],
        pressed_keys: List[str],
    ) -> bool:
        """
        Üçgen (Button 2), Options (Button 9), Button 3 veya klavyede 'r'
        tuşuna basılıp basılmadığını denetler.
        """
        return any(b in RESET_BUTTONS for b in pressed_buttons) or any(k.lower() == "r" for k in pressed_keys)

    def init_joystick(self) -> bool:
        """
        Pygame joystick alt sistemini başlatır ve bağlı kontrolcüyü seçer.
        Bağlı gamepad varsa True, yoksa False döner.
        """
        try:
            import pygame
            if not pygame.get_init():
                pygame.init()
            if not pygame.joystick.get_init():
                pygame.joystick.init()

            self._pygame_initialized = True
            count = pygame.joystick.get_count()
            if count > 0:
                self.joystick = pygame.joystick.Joystick(0)
                self.joystick.init()
                return True
            return False
        except Exception as e:
            print(f"[UYARI] Pygame joystick başlatılamadı: {e}")
            return False

    def poll_action(self) -> np.ndarray:
        """
        Bağlı gamepad veya klavyeden canlı olayları okuyup 7 boyutlu aksiyon üretir.
        """
        if not self._pygame_initialized:
            if not self.init_joystick():
                return np.zeros(7, dtype=np.float32)

        import pygame
        pygame.event.pump()

        inputs = self._read_keyboard() if self.joystick is None else self._read_joystick()
        return self.compute_action_from_inputs(**inputs)

    def _read_joystick(self) -> Dict[str, float]:
        """compute_action_from_inputs() girdileri; kolda olmayan eksenler 0 sayılır."""
        num_axes = self.joystick.get_numaxes()

        def axis(index: int) -> float:
            return self.joystick.get_axis(index) if num_axes > index else 0.0

        if num_axes >= 6:
            # Standart Linux PS4 / DualShock haritası; tetikler [-1, 1] -> [0, 1]
            rx, ry = axis(3), axis(4)
            l2 = max(0.0, (axis(2) + 1.0) / 2.0)
            r2 = max(0.0, (axis(5) + 1.0) / 2.0)
        else:
            rx, ry, l2, r2 = axis(2), axis(3), 0.0, 0.0

        droll = float(self.joystick.get_hat(0)[0]) if self.joystick.get_numhats() > 0 else 0.0
        return dict(lx=axis(0), ly=axis(1), rx=rx, ry=ry, l2=l2, r2=r2, droll=droll)

    @staticmethod
    def _read_keyboard() -> Dict[str, float]:
        """Gamepad yoksa klavye: SPACE kıskacı kapatır, F açar."""
        import pygame

        keys = pygame.key.get_pressed()

        def pair(negative_key: int, positive_key: int) -> float:
            """İkisi birden basılıysa pozitif tuş geçerlidir."""
            if keys[positive_key]:
                return 1.0
            return -1.0 if keys[negative_key] else 0.0

        return dict(
            lx=-1.0 if keys[pygame.K_d] else float(keys[pygame.K_a]),  # ikisi birden basılıysa D geçerli
            ly=pair(pygame.K_w, pygame.K_s),
            rx=pair(pygame.K_LEFT, pygame.K_RIGHT),
            ry=pair(pygame.K_UP, pygame.K_DOWN),
            l2=float(keys[pygame.K_f]),
            r2=float(keys[pygame.K_SPACE]),
            droll=pair(pygame.K_q, pygame.K_e),
        )

    def poll_reset(self) -> bool:
        """Canlı olarak reset basılıp basılmadığını kontrol eder."""
        if not self._pygame_initialized:
            return False

        import pygame
        pygame.event.pump()

        pressed_buttons = []
        if self.joystick is not None:
            pressed_buttons = [b for b in range(self.joystick.get_numbuttons()) if self.joystick.get_button(b)]
        pressed_keys = ["r"] if pygame.key.get_pressed()[pygame.K_r] else []

        return self.is_reset_requested(pressed_buttons, pressed_keys)
