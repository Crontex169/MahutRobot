"""
PS Move + PS Eye ile teleoperasyon (`mahut-record --device psmove`). Kurulum: docs/PSMOVE.md

Işıklı küre kıskacın ucu gibi davranır. Tuşlar (iki kumandada da aynı; önce basan sürer):
    MOVE (basılı)  debriyaj: basılıyken kol eli izler, bırakınca yerinde kalır
    T (tetik)      kıskaç: bastıkça kapanır
    ✕ / ○          bölümü kaydet / at ve yeniden dene
İlk MOVE basışında küre bir an sönüp yanar ve kameradaki rengi ölçülür.

Akış: arka plandaki `PSMoveReader` her kamera karesinde küreyi ve IMU'yu okur, debriyaja göre
hareketi telefonla aynı `TeleopSharedState`'e yazar; eklem hedefini telefonun eşleyicisi üretir.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

import numpy as np

from mahut_kol.teleop.phone_server import TeleopSharedState
from mahut_kol.teleop.phone_webxr import ClutchActionSource
from mahut_kol.teleop.psmove_device import Button, Camera, connect_controllers
from mahut_kol.teleop.psmove_tracking import (
    OrientationFilter,
    SphereColor,
    SphereImage,
    clutch_rotation,
    find_sphere,
    measure_color,
    sphere_position,
)

CONFIG: Dict[str, Any] = {
    "camera_index": None,     # None = PS Eye'ı kendisi bulur
    "camera_tilt_deg": 0.0,   # kamera aşağı bakıyorsa artı
    "camera_exposure": 0.3,   # 0-1; oda ışığı küreyi soluklaştırıyorsa azaltın
}

LED_COLORS = ((255, 0, 255), (0, 255, 255))  # kumanda başına bir renk; tonları birbirinden uzak
LED_SETTLE_S = 0.35       # psmoveapi LED'i en çok 120 ms'de bir yazar; Bluetooth ve kamera gecikmesiyle
DISCONNECT_S = 0.5        # bu süre sensör raporu gelmezse kumanda kopmuş sayılır
RUMBLE = 160
RUMBLE_S = 0.4
BUTTON_EVENTS = {Button.CROSS: "save", Button.CIRCLE: "discard"}


class TrackedMove:
    """Bir kumanda ve takip durumu."""

    def __init__(self, device, led: Sequence[int], now: float):
        self.device = device
        self.led = led
        self.color: Optional[SphereColor] = None  # kameradaki renk; ilk MOVE basışında ölçülür
        self.sphere: Optional[SphereImage] = None  # son karedeki iz; görünmüyorsa None
        self.position = np.zeros(3)  # son görülen konum
        self.orientation = OrientationFilter()
        self.last_report = now
        self.connected = True
        self.rumble_until = now
        self.held = 0  # önceki karede basılı tuşlar
        device.set_leds(led)

    def poll(self, now: float) -> None:
        samples = self.device.poll()
        if samples:
            dt = (now - self.last_report) / len(samples)
            for gyro, accel in samples:
                self.orientation.update(gyro, accel, dt)
            self.last_report = now
        self.connected = now - self.last_report < DISCONNECT_S
        self.device.set_rumble(RUMBLE if now < self.rumble_until else 0)

    def track(self, frame: np.ndarray, tilt_deg: float) -> None:
        self.sphere = find_sphere(frame, self.color) if self.color else None
        if self.sphere:
            self.position = sphere_position(self.sphere, frame.shape, tilt_deg)

    def newly_pressed(self) -> int:
        pressed = self.device.buttons & ~self.held
        self.held = self.device.buttons
        return pressed


class PSMoveReader(threading.Thread):
    """Kamera hızında kumandaları izler ve debriyaja göre hareketi `state`'e yazar."""

    def __init__(self, state: TeleopSharedState, devices: Sequence, camera, tilt_deg: float = 0.0,
                 clock: Callable[[], float] = time.monotonic):
        super().__init__(daemon=True, name="psmove")
        self.state = state
        self.camera = camera
        self.tilt_deg = tilt_deg
        self.clock = clock
        self.moves: List[TrackedMove] = [TrackedMove(d, led, clock()) for d, led in zip(devices, LED_COLORS)]
        self.driver: Optional[TrackedMove] = None  # kolu en son süren kumanda; kıskaç onun tetiğini izler
        self.driving = False
        self.frame: Optional[np.ndarray] = None  # önizleme için son kare
        self.error: Optional[str] = None
        self.success_rumble = False
        self._events: Set[str] = set()
        self._stop_requested = threading.Event()

    def run(self) -> None:
        try:
            while not self._stop_requested.is_set():
                self.step()
        except Exception as e:  # iş parçacığı sessizce ölmesin: kol durur, hata pencerede görünür
            self.error = f"PS Move okuması durdu: {e}"
            print(f"[PS Move] {self.error}", flush=True)

    def stop(self) -> None:
        self._stop_requested.set()
        if self.is_alive():
            self.join(timeout=2.0)

    def take_events(self) -> Set[str]:
        with self.state.lock:
            events, self._events = self._events, set()
        return events

    def step(self) -> None:
        """Bir kamera karesi."""
        now = self._read_frame()
        for move in self.moves:
            move.track(self.frame, self.tilt_deg)
        if self.success_rumble:
            self.success_rumble = False
            for move in self.moves:
                move.rumble_until = now + RUMBLE_S
        if self.driving and not (self.driver.connected and self.driver.device.buttons & Button.MOVE):
            self.driving = False

        for move in self.moves:
            pressed = move.newly_pressed()
            with self.state.lock:
                self._events |= {event for button, event in BUTTON_EVENTS.items() if pressed & button}
            if pressed & Button.MOVE and not self.driving:
                self._start_driving(move, now)
        self._publish()

    def _read_frame(self) -> float:
        self.frame = self.camera.read()
        now = self.clock()
        for move in self.moves:
            move.poll(now)
        return now

    def _start_driving(self, move: TrackedMove, now: float) -> None:
        if move.color is None:
            self._measure_color(move)
        elif move.sphere is None:
            move.rumble_until = now + RUMBLE_S  # küre görünmüyor: kol sürülemez
        else:
            self.driver, self.driving = move, True
            self._anchor_position = move.position
            self._anchor_rotation = move.orientation.rotation

    def _measure_color(self, move: TrackedMove) -> None:
        dark = self._frame_with_led(move, (0, 0, 0))
        lit = self._frame_with_led(move, move.led)
        move.color = measure_color(dark, lit)
        if move.color is None:
            move.rumble_until = self.clock() + RUMBLE_S

    def _frame_with_led(self, move: TrackedMove, rgb: Sequence[int]) -> np.ndarray:
        move.device.set_leds(rgb)
        settled = self.clock() + LED_SETTLE_S
        while self._read_frame() < settled:
            pass
        return self.frame

    def _publish(self) -> None:
        packet: Dict[str, Any] = {"clutch": self.driving}
        if self.driver:
            packet["gripper"] = 1.0 - self.driver.device.trigger
        if self.driving:
            packet["delta_pos"] = self.driver.position - self._anchor_position
            packet["delta_euler"] = clutch_rotation(self.driver.orientation.rotation, self._anchor_rotation)
        self.state.update_teleop(packet)


class PSMoveActionSource(ClutchActionSource):
    """PS Move'u `ActionSource` olarak sunar. Sahte kumanda ve kamerayla donanımsız test edilir."""

    name = "psmove"

    def __init__(self, config: Optional[Dict[str, Any]] = None, controllers: Optional[Sequence] = None,
                 camera=None, clock: Callable[[], float] = time.monotonic, start_thread: bool = True):
        super().__init__({**CONFIG, **(config or {})})
        self.devices = connect_controllers() if controllers is None else controllers
        self.camera = camera or Camera(self.cfg["camera_index"], self.cfg["camera_exposure"])
        self.reader = PSMoveReader(self.state, self.devices, self.camera, self.cfg["camera_tilt_deg"], clock)
        self._success = False
        if start_thread:
            self.reader.start()

    def poll_events(self) -> Set[str]:
        return super().poll_events() | self.reader.take_events()

    def start_hint(self) -> str:
        if self.reader.error:
            return self.reader.error
        if not any(move.color for move in self.reader.moves):
            return "Küreyi kameraya gösterip MOVE tuşuna bir kez basın (renk ölçülür, küre yanıp söner)"
        return "Başlamak için MOVE tuşunu basılı tutun"

    def status_text(self) -> str:
        reader = self.reader
        if reader.error:
            return reader.error
        move = reader.driver or reader.moves[0]
        if not move.connected:
            return "PS Move BAĞLANTI YOK: PS tuşuna basıp programı yeniden başlatın"
        clutch = "sürüyor" if reader.driving else "bırakıldı"
        sphere = "küre görünüyor" if move.sphere else "KÜRE GÖRÜNMÜYOR"
        return f"PS Move {clutch}, {sphere}, pil {move.device.battery}{self._mapper_warnings()}"

    def publish_status(self, **status) -> None:
        success = bool(status.get("success"))
        if success and not self._success:
            self.reader.success_rumble = True
        self._success = success

    def close(self) -> None:
        self.reader.stop()
        for device in self.devices:
            device.close()
        self.camera.close()
