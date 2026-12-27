"""
PS Move ve PS Eye donanım erişimi: psmoveapi (ctypes) ve kamera ayarları. Kurulum: docs/PSMOVE.md

`MoveController` psmoveapi'den yalnızca ham sensör, tuş ve LED kullanır; poz tahmini `psmove_tracking.py`'de.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import enum
import os
import struct
import sys
from ctypes import POINTER, byref, c_bool, c_char_p, c_float, c_int, c_ubyte, c_uint, c_void_p
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

LIBRARY_ENV = "PSMOVEAPI_LIBRARY_PATH"  # kitaplığın klasörü; psmoveapi'nin Python örnekleriyle aynı ad
SETUP_HINT = "Kurulum: Main_project/docs/PSMOVE.md"

CONNECTED_BY_BLUETOOTH = 0  # enum PSMove_Connection_Type
BATTERY_TEXT = {0: "boş", 1: "%20", 2: "%40", 3: "%60", 4: "%80", 5: "dolu", 0xEE: "şarjda", 0xEF: "dolu (şarjda)"}


class Button(enum.IntFlag):
    """enum PSMove_Button"""

    TRIANGLE = 1 << 4
    CIRCLE = 1 << 5
    CROSS = 1 << 6
    SQUARE = 1 << 7
    SELECT = 1 << 8
    START = 1 << 11
    PS = 1 << 16
    MOVE = 1 << 19
    TRIGGER = 1 << 20


# ---------------------------------------------------------------------------
# Kumandalar
# ---------------------------------------------------------------------------

_VECTOR = [POINTER(c_float)] * 3
_SIGNATURES = {  # ad: (dönüş, argümanlar) - include/psmove.h
    "psmove_count_connected": (c_int, []),
    "psmove_connect_by_id": (c_void_p, [c_int]),
    "psmove_disconnect": (None, [c_void_p]),
    "psmove_connection_type": (c_int, [c_void_p]),
    "psmove_get_serial": (c_void_p, [c_void_p]),
    "psmove_free_mem": (None, [c_void_p]),
    "psmove_has_calibration": (c_bool, [c_void_p]),
    "psmove_poll": (c_int, [c_void_p]),
    "psmove_get_buttons": (c_uint, [c_void_p]),
    "psmove_get_trigger": (c_ubyte, [c_void_p]),
    "psmove_get_battery": (c_int, [c_void_p]),
    "psmove_get_accelerometer_frame": (None, [c_void_p, c_int, *_VECTOR]),
    "psmove_get_gyroscope_frame": (None, [c_void_p, c_int, *_VECTOR]),
    "psmove_set_leds": (None, [c_void_p, c_ubyte, c_ubyte, c_ubyte]),
    "psmove_set_rumble": (None, [c_void_p, c_ubyte]),
    "psmove_update_leds": (c_int, [c_void_p]),
}


def load_library() -> ctypes.CDLL:
    """libpsmoveapi'yi yükler: önce PSMOVEAPI_LIBRARY_PATH klasörü, sonra sistem yolu."""
    name = {"win32": "psmoveapi.dll", "darwin": "libpsmoveapi.dylib"}.get(sys.platform, "libpsmoveapi.so")
    folder = os.environ.get(LIBRARY_ENV)
    path = str(Path(folder).expanduser() / name) if folder else ctypes.util.find_library("psmoveapi")
    if path is None:
        raise RuntimeError(f"psmoveapi bulunamadı; {LIBRARY_ENV} ile {name} dosyasının klasörünü verin. {SETUP_HINT}")
    try:
        lib = ctypes.CDLL(path)
    except OSError as e:
        raise RuntimeError(f"psmoveapi yüklenemedi ({path}): {e}. {SETUP_HINT}") from e
    for function, (result, arguments) in _SIGNATURES.items():
        getattr(lib, function).restype = result
        getattr(lib, function).argtypes = arguments
    return lib


class MoveController:
    """Bluetooth ile bağlı bir PS Move. Sensörler gövde eksenlerinde: +X sağ, +Y tuş yüzü, küre -Z."""

    def __init__(self, lib: ctypes.CDLL, handle: int):
        self._lib = lib
        self._handle = handle
        serial = lib.psmove_get_serial(handle)
        self.serial = ctypes.cast(serial, c_char_p).value.decode() if serial else "?"
        lib.psmove_free_mem(serial)
        self.buttons = 0
        self.trigger = 0.0  # 0 = bırakılmış, 1 = sonuna kadar basılı
        if not lib.psmove_has_calibration(handle):
            raise RuntimeError(f"{self.serial} kumandasının sensör kalibrasyonu yok: USB ile bağlayıp "
                               f"'sudo psmove pair' çalıştırın. {SETUP_HINT}")

    def poll(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Bekleyen raporları okur; eskiden yeniye (jiroskop rad/s, ivmeölçer g) örnekleri."""
        samples = []
        while self._lib.psmove_poll(self._handle):
            for half_frame in (0, 1):
                samples.append((self._vector("psmove_get_gyroscope_frame", half_frame),
                                self._vector("psmove_get_accelerometer_frame", half_frame)))
            self.buttons = self._lib.psmove_get_buttons(self._handle)
            self.trigger = self._lib.psmove_get_trigger(self._handle) / 255.0
        self._lib.psmove_update_leds(self._handle)  # küre 4-5 s'de bir yenilenmezse söner
        return samples

    def _vector(self, function: str, half_frame: int) -> np.ndarray:
        x, y, z = c_float(), c_float(), c_float()
        getattr(self._lib, function)(self._handle, half_frame, byref(x), byref(y), byref(z))
        # Sensör ekseni: +y küreye, +z tuş yüzüne bakar (psmove_orientation.cpp, "opengl" dönüşümü)
        return np.array([x.value, z.value, -y.value])

    @property
    def battery(self) -> str:
        return BATTERY_TEXT.get(self._lib.psmove_get_battery(self._handle), "?")

    def set_leds(self, rgb: Sequence[int]) -> None:
        self._lib.psmove_set_leds(self._handle, *rgb)

    def set_rumble(self, value: int) -> None:
        self._lib.psmove_set_rumble(self._handle, value)

    def close(self) -> None:
        self.set_leds((0, 0, 0))
        self.set_rumble(0)
        self._lib.psmove_update_leds(self._handle)
        self._lib.psmove_disconnect(self._handle)


def connect_controllers() -> List[MoveController]:
    """Bluetooth ile bağlı bütün kumandalar (USB'den sensör okunamaz)."""
    lib = load_library()
    handles = [lib.psmove_connect_by_id(i) for i in range(lib.psmove_count_connected())]
    wireless = [h for h in handles if h and lib.psmove_connection_type(h) == CONNECTED_BY_BLUETOOTH]
    if not wireless:
        usb = " (USB ile bağlı olan var: kabloyu çıkarıp PS tuşuna basın)" if any(handles) else ""
        raise RuntimeError(f"Bluetooth ile bağlı PS Move yok{usb}. {SETUP_HINT}")
    return [MoveController(lib, h) for h in wireless]


# ---------------------------------------------------------------------------
# Kamera
# ---------------------------------------------------------------------------

_VIDIOC_S_CTRL = 0xC008561C  # linux/videodev2.h; struct v4l2_control {u32 id; s32 value}
_V4L2_CONTROLS = {  # linux/v4l2-controls.h
    "autogain": 0x00980912,
    "gain": 0x00980913,
    "auto_white_balance": 0x0098090C,
    "exposure_auto": 0x009A0901,
    "exposure": 0x00980911,
}


def find_ps_eye() -> Optional[int]:
    """PS Eye'ın /dev/videoN numarası (çekirdekteki ov534 sürücüsünden tanınır); yoksa None."""
    for device in sorted(Path("/sys/class/video4linux").glob("video*")):
        if (device / "device" / "driver").resolve().name == "ov534":
            return int(device.name.removeprefix("video"))
    return None


class Camera:
    """Küre takibi için kamera: 640x480, 60 Hz, sabit ve kısa pozlama (karanlık fon, parlak küre)."""

    def __init__(self, index: Optional[int] = None, exposure: float = 0.3):
        import cv2

        if index is None:
            index = find_ps_eye()
        if index is None:
            raise RuntimeError(f"PS Eye bulunamadı; başka kamera için --camera N verin. {SETUP_HINT}")
        self.index = index
        self._capture = cv2.VideoCapture(index)
        if not self._capture.isOpened():
            raise RuntimeError(f"Kamera {index} açılamadı. {SETUP_HINT}")
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._capture.set(cv2.CAP_PROP_FPS, 60)
        if sys.platform == "linux":
            self._fix_exposure(exposure)

    def _fix_exposure(self, exposure: float) -> None:
        import fcntl

        settings = {"gain": 0, "autogain": 0, "exposure_auto": 1, "exposure": round(255 * exposure),
                    "auto_white_balance": 0}
        with open(f"/dev/video{self.index}", "rb+", buffering=0) as device:
            for name, value in settings.items():
                try:
                    fcntl.ioctl(device, _VIDIOC_S_CTRL, struct.pack("Ii", _V4L2_CONTROLS[name], value))
                except OSError as e:
                    print(f"[PS Move] Kamera ayarı yapılamadı ({name}): {e}")

    def read(self) -> np.ndarray:
        """Sıradaki BGR kare (gelene kadar bekler)."""
        ok, frame = self._capture.read()
        if not ok:
            raise RuntimeError("Kameradan görüntü gelmiyor")
        return frame

    def close(self) -> None:
        self._capture.release()
