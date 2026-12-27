"""
psmove_device.py'nin gerçek psmoveapi kitaplığıyla denemesi, kumandasız.

psmoveapi uzak kumandalara kendi UDP protokolüyle ("moved", src/daemon/psmove_moved_protocol.h) bağlanabilir;
burada bu protokolü konuşan sahte bir Move çalışır. Ham bayt -> ölçeklenmiş sensör, tuş, tetik ve LED
yolu böylece gerçek C koduyla sınanır. Kitaplık yoksa (PSMOVEAPI_LIBRARY_PATH) atlanır.
"""

import os
import socket
import struct
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

from mahut_kol.teleop import psmove_device
from mahut_kol.teleop.psmove_device import Button

COUNT_CONNECTED, SET_LEDS, READ_INPUT, GET_SERIAL, GET_HOST = 2, 3, 4, 5, 6
RAW_PER_G, RAW_AT_80_RPM = 4000, 6000
RAW_PER_RAD_S = RAW_AT_80_RPM / (80 * 2 * np.pi / 60)


def library_available() -> bool:
    try:
        psmove_device.load_library()
        return True
    except RuntimeError:
        return False


def calibration_file() -> bytes:
    """psmoveapi'nin <seri>.calibration dosyası: 143 baytlık ZCM1 bloğu + "USB'den okundu" bayrağı."""
    blob = bytearray(143)

    def put(offset, value):
        struct.pack_into("<H", blob, offset, value + 0x8000)

    for pose, axis, sign in [(1, 0, -1), (3, 0, 1), (5, 1, -1), (4, 1, 1), (2, 2, -1), (0, 2, 1)]:
        put(0x04 + 6 * pose + 2 * axis, sign * RAW_PER_G)
    for axis in range(3):
        put(0x2A + 2 * axis, 0)
        put(0x46 + 8 * axis + 2 * axis, RAW_AT_80_RPM)
    return bytes(blob) + struct.pack("<i", 1)


def input_report(buttons=0, trigger=0, accel=(0, 0, 0), gyro=(0, 0, 0)) -> bytes:
    """ZCM1 giriş raporu (49 bayt); accel ve gyro sensörün kendi eksenlerinde."""
    raw = [round(0x8000 + v * RAW_PER_G) for v in accel] * 2 + [round(0x8000 + v * RAW_PER_RAD_S) for v in gyro] * 2
    head = [0x01, buttons >> 8 & 0xFF, buttons & 0xFF, buttons >> 16 & 1, buttons >> 13 & 0xF0, trigger, trigger]
    return (bytes(head) + bytes(5) + b"\x05" + struct.pack("<12H", *raw)).ljust(49, b"\0")


class FakeMoved(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", 17778))
        self.reports = []
        self.last_report = input_report()
        self.leds = None

    def run(self):
        while True:
            try:
                data, sender = self.socket.recvfrom(64)
            except OSError:
                return
            command = struct.unpack_from("<H", data, 4)[0]
            answer = b""
            if command == COUNT_CONNECTED:
                answer = struct.pack("<I", 1)
            elif command == READ_INPUT:
                is_new = bool(self.reports)
                if is_new:
                    self.last_report = self.reports.pop(0)
                answer = struct.pack("<i", is_new) + self.last_report
            elif command in (GET_SERIAL, GET_HOST):
                answer = bytes([1, 2, 3, 4, 5, 6])
            elif command == SET_LEDS:
                self.leds = data[8:15]
            self.socket.sendto((data[:8] + answer).ljust(64, b"\0"), sender)


@unittest.skipUnless(library_available(), "libpsmoveapi yok (PSMOVEAPI_LIBRARY_PATH)")
class TestRealLibrary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_cwd = os.getcwd()
        cls.folder = tempfile.TemporaryDirectory()
        os.chdir(cls.folder.name)  # psmoveapi ayar dosyalarını önce çalışma klasöründe arar
        Path("moved2_hosts.txt").write_text("127.0.0.1\n")
        cls.calibration = Path("06_05_04_03_02_01.calibration")
        cls.calibration.write_bytes(calibration_file())
        cls.remote = FakeMoved()
        cls.remote.start()

    @classmethod
    def tearDownClass(cls):
        cls.remote.socket.close()
        os.chdir(cls.old_cwd)
        cls.folder.cleanup()

    def setUp(self):
        self.remote.reports.clear()
        (self.move,) = psmove_device.connect_controllers()
        self.addCleanup(self.move.close)

    def test_all_waiting_samples_are_read_in_body_axes(self):
        # Kumanda yatık dururken sensörün +z'si yukarı bakar; gövde ekseninde +Y olmalı
        self.remote.reports += [input_report(accel=(0, 0, 1)), input_report(accel=(0, 1, 0), gyro=(1.0, 2.0, -0.5))]
        samples = self.move.poll()
        self.assertEqual(len(samples), 4)  # rapor başına iki yarım örnek
        np.testing.assert_allclose(samples[0][1], [0, 1, 0], atol=1e-3)
        np.testing.assert_allclose(samples[-1][1], [0, 0, -1], atol=1e-3)
        np.testing.assert_allclose(samples[-1][0], [1.0, -0.5, -2.0], atol=1e-3)
        self.assertEqual(self.move.poll(), [])

    def test_buttons_trigger_battery_and_serial(self):
        self.remote.reports.append(input_report(buttons=Button.MOVE | Button.CROSS | Button.TRIGGER, trigger=255))
        self.move.poll()
        self.assertEqual(Button(self.move.buttons), Button.MOVE | Button.CROSS | Button.TRIGGER)
        self.assertEqual(self.move.trigger, 1.0)
        self.assertEqual(self.move.battery, "dolu")
        self.assertEqual(self.move.serial, "06:05:04:03:02:01")

    def test_leds_and_rumble_reach_the_controller(self):
        self.move.set_leds((255, 0, 128))
        self.move.set_rumble(90)
        self.move.poll()
        self.remote.reports.clear()
        self.move.poll()  # yanıt beklenmeden gönderilir; ikinci tur paketin işlendiğini garanti eder
        self.assertEqual((*self.remote.leds[2:5], self.remote.leds[6]), (255, 0, 128, 90))

    def test_missing_calibration_is_explained(self):
        self.calibration.rename("yedek")
        self.addCleanup(lambda: Path("yedek").rename(self.calibration))
        with self.assertRaisesRegex(RuntimeError, "psmove pair"):
            psmove_device.connect_controllers()


class TestMissingLibrary(unittest.TestCase):
    def test_error_says_what_to_set(self):
        with unittest.mock.patch.dict(os.environ, {psmove_device.LIBRARY_ENV: "/yok"}):
            with self.assertRaisesRegex(RuntimeError, "PSMOVE.md"):
                psmove_device.load_library()


if __name__ == "__main__":
    unittest.main()
