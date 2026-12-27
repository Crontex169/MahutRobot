"""Sahte kart: gerçek firmware/main.py'yi sahte ESP32 çevre birimleriyle çalıştırır (donanım gerekmez)."""

import copy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from lerobot_robot_mahut import MahutKolConfig, mahut_kol as driver

FIRMWARE = Path(__file__).parents[2] / "firmware" / "main.py"
JOINTS = driver.JOINTS
# joint0'ın ölçülmüş pot doğrusu (HATIRLATICI.md): 1500 us'de 1650 mV, -873 mV/rad; PWM yokken 20 mV
MV_CENTER, MV_PER_RAD, UNPOWERED_MV = 1650.0, -873.0, 20


def pot_mv(us):
    return MV_CENTER + MV_PER_RAD * (us - 1500) / driver.US_PER_RAD


CALIBRATION = {
    j: dict(us_zero=us, us_per_rad=driver.US_PER_RAD, mv_zero=pot_mv(us), mv_per_rad=MV_PER_RAD)
    for j, us in driver.DEFAULT_US_ZERO.items()
}


class FakeBoard:
    """Seri portun ucundaki ESP32: firmware'i çalıştırır, her servonun potu o servonun açısını gösterir."""

    def __init__(self):
        self.pulses = {}  # pin -> us; anahtar yoksa servo PWM almıyor
        self.pots = set(JOINTS)  # potu bağlı eklemler
        self.mute = False
        self.is_open = True
        self._replies = []
        machine = mock.MagicMock()
        machine.Pin = lambda pin: pin
        machine.I2C.return_value.scan.return_value = []
        machine.PWM = self._pwm
        setup, _main_loop = FIRMWARE.read_text(encoding="utf-8").split("\nwhile True:")
        self.firmware = {}
        with mock.patch.dict(sys.modules, {"machine": machine}):
            exec(compile(setup, str(FIRMWARE), "exec"), self.firmware)
        self.firmware["POT_MAP"] = JOINTS
        self.firmware["read_pot"] = self._read_pot

    def _pwm(self, pin, freq, duty_ns):
        def write(ns):
            self.pulses[pin] = ns // 1000

        write(duty_ns)
        return SimpleNamespace(duty_ns=write, deinit=lambda: self.pulses.pop(pin))

    def _read_pot(self, joint):
        if joint not in self.pots:
            return -1
        us = self.us(joint)
        if us is None:
            return UNPOWERED_MV
        return round(pot_mv(us))

    def us(self, joint):
        return self.pulses.get(self.firmware["SERVO_PINS"][JOINTS.index(joint)])

    # --- pyserial arayüzü ---
    def write(self, data):
        try:
            reply = self.firmware["handle"](data.decode())
        except ValueError:
            reply = "ERR sayi bekleniyor"
        if not self.mute:
            self._replies.append(reply + "\n")

    def readline(self):
        return self._replies.pop(0).encode() if self._replies else b""

    def reset_input_buffer(self):
        self._replies.clear()

    def close(self):
        self.is_open = False


def make_robot(tmp_path, calibrated=True, **config):
    robot = driver.MahutKol(MahutKolConfig(port="sahte", id="test", calibration_dir=tmp_path, **config))
    if calibrated:
        robot.calibration = copy.deepcopy(CALIBRATION)
    return robot
