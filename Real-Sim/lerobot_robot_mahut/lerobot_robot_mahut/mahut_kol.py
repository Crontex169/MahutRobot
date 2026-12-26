"""MahutKol için LeRobot Robot sürücüsü.

ESP32-S3 firmware'i (Real-Sim/firmware/main.py) ile USB seri üzerinden konuşur.
Durum/eylem şeması simülasyonla birebir: joint0..joint4 + gripper, radyan
(kıskaç 0 = açık, π = kapalı), bkz. src/mahut_kol/robots/mahut_robot.py STATE_NAMES.
"""

import json
import math
import time

import numpy as np
import serial
from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.robots import Robot

from .config_mahut_kol import MahutKolConfig

JOINTS = ("joint0", "joint1", "joint2", "joint3", "joint4", "gripper")
US_PER_RAD = 2000 / math.pi  # 500-2500 us = 180 derece varsayımı
# Kalibrasyon yokken kullanılan PWM sıfırı: kol eklemleri ortada, kıskaç 0 rad = açık = 500 us
DEFAULT_US_ZERO = {j: 1500 for j in JOINTS} | {"gripper": 500}


class MahutKol(Robot):
    config_class = MahutKolConfig
    name = "mahut_kol"

    def __init__(self, config: MahutKolConfig):
        super().__init__(config)
        self.config = config
        self.ser: serial.Serial | None = None
        self.cameras = make_cameras_from_configs(config.cameras)

    # --- şema ---
    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {k: (c.height, c.width, 3) for k, c in self.config.cameras.items()}

    @property
    def observation_features(self) -> dict:
        return {j: float for j in JOINTS} | self._cameras_ft

    @property
    def action_features(self) -> dict:
        return {j: float for j in JOINTS}

    # --- kalibrasyon: eklem başına {us_zero, us_per_rad, mv_zero, mv_per_rad} ---
    # LeRobot'un MotorCalibration'ı seri hatlı servo içindir; düz JSON tutuyoruz.
    def _load_calibration(self, fpath=None) -> None:
        with open(fpath or self.calibration_fpath) as f:
            self.calibration = json.load(f)

    def _save_calibration(self, fpath=None) -> None:
        with open(fpath or self.calibration_fpath, "w") as f:
            json.dump(self.calibration, f, indent=2)

    @property
    def is_calibrated(self) -> bool:
        return all(j in self.calibration for j in self.config.calib_joints)

    def _us_zero(self, j):
        return self.calibration.get(j, {}).get("us_zero", DEFAULT_US_ZERO[j])

    def _us_per_rad(self, j):
        return self.calibration.get(j, {}).get("us_per_rad", US_PER_RAD)

    def calibrate(self) -> None:
        print(
            "\nKalibrasyon: motorlar kendileri hareket edecek, elle tutmayın.\n"
            "Her eklem sıfır etrafında ±%.2f rad taranacak; kolun çevresinde engel olmasın."
            % self.config.calib_sweep_rad
        )
        input("Hazır olunca ENTER...")
        for j in self.config.calib_joints:
            self._calibrate_joint(j)
        self._save_calibration()
        print(f"Kalibrasyon kaydedildi: {self.calibration_fpath}")

    def _calibrate_joint(self, j: str) -> None:
        i = JOINTS.index(j)
        us0, k = self._us_zero(j), self._us_per_rad(j)
        sweep = self.config.calib_sweep_rad
        # kıskaç 0'ın altına gidemez: yalnızca açık yönde (0..sweep) tara
        lo = 0.0 if j == "gripper" else -sweep
        rads = np.linspace(lo, sweep, 7)
        rads = np.concatenate([rads, rads[::-1]])  # gidiş-dönüş: histerezis ortalansın
        cmd = self._last_us()
        mvs = []
        for r in rads:
            cmd[i] = round(us0 + k * r)
            self._write_us(cmd)
            time.sleep(0.6)
            mv = self._read_mv()[i]
            if mv < 0:
                raise RuntimeError(f"{j}: pot okunamıyor (ESP32 -1 döndü), bağlantıyı kontrol et")
            mvs.append(mv)
        mv_per_rad, mv_zero = np.polyfit(rads, mvs, 1)
        resid = np.asarray(mvs) - (mv_per_rad * rads + mv_zero)
        err_deg = math.degrees(np.abs(resid).max() / abs(mv_per_rad))
        self.calibration[j] = {
            "us_zero": us0,
            "us_per_rad": k,
            "mv_zero": float(mv_zero),
            "mv_per_rad": float(mv_per_rad),
        }
        print(f"  {j}: {mv_per_rad:.1f} mV/rad, sıfırda {mv_zero:.0f} mV, en büyük hata {err_deg:.2f}°")
        cmd[i] = us0
        self._write_us(cmd)
        time.sleep(0.6)

    # --- bağlantı ---
    @property
    def is_connected(self) -> bool:
        return self.ser is not None and all(c.is_connected for c in self.cameras.values())

    def connect(self, calibrate: bool = True) -> None:
        if self.ser is not None:
            raise RuntimeError(f"{self} zaten bağlı")
        self.ser = serial.Serial(self.config.port, 115200, timeout=1)
        time.sleep(0.2)
        self.ser.reset_input_buffer()
        ident = self._ask("I")
        if not ident.startswith("MAHUT"):
            self.ser.close()
            self.ser = None
            raise ConnectionError(f"{self.config.port} MahutKol firmware'i değil: {ident!r}")
        self._us = None
        if calibrate and not self.is_calibrated:
            self.calibrate()
        for cam in self.cameras.values():
            cam.connect()
        self.configure()

    def configure(self) -> None:
        pass  # PWM servolarda ayarlanacak bir kayıtçı yok

    def disconnect(self) -> None:
        if self.ser is None:
            raise RuntimeError(f"{self} bağlı değil")
        if self.config.disconnect_release:
            self._ask("D")
        self.ser.close()
        self.ser = None
        for cam in self.cameras.values():
            cam.disconnect()

    # --- seri protokol ---
    def _ask(self, cmd: str) -> str:
        self.ser.write((cmd + "\n").encode())
        out = self.ser.readline().decode().strip()
        if not out or out.startswith("ERR"):
            raise ConnectionError(f"ESP32 cevabı {cmd!r} için: {out!r}")
        return out

    def _read_mv(self) -> list[int]:
        p = self._ask("R").split()
        if p[0] != "S" or len(p) != 7:
            raise ConnectionError(f"Beklenmeyen pot cevabı: {p}")
        return [int(x) for x in p[1:]]

    def _write_us(self, us: list[int]) -> None:
        self._ask("W " + " ".join(str(int(u)) for u in us))
        self._us = list(us)

    def _last_us(self) -> list[int]:
        return list(self._us) if self._us else [self._us_zero(j) for j in JOINTS]

    # --- dönüşümler ---
    def _mv_to_rad(self, j: str, mv: int) -> float:
        c = self.calibration.get(j)
        if c is None or mv < 0:
            return float("nan")  # kalibre edilmemiş / okunamayan eklem
        return (mv - c["mv_zero"]) / c["mv_per_rad"]

    def _rad_to_us(self, j: str, rad: float) -> int:
        return round(self._us_zero(j) + self._us_per_rad(j) * rad)

    # --- LeRobot döngüsü ---
    def get_observation(self) -> dict:
        if self.ser is None:
            raise RuntimeError(f"{self} bağlı değil")
        mvs = self._read_mv()
        obs = {j: self._mv_to_rad(j, mv) for j, mv in zip(JOINTS, mvs)}
        for k, cam in self.cameras.items():
            obs[k] = cam.read_latest()
        return obs

    def send_action(self, action: dict) -> dict:
        if self.ser is None:
            raise RuntimeError(f"{self} bağlı değil")
        goal = {j: float(action[j]) for j in JOINTS}
        goal["gripper"] = min(max(goal["gripper"], 0.0), math.pi)
        lim = self.config.max_relative_target
        if lim is not None:
            # Mevcut konum potsuz eklemlerde bilinmez: son komut temel alınır
            cur = {j: (u - self._us_zero(j)) / self._us_per_rad(j) for j, u in zip(JOINTS, self._last_us())}
            pot = {j: self._mv_to_rad(j, mv) for j, mv in zip(JOINTS, self._read_mv())}
            for j in JOINTS:
                base = pot[j] if not math.isnan(pot[j]) else cur[j]
                goal[j] = base + max(-lim, min(lim, goal[j] - base))
        self._write_us([self._rad_to_us(j, goal[j]) for j in JOINTS])
        return goal
