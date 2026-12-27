"""MahutKol için LeRobot Robot sürücüsü.

ESP32-S3 firmware'i (Real-Sim/firmware/main.py) ile USB seri üzerinden konuşur.
Durum/eylem şeması simülasyonla birebir: kol eklemleri + gripper (kıskaç servosu), radyan. Eklem adları,
limitler ve kıskaç aralığı simülasyonla aynı kol tanımından okunur (mahut_kol/robots/kinematics.py).
"""

import json
import logging
import math
import time

import numpy as np
import serial
from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.robots import Robot

from .config_mahut_kol import MahutKolConfig

try:
    from mahut_kol.robots.kinematics import get_kinematics, rest_posture
except ImportError as e:
    raise ImportError(
        "Sürücü kol tanımını mahut_kol paketinden okur. Depo kökünde kurun (simülatör paketleri gerekmez): "
        "pip install --no-deps -e Main_project"
    ) from e

ARM = get_kinematics()
JOINTS = (*ARM.arm_joints, "gripper")
LOWER = dict(zip(JOINTS, map(float, (*ARM.q_min, ARM.gripper_servo_rad[0]))))  # rad
UPPER = dict(zip(JOINTS, map(float, (*ARM.q_max, ARM.gripper_servo_rad[-1]))))
US_LIMITS = (500, 2500)  # firmware'in kabul ettiği darbe aralığı
US_PER_RAD = 2000 / math.pi  # 500-2500 us = 180 derece varsayımı
# Kalibrasyon yokken kullanılan PWM sıfırı: kol eklemleri ortada, kıskaç 0 rad = açık = 500 us
DEFAULT_US_ZERO = {j: 1500 for j in JOINTS} | {"gripper": 500}
# Eklem limitini bundan fazla aşan pot değeri ölçüm sayılmaz (ölçülen en büyük pot hatası 0.05 rad)
POT_MARGIN_RAD = 0.15

# start(): simülasyondaki bölüm başı duruşu, kıskaç açık; politikalar bu duruştan başlayan veriyle eğitilir
START_POSE = dict(zip(JOINTS, (*rest_posture(), LOWER["gripper"])))  # rad
START_SPEED = 0.5  # rad/s, en çok yol alan eklem
START_DT = 0.05  # s, ardışık başlangıç komutları arası
SERVO_SETTLE_S = 1.0  # tam hızla (5.45 rad/s) en uzun yol (180°) 0.6 s sürer

logger = logging.getLogger(__name__)


class MahutKol(Robot):
    config_class = MahutKolConfig
    name = "mahut_kol"

    def __init__(self, config: MahutKolConfig):
        super().__init__(config)
        self.config = config
        self.calib_joints = config.calib_joints or list(JOINTS)
        self.ser: serial.Serial | None = None
        self._us: list[int] | None = None  # servolara yazılı son darbeler; None = bilinmiyor
        self._started = False  # bu bağlantıda start() tamamlandı mı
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
        return all(j in self.calibration for j in self.calib_joints)

    def _us_zero(self, j):
        return self.calibration.get(j, {}).get("us_zero", DEFAULT_US_ZERO[j])

    def _us_per_rad(self, j):
        return self.calibration.get(j, {}).get("us_per_rad", US_PER_RAD)

    def calibrate(self) -> None:
        print(
            "\nKalibrasyon: motorlar kendileri hareket edecek, elle tutmayın.\n"
            f"{self._first_move_notice()}\n"
            "Her eklem başlangıç duruşunun çevresinde ±%.2f rad taranacak; kolun çevresinde engel olmasın."
            % self.config.calib_sweep_rad
        )
        input("Hazır olunca ENTER...")
        self._go(START_POSE)  # sıfır duruşunda taransa parmaklar masaya çarpardı
        for j in self.calib_joints:
            self._calibrate_joint(j)
        self._save_calibration()
        print(f"Kalibrasyon kaydedildi: {self.calibration_fpath}")

    def _calibrate_joint(self, j: str) -> None:
        i = JOINTS.index(j)
        us0, k = self._us_zero(j), self._us_per_rad(j)
        center, sweep = START_POSE[j], self.config.calib_sweep_rad
        rads = np.linspace(max(center - sweep, LOWER[j]), min(center + sweep, UPPER[j]), 7)
        rads = np.concatenate([rads, rads[::-1]])  # gidiş-dönüş: histerezis ortalansın
        cmd = list(self._us)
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
        cmd[i] = self._rad_to_us(j, center)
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
        self._us, self._started = None, False
        try:
            time.sleep(0.2)
            ident = self._ask("I")
            if not ident.startswith("MAHUT"):
                raise ConnectionError(f"{self.config.port} MahutKol firmware'i değil: {ident!r}")
            self._us = self._read_pulses(ident)
            self._read_mv()  # kanal sayısı kolla uyuşmuyorsa hareket etmeden hata versin
            if calibrate and not self.is_calibrated:
                self.calibrate()
            for cam in self.cameras.values():
                cam.connect()
            self.configure()
            if self.config.start_on_connect:
                self.start()
        except BaseException:  # onay beklerken Ctrl+C dahil: port açık kalmasın
            self._close()
            raise

    def start(self) -> None:
        """Haber verip onay bekler, sonra kolu START_POSE'a götürür. Bundan önce send_action hata verir.

        Kart servoları hâlâ tutuyorsa kol bulunduğu yerden yavaşça gider; tutmuyorsa bkz. _go."""
        if self.ser is None:
            raise RuntimeError(f"{self} bağlı değil")
        print("\nKol hareket edecek: çevresinde engel ve el olmasın.")
        print(f"{self._first_move_notice()}\nSonra yavaşça başlangıç duruşuna gider.")
        input("Hazır olunca ENTER, vazgeçmek için Ctrl+C...")
        self._go(START_POSE)
        self._started = True
        unmeasured = [j for j, rad in self._read_rad().items() if math.isnan(rad)]
        if unmeasured:
            logger.warning(
                "Açısı okunamayan eklemler gözlemde nan döner (%s): kol bu hâliyle politikayla sürülemez. "
                "Pot bağlantısını ve kalibrasyonu kontrol edin.",
                ", ".join(unmeasured),
            )

    def _first_move_notice(self) -> str:
        if self._us is None:
            return (
                "Masayı boşaltın: önce bütün eklemler TAM HIZLA sıfır duruşuna gider, kıskaç orada masaya yakındır.\n"
                "Kolu sıfır duruşuna yakın bırakın."
            )
        return "Kart kolu hâlâ tutuyor: kol bulunduğu yerden yavaşça hareket eder."

    def _go(self, pose: dict[str, float]) -> None:
        """Kolu START_SPEED ile `pose`a (rad) götürür.

        Servolar PWM almadan nerede oldukları okunamaz; konum bilinmiyorsa ilk hareket kaçınılmaz olarak tam
        hızlıdır ve sıfır duruşunadır.
        """
        if self._us is None:
            self._write_us([self._us_zero(j) for j in JOINTS])
            time.sleep(SERVO_SETTLE_S)
        origin = self._us_to_rad(self._us)
        distance = max(abs(pose[j] - origin[j]) for j in JOINTS)
        for s in np.linspace(0, 1, math.ceil(distance / (START_SPEED * START_DT)) + 1)[1:]:
            self._write_us([self._rad_to_us(j, origin[j] + s * (pose[j] - origin[j])) for j in JOINTS])
            time.sleep(START_DT)
        time.sleep(SERVO_SETTLE_S)

    def configure(self) -> None:
        pass  # PWM servolarda ayarlanacak bir kayıtçı yok

    def disconnect(self) -> None:
        if self.ser is None:
            raise RuntimeError(f"{self} bağlı değil")
        try:
            if self.config.disconnect_release:
                self._ask("D")
        finally:
            self._close()

    def _close(self) -> None:
        self.ser.close()
        self.ser = None
        for cam in self.cameras.values():
            if cam.is_connected:
                cam.disconnect()

    # --- seri protokol ---
    def _ask(self, cmd: str) -> str:
        self.ser.reset_input_buffer()  # zaman aşımından sonra gelen cevap bu komutunki sanılmasın
        self.ser.write((cmd + "\n").encode())
        out = self.ser.readline().decode(errors="replace").strip()
        if not out or out.startswith("ERR"):
            raise ConnectionError(f"ESP32 cevabı {cmd!r} için: {out!r}")
        return out

    def _read_mv(self) -> list[int]:
        p = self._ask("R").split()
        if p[0] != "S" or len(p) != 1 + len(JOINTS):
            raise ConnectionError(
                f"Pot cevabında {len(JOINTS)} değer beklenir ({', '.join(JOINTS)}), gelen: {p}. "
                "Eklem sayısı değiştiyse firmware/main.py içindeki SERVO_PINS ve POT_MAP güncellenmeli."
            )
        return [int(x) for x in p[1:]]

    def _read_pulses(self, ident: str) -> list[int] | None:
        """Kartın servolara hâlâ yazdığı darbeler; sinyal kesikse ya da firmware bunu bildirmiyorsa None."""
        if ident.split()[1:] == ["1"]:  # P komutu olmayan eski sürüm
            return None
        us = [int(x) for x in self._ask("P").split()[1:]]
        return us if len(us) == len(JOINTS) and min(us) >= 0 else None

    def _write_us(self, us: list[int]) -> None:
        out = self._ask("W " + " ".join(str(u) for u in us))
        if out != "OK":
            raise ConnectionError(f"ESP32 darbe komutunu onaylamadı: {out!r}")
        self._us = list(us)

    # --- dönüşümler ---
    def _mv_to_rad(self, j: str, mv: int) -> float:
        c = self.calibration.get(j)
        if c is None or mv < 0:
            return math.nan  # kalibre edilmemiş / okunamayan eklem
        rad = (mv - c["mv_zero"]) / c["mv_per_rad"]
        return rad if LOWER[j] - POT_MARGIN_RAD <= rad <= UPPER[j] + POT_MARGIN_RAD else math.nan

    def _read_rad(self) -> dict[str, float]:
        """Potlardan eklem açıları (rad); ölçülemeyen eklem NaN."""
        mvs = self._read_mv()
        if self._us is None:  # servo PWM almadan potunu beslemez: okunan gerilim açı değildir
            return dict.fromkeys(JOINTS, math.nan)
        return {j: self._mv_to_rad(j, mv) for j, mv in zip(JOINTS, mvs)}

    def _rad_to_us(self, j: str, rad: float) -> int:
        rad = min(max(rad, LOWER[j]), UPPER[j])
        us = round(self._us_zero(j) + self._us_per_rad(j) * rad)
        return min(max(us, US_LIMITS[0]), US_LIMITS[1])

    def _us_to_rad(self, us: list[int]) -> dict[str, float]:
        return {j: (u - self._us_zero(j)) / self._us_per_rad(j) for j, u in zip(JOINTS, us)}

    # --- LeRobot döngüsü ---
    def get_observation(self) -> dict:
        if self.ser is None:
            raise RuntimeError(f"{self} bağlı değil")
        obs = self._read_rad()
        for k, cam in self.cameras.items():
            obs[k] = cam.read_latest()
        return obs

    def send_action(self, action: dict) -> dict:
        """Hedefi adım ve eklem limitlerine kırpıp yazar; servolara gerçekten yazılan açıları (rad) döner."""
        if self.ser is None:
            raise RuntimeError(f"{self} bağlı değil")
        goal = {j: float(action[j]) for j in JOINTS}
        bad = [j for j in JOINTS if not math.isfinite(goal[j])]
        if bad:
            raise ValueError(f"Eylemde sonlu olmayan değer var ({', '.join(bad)}); hiçbir şey yazılmadı")
        if not self._started:
            raise RuntimeError("Kol henüz başlangıç duruşunda değil: önce start() çağrılmalı; hiçbir şey yazılmadı")
        lim = self.config.max_relative_target
        if lim is not None:
            pot = self._read_rad()
            last = self._us_to_rad(self._us)  # potla ölçülemeyen eklemde son komut temel alınır
            for j in JOINTS:
                base = last[j] if math.isnan(pot[j]) else pot[j]
                goal[j] = base + max(-lim, min(lim, goal[j] - base))
        us = [self._rad_to_us(j, goal[j]) for j in JOINTS]
        self._write_us(us)
        return self._us_to_rad(us)
