from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.robots import RobotConfig


@RobotConfig.register_subclass("mahut_kol")
@dataclass
class MahutKolConfig(RobotConfig):
    port: str = "/dev/ttyACM0"
    # Tek adımda bir eklemin gidebileceği en büyük fark (rad); None = sınırsız
    max_relative_target: float | None = 0.2
    # Bağlanınca start() çağrılır: haber verir, ENTER bekler, kolu başlangıç duruşuna götürür. False: kol
    # yerinden oynamaz; yalnızca okuma yapılır, sürmeden önce start() elle çağrılmalıdır
    start_on_connect: bool = True
    # Kalibrasyonda her eklemin başlangıç duruşu çevresinde taranacağı açı (rad)
    calib_sweep_rad: float = 0.5
    # Kalibre edilecek eklemler (None: hepsi); potu henüz bağlı olmayanları dışarıda bırak
    calib_joints: list[str] | None = None
    disconnect_release: bool = False  # True: kapatınca PWM kesilir, kol yer çekimiyle düşebilir
    cameras: dict[str, CameraConfig] = field(default_factory=dict)  # sim ile aynı: "front", "wrist"
