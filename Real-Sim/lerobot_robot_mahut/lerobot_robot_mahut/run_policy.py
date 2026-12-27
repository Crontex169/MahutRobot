"""Eğitilmiş modeli gerçek kolda çalıştırır: kameralar ve eklem açıları → model → servo hedefleri.

    # 1) Kameraları yerleştir (kol oynamaz): üstte gerçek görüntü, altta simülasyondaki; ikisi benzemeli
    mahut-run --top 0 --wrist 2 --camera-check bakis.png
    # 2) İlk denemeler yarı hızda: kol aynı yolu izler, iki kat uzun sürer
    mahut-run --top 0 --wrist 2 --checkpoint latest --hz 10
    # 3) Komutu yazmak yerine söylemek ya da tek komut verip çıkmak
    mahut-run --top 0 --wrist 2 --voice
    mahut-run --top 0 --wrist 2 --command "kırmızı küpü mavi silindirin sağına koy"

Masa boşken başlatın: kol başlangıç duruşuna gider, nesneler ondan sonra konur. Her komuttan önce onay istenir ve kol
aynı duruşa döner. Ctrl+C hareketi durdurur, servolar kolu son hedefte tutar; komut beklerken Ctrl+C programdan çıkarır.
Bir eklemin açısı ölçülemezse, görüntü gelmezse ya da model kolu masaya sokacak bir hedef verirse hareket durur ve
program hatayla biter.
"""

import argparse
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.cameras.utils import make_cameras_from_configs
from mahut_kol.commands import Command, TextCommandSource, VoiceCommandSource, to_english_instruction
from mahut_kol.envs.episode_progress import NEAR_OBJECT_M, RETREAT_HOLD_STEPS
from mahut_kol.envs.multi_shape_task import CAMERA_HEIGHT, CAMERA_WIDTH, DEFAULT_MAX_EPISODE_STEPS
from mahut_kol.evaluation import LeRobotPolicy, add_execution_args, latest_checkpoint
from mahut_kol.recording import FPS, IMAGE_KEYS
from mahut_kol.recording.session import make_env
from mahut_kol.robots.kinematics import finger_min_z
from mahut_kol.robots.mahut_robot import gripper_to_finger

from .config_mahut_kol import MahutKolConfig
from .mahut_kol import ARM, JOINTS, MahutKol

CAMERAS = tuple(IMAGE_KEYS.values())
# Parmak hedefi masa üstünün en çok bu kadar altına inebilir (m); gösterimlerde en az 2 mm üstünde kalıyor
TABLE_MARGIN = 0.005
# Model hedefi bu kadar adım boyunca bundan az değişirse kol durmuş sayılır (gösterim sonunda bekleme 20 adım)
STILL_STEPS = 60
STILL_RAD = 0.02
# Kapanması istenen parmaklar bu kadar geride (m) ve bu kadar adım yerinde duruyorsa arada nesne vardır
GRIP_GAP_M = 0.002
GRIP_STEPS = 10
# Bıraktığı yerden bu kadar uzaklaşan kıskaç nesneden ayrılmıştır; gösterimlerdekinden 1 cm az, ölçüm gürültüsü payı
AWAY_M = NEAR_OBJECT_M - 0.01


def turkish_command(text: str) -> Command:
    cmd, info = TextCommandSource(input_fn=lambda _: text).next_command()
    if cmd is None:
        raise argparse.ArgumentTypeError(f"komut anlaşılmadı: {info.get('error')}")
    return cmd


def add_robot_args(ap: argparse.ArgumentParser) -> None:
    """Kart ve kameralar; `mahut-run` ve `mahut-record-real` paylaşır."""
    ap.add_argument("--port", default=MahutKolConfig.port, help="kartın seri portu (Windows'ta ör. COM3)")
    ap.add_argument("--id", default="mahut", help="kalibrasyon dosyasının adı")
    for camera in CAMERAS:
        ap.add_argument(f"--{camera}", required=True, metavar="KAMERA", help=f"{camera} kamerası: sıra no ya da yol")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(ap)
    ap.add_argument("--checkpoint", default="latest", help="pretrained_model yolu ya da latest")
    ap.add_argument("--device", default=None, help="cuda | cpu (varsayılan: checkpoint'teki)")
    add_execution_args(ap)
    ap.add_argument("--command", type=turkish_command, help="tek Türkçe komut; verilmezse sırayla sorulur")
    ap.add_argument("--voice", action="store_true", help="komutu mikrofondan al")
    ap.add_argument("--hz", type=float, default=FPS, help=f"saniyedeki adım (eğitimde {FPS}); azaltınca kol yavaşlar")
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_EPISODE_STEPS)
    ap.add_argument("--camera-check", type=Path, metavar="PNG", help="kamera görüntülerini kaydedip çık; kol oynamaz")
    return ap.parse_args(argv)


def camera_configs(args) -> dict:
    sources = {name: getattr(args, name) for name in CAMERAS}
    return {
        name: OpenCVCameraConfig(int(s) if s.isdigit() else Path(s), fps=30, width=640, height=480)
        for name, s in sources.items()
    }


def model_view(image: np.ndarray) -> np.ndarray:
    """Görüntünün ortasındaki kare, eğitimdeki boyutta."""
    height, width = image.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    square = image[top:top + side, left:left + side]
    return cv2.resize(square, (CAMERA_WIDTH, CAMERA_HEIGHT), interpolation=cv2.INTER_AREA)


def save_camera_check(configs: dict, path: Path) -> None:
    cameras = make_cameras_from_configs(configs)
    try:
        for camera in cameras.values():
            camera.connect()
        real = np.hstack([model_view(cameras[name].read_latest()) for name in CAMERAS])
    finally:
        for camera in cameras.values():
            if camera.is_connected:
                camera.disconnect()
    obs, _ = make_env().reset(seed=0)
    simulated = np.hstack([obs["sensor_data"][name]["rgb"][0].cpu().numpy() for name in CAMERAS])
    if not cv2.imwrite(str(path), np.vstack([real, simulated])[..., ::-1]):
        raise OSError(f"{path} yazılamadı")
    print(f"{path}: üstte gerçek, altta simülasyon; solda top, sağda wrist. Masa, kolun tabanı ve parmaklar "
          "alttakiyle aynı yerde görünmeli.")


class ReleaseWatch:
    """Tuttuğu nesneyi bırakan kıskaç oradan uzaklaştı mı? Yalnızca eklem açılarına bakar; nesnenin doğru yere
    konduğunu bilmez. Uzaklaştıktan sonraki bekleme gösterimlerin sonundakiyle aynıdır (`EpisodeProgress`)."""

    def __init__(self):
        self.lagging = deque(maxlen=GRIP_STEPS)  # kapanmak isterken geride kalan parmağın son yerleri (m)
        self.grip = None  # nesne tutulurken parmağın yeri (m)
        self.released_at = None  # bırakma anında TCP'nin yeri
        self.away_steps = 0

    def update(self, measured, target) -> bool:
        """Bir adımın ölçülen ve istenen açıları (kol eklemleri + kıskaç, rad); iş bittiyse True."""
        finger, wanted = (float(gripper_to_finger(np.float64(q[-1]))) for q in (measured, target))
        tcp = ARM.fk(measured[:-1])[0]
        if self.grip is None:
            if wanted - finger > GRIP_GAP_M:
                self.lagging.append(finger)
            else:
                self.lagging.clear()
            if len(self.lagging) == GRIP_STEPS and np.ptp(self.lagging) < GRIP_GAP_M:
                self.grip, self.released_at = np.mean(self.lagging), None
        elif wanted < self.grip + GRIP_GAP_M:  # sıkma bitti; kıskacın ne kadar açıldığı kola göre değişir
            self.grip, self.released_at = None, tcp
        elif finger > self.grip + GRIP_GAP_M:  # nesne kaydı, kıskaç boş kapandı
            self.grip = None
        away = self.released_at is not None and np.linalg.norm(tcp - self.released_at) > AWAY_M
        self.away_steps = self.away_steps + 1 if away else 0
        return self.away_steps > RETREAT_HOLD_STEPS


def measure(robot: MahutKol) -> tuple[dict, list]:
    """(kamera adı -> eğitimdeki boyutta görüntü, eklem açıları); açılar JOINTS sırasıyla, rad."""
    obs = robot.get_observation()
    unmeasured = [j for j in JOINTS if math.isnan(obs[j])]
    if unmeasured:
        raise RuntimeError(f"Açısı ölçülemeyen eklem var ({', '.join(unmeasured)}); kol son hedefinde tutuluyor")
    return {name: model_view(obs[name]) for name in CAMERAS}, [obs[j] for j in JOINTS]


def next_target(robot: MahutKol, policy) -> tuple[list, list]:
    """Ölçülen açılar ve modelin onlara bakıp istediği hedefler."""
    images, measured = measure(robot)
    images = {name: torch.from_numpy(image)[None] for name, image in images.items()}
    target = policy.predict(images, torch.tensor([measured]))[0].tolist()
    lowest = finger_min_z(ARM, target[:-1])
    if lowest < -TABLE_MARGIN:
        raise RuntimeError(f"Model parmakları masanın {-lowest * 1000:.0f} mm altına istedi; kol son hedefinde tutuluyor")
    return measured, target


def run(robot: MahutKol, policy, cmd, hz: float, max_steps: int) -> str:
    """Bir komutu uygular; neden bittiğini döner."""
    instruction = to_english_instruction(cmd)
    policy.reset(None, instruction, cmd)
    print(f"▶️  {instruction}  (durdurmak için Ctrl+C)", flush=True)
    recent = deque(maxlen=STILL_STEPS)
    watch = ReleaseWatch()
    late = 0
    for step in range(1, max_steps + 1):  # noqa: B007 (son satırda yazılır)
        started = time.perf_counter()
        measured, target = next_target(robot, policy)
        robot.send_action(dict(zip(JOINTS, target)))
        recent.append(target)
        if watch.update(measured, target):
            reason = "kıskaç nesneyi bırakıp uzaklaştı"
            break
        if len(recent) == STILL_STEPS and np.ptp(recent, axis=0).max() < STILL_RAD:
            reason = "kol durdu"
            break
        spare = 1 / hz - (time.perf_counter() - started)
        late += spare < 0
        time.sleep(max(0.0, spare))
    else:
        reason = "adım sınırı doldu"
    return f"{reason}: {step} adım, {late} adım {1000 / hz:.0f} ms'ye sığmadı"


def ask_commands(source):
    """Anlaşılan komutlar; komut beklerken Ctrl+C ya da Ctrl+D bitirir."""
    while True:
        try:
            cmd, info = source.next_command()
        except (KeyboardInterrupt, EOFError):
            return
        if cmd is None:
            print(f"Komut anlaşılmadı: {info.get('error')}")
        else:
            yield cmd


def main(argv=None):
    args = parse_args(argv)
    cameras = camera_configs(args)
    if args.camera_check:
        save_camera_check(cameras, args.camera_check)
        return
    checkpoint = latest_checkpoint() if args.checkpoint == "latest" else args.checkpoint
    policy = LeRobotPolicy(checkpoint, args.device, {}, args.n_action_steps, args.temporal_ensemble)
    if args.command:
        commands = [args.command]
    else:
        commands = ask_commands(VoiceCommandSource() if args.voice else TextCommandSource(input_fn=input))
    robot = MahutKol(MahutKolConfig(port=args.port, id=args.id, cameras=cameras))
    robot.connect()
    try:
        print("\nKol başlangıç duruşunda. Nesneleri şimdi masaya koyabilirsiniz.")
        for cmd in commands:
            try:
                robot.start()
                print("⏹️ ", run(robot, policy, cmd, args.hz, args.max_steps))
            except KeyboardInterrupt:
                print("\n⏹️  Durduruldu; servolara yeni hedef yazılmıyor.")
    finally:
        robot.disconnect()
