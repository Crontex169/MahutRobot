"""mahut-run testleri: program, sürücü ve gerçek firmware kodu birlikte; sahte olan kart, kameralar ve model.

Son test sahte kartın ucuna simülasyondaki kolu bağlar: yazılan darbeler onu sürer, pot değerleri ondan okunur.
Çalıştırma: test_driver.py'nin başındaki komut. `mahut_kol` simülatörüyle birlikte kurulu olmalı.
"""

import json
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fake_board import CALIBRATION, JOINTS, FakeBoard

pytest.importorskip("mani_skill")

import torch  # noqa: E402
from mahut_kol.robots.kinematics import finger_min_z  # noqa: E402

from lerobot_robot_mahut import mahut_kol as driver, run_policy  # noqa: E402

COMMAND = "kırmızı küpü mavi silindirin sağına koy"
START = list(driver.START_POSE.values())


class FakePolicy:
    """Başlangıç duruşunu isteyen model; `answers` verilirse eylemleri (ya da hatayı) sırayla ondan alır."""

    def __init__(self, answers=()):
        self.answers = list(answers)
        self.instructions, self.states, self.images = [], [], []

    def reset(self, env, instruction, cmd):
        self.instructions.append((instruction, cmd.key))

    def predict(self, images, state):
        self.images.append(images)
        self.states.append(state)
        answer = self.answers.pop(0) if self.answers else START
        if isinstance(answer, BaseException):
            raise answer
        return torch.tensor([answer])


class FakeCamera:
    is_connected = False

    def __init__(self, image):
        self.image = image

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def read_latest(self):
        return self.image


@pytest.fixture
def cameras(monkeypatch):
    """640x480: kırpılacak yanlar beyaz, ortadaki kare kırmızı (top) ya da mavi (wrist)."""
    fakes = {}
    for name, colour in {"top": (255, 0, 0), "wrist": (0, 0, 255)}.items():
        image = np.full((480, 640, 3), 255, np.uint8)
        image[:, 80:560] = colour
        fakes[name] = FakeCamera(image)
    monkeypatch.setattr(driver, "make_cameras_from_configs", lambda configs: fakes)
    monkeypatch.setattr(run_policy, "make_cameras_from_configs", lambda configs: fakes)
    return fakes


@pytest.fixture
def launch(board, cameras, monkeypatch, tmp_path):
    """`mahut-run`ı kayıtlı kalibrasyonla ve verilen modelle çalıştırır."""
    monkeypatch.setattr("lerobot.robots.robot.HF_LEROBOT_CALIBRATION", tmp_path)
    calibration = tmp_path / "robots" / "mahut_kol" / "kol.json"
    calibration.parent.mkdir(parents=True)
    calibration.write_text(json.dumps(CALIBRATION))

    def run(policy, *args):
        monkeypatch.setattr(run_policy, "LeRobotPolicy", lambda *a: policy)
        run_policy.main(["--checkpoint", "sahte", "--id", "kol", "--top", "0", "--wrist", "1", *args])

    return run


def angles(board):
    return [(board.us(j) - driver.DEFAULT_US_ZERO[j]) / driver.US_PER_RAD for j in JOINTS]


def test_model_gets_the_command_the_joint_angles_and_square_images(launch, board):
    policy = FakePolicy()
    launch(policy, "--command", COMMAND, "--max-steps", "3")
    ((instruction, key),) = policy.instructions
    assert key == "red_cube|blue_cylinder|RIGHT"
    assert "red cube" in instruction and "blue cylinder" in instruction
    assert len(policy.states) == 3
    assert policy.states[0].dtype == torch.float32
    assert policy.states[0][0].tolist() == pytest.approx(START, abs=2e-3)
    for camera, channel in {"top": 0, "wrist": 2}.items():
        image = policy.images[0][camera]
        assert image.shape == (1, 224, 224, 3) and image.dtype == torch.uint8
        assert (image[..., channel] == 255).all() and image.sum() == 255 * 224 * 224  # yanlar kırpıldı, renk doğru
    assert not board.is_open and len(board.pulses) == len(JOINTS)  # port kapandı, servolar kolu tutuyor


def test_model_drives_the_arm(launch, board):
    target = [a + 0.1 for a in START]
    launch(FakePolicy([target] * 5), "--command", COMMAND, "--max-steps", "5")
    assert angles(board) == pytest.approx(target, abs=2e-3)


def test_loop_keeps_the_requested_rate(launch, monkeypatch):
    clock = SimpleNamespace(now=0.0)
    slept = []

    class SlowPolicy(FakePolicy):
        def predict(self, images, state):
            clock.now += 0.03
            return super().predict(images, state)

    monkeypatch.setattr(run_policy.time, "perf_counter", lambda: clock.now)
    monkeypatch.setattr(run_policy.time, "sleep", slept.append)
    launch(SlowPolicy(), "--command", COMMAND, "--max-steps", "4", "--hz", "10")
    assert slept[-4:] == pytest.approx([0.07] * 4)


def test_run_ends_when_the_model_stops_moving_the_arm(launch, capsys):
    moving = [[a + 0.01 * i for a in START] for i in range(20)]
    policy = FakePolicy(moving + [moving[-1]] * 500)
    launch(policy, "--command", COMMAND)
    assert len(policy.states) == pytest.approx(20 + run_policy.STILL_STEPS, abs=3)
    assert "kol durdu" in capsys.readouterr().out


OPEN, CLOSED = driver.LOWER["gripper"], driver.UPPER["gripper"]
HERE = START[:-1]
AWAY = [HERE[0] + 0.5, *HERE[1:]]  # taban döner, el yana gider


def finished_at(*parts):
    """parts: (adım sayısı, kol duruşu, ölçülen kıskaç, istenen kıskaç). İşin bittiği adım; bitmezse None."""
    watch = run_policy.ReleaseWatch()
    steps = [part[1:] for part in parts for _ in range(part[0])]
    for i, (arm, measured, wanted) in enumerate(steps):
        if watch.update([*arm, measured], [*arm, wanted]):
            return i
    return None


RELEASE = (10, HERE, OPEN, OPEN)
LEAVE = (60, AWAY, OPEN, OPEN)
# Parmakların nesnede durduğu açı: kıskaç nesneden az ya da çok geniş olabilir
on_object = pytest.mark.parametrize("grip", [OPEN + share * (CLOSED - OPEN) for share in (0.05, 0.5, 0.8)])


@on_object
def test_work_is_done_after_the_object_is_released_and_left(grip):
    assert 70 < finished_at((60, HERE, grip, CLOSED), RELEASE, LEAVE) < 70 + 30


@on_object
def test_work_is_not_done_while_the_gripper_is_still_there(grip):
    hold = (60, HERE, grip, CLOSED)
    assert finished_at(hold, (200, HERE, OPEN, OPEN)) is None
    assert finished_at(hold, (200, AWAY, grip, CLOSED)) is None  # nesneyle birlikte uzaklaştı


@on_object
def test_gripper_that_never_held_the_object_may_try_again(grip):
    hold, empty = (60, HERE, grip, CLOSED), (60, HERE, CLOSED, CLOSED)
    assert finished_at(empty, RELEASE, LEAVE) is None
    assert finished_at(hold, empty, RELEASE, LEAVE) is None  # nesne parmakların arasından kaydı
    assert finished_at(empty, RELEASE, LEAVE, hold, RELEASE, LEAVE) is not None


@on_object
def test_short_retreat_is_seen_despite_noisy_measurement(grip):
    """Dar yerde el ancak birkaç santim çekilebilir; potun ölçümü de sabit durmaz."""
    x, y = driver.ARM.fk(HERE)[0][:2]
    nearby = [HERE[0] + 2 * math.asin(0.045 / 2 / math.hypot(x, y)), *HERE[1:]]
    rng, missed = np.random.default_rng(0), 0
    for _ in range(20):
        watch, done = run_policy.ReleaseWatch(), False
        for steps, arm, measured, wanted in ((60, HERE, grip, CLOSED), RELEASE, (60, nearby, OPEN, OPEN)):
            for _ in range(steps):
                done = done or watch.update([*arm, measured] + rng.normal(0, 0.012, len(JOINTS)), [*arm, wanted])
        missed += not done
    assert missed == 0


def test_lost_measurement_stops_the_arm(launch, board):
    policy = FakePolicy([[a + 0.1 for a in START]])

    def lose_the_pot(images, state, predict=policy.predict):
        board.pots.discard("joint2")
        return predict(images, state)

    policy.predict = lose_the_pot
    with pytest.raises(RuntimeError, match="joint2"):
        launch(policy, "--command", COMMAND)
    assert len(policy.states) == 1 and not board.is_open
    assert angles(board) == pytest.approx([a + 0.1 for a in START], abs=2e-3)  # son hedefte tutuluyor


def test_target_below_the_table_is_not_sent(launch, board):
    poses = np.random.default_rng(0).uniform(list(driver.LOWER.values()), list(driver.UPPER.values()), (200, len(JOINTS)))
    reach_down = next(pose.tolist() for pose in poses if -0.05 < finger_min_z(driver.ARM, pose[:-1]) < -0.02)
    with pytest.raises(RuntimeError, match="masa"):
        launch(FakePolicy([reach_down]), "--command", COMMAND)
    assert angles(board) == pytest.approx(START, abs=2e-3)


def test_non_finite_target_is_not_sent(launch, board):
    with pytest.raises(ValueError, match="joint0"):
        launch(FakePolicy([[math.nan] * len(JOINTS)]), "--command", COMMAND)
    assert angles(board) == pytest.approx(START, abs=2e-3)


def test_ctrl_c_stops_the_arm_and_asks_for_the_next_command(launch, board, monkeypatch):
    second = "yeşil prizmayı kırmızı silindirin soluna koy"
    # onay; komut, onay (çalışırken Ctrl+C); boş satır; komut, onay; sonra Ctrl+C ile çıkış
    typed = iter(["", COMMAND, "", "", second, ""])

    def type_next(*_):
        try:
            return next(typed)
        except StopIteration:
            raise KeyboardInterrupt from None

    monkeypatch.setattr("builtins.input", type_next)
    policy = FakePolicy([START, [a + 0.1 for a in START], KeyboardInterrupt()])
    launch(policy, "--max-steps", "5")
    assert [key for _, key in policy.instructions] == [
        "red_cube|blue_cylinder|RIGHT", "green_triangular_prism|red_cylinder|LEFT"]
    assert len(policy.states) == 3 + 5
    assert not board.is_open and len(board.pulses) == len(JOINTS)


def test_arm_is_in_place_before_the_objects_are_put_on_the_table(launch, board, monkeypatch, capsys):
    """Yeri bilinmeyen kol önce masaya yakın sıfır duruşuna sıçrar; masada nesne varsa çarpar."""
    seen = []

    def ask(prompt):
        seen.append((capsys.readouterr().out, bool(board.pulses) and angles(board)))
        return ""

    monkeypatch.setattr("builtins.input", ask)
    launch(FakePolicy(), "--command", COMMAND, "--max-steps", "1")
    (first_notice, before), (second_notice, after) = seen
    assert "Masayı boşaltın" in first_notice and before is False
    assert "Nesneleri" in second_notice and after == pytest.approx(START, abs=2e-3)


def test_unknown_command_never_touches_the_arm(launch, board):
    with pytest.raises(SystemExit):
        launch(FakePolicy(), "--command", "kahve yap")
    assert not board.pulses


def test_camera_check_shows_both_views_next_to_the_simulation(launch, board, tmp_path):
    out = tmp_path / "bakis.png"
    launch(None, "--camera-check", str(out))
    image = cv2.imread(str(out))[..., ::-1]
    assert image.shape == (448, 448, 3)  # üstte gerçek, altta simülasyon; solda top, sağda wrist
    assert (image[:224, :224] == (255, 0, 0)).all() and (image[:224, 224:] == (0, 0, 255)).all()
    assert image[224:].std() > 10
    assert not board.pulses


class SimulatedArm(FakeBoard):
    """Kartın ucunda simülasyondaki kol var: her darbe yazımı bir kontrol adımıdır."""

    def __init__(self, env):
        super().__init__()
        self.env = env

    def _state(self):
        from mahut_kol.robots.mahut_robot import robot_state

        return robot_state(self.env.unwrapped.agent.robot.get_qpos())[0].tolist()

    def _read_pot(self, joint):
        if self.us(joint) is None:
            return super()._read_pot(joint)
        line = CALIBRATION[joint]
        return round(line["mv_zero"] + line["mv_per_rad"] * self._state()[JOINTS.index(joint)])

    def write(self, data):
        super().write(data)
        if data.startswith(b"W"):
            self.hold(1)

    def hold(self, steps):
        for _ in range(steps):
            self.env.step(torch.tensor([angles(self)], dtype=torch.float32))


def test_finishes_the_task_on_the_simulated_arm_and_stops(launch, monkeypatch, capsys):
    from mahut_kol.commands import Command
    from mahut_kol.envs.scripted_policy import MultiShapeScriptedPolicy
    from mahut_kol.recording.session import make_env

    env = make_env(obs_mode="state_dict")
    env.reset(seed=3, options=Command("red_cube", "blue_cylinder", "RIGHT").to_reset_options(2))
    task = env.unwrapped
    arm = SimulatedArm(env)
    monkeypatch.setattr(driver.serial, "Serial", lambda *a, **k: arm)
    # Sürücü servoların oturmasını beklerken simülasyon da sürer; döngünün kısa beklemeleri adımlara dahil
    monkeypatch.setattr(driver.time, "sleep", lambda s: arm.hold(round(s * 20)) if s >= 0.5 else None)

    class Oracle(FakePolicy):
        def reset(self, env, instruction, cmd):
            self.plan = MultiShapeScriptedPolicy(task)
            self.plan.reset(task.agent.robot.get_qpos()[0].numpy())

        def predict(self, images, state):
            self.states.append(state[0].tolist())
            assert self.states[-1] == pytest.approx(arm._state(), abs=2e-3)
            action = torch.as_tensor(self.plan.act(None))[None].clone()
            extra = len(self.states) - len(self.plan)
            if extra > 0:  # iş bitti ama model durmuyor
                action[0, 0] += 0.3 * math.sin(extra / 5)
            return action

    policy = Oracle()
    launch(policy, "--command", COMMAND)
    assert bool(task.evaluate()["success"])
    assert "bırakıp uzaklaştı" in capsys.readouterr().out and len(policy.states) < len(policy.plan) + 30
