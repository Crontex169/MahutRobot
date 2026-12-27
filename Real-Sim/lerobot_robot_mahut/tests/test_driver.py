"""Sürücü testleri: gerçek firmware/main.py, sahte ESP32 çevre birimleri ve sahte seri portla (donanım gerekmez).

lerobot kurulu ortamda, depo kökünden:
    PYTHONPATH="Main_project/src:Real-Sim/lerobot_robot_mahut" python -m pytest Real-Sim/lerobot_robot_mahut/tests
(Windows'ta yolların arasına ':' yerine ';')
"""

import importlib
import math
import subprocess
import sys
from unittest import mock

import numpy as np
import pytest
from fake_board import JOINTS, MV_PER_RAD, UNPOWERED_MV, make_robot
from mahut_kol.robots.kinematics import finger_min_z

from lerobot_robot_mahut import mahut_kol as driver

ZERO = dict.fromkeys(JOINTS, 0.0)


def drive(robot, action, steps):
    for _ in range(steps):
        written = robot.send_action(action)
    return written


def test_schema_matches_simulation(robot):
    from mahut_kol.robots.kinematics import get_kinematics

    assert list(robot.action_features) == [*get_kinematics().arm_joints, "gripper"]


@pytest.mark.parametrize("joint", JOINTS)
@pytest.mark.parametrize("target", [-9.0, 9.0])
def test_commands_stop_at_joint_limits(robot, board, joint, target):
    robot.connect()
    written = drive(robot, {**ZERO, joint: target}, 30)
    limit = driver.LOWER[joint] if target < 0 else driver.UPPER[joint]
    assert written[joint] == pytest.approx(limit, abs=1 / driver.US_PER_RAD)
    assert board.us(joint) == round(driver.DEFAULT_US_ZERO[joint] + driver.US_PER_RAD * written[joint])


def test_step_is_limited_and_written_value_is_returned(robot, board):
    robot.connect()
    drive(robot, ZERO, 10)
    written = robot.send_action({**ZERO, "joint1": 1.0})
    assert written["joint1"] == pytest.approx(0.2, abs=2e-3)
    assert robot.get_observation()["joint1"] == pytest.approx(written["joint1"], abs=2e-3)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("max_step", [0.2, None])
def test_non_finite_action_writes_nothing(board, tmp_path, value, max_step):
    robot = make_robot(tmp_path, max_relative_target=max_step)
    robot.connect()
    robot.send_action(ZERO)
    before = dict(board.pulses)
    with pytest.raises(ValueError, match="joint2"):
        robot.send_action({**ZERO, "joint1": 0.1, "joint2": value})
    assert board.pulses == before


def test_connect_goes_to_the_start_pose_and_first_observation_is_usable(robot, caplog):
    robot.connect()
    obs = robot.get_observation()
    assert obs == pytest.approx(driver.START_POSE, abs=2e-3)
    assert robot.send_action(obs) == pytest.approx(driver.START_POSE, abs=2e-3)
    assert not caplog.records


def test_nothing_moves_before_the_operator_approves(robot, board, monkeypatch, capsys):
    def refuse(*_):
        assert "TAM HIZLA" in capsys.readouterr().out
        assert not board.pulses
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", refuse)
    with pytest.raises(KeyboardInterrupt):
        robot.connect()
    assert not board.pulses and not board.is_open


def test_start_goes_to_zero_then_slowly_to_the_start_pose(robot, monkeypatch):
    poses = []
    write = robot._write_us

    def record(us):
        poses.append(list(robot._us_to_rad(us).values()))
        write(us)

    monkeypatch.setattr(robot, "_write_us", record)
    robot.connect()
    assert poses[0] == pytest.approx([0.0] * len(JOINTS), abs=1e-3)
    assert poses[-1] == pytest.approx(list(driver.START_POSE.values()), abs=1e-3)
    fastest = np.abs(np.diff(poses, axis=0)).max() / driver.START_DT
    assert fastest <= driver.START_SPEED * 1.1  # pay: darbe tam mikrosaniyeye yuvarlanır
    assert all(finger_min_z(driver.ARM, pose[:-1]) > 0 for pose in poses)  # parmaklar masaya girmiyor

    robot.send_action(driver.START_POSE)
    poses.clear()
    robot.start()  # konum biliniyor: sıfır duruşuna uğramadan
    assert np.abs(np.subtract(poses, list(driver.START_POSE.values()))).max(initial=0) < 2e-3


def test_reconnect_continues_from_the_held_pose(board, tmp_path, monkeypatch, capsys):
    held = {**driver.START_POSE, "joint0": 0.6}
    robot = make_robot(tmp_path)
    robot.connect()
    drive(robot, held, 10)
    robot.disconnect()

    robot = make_robot(tmp_path, start_on_connect=False)
    capsys.readouterr()
    robot.connect()
    assert robot.get_observation() == pytest.approx(held, abs=2e-3)
    with pytest.raises(RuntimeError, match="start()"):  # konum bilinse de onaysız sürülemez
        robot.send_action(held)
    poses = [list(held.values())]
    write = robot._write_us
    monkeypatch.setattr(robot, "_write_us", lambda us: (poses.append(list(robot._us_to_rad(us).values())), write(us)))
    robot.start()
    assert "TAM HIZLA" not in capsys.readouterr().out
    assert np.abs(np.diff(poses, axis=0)).max() / driver.START_DT <= driver.START_SPEED * 1.1
    assert poses[-1] == pytest.approx(list(driver.START_POSE.values()), abs=2e-3)


@pytest.mark.parametrize("released_or_old", ["sinyal kesik", "eski firmware"])
def test_reconnect_with_unknown_pose_announces_the_jump(board, tmp_path, capsys, released_or_old):
    robot = make_robot(tmp_path, disconnect_release=released_or_old == "sinyal kesik")
    robot.connect()
    robot.disconnect()
    if released_or_old == "eski firmware":
        handle = board.firmware["handle"]
        old = {"I": "MAHUT 1", "P": "ERR bilinmeyen komut"}
        board.firmware["handle"] = lambda line: old.get(line.strip()) or handle(line)
    capsys.readouterr()
    robot.connect()
    assert "TAM HIZLA" in capsys.readouterr().out
    assert robot.get_observation() == pytest.approx(driver.START_POSE, abs=2e-3)


def test_without_start_the_arm_can_only_be_read(board, tmp_path):
    robot = make_robot(tmp_path, start_on_connect=False)
    robot.connect()
    assert all(math.isnan(v) for v in robot.get_observation().values())
    with pytest.raises(RuntimeError, match="start()"):
        robot.send_action(ZERO)
    assert not board.pulses
    robot.start()
    assert robot.get_observation() == pytest.approx(driver.START_POSE, abs=2e-3)


def test_start_reports_joints_without_a_measurement(robot, board, caplog):
    board.pots.remove("joint2")
    robot.connect()
    assert "(joint2)" in caplog.text


def test_pot_reading_outside_joint_limits_is_not_a_measurement(robot, board):
    robot.connect()
    drive(robot, ZERO, 10)
    board.firmware["read_pot"] = lambda joint: UNPOWERED_MV  # besleme koptu
    assert math.isnan(robot.get_observation()["joint0"])
    assert robot.send_action(ZERO)["joint0"] == pytest.approx(0.0, abs=1e-3)


def test_gripper_closed_on_nothing_is_still_measured(robot):
    robot.connect()
    closed = {**driver.START_POSE, "gripper": driver.UPPER["gripper"]}
    for _ in range(20):
        robot.send_action(closed)
    assert robot.get_observation() == pytest.approx(closed, abs=2e-3)


def test_joint_without_pot_follows_the_last_command(robot, board):
    board.pots.remove("joint2")
    robot.connect()
    drive(robot, ZERO, 10)
    assert drive(robot, {**ZERO, "joint2": 0.5}, 2)["joint2"] == pytest.approx(0.4, abs=2e-3)
    assert math.isnan(robot.get_observation()["joint2"])


def test_failed_connect_closes_the_port_and_can_be_retried(robot, board):
    board.mute = True
    with pytest.raises(ConnectionError):
        robot.connect()
    assert not board.is_open and robot.ser is None
    board.mute = False
    robot.connect()
    assert robot.is_connected


def test_camera_failure_closes_the_port(robot, board):
    robot.cameras = {"top": mock.Mock(is_connected=False, connect=mock.Mock(side_effect=RuntimeError("kamera yok")))}
    with pytest.raises(RuntimeError, match="kamera yok"):
        robot.connect()
    assert not board.is_open


def test_disconnect_closes_the_port_even_without_an_answer(board, tmp_path):
    robot = make_robot(tmp_path, disconnect_release=True)
    robot.connect()
    board.mute = True
    with pytest.raises(ConnectionError):
        robot.disconnect()
    assert not board.is_open and robot.ser is None


def test_channel_count_mismatch_is_reported_before_moving(robot, board):
    board.firmware["POT_MAP"] = JOINTS[:-1]
    with pytest.raises(ConnectionError, match="SERVO_PINS"):
        robot.connect()
    assert not board.pulses and not board.is_open


def test_firmware_rejects_wrong_number_of_pulses(board):
    n = len(board.firmware["SERVO_PINS"])
    assert board.firmware["handle"]("W 1500") == f"ERR W {n} deger ister"
    assert board.firmware["handle"]("W" + " 1500" * n) == "OK"


def test_calibration_recovers_the_pot_line(board, tmp_path):
    robot = make_robot(tmp_path, calibrated=False)
    robot.connect()
    for joint in JOINTS:
        assert robot.calibration[joint]["mv_per_rad"] == pytest.approx(MV_PER_RAD, rel=0.01)
    drive(robot, ZERO, 10)
    assert drive(robot, {**ZERO, "joint3": 0.3}, 3)["joint3"] == pytest.approx(0.3, abs=2e-3)
    assert robot.get_observation()["joint3"] == pytest.approx(0.3, abs=5e-3)


def test_calibration_keeps_the_fingers_above_the_table(board, tmp_path, monkeypatch):
    robot = make_robot(tmp_path, calibrated=False)
    poses = []
    write = robot._write_us
    monkeypatch.setattr(robot, "_write_us", lambda us: (poses.append(list(robot._us_to_rad(us).values())), write(us)))
    robot.connect()
    assert np.ptp(poses, axis=0).min() > 0.4  # her eklem tarandı
    assert min(finger_min_z(driver.ARM, pose[:-1]) for pose in poses) > 0


def test_missing_arm_package_explains_the_install():
    with mock.patch.dict(sys.modules, {"mahut_kol": None, "mahut_kol.robots.kinematics": None}):
        with pytest.raises(ImportError, match="pip install --no-deps -e Main_project"):
            importlib.reload(driver)
    importlib.reload(driver)


def test_driver_does_not_need_the_simulator():
    code = "import sys, lerobot_robot_mahut; print(sorted({'mani_skill', 'sapien'} & set(sys.modules)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
