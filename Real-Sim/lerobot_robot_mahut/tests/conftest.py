import json

import numpy as np
import pytest

pytest.importorskip("lerobot")
pytest.importorskip("serial")

from fake_board import CALIBRATION, FakeBoard, FakeCamera, make_robot  # noqa: E402

from lerobot_robot_mahut import mahut_kol as driver  # noqa: E402


@pytest.fixture
def board(monkeypatch):
    fake = FakeBoard()

    def open_port(port, baudrate, timeout):
        fake.is_open = True
        return fake

    monkeypatch.setattr(driver.serial, "Serial", open_port)
    monkeypatch.setattr(driver.time, "sleep", lambda s: None)
    monkeypatch.setattr("builtins.input", lambda *a: "")  # onay istenince ENTER
    return fake


@pytest.fixture
def robot(board, tmp_path):
    return make_robot(tmp_path)


@pytest.fixture
def cameras(monkeypatch):
    """640x480: kırpılacak yanlar beyaz, ortadaki kare kırmızı (top) ya da mavi (wrist)."""
    fakes = {}
    for name, colour in {"top": (255, 0, 0), "wrist": (0, 0, 255)}.items():
        image = np.full((480, 640, 3), 255, np.uint8)
        image[:, 80:560] = colour
        fakes[name] = FakeCamera(image)
    monkeypatch.setattr(driver, "make_cameras_from_configs", lambda configs: fakes)
    monkeypatch.setattr("lerobot_robot_mahut.run_policy.make_cameras_from_configs", lambda configs: fakes)
    return fakes


@pytest.fixture
def calibrated(monkeypatch, tmp_path):
    """`--id kol` için kayıtlı kalibrasyon."""
    monkeypatch.setattr("lerobot.robots.robot.HF_LEROBOT_CALIBRATION", tmp_path)
    calibration = tmp_path / "robots" / "mahut_kol" / "kol.json"
    calibration.parent.mkdir(parents=True)
    calibration.write_text(json.dumps(CALIBRATION))
