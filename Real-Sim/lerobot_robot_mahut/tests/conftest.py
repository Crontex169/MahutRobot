import pytest

pytest.importorskip("lerobot")
pytest.importorskip("serial")

from fake_board import FakeBoard, make_robot  # noqa: E402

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
