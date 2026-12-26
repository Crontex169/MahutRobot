"""Kol tanımı ve IK, bugünkü kolun ölçülerine ya da eklem sayısına bağlı olmamalı (sentetik kollarla)."""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from synthetic_arm import write_arm

from mahut_kol.robots.kinematics import DEFAULT_URDF, MahutKinematics, finger_min_z, solve_grasp_ik


def test_finger_geometry_comes_from_the_loaded_arm(tmp_path):
    short = MahutKinematics(write_arm(tmp_path / "short.urdf", finger_length=0.05))
    long = MahutKinematics(write_arm(tmp_path / "long.urdf", finger_length=0.09))
    pointing_down = [0.0, np.pi / 3, np.pi / 3, np.pi / 3, 0.0]
    assert finger_min_z(short, pointing_down) - finger_min_z(long, pointing_down) == pytest.approx(0.04, abs=1e-6)


@pytest.mark.parametrize("links", [(0.10, 0.12, 0.08), (0.08, 0.07, 0.09, 0.06)], ids=["5 eklem", "6 eklem"])
def test_ik_reaches_targets_in_front_of_any_arm(tmp_path, links):
    K = MahutKinematics(write_arm(tmp_path / "arm.urdf", links=links))
    assert K.arm_joints == tuple(f"joint{i}" for i in range(len(links) + 2))
    postures = np.random.default_rng(0).uniform(K.q_min, K.q_max, size=(120, len(K.arm_joints)))
    targets, _ = K.fk_batch(postures)
    facing = np.cos(np.arctan2(targets[:, 1], targets[:, 0]) - postures[:, 0]) > 0.99  # arkaya katlanmamış
    assert facing.sum() > 40
    for q_true, target in zip(postures[facing], targets[facing]):
        tilt = K.tilt_of(q_true)
        q, ok, _ = K.ik_multi_start(target, tilt=tilt, roll=0.3)
        assert ok, (target, tilt)
        assert np.linalg.norm(K.fk(q)[0] - target) < 1e-3
        assert abs(K.tilt_of(q) - tilt) < np.radians(3)
        assert q[-1] == pytest.approx(0.3) and np.all(q >= K.q_min) and np.all(q <= K.q_max)


def test_unreachable_target_is_reported(tmp_path):
    K = MahutKinematics(write_arm(tmp_path / "arm.urdf"))
    _, ok, err = K.ik_multi_start([1.0, 0.0, 0.1], tilt=0.0)
    assert not ok and err > 0.3


def test_grasp_point_is_placed_between_the_fingers(tmp_path):
    K = MahutKinematics(write_arm(tmp_path / "arm.urdf"))
    G = np.array([0.15, 0.05, 0.06])
    q, ok = solve_grasp_ik(G, np.radians(10), roll=0.4, side=0.004, K=K)
    p, R = K.fk(q)
    assert ok
    np.testing.assert_allclose(p + R @ [K.grasp_depth, 0.004, 0.0], G, atol=1e-3)


@pytest.mark.parametrize("roll", [0.0, 0.7])
def test_tilted_grasp_centers_the_object_where_the_fingertips_touch(roll):
    """V biçimli parmaklar nesneye yalnızca uçlarıyla değer: nesnenin dik ekseni orada ortadan geçmeli."""
    K = MahutKinematics(DEFAULT_URDF)
    if K.contact_depth == K.grasp_depth:
        pytest.skip("bu kolun parmakları kavrama noktasında değiyor")
    G = np.array([0.16, 0.05, 0.05])
    q, ok = solve_grasp_ik(G, np.radians(20), roll=roll, K=K)
    p, R = K.fk(q)
    assert ok
    center, up = R.T @ (G - p), R[2]
    at_contact = center + up * (K.contact_depth - center[0]) / up[0]
    np.testing.assert_allclose(at_contact, [K.contact_depth, 0.0, 0.0], atol=1e-3)


def test_wide_finger_side(tmp_path):
    def side(widths):
        return MahutKinematics(write_arm(tmp_path / "arm.urdf", finger_widths=widths)).wide_finger_side

    assert [side((0.02, 0.01)), side((0.01, 0.02)), side((0.01, 0.01))] == [1, -1, 0]


def _copy_arm(source, target, edit_urdf=lambda text: text, edit_gripper=lambda gripper: None):
    target.write_bytes(edit_urdf(Path(source).read_text(encoding="utf-8")).encode())
    gripper = json.loads(Path(source).with_suffix(".json").read_text(encoding="utf-8"))
    edit_gripper(gripper["gripper"])
    target.with_suffix(".json").write_text(json.dumps(gripper), encoding="utf-8")
    return MahutKinematics(target).fingerprint


def test_fingerprint_ignores_file_format_and_generator_noise(tmp_path):
    expected = MahutKinematics(DEFAULT_URDF).fingerprint
    assert _copy_arm(DEFAULT_URDF, tmp_path / "crlf.urdf", lambda text: text.replace("\n", "\r\n")) == expected
    rng = np.random.default_rng(0)

    def with_noise(text):
        def shift(match):
            numbers = [float(v) + rng.uniform(-1e-9, 1e-9) for v in match[2].split()]
            return f'{match[1]}="{" ".join(map(repr, numbers))}"'

        return re.sub(r'(xyz|rpy|lower|upper)="([^"]*)"', shift, text)

    for i in range(20):
        assert _copy_arm(DEFAULT_URDF, tmp_path / f"noise{i}.urdf", with_noise) == expected


def test_fingerprint_changes_with_the_design(tmp_path):
    base = write_arm(tmp_path / "base.urdf")
    longer = write_arm(tmp_path / "longer.urdf", links=(0.101, 0.12, 0.08))
    fingerprints = {
        MahutKinematics(base).fingerprint,
        MahutKinematics(longer).fingerprint,
        _copy_arm(base, tmp_path / "limit.urdf", lambda text: text.replace('upper="2.5"', 'upper="2.4"')),
        _copy_arm(base, tmp_path / "gripper.urdf", edit_gripper=lambda g: g["finger_m"].__setitem__(1, 0.011)),
    }
    assert len(fingerprints) == 4


def test_arm_outside_the_contract_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="en az 5 eklem"):
        MahutKinematics(write_arm(tmp_path / "arm.urdf", links=(0.1, 0.1)))


def test_kinematics_import_does_not_need_the_simulator():
    code = (
        "import sys, mahut_kol.robots.kinematics as k; k.get_kinematics(); "
        "print(sorted({'mani_skill', 'sapien', 'torch'} & set(sys.modules)))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
