"""Denavit-Hartenberg tablosu: URDF'ten çıkan ileri kinematikle aynı sonucu vermeli, kol değişse de."""

import re

import numpy as np
import pytest
from synthetic_arm import write_arm

from mahut_kol.robots.dh import dh_matrix, dh_model
from mahut_kol.robots.kinematics import MahutKinematics, get_kinematics


def assert_same_fk(K, atol=1e-9):
    model = dh_model(K)
    assert [row.joint for row in model.rows] == list(K.arm_joints)
    for q in np.random.default_rng(0).uniform(K.q_min, K.q_max, (50, len(K.arm_joints))):
        p, R = K.fk(q)
        T = model.fk(q)
        np.testing.assert_allclose(T[:3, 3], p, atol=atol)
        np.testing.assert_allclose(T[:3, :3], R, atol=atol)


def test_current_arm():
    assert_same_fk(get_kinematics())


@pytest.mark.parametrize("links", [(0.1, 0.12, 0.08), (0.1, 0.09, 0.07, 0.06)])
def test_other_arm(tmp_path, links):
    assert_same_fk(MahutKinematics(write_arm(tmp_path / "arm.urdf", links=links)))


def edit_joint(path, name, **origin):
    """Bir eklemin <origin> değerlerini değiştirir."""
    text = path.read_text(encoding="utf-8")
    for key, value in origin.items():
        pattern = rf'(<joint name="{name}".*?<origin[^>]*?{key}=")[^"]*'
        text, count = re.subn(pattern, rf"\g<1>{value}", text, flags=re.S)
        assert count == 1
    path.write_text(text, encoding="utf-8")


def test_skew_axes(tmp_path):
    """Eksenler ne paralel ne kesişiyor: ortak dikme tek."""
    path = tmp_path / "arm.urdf"
    write_arm(path)
    edit_joint(path, "joint1", rpy="0.3 0.2 -0.4", xyz="0.02 0.03 0.05")
    edit_joint(path, "joint2", rpy="-0.5 0.1 0.7")
    assert_same_fk(MahutKinematics(path))


def test_nearly_parallel_axes_do_not_push_the_frame_away(tmp_path):
    """CAD gürültüsü paralel eksenleri çok uzakta kesiştirir; çerçeve yine kolun üzerinde kalmalı."""
    path = tmp_path / "arm.urdf"
    write_arm(path)
    edit_joint(path, "joint2", rpy="1e-8 0 1e-8")
    K = MahutKinematics(path)
    assert_same_fk(K, atol=1e-7)
    assert max(abs(row.d) for row in dh_model(K).rows) < 1.0


def test_offsets_are_small_and_parameters_are_exact_link_lengths(tmp_path):
    links = (0.1, 0.12, 0.08)
    rows = dh_model(MahutKinematics(write_arm(tmp_path / "arm.urdf", links=links))).rows
    assert all(abs(row.offset) <= np.pi / 2 + 1e-9 for row in rows)
    np.testing.assert_allclose([abs(row.a) for row in rows[1:3]], links[:2], atol=1e-9)


def test_modified_table_describes_the_same_arm():
    """Craig düzeni: T_i = Rx(alfa_{i-1}) Tx(a_{i-1}) Rz(teta_i) Tz(d_i)."""
    K = get_kinematics()
    model = dh_model(K)
    q = K.q_max * 0.4
    T = model.base
    for row, angle in zip(model.modified_rows(), q):
        T = T @ dh_matrix(0, 0, row.a, row.alpha) @ dh_matrix(angle + row.offset, row.d, 0, 0)
    np.testing.assert_allclose(T @ model.tool, model.fk(q), atol=1e-12)
