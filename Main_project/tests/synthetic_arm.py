"""Testler için bugünkü kola benzemeyen, yalnızca kinematics.py sözleşmesine uyan bir kol yazar."""

import json
from pathlib import Path
from typing import Sequence

import numpy as np

ARM_LIMIT = '<limit lower="-2.5" upper="2.5" effort="4" velocity="5"/>'
FINGER_LIMIT = '<limit lower="0" upper="0.02" effort="8" velocity="0.2"/>'


def _joint(name: str, kind: str, parent: str, child: str, origin: str, axis: str = "", limit: str = "") -> str:
    axis = f'<axis xyz="{axis}"/>' if axis else ""
    return (
        f'<joint name="{name}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>'
        f"<origin {origin}/>{axis}{limit}</joint>"
    )


def _link(name: str, mass: float, center: Sequence[float], size: Sequence[float]) -> str:
    """Tek kutudan oluşan link; `center` ve `size` link çerçevesinde (m)."""
    xyz, box = (" ".join(map(str, v)) for v in (center, size))
    ixx, iyy, izz = mass * (np.dot(size, size) - np.square(size)) / 12
    return (
        f'<link name="{name}"><inertial><origin xyz="{xyz}"/><mass value="{mass}"/>'
        f'<inertia ixx="{ixx}" iyy="{iyy}" izz="{izz}" ixy="0" ixz="0" iyz="0"/></inertial>'
        f'<collision><origin xyz="{xyz}"/><geometry><box size="{box}"/></geometry></collision></link>'
    )


def write_arm(
    path: Path,
    links: Sequence[float] = (0.10, 0.12, 0.08),
    finger_length: float = 0.05,
    finger_widths: Sequence[float] = (0.01, 0.01),
) -> str:
    """
    q = 0'da dimdik duran kol: taban yaw'ı, `links`in her elemanı (m) için bir pitch eklemi, bilek roll'u.
    finger_widths: TCP +y ve -y tarafındaki parmağın TCP z boyunca genişliği (m). URDF yolunu döner.
    """
    n = len(links)
    heights = (0.05, *links)  # link0..link{n}: bir sonraki ekleme kadar yükseklik
    tip = f"link{n + 1}"
    parts = [_link("base", 0.4, (0, 0, 0.02), (0.08, 0.08, 0.04))]
    parts += [_link(f"link{i}", 0.08, (0, 0, h / 2), (0.03, 0.03, max(h - 0.04, 0.01))) for i, h in enumerate(heights)]
    parts += [_link(tip, 0.08, (0.015, 0, 0), (0.02, 0.03, 0.03)), '<link name="link_gripper_center"/>']
    parts.append(_joint("joint0", "revolute", "base", "link0", 'xyz="0 0 0.05"', "0 0 1", ARM_LIMIT))
    for i in range(1, n + 1):
        origin = f'xyz="0 0 {heights[i - 1]}"'
        parts.append(_joint(f"joint{i}", "revolute", f"link{i - 1}", f"link{i}", origin, "0 1 0", ARM_LIMIT))
    # Son linkin +x'i kol boyunca yukarı bakar; TCP çerçevesi onunla aynı yöndedir
    origin = f'xyz="0 0 {heights[n]}" rpy="0 {-np.pi / 2} 0"'
    parts.append(_joint(f"joint{n + 1}", "revolute", f"link{n}", tip, origin, "1 0 0", ARM_LIMIT))
    parts.append(_joint("tcp", "fixed", tip, "link_gripper_center", 'xyz="0.08 0 0"'))
    for name, side, width in zip(("finger_a", "finger_b"), (1, -1), finger_widths):
        parts.append(_link(f"{name}_link", 0.03, (finger_length / 2, 0, 0), (finger_length, 0.005, width)))
        origin = f'xyz="0.03 {side * 0.03} 0"'
        parts.append(_joint(name, "prismatic", tip, f"{name}_link", origin, f"0 {-side} 0", FINGER_LIMIT))
    path.write_text(f'<robot name="synthetic">{"".join(parts)}</robot>', encoding="utf-8")
    gripper = dict(servo_rad=[0.0, 1.0, 2.0], finger_m=[0.0, 0.012, 0.02], grasp_depth_m=-0.01)
    path.with_suffix(".json").write_text(json.dumps(dict(gripper=gripper)), encoding="utf-8")
    return str(path)
