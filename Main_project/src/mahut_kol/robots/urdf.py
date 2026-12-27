"""URDF dosyasından eklemleri ve dönüşümleri okur (saf numpy)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np


def rpy_to_mat(rpy: Sequence[float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


@dataclass(eq=False)
class Joint:
    name: str
    type: str
    parent: str
    child: str
    origin_R: np.ndarray
    origin_p: np.ndarray
    axis: np.ndarray  # birim vektör
    lower: float
    upper: float
    effort: float  # Nm (prizmatikte N)
    velocity: float  # rad/s (prizmatikte m/s)


def floats(text: str) -> List[float]:
    return [float(v) for v in text.split()]


def origin_of(element: ET.Element) -> Tuple[np.ndarray, np.ndarray]:
    """<origin> öğesinin (dönüş matrisi, öteleme) karşılığı; öğe yoksa birim dönüşüm."""
    origin = element.find("origin")
    if origin is None:
        return np.eye(3), np.zeros(3)
    return rpy_to_mat(floats(origin.get("rpy", "0 0 0"))), np.array(floats(origin.get("xyz", "0 0 0")))


def parse_joints(path: str) -> List[Joint]:
    joints = []
    for element in ET.parse(path).getroot().findall("joint"):
        rotation, translation = origin_of(element)
        axis_element = element.find("axis")
        axis = np.array(floats(axis_element.get("xyz")) if axis_element is not None else [1.0, 0.0, 0.0])
        limit_element = element.find("limit")
        limits = {} if limit_element is None else limit_element.attrib
        joints.append(
            Joint(
                name=element.get("name"),
                type=element.get("type"),
                parent=element.find("parent").get("link"),
                child=element.find("child").get("link"),
                origin_R=rotation,
                origin_p=translation,
                axis=axis / np.linalg.norm(axis),
                lower=float(limits.get("lower", 0)),
                upper=float(limits.get("upper", 0)),
                effort=float(limits.get("effort", 0)),
                velocity=float(limits.get("velocity", 0)),
            )
        )
    return joints


def chain_to(joints: List[Joint], tip: str) -> List[Joint]:
    """Tabandan `tip` bağlantısına giden eklemler, sırayla."""
    joint_above = {joint.child: joint for joint in joints}
    chain = []
    link = tip
    while link in joint_above:
        chain.append(joint_above[link])
        link = joint_above[link].parent
    return chain[::-1]
