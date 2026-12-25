"""
Dokuz görev nesnesi: 3 şekil (küp, silindir, üçgen prizma) x 3 renk (kırmızı, yeşil, mavi).

Hepsi 25 mm ölçeğinde, 35 g, sürtünme 2.0; z = -10.0'da çarpışmasız "park edilmiş" kurulur.
"""

from __future__ import annotations

from typing import Dict, List, Union

import sapien
import sapien.physx as physx
import sapien.render as render
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.utils.structs.actor import Actor

from mahut_kol.envs.prism_mesh import DEFAULT_OUTPUT_PATH as PRISM_MESH_PATH

OBJECT_SHAPES = ("cube", "cylinder", "triangular_prism")

OBJECT_COLORS: Dict[str, List[float]] = {
    "red": [0.85, 0.15, 0.15, 1.0],
    "green": [0.15, 0.80, 0.20, 1.0],
    "blue": [0.15, 0.30, 0.85, 1.0],
}

# 25 mm: yeni kıskacın parmak uçları açıkken 27 mm (2026-12). Prizma ölçüsü mesh'ten gelir (prism_mesh.py).
CUBE_HALF_SIZE: List[float] = [0.0125, 0.0125, 0.0125]
CYLINDER_RADIUS: float = 0.0125
CYLINDER_HALF_LENGTH: float = 0.0125

DEFAULT_MASS: float = 0.035  # kg
FRICTION: float = 2.0
DEFAULT_PARKING_Z: float = -10.0

# kg/m^3; 35 g hedef kütleye göre. Kütle ayrıca atanır, yoğunluk ataleti belirler.
SHAPE_DENSITIES: Dict[str, float] = {
    "cube": 2240.0,
    "cylinder": 2852.0,
    "triangular_prism": 5173.1,
}

# SAPIEN silindirinin ekseni yerel X; Y etrafında 90° dönünce tabanı masaya oturur.
CYLINDER_UPRIGHT_POSE = sapien.Pose(q=[0.7071067811865476, 0.0, 0.7071067811865476, 0.0])


def _rigid_bodies(actor: Union[Actor, sapien.Entity]) -> List[physx.PhysxRigidDynamicComponent]:
    """ManiSkill Actor'ünün (paralel ortam başına bir) ya da düz SAPIEN Entity'sinin rijit gövdeleri."""
    return [e.find_component_by_type(physx.PhysxRigidDynamicComponent) for e in getattr(actor, "_objs", [actor])]


def _set_collision_groups(actor: Union[Actor, sapien.Entity], groups: List[int]) -> None:
    for body in _rigid_bodies(actor):
        for shape in body.get_collision_shapes():
            shape.set_collision_groups(groups)


def enable_actor_collision(actor: Union[Actor, sapien.Entity]) -> None:
    """Standart PhysX çarpışma grupları."""
    _set_collision_groups(actor, [1, 1, 0, 0])


def disable_actor_collision(actor: Union[Actor, sapien.Entity]) -> None:
    """Park edilmiş nesne için: PhysX zemin düzlemi yer altındaki nesneyi dışarı fırlatmasın."""
    _set_collision_groups(actor, [0, 0, 0, 0])


def _build_object(scene: Union[ManiSkillScene, sapien.Scene], color: str, shape: str) -> Union[Actor, sapien.Entity]:
    builder = scene.create_actor_builder()
    builder.initial_pose = sapien.Pose(p=[0.0, 0.0, DEFAULT_PARKING_Z])
    visual = render.RenderMaterial()
    visual.base_color = OBJECT_COLORS[color]
    contact = dict(
        material=physx.PhysxMaterial(static_friction=FRICTION, dynamic_friction=FRICTION, restitution=0.0),
        density=SHAPE_DENSITIES[shape],
    )
    if shape == "cube":
        builder.add_box_collision(half_size=CUBE_HALF_SIZE, **contact)
        builder.add_box_visual(half_size=CUBE_HALF_SIZE, material=visual)
    elif shape == "cylinder":
        size = dict(radius=CYLINDER_RADIUS, half_length=CYLINDER_HALF_LENGTH, pose=CYLINDER_UPRIGHT_POSE)
        builder.add_cylinder_collision(**size, **contact)
        builder.add_cylinder_visual(**size, material=visual)
    else:
        if not PRISM_MESH_PATH.is_file():  # SAPIEN eksik dosyada hata vermez, yalnızca log yazar
            raise FileNotFoundError(f"{PRISM_MESH_PATH} yok; üretmek için: python -m mahut_kol.envs.prism_mesh")
        builder.add_convex_collision_from_file(filename=str(PRISM_MESH_PATH), **contact)
        builder.add_visual_from_file(filename=str(PRISM_MESH_PATH), material=visual)
    actor = builder.build(name=f"{color}_{shape}")
    for body in _rigid_bodies(actor):
        body.set_mass(DEFAULT_MASS)
    disable_actor_collision(actor)
    return actor


def build_manipulation_objects(
    scene: Union[ManiSkillScene, sapien.Scene],
) -> Dict[str, Union[Actor, sapien.Entity]]:
    """Dokuz nesneyi kurar; anahtar '{renk}_{şekil}' (ör. 'red_cube', 'blue_triangular_prism')."""
    return {f"{c}_{s}": _build_object(scene, c, s) for c in OBJECT_COLORS for s in OBJECT_SHAPES}
