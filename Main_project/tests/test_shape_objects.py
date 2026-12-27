"""Dokuz görev nesnesi: ad, renk, temas, ölçü, kütle, park pozu, çarpışma grupları, ManiSkill ve düşme testi."""

import gymnasium as gym
import numpy as np
import pytest
import sapien
import sapien.physx as physx
import sapien.render as render
from mani_skill.envs.utils.system.backend import parse_sim_and_render_backend
from mani_skill.utils.structs.actor import Actor

import mahut_kol.envs  # noqa: F401  (ortam kaydı)
from mahut_kol.envs import shape_objects as so

KEYS = [f"{c}_{s}" for c in ("red", "green", "blue") for s in ("cube", "cylinder", "triangular_prism")]


def make_scene() -> sapien.Scene:
    """Görev ortamıyla aynı görüntü aygıtında ham SAPIEN sahnesi.

    SAPIEN bir süreçte tek görüntü aygıtı açabilir. `sapien.Scene()` ManiSkill'den başka bir aygıt seçerse
    aynı süreçte sonra açılan ortam "single-GPU rendering" hatası verir.
    """
    device = parse_sim_and_render_backend("cpu", "gpu").render_device
    return sapien.Scene([physx.PhysxCpuSystem(), render.RenderSystem(device)])


def body_of(entity):
    return entity.find_component_by_type(physx.PhysxRigidDynamicComponent)


@pytest.fixture(scope="module")
def objects():
    scene = make_scene()
    objs = so.build_manipulation_objects(scene)
    objs["_scene"] = scene  # sahne testler boyunca yaşasın
    return objs


def test_names(objects):
    assert set(objects) - {"_scene"} == set(KEYS)
    assert all(objects[k].name == k for k in KEYS)


@pytest.mark.parametrize("key", KEYS)
def test_color_contact_and_size(objects, key):
    color, shape_name = key.split("_", 1)
    visual = objects[key].find_component_by_type(render.RenderBodyComponent).render_shapes[0]
    np.testing.assert_allclose(visual.material.base_color, so.OBJECT_COLORS[color], atol=1e-6)

    (shape,) = body_of(objects[key]).collision_shapes
    mat = shape.physical_material
    np.testing.assert_allclose([mat.static_friction, mat.dynamic_friction, mat.restitution], [2.0, 2.0, 0.0], atol=1e-5)
    if shape_name == "cube":
        assert isinstance(shape, physx.PhysxCollisionShapeBox)
        np.testing.assert_allclose(shape.half_size, 0.0125, atol=1e-6)
    elif shape_name == "cylinder":
        assert isinstance(shape, physx.PhysxCollisionShapeCylinder)
        np.testing.assert_allclose([shape.radius, shape.half_length], 0.0125, atol=1e-6)
    else:
        assert isinstance(shape, physx.PhysxCollisionShapeConvexMesh)
        assert shape.vertices.shape == (6, 3) and shape.triangles.shape == (8, 3)
        np.testing.assert_allclose(np.ptp(shape.vertices, axis=0)[[0, 2]], 0.025, atol=1e-5)


@pytest.mark.parametrize("key", KEYS)
def test_mass_inertia_and_parking(objects, key):
    body = body_of(objects[key])
    assert body.mass == pytest.approx(so.DEFAULT_MASS, abs=0.001)
    assert np.linalg.norm(body.cmass_local_pose.p) < 1e-4
    assert np.all(body.inertia > 0)
    np.testing.assert_allclose(objects[key].pose.p, [0, 0, so.DEFAULT_PARKING_Z], atol=1e-4)
    np.testing.assert_allclose(objects[key].pose.q, [1, 0, 0, 0], atol=1e-5)


def test_collision_groups_toggle(objects):
    def groups(key):
        return body_of(objects[key]).collision_shapes[0].get_collision_groups()

    assert all(groups(k) == [0, 0, 0, 0] for k in KEYS)  # park edilmişken kapalı
    so.enable_actor_collision(objects["red_cube"])
    assert groups("red_cube") == [1, 1, 0, 0]
    so.disable_actor_collision(objects["red_cube"])
    assert groups("red_cube") == [0, 0, 0, 0]


def test_missing_prism_mesh_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(so, "PRISM_MESH_PATH", tmp_path / "yok.obj")
    with pytest.raises(FileNotFoundError, match="prism_mesh"):
        so.build_manipulation_objects(make_scene())


def test_maniskill_integration():
    env = gym.make("MahutKol-MultiShapeRelational-v1")
    env.reset(seed=0)
    u = env.unwrapped
    active = {u.manipulated_object_id, u.reference_object_id, *u.distractor_object_ids}
    assert set(u.manipulation_objects) == set(KEYS)
    for key, actor in u.manipulation_objects.items():
        assert isinstance(actor, Actor) and actor.name == key
        assert actor.mass.item() == pytest.approx(so.DEFAULT_MASS, abs=0.001)
        if key not in active:
            assert actor.pose.p.squeeze()[2].item() == pytest.approx(so.DEFAULT_PARKING_Z, abs=1e-3)
    env.close()


def test_dropped_objects_settle():
    scene = make_scene()
    scene.set_timestep(1.0 / 60.0)
    ground = scene.create_actor_builder()
    ground.add_plane_collision(
        sapien.Pose(q=[0.7071068, 0, -0.7071068, 0]),
        material=physx.PhysxMaterial(static_friction=2.0, dynamic_friction=2.0, restitution=0.0),
    )
    ground.build_static("ground")
    objs = so.build_manipulation_objects(scene)
    dropped = {"red_cube": -0.10, "green_cylinder": 0.0, "blue_triangular_prism": 0.10}
    for key, x in dropped.items():
        so.enable_actor_collision(objs[key])
        objs[key].set_pose(sapien.Pose(p=[x, 0.0, 0.10]))
    for _ in range(150):  # ~2.5 s
        scene.step()
    for key in dropped:
        z = objs[key].pose.p[2]
        assert np.isfinite(objs[key].pose.p).all(), key
        assert np.linalg.norm(body_of(objs[key]).linear_velocity) < 0.05, f"{key} durmadı"
        assert 0.010 < z < 0.030, f"{key} zemine girdi ya da fırladı: z = {z}"
