"""Görüntü çeşitliliği: her tohumda başka ışık, masa ve kamera; fizik ve görev aynı."""

import numpy as np
import pytest
import torch

from mahut_kol.commands import Command
from mahut_kol.envs.multi_shape_task import CAMERA_WIDTH
from mahut_kol.envs.scripted_policy import MultiShapeScriptedPolicy
from mahut_kol.recording.session import make_env

COMMAND = Command("red_cube", "blue_cylinder", "RIGHT")
CAMERAS = ("front", "wrist")


@pytest.fixture(scope="module")
def env():
    env = make_env(obs_mode="rgb+segmentation")
    yield env
    env.close()


def reset(env, look_seed=None, seed=3):
    options = COMMAND.to_reset_options(7)  # dokuz nesnenin hepsi masada
    if look_seed is not None:
        options["look_seed"] = look_seed
    return env.reset(seed=seed, options=options)[0]


def pictures(obs):
    return np.stack([obs["sensor_data"][camera]["rgb"][0].cpu().numpy() for camera in CAMERAS]).astype(int)


def test_look_depends_only_on_its_seed(env):
    first = pictures(reset(env, look_seed=1))
    other = pictures(reset(env, look_seed=2))
    assert np.abs(first - other).mean(axis=(1, 2, 3)).min() > 3  # iki kamerada da gözle görülür fark
    np.testing.assert_array_equal(pictures(reset(env, look_seed=1)), first)


def test_without_a_look_seed_the_standard_look_returns(env):
    standard = pictures(reset(env))
    for look_seed in range(4):  # dokulu ve düz masa, gölgeli ve gölgesiz
        reset(env, look_seed=look_seed)
    np.testing.assert_array_equal(pictures(reset(env)), standard)


def test_look_does_not_change_the_physics(env):
    def rollout(look_seed):
        reset(env, look_seed)
        task = env.unwrapped
        policy = MultiShapeScriptedPolicy(task)
        policy.reset(task.agent.robot.get_qpos()[0].cpu().numpy())
        for _ in range(policy.phase_end("lift")):
            env.step(torch.as_tensor(policy.act(None)))
        return task.agent.robot.get_qpos().numpy(), task.get_manipulated_object().pose.raw_pose.numpy()

    rollout(None)  # simülatörün ilk koşusu, görünümden bağımsız olarak sonrakilerden 1e-4 kadar farklı
    for standard, varied in zip(rollout(None), rollout(5)):
        np.testing.assert_array_equal(standard, varied)


def test_objects_keep_their_colour_and_stand_out_from_the_table(env):
    """Komut nesneyi rengiyle anlatır: hangi ışıkta ve masada olursa olsun rengi okunmalı."""
    objects = env.unwrapped.manipulation_objects
    for look_seed in range(40):
        for camera, image in reset(env, look_seed)["sensor_data"].items():
            rgb, ids = image["rgb"][0].numpy().astype(float), image["segmentation"][0, ..., 0].numpy()
            table = rgb[ids == int(env.unwrapped.table_scene.table.per_scene_id[0])]
            for name, actor in objects.items():
                pixels = rgb[ids == int(actor.per_scene_id[0])]
                if len(pixels) < 12:  # bilek kamerası bütün masayı görmez
                    assert camera == "wrist", f"{name} ön kamerada görünmüyor (look_seed={look_seed})"
                    continue
                colour = np.median(pixels, axis=0)
                wanted = ("red", "green", "blue").index(name.split("_")[0])
                assert colour[wanted] > 1.15 * np.delete(colour, wanted).max(), (name, camera, look_seed, colour)
                table_colour = np.median(table, axis=0)
                contrast = np.linalg.norm(colour - table_colour) / np.linalg.norm(table_colour)
                assert contrast > 0.1, (name, camera, look_seed, colour, table_colour)  # standart görünümde 0.12


def test_front_camera_always_sees_the_whole_workspace(env):
    reset(env)
    task = env.unwrapped
    corners = torch.tensor([[x, y, 0.0, 1.0] for x in task.workspace_x_bounds for y in task.workspace_y_bounds])
    for look_seed in range(200):
        task._apply_look(look_seed)
        params = task.get_sensor_params()["front"]
        u, v, w = params["intrinsic_cv"][0] @ params["extrinsic_cv"][0] @ corners.T
        pixels = torch.stack([u / w, v / w])
        assert 5 < pixels.min() and pixels.max() < CAMERA_WIDTH - 5, look_seed


def test_camera_parameters_follow_the_moved_camera(env):
    """Operatör penceresindeki hedef işareti kamera matrisleriyle çizilir; kamera oynayınca kaymamalı."""
    task = env.unwrapped
    for look_seed in range(5):
        obs = reset(env, look_seed)
        params = obs["sensor_param"]["front"]
        ids = obs["sensor_data"]["front"]["segmentation"][0, ..., 0].numpy()
        for actor in task.manipulation_objects.values():
            rows, columns = np.nonzero(ids == int(actor.per_scene_id[0]))
            point = params["extrinsic_cv"][0] @ torch.cat([actor.pose.p[0], torch.ones(1)])
            u, v, w = (params["intrinsic_cv"][0] @ point).tolist()
            if 5 < columns.min() and columns.max() < CAMERA_WIDTH - 5:
                assert abs(u / w - columns.mean()) < 3 and abs(v / w - rows.mean()) < 3
