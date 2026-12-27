"""
Dokümantasyon sitesinin (`docs/index.html`, depo kökünde) görsellerini simülasyondan üretir.

Kol ya da görev değişince yeniden çalıştırın; site aynı dosya adlarını kullandığı için başka değişiklik gerekmez.

    python scripts/render_site_media.py                 # hepsi (~4 dk, CPU)
    python scripts/render_site_media.py gorev psmove    # yalnızca bunlar
"""

import argparse
import sys
from pathlib import Path

import cv2
import gymnasium as gym
import imageio
import numpy as np
import sapien
import torch
from mani_skill.utils import sapien_utils
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from mahut_kol.commands import Command
from mahut_kol.envs.multi_shape_task import ENV_ID, FRONT_CAMERA_EYE, FRONT_CAMERA_TARGET
from mahut_kol.envs.scripted_policy import MultiShapeScriptedPolicy
from mahut_kol.robots.mahut_robot import ARM

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "docs" / "gorsel"
COMMAND = Command("red_cube", "blue_cylinder", "RIGHT")
SEED, OBJECTS = 3, 7
FPS = 20
INK, WHITE = (24, 24, 27), (255, 255, 255)
HERO_VIEW = dict(eye=[0.62, 0.36, 0.42], target=[0.10, 0.02, 0.11], fov=40)
DIRECTIONS = {"FRONT": "ÖN", "BACK": "ARKA", "LEFT": "SOL", "RIGHT": "SAĞ", "TOP": "ÜST"}
JOINTS = {"joint0": "taban", "joint1": "omuz", "joint2": "dirsek", "joint3": "bilek", "joint4": "bilek dönüşü"}


def make_env(size, eye, target, fov, obs_mode="state_dict", studio=True, objects=OBJECTS):
    """Görevin sahnesi; `studio`: masa ve zemin sitenin zemini gibi düz beyaz."""
    camera = dict(width=size[0], height=size[1], fov=np.deg2rad(fov), pose=sapien_utils.look_at(eye, target))
    env = gym.make(ENV_ID, obs_mode=obs_mode, control_mode="pd_joint_pos", render_mode="rgb_array",
                   human_render_camera_configs=camera, enable_shadow=studio)
    env.reset(seed=SEED, options=COMMAND.to_reset_options(objects - 2))
    if studio:
        for name in ("table-workspace", "ground"):
            paint_white(env.unwrapped.scene.actors[name])
    return env


def paint_white(actor) -> None:
    for entity in actor._objs:
        for shape in entity.find_component_by_type(sapien.render.RenderBodyComponent).render_shapes:
            for part in shape.parts:
                material = part.material
                material.base_color_texture = material.normal_texture = None
                material.roughness_texture = material.metallic_texture = None
                material.base_color, material.roughness = [1, 1, 1, 1], 1.0
                material.metallic = material.specular = 0.0


def picture(env) -> np.ndarray:
    """Görüntü; açık gri çıkan beyaz masa sitenin beyaz zeminine karışsın diye biraz açılır."""
    return np.clip(env.render()[0].cpu().numpy() * 1.12, 0, 255).astype(np.uint8)


def scripted_policy(env) -> MultiShapeScriptedPolicy:
    policy = MultiShapeScriptedPolicy(env.unwrapped)
    policy.reset(env.unwrapped.agent.robot.get_qpos()[0].cpu().numpy())
    return policy


def save_video(name: str, frames: list, poster: int) -> None:
    """MP4 ve oynatılmadan önce görünen kare."""
    with imageio.get_writer(OUT / f"{name}.mp4", fps=FPS, codec="libx264", macro_block_size=2,
                            output_params=["-crf", "25", "-preset", "slow", "-movflags", "+faststart"]) as video:
        for frame in frames:
            video.append_data(frame)
    save_image(name, frames[poster])


def save_image(name: str, image) -> None:
    Image.fromarray(np.asarray(image)).save(OUT / f"{name}.jpg", quality=88, optimize=True)


def pixel_of(env, point) -> np.ndarray:
    """Dünya noktasının görüntüdeki yeri."""
    camera = env.unwrapped.scene.human_render_cameras["render_camera"].camera
    in_camera = camera.get_extrinsic_matrix()[0].cpu().numpy() @ np.append(point, 1.0)
    u, v, w = camera.get_intrinsic_matrix()[0].cpu().numpy() @ in_camera[:3]
    return np.array([u / w, v / w])


def draw_tag(draw, at, text, size=38) -> None:
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), size)
    box = draw.textbbox(at, text, font=font, anchor="mm")
    draw.rounded_rectangle([box[0] - 14, box[1] - 10, box[2] + 14, box[3] + 10], 10, fill=INK)
    draw.text(at, text, font=font, fill=WHITE, anchor="mm")


def render_task() -> None:
    """gorev: kol komutu yerine getiriyor."""
    env = make_env((1280, 800), **HERO_VIEW)
    policy = scripted_policy(env)
    frames = []
    for _ in range(len(policy)):
        env.step(torch.as_tensor(policy.act(None)))
        frames.append(picture(env))
    save_video("gorev", frames, poster=policy.phase_end("lift") + 10)


def render_directions() -> None:
    """yonler: bir referans nesnenin çevresindeki beş hedef, front kameranın baktığı yönden."""
    env = make_env((1200, 760), FRONT_CAMERA_EYE, [FRONT_CAMERA_TARGET[0] + 0.02, 0.03, 0.0], 24, objects=2)
    task = env.unwrapped
    targets = {name: p[0].numpy() for name, p in task.get_all_relational_target_positions().items()}
    centre = pixel_of(env, task.get_reference_object().pose.p[0].numpy())
    image = Image.fromarray(picture(env))
    draw = ImageDraw.Draw(image)
    for name, target in targets.items():
        at = pixel_of(env, target)
        away = (at - centre) / np.linalg.norm(at - centre) * [112, 62]
        if name == "TOP":  # hedefi ön hedefle aynı doğrultuda: etiketi yana alınır
            away = np.array([165.0, -48.0])
            draw.line([*at, *(at + away)], fill=INK, width=4)
        draw.ellipse([*(at - 9), *(at + 9)], fill=INK)
        draw_tag(draw, tuple(at + away), DIRECTIONS[name])
    save_image("yonler", image)


def render_arm() -> None:
    """kol: eklemlerin adları."""
    env = make_env((1000, 1000), [0.32, 0.62, 0.52], [0.09, 0.0, 0.14], 32)
    policy = scripted_policy(env)
    for _ in range(policy.phase_end("lift") + 10):
        env.step(torch.as_tensor(policy.act(None)))
    robot = env.unwrapped.agent.robot
    points = {JOINTS.get(name, name): robot.joints_map[name].child_link.pose.p[0].numpy()
              for name in ARM.arm_joints}
    points["kıskaç"] = env.unwrapped.agent.tcp.pose.p[0].numpy()
    image = Image.fromarray(picture(env))
    draw = ImageDraw.Draw(image)
    for text, point in points.items():
        at = pixel_of(env, point)
        side = 1 if at[0] > image.width / 2 else -1
        end = np.array([image.width / 2 + side * 340, at[1]])
        draw.line([*at, *end], fill=INK, width=4)
        draw.ellipse([*(at - 9), *(at + 9)], fill=INK)
        draw_tag(draw, tuple(end), text)
    save_image("kol", image)


def render_cameras() -> None:
    """kamera_front, kamera_wrist: modelin gördüğü iki görüntü, kavramadan hemen önce."""
    env = make_env((64, 64), **HERO_VIEW, obs_mode="rgb", studio=False)
    policy = scripted_policy(env)
    for _ in range(policy.phase_end("approach")):
        obs, *_ = env.step(torch.as_tensor(policy.act(None)))
    for name, data in obs["sensor_data"].items():
        Image.fromarray(data["rgb"][0].cpu().numpy()).save(OUT / f"kamera_{name}.png")


def render_looks() -> None:
    """gorunumler: aynı sahne başka ışık, masa ve kamera yerleşimleriyle; üstte front, altta wrist."""
    env = make_env((64, 64), **HERO_VIEW, obs_mode="rgb", studio=False)
    columns = []
    for look_seed in (None, 1, 2, 3, 4, 5):  # None = standart görünüm
        obs, _ = env.reset(seed=SEED, options=COMMAND.to_reset_options(OBJECTS - 2, look_seed=look_seed))
        columns.append(np.vstack([data["rgb"][0].cpu().numpy() for data in obs["sensor_data"].values()]))
    save_image("gorunumler", np.hstack(columns))


def render_psmove() -> None:
    """psmove: solda PS Eye'ın (üretilmiş) görüntüsü, sağda onun sürdüğü kol."""
    sys.path.insert(0, str(ROOT / "tests"))
    from synthetic_move import VirtualOperator

    env = make_env((640, 480), **HERO_VIEW)
    operator = VirtualOperator(env)
    frames = []
    while operator.reached < len(operator.path):
        env.step(torch.as_tensor(operator.act()))
        reader = operator.source.reader
        eye = cv2.cvtColor(reader.frame, cv2.COLOR_BGR2RGB)
        sphere = reader.moves[0].sphere
        if sphere:
            radius = int(np.sqrt(sphere.area / np.pi)) + 5
            cv2.circle(eye, (int(sphere.u), int(sphere.v)), radius, (60, 230, 110), 2, cv2.LINE_AA)
        frames.append(np.hstack([eye, picture(env)]))
    save_video("psmove", frames, poster=len(frames) // 2)


MEDIA = {"gorev": render_task, "yonler": render_directions, "kol": render_arm, "kameralar": render_cameras,
         "gorunumler": render_looks, "psmove": render_psmove}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="görsel", help=", ".join(MEDIA))
    names = ap.parse_args().names or list(MEDIA)
    if unknown := set(names) - set(MEDIA):
        ap.error(f"bilinmeyen görsel: {', '.join(unknown)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        MEDIA[name]()
        print(f"{name} hazır")


if __name__ == "__main__":
    main()
