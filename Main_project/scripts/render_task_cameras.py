#!/usr/bin/env python3
"""
MultiShapeRelationalTask kameralarını render eder ve yön tanımlarını görsel olarak doğrular.

Front (sabit) kamera görüntüsüne referans nesnenin 5 yön hedefi (FRONT/BACK/LEFT/RIGHT/TOP)
kamera iç/dış parametreleriyle izdüşürülüp etiketlenir; yanına bilek kamerası eklenir.
Beklenen: RIGHT etiketi referansın görüntüde SAĞINDA, FRONT robota doğru (görüntüde yukarı).
Ek (G5): çalışma alanı köşeleri ve kol TCP'si front görüntüsünün içinde mi; scripted politika
kavrama anına kadar oynatılıp bilek kamerasında manipüle nesne görünüyor mu (nesne maskesi).

Kullanım:
    python3 scripts/render_task_cameras.py --out docs/yeni_kol/kameralar.png
"""

import argparse
import os
import sys

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw

from mahut_kol.envs.multi_shape_task import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    ENV_ID,
    TABLETOP_HALF_HEIGHT,
    WORKSPACE_X_MAX,
    WORKSPACE_X_MIN,
    WORKSPACE_Y_MAX,
    WORKSPACE_Y_MIN,
)
from mahut_kol.envs.scripted_policy import MultiShapeScriptedPolicy


MIN_GRASPED_OBJECT_AREA = 0.01  # kavrama anında nesne bilek görüntüsünün en az bu oranını kaplamalı
WHITE, YELLOW, CYAN = (255, 255, 255), (255, 255, 0), (0, 255, 255)


def project(K, E, point):
    """Dünya noktası -> piksel (u, v)."""
    in_camera = E[:3, :3] @ point + E[:3, 3]
    uv = K @ in_camera
    return uv[:2] / uv[2]


def is_in_image(uv) -> bool:
    return 0 <= uv[0] < CAMERA_WIDTH and 0 <= uv[1] < CAMERA_HEIGHT


def camera_image(obs, camera, scale):
    size = (CAMERA_WIDTH * scale, CAMERA_HEIGHT * scale)
    return Image.fromarray(obs["sensor_data"][camera]["rgb"][0].numpy()).resize(size, Image.LANCZOS)


def add_label(image, text) -> None:
    ImageDraw.Draw(image).text((8, 8), text, fill=WHITE)


def draw_directions(draw, to_pixel, reference, targets, scale) -> None:
    x, y = to_pixel(reference) * scale
    draw.ellipse([x - 5, y - 5, x + 5, y + 5], outline=WHITE, width=2)
    draw.text((x + 6, y - 6), "REF", fill=WHITE)
    for relation, target in targets.items():
        x, y = to_pixel(target) * scale
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=YELLOW)
        draw.text((x + 6, y + 2), relation, fill=YELLOW)


def play_until_grasped(env, obs):
    """Scripted politikayı "close" fazının sonuna kadar oynatır.
    Döner: (son gözlem, nesnenin bilek görüntüsündeki oranı | None, plan hatası | None)."""
    task = env.unwrapped
    policy = MultiShapeScriptedPolicy(task)
    policy.reset(task.agent.robot.get_qpos()[0].numpy())
    if policy.plan_error is not None:
        return obs, None, policy.plan_error
    for _ in range(policy.phase_end("close")):
        obs, *_ = env.step(torch.as_tensor(policy.act(task.agent.robot.get_qpos()[0].numpy())))
    segmentation = obs["sensor_data"]["wrist"]["segmentation"][0, ..., 0].numpy()
    object_area = float((segmentation == task.get_manipulated_object().per_scene_id[0].item()).mean())
    return obs, object_area, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/yeni_kol/kameralar.png")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--scale", type=int, default=3)
    args = ap.parse_args()

    env = gym.make(
        ENV_ID,
        obs_mode="rgb+segmentation",
        control_mode="pd_joint_pos",
        render_backend="cpu",
        render_mode="rgb_array",
    )
    obs, _ = env.reset(
        seed=args.seed,
        options=dict(manipulated_object="blue_cube", reference_object="red_cylinder", relation="RIGHT"),
    )
    task = env.unwrapped
    intrinsic = obs["sensor_param"]["front"]["intrinsic_cv"][0].numpy()
    extrinsic = obs["sensor_param"]["front"]["extrinsic_cv"][0].numpy()

    def to_pixel(point):
        return project(intrinsic, extrinsic, point)

    targets = {rel: pos[0].numpy() for rel, pos in task.get_all_relational_target_positions().items()}
    # Çalışma alanı köşeleri: masa yüzeyi ve nesne üstü
    corners = [np.array((x, y, z)) for x in (WORKSPACE_X_MIN, WORKSPACE_X_MAX)
               for y in (WORKSPACE_Y_MIN, WORKSPACE_Y_MAX) for z in (0.0, 2 * TABLETOP_HALF_HEIGHT)]
    right_ok = to_pixel(targets["RIGHT"])[0] > to_pixel(targets["LEFT"])[0]
    front_ok = to_pixel(targets["FRONT"])[1] < to_pixel(targets["BACK"])[1]
    workspace_visible = all(is_in_image(to_pixel(corner)) for corner in corners)
    tcp_visible = is_in_image(to_pixel(task.agent.tcp.pose.p[0].numpy()))

    front, wrist = camera_image(obs, "front", args.scale), camera_image(obs, "wrist", args.scale)
    draw = ImageDraw.Draw(front)
    draw_directions(draw, to_pixel, task.get_reference_object().pose.p[0].numpy(), targets, args.scale)
    for corner in corners:
        x, y = to_pixel(corner) * args.scale
        draw.rectangle([x - 3, y - 3, x + 3, y + 3], outline=CYAN)
    add_label(front, "front (sabit kamera)")
    add_label(wrist, "wrist (bilek kamerasi)")

    obs, object_area, plan_error = play_until_grasped(env, obs)
    front_grasp, wrist_grasp = camera_image(obs, "front", args.scale), camera_image(obs, "wrist", args.scale)
    add_label(front_grasp, "front - kavrama ani")
    add_label(wrist_grasp, "wrist - kavrama ani")

    width, height = front.size
    canvas = Image.new("RGB", (2 * width, 2 * height))
    canvas.paste(front, (0, 0))
    canvas.paste(wrist, (width, 0))
    canvas.paste(front_grasp, (0, height))
    canvas.paste(wrist_grasp, (width, height))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    canvas.save(args.out)
    base, ext = os.path.splitext(args.out)
    Image.fromarray(env.render()[0].numpy()).save(base + "_genel" + ext)

    # Plan kurulamadıysa kavrama görüntüsü denetlenemez, sonucu etkilemez
    grasp_ok = object_area is None or object_area > MIN_GRASPED_OBJECT_AREA
    ok = right_ok and front_ok and workspace_visible and tcp_visible and grasp_ok
    print(f"Kaydedildi: {args.out}, {base}_genel{ext}")
    print(f"RIGHT görüntüde LEFT'in sağında: {right_ok}; FRONT görüntüde BACK'in üstünde (robota doğru): {front_ok}")
    print(f"Çalışma alanı köşeleri front görüntüsünde: {workspace_visible}; TCP front görüntüsünde: {tcp_visible}")
    print(f"Kavrama anında manipüle nesne bilek görüntüsünün oranı: "
          f"{'plan yok: ' + str(plan_error) if object_area is None else f'{object_area:.1%}'}")
    print("SONUÇ:", "GEÇTİ" if ok else "KALDI")
    env.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
