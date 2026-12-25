#!/usr/bin/env python3
"""
Görev sahnesini ('MahutKol-MultiShapeRelational-v1') SAPIEN Viewer ile gösterir.

Kullanım:
    python3 scripts/view_multi_shape.py                   # her 3.5 saniyede yeni rastgele bölüm
    python3 scripts/view_multi_shape.py --show-all-9      # 9 nesnenin tamamı masada 3x3 dizili
    python3 scripts/view_multi_shape.py --save-snapshot   # ./multi_shape_view.png yazar ve çıkar (--show-all-9 ile de)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from mani_skill.utils.structs import Pose

import mahut_kol.envs  # noqa: F401  (ortam kaydı)
from mahut_kol.envs.multi_shape_task import ROBOT_REST_QPOS, TABLETOP_HALF_HEIGHT
from mahut_kol.envs.shape_objects import OBJECT_COLORS, OBJECT_SHAPES, enable_actor_collision
from mahut_kol.robots.mahut_robot import robot_state

ENV_ID = "MahutKol-MultiShapeRelational-v1"


def show_all_objects(env) -> None:
    """9 nesneyi masaya dizer: satırlar renk, sütunlar şekil."""
    for row, color in enumerate(OBJECT_COLORS):
        for col, shape in enumerate(OBJECT_SHAPES):
            actor = env.manipulation_objects[f"{color}_{shape}"]
            p = [0.13 + col * 0.048, -0.06 + row * 0.06, TABLETOP_HALF_HEIGHT]
            enable_actor_collision(actor)
            actor.set_pose(Pose.create_from_pq(p=torch.tensor([p], device=env.device)))
            print(f"  [+] {color}_{shape:17s} @ x={p[0]:.3f}, y={p[1]:.3f}, z={p[2]:.4f}")


def save_snapshot(show_all: bool) -> None:
    import cv2

    env = gym.make(ENV_ID, render_mode="rgb_array")
    env.reset()
    if show_all:
        show_all_objects(env.unwrapped)
    img = env.render()
    img = img.cpu().numpy() if isinstance(img, torch.Tensor) else img
    out = Path("multi_shape_view.png")
    cv2.imwrite(str(out), cv2.cvtColor(img[0] if img.ndim == 4 else img, cv2.COLOR_RGB2BGR))
    env.close()
    print(f"✅ Görüntü kaydedildi: {out}")


def watch(env, hold, seconds: float = float("inf")) -> bool:
    """Robotu dinlenme duruşunda tutup sahneyi gösterir; pencere kapatılırsa False döner."""
    end = time.time() + seconds
    while time.time() < end:
        if getattr(env.render(), "closed", False):
            return False
        env.step(hold)
        time.sleep(0.02)
    return True


def main():
    ap = argparse.ArgumentParser(description="MahutKol görev sahnesi görüntüleyici")
    ap.add_argument("--show-all-9", action="store_true", help="9 nesnenin tamamını masaya 3x3 dizer")
    ap.add_argument("--save-snapshot", action="store_true", help="./multi_shape_view.png olarak kaydeder ve çıkar")
    ap.add_argument("--episodes", type=int, default=10, help="gösterilecek bölüm sayısı (varsayılan: 10)")
    args = ap.parse_args()

    if args.save_snapshot:
        return save_snapshot(args.show_all_9)

    print("Fare: sol tık döndür, sağ tık/tekerlek yakınlaştır, orta tık kaydır. Çıkış: pencereyi kapat ya da Ctrl+C.")
    env = gym.make(ENV_ID, obs_mode="state", control_mode="pd_joint_pos", render_mode="human")
    u = env.unwrapped
    hold = torch.as_tensor(robot_state(np.asarray(ROBOT_REST_QPOS, np.float32)), device=u.device)
    try:
        if args.show_all_9:
            env.reset()
            show_all_objects(u)
            watch(env, hold)
            return
        for ep in range(1, args.episodes + 1):
            env.reset()
            x, y, z = u.get_relational_target_position().squeeze().tolist()
            print(f"\n[Bölüm {ep}/{args.episodes}] taşınacak: {u.manipulated_object_id} | "
                  f"referans: {u.reference_object_id} | çeldirici: {u.distractor_object_ids}\n"
                  f"  hedef: {u.current_relation} -> [{x:.3f}, {y:.3f}, {z:.3f}]")
            if not watch(env, hold, 3.5):
                return
    except KeyboardInterrupt:
        print("\nÇıkış yapılıyor...")
    finally:
        env.close()


if __name__ == "__main__":
    main()
