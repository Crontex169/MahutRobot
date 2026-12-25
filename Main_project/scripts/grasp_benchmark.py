"""Fiziksel kavrama benchmark'ı: eğim × yarıçap × şekil; nesne masada, kıskaç kapanır, 6 cm kaldırılır.
Hücre: T = 3 şeklin hepsi tutuldu, sayı = tutulan şekil sayısı, i = IK yok (parmak masaya giriyor ya da erişim yok).
"""
from functools import lru_cache

import gymnasium as gym
import numpy as np
from check_robot_control import LIFT_HEIGHT, MIN_LIFTED, SHAPES, close_and_lift, place_object

from mahut_kol.envs.multi_shape_task import ENV_ID, TABLETOP_HALF_HEIGHT, arm_heading
from mahut_kol.envs.scripted_policy import GRASP_DZ
from mahut_kol.robots.kinematics import DEFAULT_IK_SEEDS, solve_grasp_ik

SEEDS = DEFAULT_IK_SEEDS[::8]
TILTS = range(0, 61, 10)  # derece
RS = np.round(np.arange(0.08, 0.321, 0.04), 2)  # taban eksenine uzaklık (m)


@lru_cache(None)
def plan(x, y, tilt_deg, roll):
    """(kavrama, kaldırma) eklem açıları; IK yoksa (None, None)."""
    tilt = np.radians(tilt_deg)
    grasp_point = np.array([x, y, TABLETOP_HALF_HEIGHT + GRASP_DZ])
    for dz in np.arange(0.0, 0.0101, 0.002):  # scripted gibi: parmak masaya değiyorsa kavrama noktasını yükselt
        q_grasp, grasp_ok = solve_grasp_ik(grasp_point + [0, 0, dz], tilt, roll=roll, seeds=SEEDS)
        if grasp_ok:
            grasp_point = grasp_point + [0, 0, dz]
            break
    q_lift, lift_ok = solve_grasp_ik(
        grasp_point + [0, 0, LIFT_HEIGHT], tilt, q_init=q_grasp, roll=roll, seeds=SEEDS)
    return (q_grasp, q_lift) if grasp_ok and lift_ok else (None, None)


def trial(env, shape, x, y, tilt_deg, roll):
    """Nesne tutulup kaldırıldı mı; IK yoksa None."""
    env.reset(seed=0, options=dict(manipulated_object=f"red_{shape}", reference_object="blue_cube",
                                   relation="FRONT", num_distractors=0))
    objects = env.unwrapped.manipulation_objects
    place_object(objects["blue_cube"], (-0.05, 0.35, TABLETOP_HALF_HEIGHT), 0.0)  # referans yoldan çekilir
    q_grasp, q_lift = plan(x, y, tilt_deg, roll)
    if q_grasp is None:
        return None
    obj = objects[f"red_{shape}"]
    place_object(obj, (x, y, TABLETOP_HALF_HEIGHT), arm_heading(x, y) + roll)
    lifted, held = close_and_lift(env, obj, q_grasp, q_lift)
    return lifted > MIN_LIFTED and held


def format_cell(results):
    if results[0] is None:
        return "i"
    return "T" if all(results) else str(sum(bool(held) for held in results))


def main():
    env = gym.make(ENV_ID, obs_mode="state_dict", control_mode="pd_joint_pos")
    for roll_name, roll in (("roll 0° (parmaklar yatay)", 0.0), ("roll 90° (parmaklar eğim düzleminde)", np.pi / 2)):
        print(f"\n## {roll_name}   (satır: eğim, sütun: r cm; T=3/3, sayı=tutulan şekil, i=IK/masa)")
        print("        " + "".join(f"{r * 100:5.0f}" for r in RS))
        for tilt in TILTS:
            cells = [format_cell([trial(env, shape, r, 0.0, tilt, roll) for shape in SHAPES]) for r in RS]
            print(f"  {tilt:2d}°   " + "".join(f"{c:>5}" for c in cells), flush=True)
    env.close()


if __name__ == "__main__":
    main()
