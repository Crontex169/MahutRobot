#!/usr/bin/env python3
"""
Builds a parallel Turkish/English visual question set for the backbone pretest.

Takes front-camera images from the MahutKol 9-object scene; questions and ground-truth answers
are derived automatically from the true scene state (active objects, positions).
The front camera faces the operator: image right = +y.

Usage (lerobot venv, Main_project installed with pip install -e .; from Paper/):
    python scripts/other/make_vqa_set.py --out data/other/vqa --scenes 10
Output: <out>/scene_XX.png + <out>/questions.jsonl (5 questions per scene, each in TR and EN)
"""

import argparse
import json
import os

import gymnasium as gym
import numpy as np
from PIL import Image

import mahut_kol.envs  # noqa: F401
import mahut_kol.robots  # noqa: F401

COLOR = {"red": ("kırmızı", "red"), "green": ("yeşil", "green"), "blue": ("mavi", "blue")}
SHAPE = {"cube": ("küp", "cube"), "cylinder": ("silindir", "cylinder"), "triangular_prism": ("prizma", "prism")}
NUM_TR = ["sıfır", "bir", "iki", "üç", "dört", "beş"]
NUM_EN = ["zero", "one", "two", "three", "four", "five"]


def name(obj_id, lang):
    color, shape = obj_id.split("_", 1)
    i = 0 if lang == "tr" else 1
    return f"{COLOR[color][i]} {SHAPE[shape][i]}"


def questions(active, rng):
    """active: {id: (x, y, yaw)}. Returns [(type, tr, en, answer_tr, answer_en)]."""
    ids = list(active)
    every = [f"{c}_{s}" for c in COLOR for s in SHAPE]
    out = []
    # 1-2. Presence: one present and one absent object
    for obj, present in ((rng.choice(ids), True), (rng.choice([o for o in every if o not in ids]), False)):
        out.append(("exists",
                    f"Görüntüde {name(obj, 'tr')} var mı? Sadece evet veya hayır yaz.",
                    f"Is there a {name(obj, 'en')} in the image? Answer only yes or no.",
                    "evet" if present else "hayır", "yes" if present else "no"))
    # 3. Counting
    n = len(ids)
    out.append(("count", "Masada kaç nesne var? Sadece sayıyı yaz.",
                "How many objects are on the table? Answer only with a number.",
                f"{n}|{NUM_TR[n]}", f"{n}|{NUM_EN[n]}"))
    # 4. Shape: pick an object whose color is unique in the scene
    colors = [i.split("_", 1)[0] for i in ids]
    unique = [i for i in ids if colors.count(i.split("_", 1)[0]) == 1] or ids
    obj = rng.choice(unique)
    c, s = obj.split("_", 1)
    out.append(("shape", f"{COLOR[c][0].capitalize()} nesnenin şekli ne? Küp, silindir veya prizma diye cevap ver.",
                f"What is the shape of the {COLOR[c][1]} object? Answer cube, cylinder or prism.",
                SHAPE[s][0], SHAPE[s][1]))
    # 5. Left/right (pair with a clear y gap)
    pairs = [(a, b) for a in ids for b in ids if a != b and abs(active[a][1] - active[b][1]) > 0.05]
    a, b = pairs[rng.randint(len(pairs))] if pairs else max(
        ((a, b) for a in ids for b in ids if a != b), key=lambda p: abs(active[p[0]][1] - active[p[1]][1]))
    right = active[a][1] > active[b][1]
    out.append(("left_right",
                f"{name(a, 'tr').capitalize()}, {name(b, 'tr')} nesnesinin solunda mı sağında mı? Sadece sol veya sağ yaz.",
                f"Is the {name(a, 'en')} to the left or to the right of the {name(b, 'en')}? Answer only left or right.",
                "sağ" if right else "sol", "right" if right else "left"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/other/vqa")
    ap.add_argument("--scenes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    env = gym.make("MahutKol-MultiShapeRelational-v1", obs_mode="rgb", control_mode="pd_joint_pos")
    with open(os.path.join(args.out, "questions.jsonl"), "w", encoding="utf-8") as f:
        for k in range(args.scenes):
            obs, _ = env.reset(seed=args.seed + k, options={"num_distractors": int(rng.randint(1, 4))})
            img = f"scene_{k:02d}.png"
            Image.fromarray(obs["sensor_data"]["front"]["rgb"][0].cpu().numpy()).save(os.path.join(args.out, img))
            for qtype, tr, en, a_tr, a_en in questions(env.unwrapped.get_active_object_poses(), rng):
                f.write(json.dumps({"img": img, "type": qtype, "tr": tr, "en": en, "answer_tr": a_tr, "answer_en": a_en},
                                   ensure_ascii=False) + "\n")
    env.close()
    print(f"{args.scenes} scenes, {args.scenes * 5} questions -> {args.out}")


if __name__ == "__main__":
    main()
