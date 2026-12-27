#!/usr/bin/env python3
"""
MahutKol erişilebilir masa çalışma alanını FK/IK ile ÖRNEKLEYEREK hesaplar.

Yöntem:
1. Kaba tarama (FK): eklem uzayından rastgele N konfigürasyon -> kavrama noktası
   G = TCP + D * yaklaşma_yönü. (x, y) hücreleri, kavrama eğimi (yaklaşma yönünün
   düşeyle açısı) bandına göre işaretlenir.
2. İnce doğrulama (IK): her (x, y) hücresi ve her eğim için üç yüksekliğin üçü de
   IK ile çözülebiliyor mu?
     - kavrama: G_z = GZ (nesne merkezinin biraz üstü)
     - TOP bırakma: referansın üstüne yerleştirme
     - taşıma: diğer nesnelerin üstünden geçiş
   Ayrıca IK çözümünde parmakların masaya girmediği (en alçak parmak noktası > 0) kontrol edilir.
3. Aday dikdörtgenin her hücresinin en az bir eğimle erişilebilir olduğu doğrulanır.
4. Değilse kolun kendi erişim alanındaki en büyük uygun dikdörtgen önerilir.

Kullanım:
    python3 scripts/arm/compute_workspace.py                 # varsayılan aday dikdörtgeni doğrula
    python3 scripts/arm/compute_workspace.py --fk-samples 2000000 --step 0.01
    python3 scripts/arm/compute_workspace.py --suggest       # yalnız öneri
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

import gymnasium as gym
import numpy as np

from mahut_kol.envs.multi_shape_task import (
    DEFAULT_OBJECT_HEIGHT,
    ENV_ID,
    TABLETOP_HALF_HEIGHT,
    WORKSPACE_X_MAX,
    WORKSPACE_X_MIN,
    WORKSPACE_Y_MAX,
    WORKSPACE_Y_MIN,
)
from mahut_kol.envs.scripted_policy import GRASP_DZ, MultiShapeScriptedPolicy
from mahut_kol.robots.kinematics import GRASP_TILTS_DEG, finger_min_z, get_kinematics, solve_grasp_ik

GZ = TABLETOP_HALF_HEIGHT + GRASP_DZ  # nesne merkezinin biraz üstü
HEIGHTS = (GZ, GZ + DEFAULT_OBJECT_HEIGHT + 0.003, GZ + 2 * DEFAULT_OBJECT_HEIGHT + 0.005)  # kavrama, TOP, taşıma


def fk_scan(n: int, tilts, step: float, xs, ys):
    """{eğim: (x, y) tablosu}: rastgele duruşlar hücreye üç yükseklikte de düştü mü."""
    K = get_kinematics()
    rng = np.random.default_rng(0)
    chunk = 500_000
    hit = {t: np.zeros((len(HEIGHTS), len(xs), len(ys)), bool) for t in tilts}
    for start in range(0, n, chunk):
        q = rng.uniform(K.q_min, K.q_max, size=(min(chunk, n - start), len(K.q_min)))
        q[:, -1] = 0.0
        tcp, approach = K.fk_batch(q)
        points = tcp + K.grasp_depth * approach
        point_tilts = np.degrees(np.arccos(np.clip(-approach[:, 2], -1, 1)))
        for t in tilts:
            has_tilt = np.abs(point_tilts - t) < 3.0
            for level, height in enumerate(HEIGHTS):
                selected = has_tilt & (np.abs(points[:, 2] - height) < 0.005)
                ix = np.round((points[selected, 0] - xs[0]) / step).astype(int)
                iy = np.round((points[selected, 1] - ys[0]) / step).astype(int)
                inside = (ix >= 0) & (ix < len(xs)) & (iy >= 0) & (iy < len(ys))
                hit[t][level, ix[inside], iy[inside]] = True
    return {t: hit[t].all(axis=0) for t in tilts}


def solve_all_heights(x, y, tilt, q_init):
    """(üç yüksekliğin hepsi çözüldü mü, kavrama yüksekliğinin çözümü; o da yoksa q_init)"""
    q, q_grasp = q_init, q_init
    for level, height in enumerate(HEIGHTS):
        q, ok = solve_grasp_ik(np.array([x, y, height]), tilt, q_init=q)
        if not ok:
            return False, q_grasp
        if level == 0:
            q_grasp = q
    return True, q_grasp


def ik_grid(tilts, xs, ys):
    """Her hücre için üç yükseklikte IK; komşu hücrenin çözümüyle ısıtılmış başlangıç."""
    grids = {t: np.zeros((len(xs), len(ys)), bool) for t in tilts}
    for t in tilts:
        for i, x in enumerate(xs):
            warm_start = None
            for j, y in enumerate(ys):
                grids[t][i, j], warm_start = solve_all_heights(x, y, np.radians(t), warm_start)
        print(f"   eğim {t}° tamam", flush=True)
    return grids


def spawn_check(n: int) -> float:
    """Ortamın spawn ettiği n sahnede scripted planın (alma + taşıma + bırakma IK'sı) kurulma oranı."""
    env = gym.make(ENV_ID, obs_mode="state_dict", control_mode="pd_joint_pos")
    outcomes = Counter()
    for seed in range(n):
        env.reset(seed=seed)
        task = env.unwrapped
        policy = MultiShapeScriptedPolicy(task)
        policy.reset(task.agent.robot.get_qpos()[0].numpy())
        outcomes[policy.plan_error or "ok"] += 1
    env.close()
    rate = outcomes["ok"] / n
    print(f"4) Spawn erişilebilirliği: {outcomes['ok']}/{n} = {rate:.1%}  (hatalar: {dict(outcomes)})")
    return rate


def print_grid(title, grid, xs, ys):
    print(f"{title} (erişilebilir hücre: {int(grid.sum())})", flush=True)
    print("       y:" + "".join(f"{y * 100:5.0f}" for y in ys))
    for i, x in enumerate(xs):
        print(f"x={x:5.2f}  " + "".join("    #" if reachable else "    ." for reachable in grid[i]))


def in_range(values, low, high, margin=0.0):
    return (values >= low - margin - 1e-9) & (values <= high + margin + 1e-9)


def check_rect(rect, tilts, xs, ys) -> bool:
    """Dikdörtgenin her hücresi en az bir eğimle erişilebilir mi (4 cm çevresiyle birlikte çizer)."""
    x_min, x_max, y_min, y_max = rect
    xs = xs[in_range(xs, x_min, x_max, margin=0.04)]
    ys = ys[in_range(ys, y_min, y_max, margin=0.04)]
    grids = ik_grid(tilts, xs, ys)
    for t in tilts:
        print_grid(f"   IK eğim {t}°", grids[t], xs, ys)
    any_tilt = np.any(list(grids.values()), axis=0)
    print_grid("   IK birleşim (herhangi bir eğim)", any_tilt, xs, ys)

    cells = any_tilt[np.ix_(in_range(xs, x_min, x_max), in_range(ys, y_min, y_max))]
    print(f"3) Aday dikdörtgen x[{x_min}, {x_max}] y[{y_min}, {y_max}]: "
          f"{int(cells.sum())}/{cells.size} hücre erişilebilir")
    return bool(cells.all())


def largest_rect(reachable, xs, ys):
    """Bütün hücreleri erişilebilir en büyük dikdörtgen (x_min, x_max, y_min, y_max); eşitlikte ortaya yakın olan."""
    best = None
    for i in range(len(xs)):
        for k in range(i + 1, len(xs)):
            columns = reachable[i : k + 1].all(axis=0)
            for j in range(len(ys)):
                end = j
                while end < len(ys) and columns[end]:
                    end += 1
                if end - j < 2:
                    continue
                area = (xs[k] - xs[i]) * (ys[end - 1] - ys[j])
                score = (round(area, 6), -abs(ys[j] + ys[end - 1]))
                if best is None or score > best[0]:
                    best = score, (xs[i], xs[k], ys[j], ys[end - 1])
    return best and best[1]


def suggest(tilts, step=0.04) -> None:
    """Kolun masada kavrayıp taşıyabildiği en büyük dikdörtgeni, yoksa nedenini yazar."""
    K = get_kinematics()
    q = np.random.default_rng(0).uniform(K.q_min, K.q_max, size=(200_000, len(K.q_min)))
    q[:, -1] = 0.0
    tcp, approach = K.fk_batch(q)
    points = tcp + K.grasp_depth * approach
    reach = np.linalg.norm(points[points[:, 2] < HEIGHTS[-1], :2], axis=1).max()
    xs = np.arange(0.06, reach + step, step)
    ys = np.arange(-np.ceil(reach / step), np.ceil(reach / step) + 1) * step
    reachable = np.array([[np.hypot(x, y) < reach and any(solve_all_heights(x, y, np.radians(t), None)[0] for t in tilts)
                           for y in ys] for x in xs])
    rect = largest_rect(reachable, xs, ys)
    if rect:
        print("Bu kolun erişebildiği en büyük dikdörtgen (içinden seçin; kameralar da görmeli):")
        for name, value in zip(("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"), rect):
            print(f"   WORKSPACE_{name} = {value + 0.0:.2f}")
        return
    print("Bu kol masada nesneyi hiçbir dikdörtgende kavrayıp taşıyamıyor.")
    # Parmak ucunun kavrama noktasına göre yüksekliği yalnızca eğime bağlıdır: her eğim için bir duruş yeter
    point_tilts = np.degrees(np.arccos(np.clip(-approach[:, 2], -1, 1)))
    nearest = [int(np.abs(point_tilts - t).argmin()) for t in tilts]
    below = min(points[n, 2] - finger_min_z(K, q[n]) for n in nearest)
    if below > GZ:
        print(f"   Neden: parmak uçları kavrama noktasının en az {below * 1000:.0f} mm altında, o nokta ise masadan "
              f"yalnızca {GZ * 1000:.0f} mm yukarıda. grasp_depth_m büyümeli ya da parmaklar kısalmalı.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fk-samples", type=int, default=1_000_000)
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--rect", type=float, nargs=4, default=None, metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    ap.add_argument("--skip-ik", action="store_true")
    ap.add_argument("--spawn-check", type=int, default=0, metavar="N",
                    help="Yalnızca ortamın spawn ettiği N sahnede scripted plan kurulma oranını ölç (hedef >= %%98)")
    ap.add_argument("--tilts", type=float, nargs="+", default=None, help="Kavrama eğimleri (derece)")
    ap.add_argument("--suggest", action="store_true", help="denetleme; yalnız bu kola uyan dikdörtgeni öner")
    args = ap.parse_args()

    if args.spawn_check:
        sys.exit(0 if spawn_check(args.spawn_check) >= 0.98 else 1)

    rect = args.rect or (WORKSPACE_X_MIN, WORKSPACE_X_MAX, WORKSPACE_Y_MIN, WORKSPACE_Y_MAX)
    xs = np.round(np.arange(0.06, 0.40 + 1e-9, args.step), 4)
    ys = np.round(np.arange(-0.30, 0.30 + 1e-9, args.step), 4)
    tilts = tuple(args.tilts) if args.tilts else GRASP_TILTS_DEG
    if args.suggest:
        suggest(tilts)
        return

    depth = get_kinematics().grasp_depth
    print(f"1) FK taraması: {args.fk_samples} rastgele konfigürasyon, kavrama derinliği D={depth} m")
    fk_grids = fk_scan(args.fk_samples, tilts, args.step, xs, ys)
    for t in tilts:
        print_grid(f"   FK eğim {t}°", fk_grids[t], xs, ys)

    if args.skip_ik:
        return
    print("2) IK doğrulaması (üç yükseklik + parmak-masa açıklığı), aday dikdörtgen ± 4 cm")
    if not check_rect(rect, tilts, xs, ys):
        print("   ❌ erişilemeyen hücreler var")
        suggest(tilts)
        sys.exit(1)
    print("   ✅ dikdörtgenin tamamı erişilebilir")


if __name__ == "__main__":
    main()
