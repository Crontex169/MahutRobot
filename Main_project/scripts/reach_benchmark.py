"""Açı (eğim) bazlı radyal erişim benchmark'ı + kol tasarım varyantları.

Kol düzlemi taban ekseninden geçtiği için (joint1 y=-0.025, joint4 y=+0.025 birbirini götürür)
erişim yalnız yarıçapa (r) bağlı; x ekseni boyunca r taranır.
Bir (r, eğim) "görev için kullanılabilir" sayılır ise aynı eğimde hepsi çözülür:
  alma (z 0.017, roll 0 ve 90°, parmak masaya girmez), ön-kavrama (0.055 geri + 0.02 yukarı),
  TOP bırakma (0.046), taşıma (0.085), geri çekilme (0.091).
"""
import copy
from multiprocessing import Pool

import numpy as np

from mahut_kol.robots.kinematics import (
    DEFAULT_IK_SEEDS,
    GRASP_DEPTH,
    TABLE_CLEARANCE,
    finger_min_z,
    get_kinematics,
    solve_grasp_ik,
)

TILTS = list(range(0, 91, 10))  # derece
R_STEP = 0.01
RS = np.round(np.arange(0.04, 0.505, R_STEP), 3)  # taranan yarıçaplar (m)
SEEDS = DEFAULT_IK_SEEDS[::8]
Z_PICK, Z_TOP, Z_CARRY, Z_UP = 0.017, 0.046, 0.085, 0.091
PICK_RAISE = np.arange(0.0, 0.0101, 0.002)  # scripted PICK_RAISE_MAX gibi
# Bir (r, eğim) hücresinde ayrı ayrı denetlenen noktalar; sonuç dizilerinin satır sırası
PICK, PREGRASP, TOP, CARRY, UP = range(5)


def make_K(up=0.0, fore=0.0, base=0.0, wrist=0.0, lim=90.0):
    """Tasarım varyantının kinematiği: üst kol/önkol/taban/bilek uzatması (m), eklem sınırı (±derece)."""
    K = copy.deepcopy(get_kinematics())
    origins = {joint.name: joint.origin_p for joint in K.chain}
    upper_arm, forearm, wrist_offset = origins["joint2"], origins["joint3"], origins["joint4"]
    upper_arm *= (np.linalg.norm(upper_arm) + up) / np.linalg.norm(upper_arm)
    forearm *= (np.linalg.norm(forearm) + fore) / np.linalg.norm(forearm)
    if wrist:  # bilek kayışı (link3 -> link4), x-z bileşeni ölçeklenir
        length = np.linalg.norm(wrist_offset[[0, 2]])
        wrist_offset[[0, 2]] *= (length + wrist) / length
    K.base_pos = K.base_pos + [0, 0, base]
    limit = np.radians(lim)
    K.q_min[1:4], K.q_max[1:4] = -limit, limit
    return K


def solve_pick(K, r, tilt, q_init):
    """Parmakları masaya sokmayan ilk alma çözümü: (q, kavrama noktası) ya da (None, son nokta)."""
    for dz in PICK_RAISE:
        grasp_point = np.array([r, 0.0, Z_PICK + dz])
        q, ok = solve_grasp_ik(grasp_point, tilt, q_init=q_init, K=K, seeds=SEEDS)
        if not ok and finger_min_z(K, q) > TABLE_CLEARANCE:
            break  # IK erişemiyor (parmaklar masada değil): yükseltmek çözmez
        if ok and all(finger_min_z(K, np.r_[q[:4], roll]) > TABLE_CLEARANCE for roll in (np.pi / 4, np.pi / 2)):
            return q, grasp_point
    return None, grasp_point


def ok_at(K, r, tilt_deg, q_init):
    """Her tür nokta için ayrı sonuç (5 bool) ve sonraki hücre için başlangıç q'su."""
    tilt = np.radians(tilt_deg)
    reachable = np.zeros(5, bool)
    q_pick, grasp_point = solve_pick(K, r, tilt, q_init)
    if q_pick is not None:
        reachable[PICK] = True
        approach = K.approach_of(K.fk(q_pick)[1])
        pregrasp_point = grasp_point - 0.055 * approach + [0, 0, 0.02]
        reachable[PREGRASP] = solve_grasp_ik(pregrasp_point, tilt, q_init=q_pick, K=K, seeds=SEEDS)[1]
        q_init = q_pick
    for kind, z in ((TOP, Z_TOP), (CARRY, Z_CARRY), (UP, Z_UP)):
        reachable[kind] = solve_grasp_ik(np.array([r, 0, z]), tilt, q_init=q_init, K=K, seeds=SEEDS)[1]
    return reachable, q_init


def candidates(K, n=3_000_000):
    """FK örneklemesi: (eğim, r) hücresine bir çözüm düşüyor mu (±1 hücre genişletilmiş)."""
    rng = np.random.default_rng(0)
    hit = {tilt: np.zeros(len(RS), bool) for tilt in TILTS}
    z_low, z_high = Z_PICK - 0.006, Z_UP + 0.006
    chunk = 500_000
    for _ in range(n // chunk):
        q = rng.uniform(K.q_min, K.q_max, size=(chunk, 5))
        q[:, 4] = 0
        tcp, approach = K.fk_batch(q)
        points = tcp + GRASP_DEPTH * approach
        tilts = np.degrees(np.arccos(np.clip(-approach[:, 2], -1, 1)))
        r_index = np.round((np.hypot(points[:, 0], points[:, 1]) - RS[0]) / R_STEP).astype(int)
        in_range = ((r_index >= 0) & (r_index < len(RS)) & (points[:, 0] > 0)
                    & (points[:, 2] > z_low) & (points[:, 2] < z_high))
        for tilt in TILTS:
            hit[tilt][r_index[in_range & (np.abs(tilts - tilt) < 5)]] = True
    return {tilt: hit[tilt] | np.roll(hit[tilt], 1) | np.roll(hit[tilt], -1) for tilt in TILTS}


def bench(variant):
    """Döner: (varyant adı, {eğim: (5 nokta türü × yarıçap) erişim tablosu})."""
    name, dimensions = variant
    K = make_K(**dimensions)
    candidate_cells = candidates(K)
    results = {}
    for tilt in TILTS:
        q, reachable = None, np.zeros((5, len(RS)), bool)
        for i, r in enumerate(RS):
            if candidate_cells[tilt][i]:
                reachable[:, i], q = ok_at(K, r, tilt, q)
        results[tilt] = reachable
    return name, results


def band(row):
    """Erişilen yarıçap aralıkları, ör. "0.08-0.21 0.25-0.27"."""
    reached = np.where(row)[0]
    if len(reached) == 0:
        return "-"
    runs = np.split(reached, np.where(np.diff(reached) != 1)[0] + 1)
    return " ".join(f"{RS[run[0]]:.2f}-{RS[run[-1]]:.2f}" for run in runs)


def best_rect(cover_r):
    """x>=x0, y simetrik en büyük dikdörtgen; içindeki r'ler [x0, hypot(x1, yh)] aralığını sürekli kaplar.
    Döner: (alan m², (x0, x1, yh) | None)."""
    best = (0, None)
    for x0 in np.arange(0.06, 0.20, 0.02):
        for x1 in np.arange(x0 + 0.04, 0.50, 0.02):
            for half_width in np.arange(0.04, 0.40, 0.02):
                needed = (RS >= x0 - 1e-9) & (RS <= np.hypot(x1, half_width) + 1e-9)
                if cover_r[needed].all() and needed.any():
                    area = (x1 - x0) * 2 * half_width
                    if area > best[0]:
                        best = (area, (x0, x1, half_width))
    return best


def fmt(best):
    area, rect = best
    return f"x {rect[0]:.2f}-{rect[1]:.2f}, y ±{rect[2]:.2f}, alan {area*1e4:.0f} cm²" if rect else "-"


VARIANTS = [
    ("mevcut", {}),
    ("üst kol +2 cm", dict(up=0.02)), ("üst kol +4 cm", dict(up=0.04)),
    ("önkol +2 cm", dict(fore=0.02)), ("önkol +4 cm", dict(fore=0.04)),
    ("ikisi +3 cm", dict(up=0.03, fore=0.03)),
    ("taban +4 cm", dict(base=0.04)), ("taban +8 cm", dict(base=0.08)), ("taban +12 cm", dict(base=0.12)),
    ("taban -4 cm (masaya gömülü)", dict(base=-0.04)),
    ("bilek -2 cm", dict(wrist=-0.02)), ("bilek -4 cm", dict(wrist=-0.04)),
    ("eklem ±120°", dict(lim=120)), ("eklem ±135°", dict(lim=135)),
    ("taban +8 + önkol +4", dict(base=0.08, fore=0.04)),
    ("taban +8 + ±135°", dict(base=0.08, lim=135)),
]


def print_variant(name, results):
    print(f"\n### {name}")
    for tilt in TILTS:
        print(f"  eğim {tilt:2d}°: alma r {band(results[tilt][PICK]):<22} "
              f"hepsi aynı eğimde r {band(results[tilt].all(0))}")
    for low, high in ((0, 30), (0, 90)):
        tilts = [t for t in TILTS if low <= t <= high]
        *single_rect, single_tilt = max((best_rect(results[t].all(0)) + (t,) for t in tilts), key=lambda b: b[0])
        # Eğim serbest: her nokta türü kendi uygun eğimiyle çözülebilir
        any_tilt = np.all([np.any([results[t][kind] for t in tilts], 0) for kind in range(5)], 0)
        print(f"  [{low}-{high}°] tek eğim: {fmt(single_rect)} @ {single_tilt}° | "
              f"eğim serbest (r {band(any_tilt)}): {fmt(best_rect(any_tilt))}", flush=True)


def main():
    with Pool(min(16, len(VARIANTS))) as pool:
        for name, results in pool.imap(bench, VARIANTS):
            print_variant(name, results)


if __name__ == "__main__":
    main()
