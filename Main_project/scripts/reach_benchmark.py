"""Açı (eğim) bazlı radyal erişim benchmark'ı + kol tasarım varyantları.

Kol düzlemi taban ekseninden geçtiği için (joint1 y=-0.025, joint4 y=+0.025 birbirini götürür)
erişim yalnız yarıçapa (r) bağlı; x ekseni boyunca r taranır.
Bir (r, eğim) "görev için kullanılabilir" sayılır ise aynı eğimde hepsi çözülür:
  alma (z 0.017, roll 0 ve 90°, parmak masaya girmez), ön-kavrama (0.055 geri + 0.02 yukarı),
  TOP bırakma (0.046), taşıma (0.085), geri çekilme (0.091).
"""
import copy
import sys
from multiprocessing import Pool

import numpy as np

from mahut_kol.robots.kinematics import DEFAULT_IK_SEEDS, finger_min_z, get_kinematics, solve_grasp_ik, TABLE_CLEARANCE

TILTS = list(range(0, 91, 10))
RS = np.round(np.arange(0.04, 0.505, 0.01), 3)
SEEDS = DEFAULT_IK_SEEDS[::8]
Z_PICK, Z_TOP, Z_CARRY, Z_UP = 0.017, 0.046, 0.085, 0.091


def make_K(up=0.0, fore=0.0, base=0.0, wrist=0.0, lim=90.0):
    K = copy.deepcopy(get_kinematics())
    ch = {j.name: j for j in K.chain}
    j2, j3, j4 = ch["joint2"].origin_p, ch["joint3"].origin_p, ch["joint4"].origin_p
    j2 *= (np.linalg.norm(j2) + up) / np.linalg.norm(j2)
    j3 *= (np.linalg.norm(j3) + fore) / np.linalg.norm(j3)
    if wrist:  # bilek kayışı (link3 -> link4), x-z bileşeni ölçeklenir
        n = np.linalg.norm(j4[[0, 2]])
        j4[[0, 2]] *= (n + wrist) / n
    K.base_pos = K.base_pos + [0, 0, base]
    L = np.radians(lim)
    K.q_min[1:4], K.q_max[1:4] = -L, L
    return K


KINDS = ("alma", "ön-kavrama", "TOP", "taşıma", "geri")
PICK_RAISE = np.arange(0.0, 0.0101, 0.002)  # scripted PICK_RAISE_MAX gibi


def ok_at(K, r, t, q):
    """Her tür nokta için ayrı sonuç (5 bool) ve sıcak başlangıç q'su."""
    tr = np.radians(t)
    res = np.zeros(5, bool)
    qp = None
    for dz in PICK_RAISE:
        G = np.array([r, 0.0, Z_PICK + dz])
        qq, ok = solve_grasp_ik(G, tr, q_init=q, K=K, seeds=SEEDS)
        if not ok and finger_min_z(K, qq) > TABLE_CLEARANCE:
            break  # IK erişemiyor (parmaklar masada değil): yükseltmek çözmez
        if ok and all(finger_min_z(K, np.r_[qq[:4], rl]) > TABLE_CLEARANCE for rl in (np.pi / 4, np.pi / 2)):
            qp = qq
            break
    if qp is not None:
        res[0] = True
        a = K.approach_of(K.fk(qp)[1])
        res[1] = solve_grasp_ik(G - 0.055 * a + [0, 0, 0.02], tr, q_init=qp, K=K, seeds=SEEDS)[1]
        q = qp
    for i, z in ((2, Z_TOP), (3, Z_CARRY), (4, Z_UP)):
        res[i] = solve_grasp_ik(np.array([r, 0, z]), tr, q_init=q, K=K, seeds=SEEDS)[1]
    return res, (qp if qp is not None else q)


def candidates(K, n=3_000_000):
    """FK örneklemesi: (tür, eğim, r) hücresine bir çözüm düşüyor mu (±1 hücre genişletilmiş)."""
    from mahut_kol.robots.kinematics import GRASP_DEPTH
    rng = np.random.default_rng(0)
    hit = {t: np.zeros(len(RS), bool) for t in TILTS}
    zlo, zhi = Z_PICK - 0.006, Z_UP + 0.006
    for _ in range(n // 500_000):
        Q = rng.uniform(K.q_min, K.q_max, size=(500_000, 5)); Q[:, 4] = 0
        P, A = K.fk_batch(Q)
        G = P + GRASP_DEPTH * A
        tl = np.degrees(np.arccos(np.clip(-A[:, 2], -1, 1)))
        ir = np.round((np.hypot(G[:, 0], G[:, 1]) - RS[0]) / 0.01).astype(int)
        m0 = (ir >= 0) & (ir < len(RS)) & (G[:, 0] > 0) & (G[:, 2] > zlo) & (G[:, 2] < zhi)
        for t in TILTS:
            hit[t][ir[m0 & (np.abs(tl - t) < 5)]] = True
    return {t: hit[t] | np.roll(hit[t], 1) | np.roll(hit[t], -1) for t in TILTS}


def bench(args):
    name, kw = args
    K = make_K(**kw)
    cand = candidates(K)
    res = {}
    for t in TILTS:
        q, rows = None, np.zeros((5, len(RS)), bool)
        for i, r in enumerate(RS):
            if cand[t][i]:
                rows[:, i], q = ok_at(K, r, t, q)
        res[t] = rows
    return name, res


def band(row):
    idx = np.where(row)[0]
    if len(idx) == 0:
        return "-"
    # kesintili olabilir; parçaları yaz
    parts, s = [], idx[0]
    for a, b in zip(idx, idx[1:]):
        if b != a + 1:
            parts.append((s, a)); s = b
    parts.append((s, idx[-1]))
    return " ".join(f"{RS[a]:.2f}-{RS[b]:.2f}" for a, b in parts)


def best_rect(cover_r):
    """x>=x0, y simetrik en büyük dikdörtgen; içindeki r'ler [x0, hypot(x1, yh)] aralığını sürekli kaplar."""
    best = (0, None)
    for x0 in np.arange(0.06, 0.20, 0.02):
        for x1 in np.arange(x0 + 0.04, 0.50, 0.02):
            for yh in np.arange(0.04, 0.40, 0.02):
                m = (RS >= x0 - 1e-9) & (RS <= np.hypot(x1, yh) + 1e-9)
                if cover_r[m].all() and m.any():
                    a = (x1 - x0) * 2 * yh
                    if a > best[0]:
                        best = (a, (x0, x1, yh))
    return best


def fmt(b):
    a, rect = b
    return f"x {rect[0]:.2f}-{rect[1]:.2f}, y ±{rect[2]:.2f}, alan {a*1e4:.0f} cm²" if rect else "-"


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

if __name__ == "__main__":
    with Pool(min(16, len(VARIANTS))) as p:
      for name, res in p.imap(bench, VARIANTS):
        print(f"\n### {name}")
        for t in TILTS:
            print(f"  eğim {t:2d}°: alma r {band(res[t][0]):<22} hepsi aynı eğimde r {band(res[t].all(0))}")
        for lo, hi in ((0, 30), (0, 90)):
            ts = [t for t in TILTS if lo <= t <= hi]
            single = max((best_rect(res[t].all(0)) + (t,) for t in ts), key=lambda b: b[0])
            free = np.all([np.any([res[t][k] for t in ts], 0) for k in range(5)], 0)
            print(f"  [{lo}-{hi}°] tek eğim: {fmt(single[:2])} @ {single[2]}° | eğim serbest (r {band(free)}): {fmt(best_rect(free))}")
        sys.stdout.flush()
