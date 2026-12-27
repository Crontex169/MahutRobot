#!/usr/bin/env python3
"""
Held-out komut listesini üretir (src/mahut_kol/commands/heldout_commands.json).
Var olan dosyanın üzerine yazmaz; yalnızca ilk kurulumda bir kez çalıştırılır.

    python3 scripts/task/make_heldout_split.py [--out yol] [--seed N]
"""

import argparse

from mahut_kol.commands.queue import (
    DEFAULT_HELDOUT_PATH,
    HELDOUT_SEED,
    coverage_tables,
    load_heldout_levels,
    write_heldout,
)
from mahut_kol.commands.schema import all_valid_commands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_HELDOUT_PATH))
    ap.add_argument("--seed", type=int, default=HELDOUT_SEED)
    args = ap.parse_args()
    path = write_heldout(args.out, args.seed)
    levels = load_heldout_levels(path)
    held = {c.key for commands in levels.values() for c in commands}
    train = [c for c in all_valid_commands() if c.key not in held]
    cm, cr = coverage_tables(train)
    print(f"✅ {len(held)} held-out komut yazıldı: {path}")
    print("   " + ", ".join(f"{level}: {len(commands)}" for level, commands in levels.items())
          + f"; eğitimde hiç taşınmayan nesne: {levels['H3'][0].manipulated_object}")
    print(f"   Eğitim komutları: {len(train)}; hücre başına en az komut: "
          f"manipüle×yön={min(cm.values())}, referans×yön={min(cr.values())}")


if __name__ == "__main__":
    main()
