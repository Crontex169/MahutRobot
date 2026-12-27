"""
URDF doğrulama (G1 kapısı): SAPIEN'e yükler, link kütle/atalet ve çarpışma şekillerini,
eklem limitlerini yazdırır; verilen duruşta (varsayılan: ROBOT_REST_QPOS ve q = 0) bitişik
olmayan link'ler arasında kendi kendine çarpışma arar. Sorun varsa çıkış kodu 1.

Kullanım: python3 scripts/arm/check_urdf.py [--urdf yol.urdf] [--qpos q0 .. q6]
"""

import argparse
import os
import sys

import numpy as np
import sapien

from mahut_kol.robots.kinematics import DEFAULT_URDF, TCP_LINK

MIN_PENETRATION = 1e-4  # bundan sığ temaslar çarpışma sayılmaz (m)


def self_collisions(robot, scene, qpos):
    """Bitişik olmayan link çiftleri arasındaki penetrasyonlar [(a, b, derinlik_m)]."""
    robot.set_qpos(np.asarray(qpos, dtype=np.float32))
    for link in robot.get_links():
        for shape in link.get_collision_shapes():
            shape.set_collision_groups([1, 1, 0, 0])  # robot içi çarpışmayı aç
    scene.step()
    parent = {j.get_child_link().name: j.get_parent_link().name for j in robot.get_joints() if j.get_parent_link()}
    collisions = []
    for contact in scene.get_contacts():
        a, b = contact.bodies[0].entity.name, contact.bodies[1].entity.name
        if parent.get(a) == b or parent.get(b) == a:
            continue
        depth = min((p.separation for p in contact.points), default=0.0)
        if depth < -MIN_PENETRATION:
            collisions.append((a, b, depth))
    return collisions


def check_links(robot) -> bool:
    """Linkleri yazdırır; hepsinin kütlesi, ataleti ve çarpışma şekli var mı?"""
    ok = True
    print(f"Linkler ({len(robot.get_links())}):  kütle kg | atalet (asal) kg·m² | çarpışma şekli")
    total_mass = 0.0
    for link in robot.get_links():
        n_shapes = len(link.get_collision_shapes())
        total_mass += link.mass
        print(f"  {link.name:<20} {link.mass:7.4f} | {np.array2string(np.asarray(link.inertia), precision=7)} | {n_shapes}")
        if link.name != TCP_LINK and (n_shapes == 0 or link.mass <= 0 or min(link.inertia) <= 0):
            print("    ! çarpışma şekli/kütle/atalet eksik")
            ok = False
    print(f"  toplam {total_mass:.3f} kg")
    return ok


def main():
    ap = argparse.ArgumentParser(description="URDF Doğrulama Aracı")
    ap.add_argument("--urdf", default=DEFAULT_URDF)
    ap.add_argument("--qpos", type=float, nargs="*", help="Kontrol edilecek duruş (kol eklemleri + 2 parmak)")
    args = ap.parse_args()

    scene = sapien.Scene()
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    robot = loader.load(os.path.abspath(args.urdf))
    ok = check_links(robot)

    print(f"\nAktif eklemler ({len(robot.get_active_joints())}):")
    for joint in robot.get_active_joints():
        low, high = joint.get_limits()[0]
        print(f"  {joint.name:<14} {joint.type:<10} [{low:.4f}, {high:.4f}]")

    if args.qpos:
        poses = [args.qpos]
    else:
        from mahut_kol.envs.multi_shape_task import ROBOT_REST_QPOS

        poses = [ROBOT_REST_QPOS, [0.0] * len(robot.get_active_joints())]
    for qpos in poses:
        collisions = self_collisions(robot, scene, qpos)
        print(f"\nKendi kendine çarpışma @ {np.round(qpos, 3).tolist()}: {'yok' if not collisions else ''}")
        for a, b, depth in collisions:
            print(f"  {a} <-> {b}: {depth * 1000:.1f} mm")
        ok = ok and not collisions

    print("\nSONUÇ:", "GEÇTİ" if ok else "KALDI")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
