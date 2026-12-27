#!/usr/bin/env python3
"""
Yeni ya da değişmiş bir kolun bu depoyla çalışıp çalışmadığını tek komutla denetler.

Kol tanımını (URDF + JSON) ve dinlenme duruşunu okur, sonra var olan denetim betiklerini sırayla
çalıştırır. Kalan her denetim için bakılacak sabiti yazar; biri bile kalırsa çıkış kodu 1'dir.
Başka bir tasarımı bugünkünü ezmeden denemek için MAHUT_URDF ortam değişkeni URDF yolunu gösterir.

Kullanım: python scripts/arm/check_arm.py [--spawn-check 100]
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from mahut_kol.robots.kinematics import REST_TCP_POS, REST_TILT_DEG, finger_min_z, get_kinematics

SCRIPTS = Path(__file__).resolve().parents[1]
TASK = "envs/multi_shape_task.py"
MIN_REST_CLEARANCE = 0.02  # önerilen dinlenme duruşunda parmakların masadan en az yüksekliği (m)
CAMERA_IMAGE = Path(tempfile.gettempdir()) / "mahut_kameralar.png"  # belgedeki görseli ezmesin


def nearest_rest_pos(K):
    """REST_TCP_POS'a en yakın, kolun parmakları masaya sokmadan ulaştığı TCP yeri (2 cm aralıklı); yoksa None."""
    positions = [(x, 0.0, z) for x in np.arange(0.06, 0.5, 0.02) for z in np.arange(0.06, 0.4, 0.02)]
    for position in sorted(positions, key=lambda p: np.linalg.norm(np.subtract(p, REST_TCP_POS))):
        q, ok, _ = K.ik_multi_start(position, tilt=np.radians(REST_TILT_DEG))
        if ok and finger_min_z(K, q) > MIN_REST_CLEARANCE:
            return tuple(round(float(v), 2) for v in position)
    return None


def load_arm():
    """Kol tanımı ve dinlenme duruşu; ikisi de yüklenirken denetlenir."""
    try:
        K = get_kinematics()
    except (OSError, KeyError, ValueError) as e:
        sys.exit(f"KALDI, kol yüklenemedi: {e}")
    try:
        from mahut_kol.envs.multi_shape_task import ROBOT_REST_QPOS
    except RuntimeError as e:
        sys.exit(f"KALDI: {e}\nEn yakın uygun yer: REST_TCP_POS = {nearest_rest_pos(K)}")
    print(f"Kol: {K.urdf_path}")
    print(f"  eklemler: {', '.join(K.arm_joints)} | parmaklar: {', '.join(j.name for j in K.fingers)}")
    print(f"  dinlenme duruşu: {ROBOT_REST_QPOS}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spawn-check", type=int, default=100, metavar="N", help="plan kurulacak görev sahnesi sayısı")
    args = ap.parse_args()
    # (denetim, komut, kalırsa bakılacak yer)
    checks = (
        (
            "URDF, kütleler ve kendi kendine çarpışma",
            ["arm/check_urdf.py"],
            "URDF; yalnız dinlenme duruşu çarpışıyorsa REST_TCP_POS ve REST_TILT_DEG (robots/kinematics.py)",
        ),
        (
            "Servo cevabı, kavrama ve bırakma eşiği",
            ["arm/check_robot_control.py"],
            f"kıskaç tablosu ve grasp_depth_m (kolun .json dosyası), GRIPPER_RELEASED_RAD ({TASK}), "
            "ARM_STIFFNESS ve ARM_DAMPING (robots/mahut_robot.py)",
        ),
        (
            "Çalışma alanı",
            ["arm/compute_workspace.py"],
            f"yukarıdaki öneri; WORKSPACE_X_* ve WORKSPACE_Y_* ({TASK}), GRASP_TILTS_DEG (robots/kinematics.py)",
        ),
        (
            "Görev sahnelerinde plan",
            ["arm/compute_workspace.py", "--spawn-check", str(args.spawn_check)],
            f"WORKSPACE_X_* ve WORKSPACE_Y_* ({TASK}), CARRY_Z_MIN (envs/scripted_policy.py)",
        ),
        (
            "Kameraların görüşü",
            ["task/render_task_cameras.py", "--out", str(CAMERA_IMAGE)],
            f"TOP_CAMERA_* ve WRIST_CAMERA_* ({TASK}); görüntü: {CAMERA_IMAGE}",
        ),
    )
    load_arm()
    failed = []
    for title, (script, *options), hint in checks:
        print(f"\n===== {title} =====", flush=True)
        if subprocess.run([sys.executable, str(SCRIPTS / script), *options]).returncode != 0:
            failed.append((title, hint))
    print("\n===== SONUÇ =====")
    for title, hint in failed:
        print(f"KALDI: {title}\n  bakılacak yer: {hint}")
    if failed:
        sys.exit(1)
    print("GEÇTİ: kol, görev sabitleriyle birlikte kullanılabilir")


if __name__ == "__main__":
    main()
