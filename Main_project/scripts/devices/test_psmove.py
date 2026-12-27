"""
PS Move + PS Eye canlı denetimi (kol ve simülasyon olmadan). Kurulum: docs/PSMOVE.md

    python scripts/devices/test_psmove.py [--camera N] [--camera-tilt DERECE] [--exposure 0-1]

Pencerede kameranın gördüğü görüntü, bulunan küre ve MOVE basılıyken elin hareketi görünür. Denenecekler:
1. Küreyi kameraya gösterip MOVE'a bir kez basın: küre yanıp söner, çevresine daire çizilir.
2. MOVE'u basılı tutup eli SAĞA / YUKARI / KAMERAYA DOĞRU götürün: yazan yön aynı olmalı.
3. Burnu kaldırın ("burun yukarı"), kumandayı tornavida gibi çevirin ("dönme").
Yanlış yön ya da kaybolan daire varsa docs/PSMOVE.md'deki sorun tablosuna bakın. Çıkış: Q ya da pencereyi kapatmak.
"""

import argparse

import numpy as np
import pygame

from mahut_kol.teleop.psmove import PSMoveActionSource
from mahut_kol.teleop.psmove_device import Button


def describe(value: float, positive: str, negative: str, unit: str, dead_zone: float) -> str:
    return f"{positive if value > 0 else negative} {abs(value):.0f} {unit}" if abs(value) > dead_zone else ""


def motion_text(delta_pos: np.ndarray, delta_euler: np.ndarray) -> str:
    cm, deg = 100 * delta_pos, np.degrees(delta_euler)
    parts = [
        describe(cm[0], "SAĞ", "SOL", "cm", 2),
        describe(cm[1], "YUKARI", "AŞAĞI", "cm", 2),
        describe(cm[2], "GERİ (size doğru)", "İLERİ (kameraya doğru)", "cm", 2),
        describe(deg[0], "burun yukarı", "burun aşağı", "°", 8),
        describe(deg[2], "dönme: sola", "dönme: sağa", "°", 8),
    ]
    return "   ".join(p for p in parts if p) or "hareket yok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=None, help="kamera numarası (varsayılan: PS Eye)")
    ap.add_argument("--camera-tilt", type=float, default=0.0, help="kameranın aşağı eğimi (derece)")
    ap.add_argument("--exposure", type=float, default=0.3, help="pozlama, 0-1")
    args = ap.parse_args()
    source = PSMoveActionSource({"camera_index": args.camera, "camera_tilt_deg": args.camera_tilt,
                                 "camera_exposure": args.exposure})
    reader = source.reader
    for i, move in enumerate(reader.moves, 1):
        print(f"{i}. kumanda: {move.device.serial}, pil {move.device.battery}")

    pygame.init()
    screen = pygame.display.set_mode((640, 560))
    font = pygame.font.SysFont("dejavusans", 16)
    clock = pygame.time.Clock()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_q):
                running = False
        screen.fill((20, 20, 24))
        if reader.frame is not None:
            image = reader.frame[:, :, ::-1]
            screen.blit(pygame.surfarray.make_surface(np.transpose(image, (1, 0, 2))), (0, 0))
        for move in reader.moves:
            sphere = move.sphere
            if sphere:
                radius = np.sqrt(sphere.area / np.pi) + 4
                pygame.draw.circle(screen, (60, 230, 110), (sphere.u, sphere.v), radius, width=2)
        lines = [source.status_text(), source.start_hint()]
        if reader.driving:
            lines[1] = motion_text(source.state.delta_pos, source.state.delta_euler)
        lines.append("   ".join(f"{i}: [{Button(m.device.buttons).name or ''}] tetik {m.device.trigger:.2f}"
                                for i, m in enumerate(reader.moves, 1)))
        for i, line in enumerate(lines):
            screen.blit(font.render(line, True, (235, 235, 235)), (8, 486 + 24 * i))
        pygame.display.flip()
        clock.tick(30)
    source.close()
    pygame.quit()


if __name__ == "__main__":
    main()
