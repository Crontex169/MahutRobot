# MahutKol

[![Testler](https://github.com/Crontex169/MahutRobot/actions/workflows/test.yml/badge.svg)](https://github.com/Crontex169/MahutRobot/actions/workflows/test.yml)

Özel 5-DOF robot kol + paralel tutucu projesi. **Projeye yeni bakıyorsanız önce kılavuz sitesini açın:**
[`docs/index.html`](docs/index.html) (indirip tarayıcıda açmak yeterli; kurulum, kolu sürme, veri, VLA eğitimi, görsellerle).

Depo üç ana hattan oluşur:

| Klasör | Hat |
|---|---|
| `Main_project/` | Ana hat: ManiSkill simülasyonu, teleop demo kaydı, LeRobot veri kümesi, VLA eğitimi (Modal) ve robotumuza göre ince ayar, kapalı çevrim değerlendirme. Python paketi `mahut_kol` burada. |
| `Real-Sim/` | Gerçek kol ↔ simülasyon/bilgisayar köprüsü: ESP32-S3 firmware, LeRobot robot sürücüsü (`lerobot_robot_mahut`), eğitilmiş modeli kolda çalıştıran `mahut-run`. |
| `Paper/` | Türkçe dil talimatlarıyla LIBERO üzerinde sonuçlar (makale çalışması). |

Ortak: `docs/` (kılavuz sitesi; görselleri `Main_project/scripts/task/render_site_media.py` üretir), `Fikirler/` (PM notları ve promptlar), `graphify-out/` (otomatik üretilen bilgi grafı).

Ana hat kurulumu:

```bash
# Python 3.10–3.12, ayrı bir sanal ortamda
cd Main_project && pip install -r requirements.txt && pip install -e .
```

Ayrıntılar: `Main_project/README.md`, `Main_project/PROJE_REHBERI.md`.
