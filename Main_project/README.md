# MahutKol: Ana Hat (Main_project)

Özel 5-DOF kol + paralel tutucu için ManiSkill 3 simülasyonu, teleop/scripted demo kaydı (doğrudan
LeRobot v3), Modal'da VLA eğitimi (SmolVLA / ACT) ve robotumuza göre ince ayar, kapalı çevrim
değerlendirme. Python paketi: `src/mahut_kol`.

```bash
cd Main_project
pip install -r requirements.txt && pip install -e .   # Python 3.10–3.12, ayrı sanal ortamda
pytest tests/
```

Kurulum şu komutları ekler (hepsi `--help` alır):

| Komut | İş |
|---|---|
| `mahut-record` | Teleop ile demo kaydı (`--device phone\|psmove\|gamepad`, `--command-source queue\|text\|voice`) |
| `mahut-generate` | Otomatik (scripted) demo üretimi, aynı veri kümesine ekler |
| `mahut-validate` | Veri kümesi şema/kapsama/held-out sızıntı raporu |
| `mahut-act-dataset` | ACT için one-hot türev veri kümesi |
| `mahut-eval` | Kapalı çevrim değerlendirme (`--checkpoint yol\|latest` ya da `--policy scripted`) |

- Genel kılavuz, akış, klasör yapısı ve tüm komutlar: [PROJE_REHBERI.md](PROJE_REHBERI.md)
- Görev tanımları (yönler, başarı, kameralar): [docs/VLA_GOREV_TANIMLARI.md](docs/VLA_GOREV_TANIMLARI.md)
- PS Move ile teleoperasyon: [docs/PSMOVE.md](docs/PSMOVE.md)
- Kolun DH (Denavit–Hartenberg) tablosu ve çizimleri: [docs/DH.md](docs/DH.md)
- Donanım: [docs/DONANIM_BILGILERI.md](docs/DONANIM_BILGILERI.md)
- Eğitim devri: [docs/EGITIM_DEVIR_KILAVUZU.md](docs/EGITIM_DEVIR_KILAVUZU.md)
- Geliştirme günlüğü: [YAPILANLAR.md](YAPILANLAR.md)
