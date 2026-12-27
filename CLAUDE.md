# CLAUDE.md

Bu dosya, bu depoda çalışan Claude Code'a (claude.ai/code) yol gösterir. Ayrıntı burada değil, gösterilen dosyalardadır.

## Proje

MahutKol: kendi tasarımımız robot kol + çift parmak paralel tutucu (tasarımı değişebilir). Türkçe komutla ("kırmızı küpü mavi silindirin sağına koy") nesne yerleştirir.

- **`Main_project/`**: ana hat. ManiSkill 3 (SAPIEN/PhysX) simülasyonu, veri toplama, LeRobot veri kümesi, VLA eğitimi (ACT/SmolVLA), değerlendirme. Python paketi `mahut_kol` burada. Kılavuz: `Main_project/PROJE_REHBERI.md`; ilerleme günlüğü: `Main_project/YAPILANLAR.md` (yeni iş sona eklenir).
- **`Real-Sim/`**: gerçek kol. ESP32-S3 MicroPython firmware, LeRobot sürücüsü `lerobot_robot_mahut`, modeli kolda çalıştıran `mahut-run`, kolda kayıt yapan `mahut-record-real`. Kurallar: `Real-Sim/HATIRLATICI.md`.
- **`Paper/`**: Türkçe dil talimatlarıyla LIBERO sonuçları. Her klasör `real/` (yayınlanacak) ve `other/` (ön test, notlar) olarak ayrılır; koddaki her şey İngilizce, veri ve notlar Türkçe. **Bir işe başlamadan önce `Paper/docs/README.md`yi oku**; yeni sonucu oraya ya da gösterdiği dosyaya ekle.
- **`docs/`**: yeni başlayanlar için kılavuz sitesi (`index.html`). Görselleri `Main_project/scripts/task/render_site_media.py` üretir.
- **`Side_project/`**: SO-100 MuJoCo denemeleri; yalnızca yerelde durur, git'e girmez. **İçindeki dosyalara dokunma.**
- `Fikirler/`: notlar ve eski raporlar. `graphify-out/`, `.agents/`: otomatik üretilir, elle düzenleme.

## Kurallar

- **Kolun tasarımı her an değişebilir; bugünkü kola göre ayar ya da iyileştirme yapma.** Ölçü, limit ve eklem sayısını koda gömme, `get_kinematics()` üzerinden oku. Kolun tek tanımı `mahut_kol.urdf` + `mahut_kol.json`'dur ve ikisini `mjcf_to_urdf.py` yazar. Kolu ilgilendiren bir değişikliği `tests/synthetic_arm.py`'nin yazdığı başka kollarla da dene (`MAHUT_URDF`).
- Kod düz ve kısa kalsın: gereksiz soyutlama, tek kullanımlık yardımcı ve yinelenen sabit ekleme. Yeni dosya açmadan önce işin var olan modüle sığıp sığmadığına bak.
- Belgeler ve yorumlar Türkçe; commit mesajları conventional commits (`feat(speech): ...`).
- Simülasyon sonucunu tek koşuyla değerlendirme; çok sayıda sahne ve tohumla ölç. Çalıştıramadığın testi nedeniyle yaz.
- `main`'e birleştirme, PR açma ve Modal'a iş gönderme için önce sor.
- Veri kümesi her zaman eklenir, asla silinmez. Kol ya da kamera değişince yeni bir `--root` aç.
- Mimariyi keşfederken önce `graphify-out/GRAPH_REPORT.md`'ye bak (`graph.json`/`graph.html` büyüktür, açma). Eskimiş olabilir; kod esastır.

## Kurulum ve testler

Buradan sonraki bütün komutlar ve yollar `Main_project/` içindendir. Python 3.10–3.12, ayrı venv (kullanıcının makinesinde `~/.venvs/lerobot`).

```bash
pip install -r requirements.txt && pip install -e ".[dev]" -e ../Real-Sim/lerobot_robot_mahut
pytest -n 4 --dist loadfile tests ../Real-Sim/lerobot_robot_mahut/tests   # hepsi (4 çekirdekte birkaç dakika)
pytest tests/test_command_parser.py -k <isim>                             # tek test
ruff check . ../Real-Sim/lerobot_robot_mahut                              # ayarlar pyproject.toml'da
```

GitHub Actions (`.github/workflows/test.yml`) her push'ta aynı denetimi Python 3.10 ve 3.12'de koşar. `tests/test_behavior_snapshots.py` planlayıcı, IK, komut çözücü ve doğrulayıcının çıktısını sabitler; davranış bilerek değiştiyse dosyayı doğrudan çalıştırıp farkı incele.

## İş akışı

```bash
python scripts/arm/check_arm.py                              # yeni/değişen kol: hepsini denetler, değişecek sabiti yazar
mahut-record --device phone|psmove|gamepad --command-source queue|text|voice   # elle kayıt
mahut-generate --num-episodes N --workers 4                  # otomatik kayıt; kesilirse aynı komutla sürer
mahut-validate --video-check sample                          # şema, kapsama, held-out sızıntısı
mahut-act-dataset --src <kök> --dst <kök>_act                # yalnız ACT: dili one-hot'a çevirir
python cloud/mahut_cloud.py upload|train|download|ls         # Modal'da eğitim (kimliği kullanıcı doğrular)
python cloud/train_entry.py --config configs/training/act.yaml --run <ad> --data-root <kök> --out-root <klasör>   # yerelde
mahut-eval --checkpoint <yol>|latest [--varied-look] [--replay <veri kökü>] | --policy scripted
mahut-run --top 0 --wrist 2 --checkpoint latest              # gerçek kol
mahut-record-real --top 0 --wrist 2 --device phone           # gerçek kolda elle kayıt, ayrı kümeye (`mahut_real`)
```

`MAHUT_URDF=/yol/kol.urdf` (yanında aynı adlı `.json`) bugünkü kolu ezmeden başka bir tasarımı kullandırır. Eğitimin kişiler arası devri: `cloud/devir.py`, `docs/EGITIM_DEVIR_KILAVUZU.md`. Depo içi araçların listesi: `scripts/README.md`.

## Kod haritası (`src/mahut_kol/`)

- **`robots/`**: `urdf.py` (dosya okuma), `kinematics.py` (kolun tanımı, FK, IK, kavrama IK'sı, dinlenme duruşu; kolun uyması gereken sözleşme dosyanın başında), `mahut_robot.py` (ManiSkill ajanı ve servo modeli), `dh.py` (DH tablosu).
- **`envs/`**: `multi_shape_task.py` (görev: 3 şekil × 3 renk, 5 yön, kurallar, kameralar; sabitler dosya başında), `look.py` (bölümden bölüme ışık, masa, kamera), `episode_progress.py` (aşamalar, bölümün bitişi, başarısızlık nedeni), `scripted_policy.py` (otomatik gösterim), `shape_objects.py`, `prism_mesh.py`.
- **`commands/`**: `Command` şeması, İngilizce talimat, dengeli kuyruk, held-out listesi, komut kaynakları, ACT için one-hot.
- **`recording/`**: `writer.py` (LeRobot yazıcı, sidecar), `session.py` (bölüm döngüsü), `ui.py`, `record_teleop.py`, `record_scripted.py`, `validate.py`, `act_dataset.py`. Adı bilerek `datasets` değil: `.gitignore` o adı yok sayar.
- **`teleop/`**: hepsi `ActionSource` arayüzünü uygular. `teleop_ps4.py` (gamepad, klavye), `phone_server.py` + `phone_webxr.py` + `web/` (telefon), `psmove.py` + `psmove_device.py` + `psmove_tracking.py` (PS Move; `docs/PSMOVE.md`).
- **`speech/`**: mikrofon → faster-whisper → kural tabanlı Türkçe komut çözücü. Tamamen yerel.
- **`evaluation.py`**: kapalı çevrim değerlendirme. Politika sarmalayıcısını `mahut-run` da kullanır.

Paketin çalışırken okuduğu her dosya paketin içinde durmalı ve `pyproject.toml`'daki `package-data`'ya eklenmeli.

## Bilmeden bozulan yerler

- **Eylem ve durum**: kol eklemleri (rad) + kıskaç servo açısı (0 = açık). Robotun `qpos`'u iki parmağı ayrı tutar; dönüşüm `robot_state()`. Kare, eylemden önceki gözlemi eşler.
- **Kameralar**: iki tane, `top` (tepede, 30° eğik) ve `wrist` (kıskaçta), 224×224. Tam dik bakışta bazı kollar nesneyi kapatıyor; ölçüm `docs/VLA_GOREV_TANIMLARI.md`'de. Görüntüde sağ = +y = RIGHT, robota doğru = FRONT.
- **Başarı bölüm sonunda ölçülür**: kol geri çekilirken nesneyi bozarsa bölüm başarısızdır.
- **Tohumlar**: kayıt tohumları `EVAL_SEED_BASE`'in altında, değerlendirme üstündedir. Held-out komutlar kayda girmez; üç kademedir (H1–H3, `commands/heldout_commands.json`).
- **İtilen bölümler**: `mahut-generate` bölümlerin yarısında kolu yolundan iter (`--push-share`). Kaydedilen eylem doğru olandır, durum itilmiş olandır; ikisi bilerek uyuşmaz (sidecar'da `pushed`).
- **Gerçek kol habersiz oynamaz**: `connect()` içindeki `start()` onay ister ve kolu bölüm başı duruşuna götürür; ondan önce `send_action` hata verir.
- **Masadaki sabitler kola bağlıdır**: çalışma alanı (`WORKSPACE_*`), dinlenme duruşu (`REST_*`), kameralar (`*_CAMERA_*`). Yeni kolda geçerli olup olmadıklarını `check_arm.py` söyler; tahminle değiştirme.
- Aktif olmayan nesneler z = -10'a park edilir. Tek süreçte birden çok ortam açan testlerde `render_backend="cpu"` verme (SAPIEN ikinci çiziciyi açamaz).
- LeRobot videolarını okurken `video_backend="pyav"` kullan. LeRobot 0.4.4 `numpy>=2` ister.
