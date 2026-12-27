# 📖 MahutKol: Proje Açıklama ve Kullanım Kılavuzu

---

## 1. 🎯 Projenin Amacı ve Vizyonu

**MahutKol**, özel tasarım 5-DOF kol ve çift parmak paralel kıskaçtan oluşan robotik kol mimarisi üzerine kurulu, uçtan uca modern bir **Robot Öğrenme (Robot Learning)** altyapısıdır.

Projenin temel hedefi:
1. Özel robot kolunu fizik tabanlı simülasyon ortamında (**ManiSkill 3 / SAPIEN / PhysX**) çalıştırmak,
2. İnsan gösterimlerini (demonstrations) **PS4 Kolu (Gamepad)**, **VR (Meta Quest)** veya **Klavye** aracılığıyla yüksek kalitede toplamak,
3. Toplanan gösterimleri Hugging Face **LeRobot** formatına dönüştürmek,
4. **SmolVLA**, **ACT (Action Chunking with Transformers)** veya **Diffusion Policy** gibi modern taklit öğrenme (Imitation Learning) modelleri ile eğitmek,
5. Eğitilen modeli simülasyonda kapalı çevrimde (closed-loop) test edip başarı oranını ölçmektir.

---

## 2. 🦾 Robot Modeli ve Donanım Spesifikasyonu

Projede kullanılan robot kolu (yeni kol, 2026-12 sürümü: üst kol ve önkol 13 cm, gerçek 4-çubuk kıskaç), 3D baskı parçalar ve 6 adet **Feetech FT5330M**
(PWM 500–2500 µs, ±90°, ölü bant ~0.4°, mekanik durdurucu yok; 7,4 V besleme; simde stall 3,43 Nm, 5,45 rad/s, kol yerçekimi açık) servo ile çalışan 5-DOF kol ve tek
servolu çift parmak paralel kıskaçtan oluşur. Model kaynağı `Yeni_model/arm_mujoco.xml` (Fusion
MJCF, git'te izlenmez); URDF ve yanındaki kıskaç verisi (`mahut_kol.json`) `scripts/arm/mjcf_to_urdf.py` ile
üretilir ve kolun **tek tanımıdır**: eklem adları, limitler, servo ve kıskaç değerleri kodda ayrıca yazılmaz.
Kol değişince: §6, "Yeni ya da değişmiş kol".

| Eklem | Ad (MJCF) | Hareket | Aralık |
| :---: | :--- | :--- | :--- |
| 0 | `joint0` (j1) | taban yaw | ±90° |
| 1 | `joint1` (j2) | omuz pitch | ±90° |
| 2 | `joint2` (j3) | dirsek pitch | ±90° |
| 3 | `joint3` (j4) | bilek pitch | ±90° |
| 4 | `joint4` (j5) | bilek roll (= yaklaşma ekseni) | ±90° |
| kıskaç | servo j6 → `finger_left/right` | tek servo, 4-çubukla iki taşıyıcı (0–30 mm, doğrusal değil) | 0 = açık, 2.094 rad (120°) = kapalı |

**CAD'den bilinçli sapma (önemli):** simülasyonda kıskaç roll servosuna **90° döndürülmüş**
monte edilmiştir (`joint4 = 0`'da parmaklar yatay; CAD'de kol düzlemindeydi). Gerçek kol buna göre
kurulmalı; ayrıntı `scripts/arm/mjcf_to_urdf.py`. Kıskaç açıkken pedler arası 60 mm, parmak uçları
arası 27 mm; bu yüzden görev nesneleri **25 mm**'dir.

> 📌 **Ayrıntılı Donanım ve Sim-to-Real Kılavuzu:** Motor torkları, ESP32-S3 mimarisi ve mekanik hesaplar için [docs/DONANIM_BILGILERI.md](docs/DONANIM_BILGILERI.md) belgesine bakınız.

---

## 3. 🔄 Uçtan Uca Boru Hattı (Workflow Architecture)

```text
[CAD Tasarımı (src/mahut_kol/assets/meshes/)]
       ↓
[URDF Modeli (src/mahut_kol/assets/urdf/mahut_kol.urdf)]
       ↓
[ManiSkill Simülasyonu (src/mahut_kol/robots & envs)]
       ↓
[Komut: Türkçe ses/metin → CommandParser JSON → Command (src/mahut_kol/commands/)]
       ↓ reset(options) + sabit İngilizce talimat
[Telefon (WebXR) / PS Move / PS4 / klavye teleop (mahut-record)]
[+ Otomatik scripted demolar (mahut-generate)]
       ↓ LeRobotDataset v3 (lerobot 0.4.4) + mahut_episodes.jsonl
[Doğrulama + kapsama raporu (mahut-validate)]
       ↓
[Modal'da politika eğitimi (cloud/mahut_cloud.py; SmolVLA / ACT)]
       ↓ (Model Checkpoint)
[Simülasyonda Kapalı Çevrim Test (mahut-eval)]
```

---

## 4. 📁 Klasör ve Dosya Hiyerarşisi

Tüm yollar `Main_project/` altındadır; komutlar bu klasörden çalıştırılır.

```text
Main_project/
├── cloud/                    # Modal eğitim hattı (mahut_cloud.py) + eğitim devri (devir.py)
├── configs/
│   └── training/             # smolvla.yaml, act.yaml (koşu ayarları + maliyet modeli)
├── Data_Model/               # Eğitim devri tar'ları (git'e girmez, yalnızca README)
├── docs/
│   ├── DONANIM_BILGILERI.md  # Feetech FT5330M, ESP32-S3 ve mekanik hesaplar
│   ├── VLA_GOREV_TANIMLARI.md # Yön tanımları, başarı kriteri, kameralar, çalışma alanı
│   ├── DH.md, dh/            # Denavit–Hartenberg tablosu ve çizimleri (dh_parameters.py üretir)
│   ├── EGITIM_DEVIR_KILAVUZU.md # Arkadaşlar için eğitim devri kılavuzu
│   ├── workspace_map.txt     # Çalışma alanı FK/IK örnekleme çıktısı
│   └── yeni_kol/             # Kamera görüntüleri (render_task_cameras.py)
├── scripts/                  # Depo içi bağımsız araçlar (pip paketine girmez); liste: scripts/README.md
│   ├── arm/                  # Kol tasarımı ve denetimi (mjcf_to_urdf.py, check_arm.py, dh_parameters.py, ...)
│   ├── task/                 # Görev sahnesi ve veri (view_multi_shape.py, render_task_cameras.py, ...)
│   └── devices/              # Elle denenen cihazlar (PS4, PS Move, mikrofon)
├── src/mahut_kol/
│   ├── assets/               # URDF + JSON + STL (mjcf_to_urdf.py üretir) ve prizma OBJ; pakete dahil
│   ├── robots/               # kinematics.py (kolun tek tanımı, FK/IK), dh.py (DH tablosu) + MahutRobot (BaseAgent)
│   ├── envs/                 # multi_shape_task.py, look.py (ışık/masa/kamera çeşitliliği), scripted_policy.py,
│   │                         # shape_objects.py, prism_mesh.py
│   ├── commands/             # Komut şeması, İngilizce talimat, slotlar, dengeli kuyruk, held-out
│   ├── recording/            # writer.py (yazıcı, sidecar), session.py (döngü), ui.py (arayüz),
│   │                         # record_teleop.py / record_scripted.py (kayıt), validate.py, act_dataset.py
│   ├── evaluation.py         # Kapalı çevrim değerlendirme (mahut-eval çağırır)
│   ├── teleop/               # ActionSource, PS4/klavye (teleop_ps4.py), telefon (phone_webxr.py eşleme, phone_server.py sunucu),
│   │                         # PS Move (psmove.py; psmove_device.py donanım, psmove_tracking.py konum/yönelim)
│   └── speech/               # Yerel Türkçe ses -> komut hattı
├── tests/                    # pytest; her push'ta GitHub'da da koşar (../.github/workflows/test.yml)
├── Yeni_model/               # Fusion MJCF + mesh kaynağı (git'e girmez)
├── requirements.txt, pyproject.toml
├── YAPILANLAR.md             # Kronolojik geliştirme günlüğü
└── PROJE_REHBERI.md          # Bu dosya (tek genel kaynak)
```

Kayıt betikleri veriyi doğrudan `LeRobotDataset` (lerobot 0.4.4, codebase v3.0) formatında yazar;
ara HDF5 adımı yoktur. Yeni kodu `datasets/` adlı klasöre koymayın (.gitignore yok sayar).

---

## 5. 🎮 Teleoperasyon ve Kontrol Seçenekleri

### A. PS4 Kolu (DualShock 4) / Klavye
DualShock 4 Linux'ta USB (`/dev/input/js0`) ya da Bluetooth (Share + PS basılı, "Wireless Controller")
ile tak-çalıştır tanınır; kol yoksa klavyeye düşülür. Test: `python3 scripts/devices/test_ps4.py`,
canlı sürüş: `python3 scripts/devices/teleop_maniskill_ps4.py [--seed 0]`, kayıt: §8 (`--device gamepad`).

* **Sol Analog:** Taban Dönüşü (`joint0` Yaw) ve Omuz Eğimi (`joint1` Pitch)
* **Sağ Analog:** Dirsek Eğimi (`joint2` Pitch) ve Bilek Eğimi (`joint3` Pitch)
* **D-Pad Sol/Sağ:** Bilek Yuvarlanma (`joint4` Roll)
* **R2 / L2 Tetikleri:** Kıskaç Kapat / Aç
* **Üçgen / Options:** Epizotu Sıfırla (Reset)
* **Klavye:** A/D (Taban), W/S (Omuz), Yukarı/Aşağı (Dirsek), Sol/Sağ (Bilek), Q/E (Roll), Boşluk (Kıskaç Kapat), F (Kıskaç Aç), R (Reset)

### B. Telefon (WebXR)
Telefonun 6-DoF pozu IK ile kola haritalanır; adım adım kurulum §8 "Telefonla teleop (WebXR)".

### C. PS Move + PS Eye
Işıklı küreyi kamera izler, el dönüşü kumandanın sensörlerinden gelir; eşleme telefonla aynıdır. MOVE basılı =
debriyaj, tetik = kıskaç, ✕/○ = kaydet/at. Kurulum: [docs/PSMOVE.md](docs/PSMOVE.md), denetim:
`python scripts/devices/test_psmove.py`. Gerçek donanımda henüz denenmedi.

---

## 6. 🚀 Hızlı Başlangıç ve Komut Kılavuzu

`pip install -e .` şu komutları kurar: `mahut-record` (teleop kaydı), `mahut-generate` (scripted demolar), `mahut-validate` (veri doğrulama), `mahut-act-dataset` (ACT türev kümesi), `mahut-eval` (değerlendirme). Hepsi `--help` alır.

### Kol kesinleşince: baştan sona
Her adım bir öncekinin çıktısını kullanır; ayrıntılar parantezdeki bölümlerde.
```bash
python scripts/arm/mjcf_to_urdf.py && python scripts/arm/check_arm.py            # 1. kol (aşağıda, madde 2)
mahut-generate --root ~/vla_data/kol_v1 --num-episodes 2000 --workers 4          # 2. otomatik veri (§8)
mahut-record   --root ~/vla_data/kol_v1 --device phone --num-episodes 50         #    isteğe bağlı elle kayıt
mahut-validate --root ~/vla_data/kol_v1 --video-check sample                     # 3. denetim
python cloud/mahut_cloud.py upload --src ~/vla_data/kol_v1 --name kol_v1         # 4. eğitim (§9)
python cloud/mahut_cloud.py train --config configs/training/smolvla.yaml --dataset kol_v1 --run smolvla_kol_v1 --steps 30000 --timeout-min 360 --max-timeout-min 360
python cloud/mahut_cloud.py download --run smolvla_kol_v1
mahut-eval --checkpoint latest --episodes 45 --heldout-episodes 30               # 5. simülasyonda ölçüm (madde 7)
mahut-run --top 0 --wrist 2 --camera-check bakis.png                             # 6. gerçek kol (madde 8)
mahut-run --top 0 --wrist 2 --checkpoint latest --hz 10
```

### 1. Görev sahnesini izleme:
```bash
python scripts/task/view_multi_shape.py
```

### 2. Yeni ya da değişmiş kol:
1. MJCF'i `Yeni_model/arm_mujoco.xml` olarak kaydedin. `scripts/arm/mjcf_to_urdf.py` başındaki tabloyu tasarıma
   uydurun (eklem ve gövde adları, servo tork/hızı, kavrama derinliği) ve çalıştırın. URDF, JSON ve mesh'ler
   birlikte üretilir; yalnız birini almayın. Başka bir CAD'den URDF geliyorsa JSON'u elle yazın
   (`src/mahut_kol/assets/README.md`).
   ```bash
   python scripts/arm/mjcf_to_urdf.py
   ```
2. Tek komutla denetleyin. Kalan denetimin yanında değişmesi gereken sabit yazar (~2 dk).
   ```bash
   python scripts/arm/check_arm.py
   MAHUT_URDF=/yol/deneme.urdf python scripts/arm/check_arm.py   # bugünkü kolu ezmeden denemek için
   ```
3. Kamera görüntüsüne gözle de bakın (yolunu denetim yazar): bilek kamerasının yeri kola bağlıdır.
   DH tablosunu ve çizimlerini yenileyin: `python scripts/arm/dh_parameters.py`.
4. Yeni bir veri kümesi kökü açın (`--root`). Başka kolla toplanmış kümeye ekleme reddedilir.
5. Gerçek kolda: eklem sayısı değiştiyse `Real-Sim/firmware/main.py` içindeki `SERVO_PINS` ve `POT_MAP`'i
   güncelleyip karta yükleyin, sonra kolu yeniden kalibre edin. Sürücü adları ve limitleri kendisi okur.

Eklem sayısı serbesttir (roll'dan önce en az 4). Sözleşme: `src/mahut_kol/robots/kinematics.py` başı.

### 3. Robot kontrolcüsü doğrulaması (adım cevabı + kavrama):
```bash
python scripts/arm/check_robot_control.py
```

### 4. URDF Doğrulama ve Eklem Limitleri Testi:
```bash
python scripts/arm/check_urdf.py
```

### 5. Eğitim İçin Gösterim (Demonstration) Toplama:
```bash
mahut-generate --num-episodes 50
```

### 6. Modal'da SmolVLA / ACT Eğitimi:
Ayrıntı: bölüm 9.
```bash
~/.venvs/lerobot/bin/python cloud/mahut_cloud.py train --config configs/training/smolvla.yaml --run <benzersiz_ad>
```

### 7. Eğitilen Modeli Simülasyonda Değerlendirme (çok şekilli görev):
```bash
mahut-eval --checkpoint latest --episodes 45 --heldout-episodes 30 --language-scenes 10
# aynı sahneler, değişen ışık/masa/kamerayla (model görüntüdeki değişime dayanıklı mı?):
mahut-eval --checkpoint latest --episodes 45 --varied-look
# model olmadan boru hattı duman testi:
mahut-eval --policy scripted --episodes 3 --heldout-episodes 2 --language-scenes 1
```
Rapor yalnız başarıyı değil, geçilen aşamaları (`*_stages`: nesneye ulaştı, kavradı, kaldırdı, hedefe götürdü,
yerleştirdi, sonunda başarılı) ve başarısızlık nedenlerini (`*_failures`) de verir:

| Neden | Anlamı |
|---|---|
| `wrong_object` | komuttaki nesne yerine başka bir nesneyi hareket ettirdi |
| `not_reached` | kıskaç nesnenin yanına varmadı |
| `grasp_failed` | vardı ama nesneyi kaldıramadı |
| `dropped_in_transport` | taşırken düşürdü |
| `toppled` | bıraktı, nesne devrildi |
| `placement_miss` | bıraktı, yer yanlış |
| `not_released` | bırakmadı |
| `not_settled` | nesne durulmadan süre bitti |
| `disturbed_after_success` | yerleştirdi, sonra bozdu (ör. kolu geri çekerken) |

Her oranın yanında %95 güven aralığı yazar, ör. `3/8 (%38, aralık %14-69)`. İki modelin aralıkları örtüşüyorsa
hangisinin iyi olduğu belli değildir; bölüm sayısını artırın.

Eğitime hiç girmeyen 98 komut (`heldout_commands.json`; 336 geçerli komutun kalanı 238'i eğitimde) üç kademedir ve
`--heldout-episodes` bölümleri kademelere eşit dağılır (raporda `heldout_by_level`):

| Kademe | Eğitimde olmayan | Komut |
|---|---|---|
| H1 | yalnızca yön: "kırmızı küp – mavi silindir" çifti başka yönle görülmüş | 24 |
| H2 | nesne çifti: iki nesne de görülmüş ama hiç birlikte değil | 37 |
| H3 | taşınan nesne: yeşil silindir hiç taşınmamış, yalnızca referans olmuş | 37 |

H1 iyi, H2 kötüyse model çiftleri ezberlemiştir. H2 iyi, H3 kötüyse renk ile şekli ayrı ayrı öğrenememiştir.

Model her bakışta bir dizi adım tahmin eder. `--n-action-steps N` kaç adımda bir yeniden bakacağını seçer (az = daha
çabuk tepki, daha çok hesap); `--temporal-ensemble 0.01` her adımda bakıp tahminlerin ortalamasını alır (yalnız ACT).
İkisi de yeniden eğitim istemez, `mahut-run` da aynı seçenekleri alır. Verilmezse checkpoint'teki değer kullanılır.

Başarı düşükse önce kaydedilen sahnelerde ölçün: `mahut-eval --checkpoint latest --replay <veri kökü> --episodes 20`.
Orada da düşükse model öğrenmemiştir (daha çok adım); orada yüksekse yeni sahnelere uyamıyordur (daha çok veri).

Başarısız bölümlerin kamera videosu (top, wrist yan yana) raporun yanındaki `<rapor>_videos/` klasörüne yazılır;
`--save-video all|none` ile değişir. Başarı bölüm sonunda ölçülür; 2026-12-27'den önceki raporlar ilk anı ölçüyordu.

### 8. Eğitilen Modeli Gerçek Kolda Çalıştırma:
```bash
pip install -e ../Real-Sim/lerobot_robot_mahut
mahut-run --top 0 --wrist 2 --camera-check bakis.png     # önce kameraları yerleştirin
mahut-run --top 0 --wrist 2 --checkpoint latest --hz 10
```
Çalıştırma sırası ve güvenlik kuralları: `../Real-Sim/HATIRLATICI.md`. Donanımda henüz denenmedi.

---

## 7. ⚠️ Önemli Kurulum Notu
Python 3.10, 3.11 ya da 3.12 gerekir (ManiSkill'in bağımlılığı `mplib` 3.13 için yayımlanmadı). Ayrı bir sanal ortam kullanın:
```bash
python3 -m venv ~/.venvs/lerobot && source ~/.venvs/lerobot/bin/activate
pip install -r requirements.txt && pip install -e .
```
Veri biçimi ve eğitim `lerobot==0.4.4` ile sınandı, o da NumPy 2 ister. Eski `numpy<2` kuralı bununla çeliştiği için
pip sessizce lerobot 0.1.0'a düşüyordu; kaldırıldı.

---

## 8. 🗣️ VLA Veri Toplama Hattı (Çok Şekilli İlişkisel Yerleştirme)

Ayrıntılı tanımlar: [docs/VLA_GOREV_TANIMLARI.md](docs/VLA_GOREV_TANIMLARI.md).

### Komut ve veri akışı
```text
Türkçe ses ─▶ VoiceCommander (faster-whisper) ─┐
Türkçe metin ──────────────────────────────────┼─▶ CommandParser JSON ─▶ Command
Dengeli komut kuyruğu (varsayılan) ────────────┘        │
                                                         ├─▶ env.reset(options)  (MahutKol-MultiShapeRelational-v1)
                                                         ├─▶ İngilizce talimat (sabit şablon + seed'li paraphrase)  → LeRobot `task`
                                                         └─▶ 5 sayısal slot (renk, şekil, renk, şekil, yön)        → `command.slots`
```
Eğitime giren metin her zaman İngilizce şablondur; ham Türkçe/STT metni yalnızca sidecar'da
(`command_input`) saklanır. Geçersiz/onay bekleyen komutta bölüm başlatılmaz.

### Yön tanımları (tepe kamerasının görüntüsüne göre)
Robot +x'e bakar; tepe kamerası masaya operatörün gözünden bakar → **görüntünün sağı = +y, üstü = robota doğru**.
FRONT = referansın robota bakan tarafı (−x), BACK = operatöre bakan tarafı (+x), LEFT = −y,
RIGHT = +y, TOP = üstü (referans üçgen prizmaysa geçersiz). Δ = 0.06 m. 336 geçerli komut.

### Kameralar
* **top:** masanın üstünde, düşeyden 30° operatöre doğru kaydırılmış, 224×224. Tam tepeden bakınca kol nesneyi örtüyor.
* **wrist:** kıskacın uç kısmına, üst tarafa (TCP çerçevesi) monte, parmak uçlarına bakar, 224×224.
Değerler `src/mahut_kol/envs/multi_shape_task.py` başındaki `CAMERA_*` sabitlerinde tek yerden değişir.

### Veri şeması (LeRobotDataset, lerobot 0.4.4, fps 20)
| Özellik | Tür | Şekil |
|---|---|---|
| `observation.images.top`, `observation.images.wrist` | video | 224×224×3 |
| `observation.state` | float32 | 6 (joint0-4, kıskaç servo açısı rad; `robot_state(qpos)`) |
| `action` | float32 | 6 (mutlak `pd_joint_pos` hedefi: joint0-4 + kıskaç 0..2.094 rad) |
| `command.slots` | int64 | 5 |
| `task` | metin | İngilizce talimat |

Varsayılan kök `~/vla_data/mahut_multishape`, repo_id `local/mahut_multishape` (`--root`, `--repo-id`).
Var olan veri kümesi her zaman açılıp sonuna eklenir; hiçbir şey silinmez; şema uyuşmazsa hata.
Sidecar `<root>/mahut_episodes.jsonl`: bölüm indeksi, kolun parmak izi (`arm`), seed, komut JSON'u,
talimat, slotlar, held-out bayrağı, `source: teleop|scripted|real`, başarı, süre; scripted bölümlerde kavrama eğimi (`grasp_tilt_deg`) ve tempo (`pace`), itilip itilmediği (`pushed`), görünüm tohumu (`look_seed`; `null` = standart görünüm). Parmak izi şimdiki
koldan farklıysa kümeye ekleme yapılmaz. Kayıt tohumları 1 milyarın altında, `mahut-eval` tohumları üstündedir
(`EVAL_SEED_BASE`): model eğitimde gördüğü sahneyle sınanmaz.

### Komutlar
```bash
# Teleop (telefon). Önce telefonu USB ile bağlayın:
adb reverse tcp:8000 tcp:8000
mahut-record --device phone --num-episodes 20
# PS Move + PS Eye (kurulum: docs/PSMOVE.md)
mahut-record --device psmove
# PS4 / klavye
mahut-record --device gamepad
# Komutu Türkçe yazarak ya da sesle vermek
mahut-record --command-source text
mahut-record --command-source voice --voice-mode push_to_talk
# Otomatik scripted demolar (aynı veri kümesine eklenir, kaldığı yerden devam eder).
# Kavrama eğimi ve hareket temposu bölümden bölüme değişir; --fixed-motion kapatır (kıyas için)
mahut-generate --num-episodes 2000 --workers 4   # aynı anda 4 sahne; her süreç ~1,1 GB bellek
# Işık, masa ve kamera her bölümde değişir (docs/VLA_GOREV_TANIMLARI.md); --fixed-look kapatır (record ve generate)
# Doğrulama + kapsama raporu
mahut-validate --video-check sample
```
Gerçek kolda aynı kumandalarla kayıt: `mahut-record-real` (`Real-Sim/HATIRLATICI.md`).

`mahut-generate` bölümlerin yarısında (`--push-share`) kolu almadan ve bırakmadan önce yolundan hafifçe iter: eklem
başına en çok 0,15 rad, uçta en çok 2 cm. Kayda itilmiş değil doğru hedef girer; model sapınca toparlamayı böyle görür.

NVIDIA GPU'lu Windows'ta görüntü alınırken süreç çöküyorsa `mahut-record`, `mahut-generate` ve `mahut-eval`
komutlarına `--render-backend cpu` ekleyin.

Kayıt penceresinde: **Enter** kaydet (kayıt bittikten sonra), **R** at ve yeniden dene, **Q** çık. Başarı algılanınca
kayıt sürer: kolu nesneden uzaklaştırın, kayıt 1 s sonra kendiliğinden biter. Held-out komutlar kayıtta atlanır (`--include-heldout` ile açılır).

### Telefonla teleop (WebXR) – adım adım deneme
1. Android telefonda Geliştirici seçenekleri → **USB hata ayıklama** açık; telefonda **Google Play
   Services for AR (ARCore)** kurulu olmalı.
2. Telefonu USB ile bağlayın, `adb devices` telefonu göstermeli.
3. `adb reverse tcp:8000 tcp:8000` (telefondaki localhost:8000 → bilgisayar).
4. `mahut-record --device phone --num-episodes 3`
5. Telefonda Chrome ile `http://localhost:8000` açın; üstte "Bağlandı (ManiSkill)" görünmeli,
   "Görev" kutusunda İngilizce talimat yazmalı.
6. **Bilgisayar ekranına (robota) bakarken** "AR Teleop Başlat"a dokunun (eksenler bu andaki
   yönelime sabitlenir).
7. **DEBRİYAJ** düğmesini basılı tutup telefonu hareket ettirin. Pencerede kontrolün göre olduğu
   görüntü yeşil çerçeve ve etiketle işaretlidir; öteki görüntüde yönler terstir. Varsayılan
   kontrol **kıskaç (wrist) kamerasına göredir**: telefonu sağa götürmek → wrist görüntüsünde sağa, ileri itmek →
   görüntünün üstüne doğru, yukarı kaldırmak → yukarı (çerçeve her debriyaj basışında kıskacın o
   anki yönüne göre sabitlenir). Tek basışta uzun yana hareket ederseniz kol tabanda döner ve
   yönler kayar; kayma 30°'yi geçince pencerenin durum satırında **"YÖN KAYDI: debriyajı bırakıp
   tekrar basın"** uyarısı çıkar. Bırakıp yeniden basınca yönler görüntüye yeniden oturur. Tepe kamerasına göre eşleme için `--control-frame world`
   (ileri → robota doğru −x, sağa → +y). Telefonun burnunu aşağı
   eğmek kıskacı dikleştirir; direksiyon gibi çevirmek bilek roll'ü. Düğmeyi bırakınca kol durur
   (yeniden konumlanmak için bırakıp telefonu rahat pozisyona getirin). Bölüm ve süre sayacı
   (varsayılan 1200 adım = 60 s, `--max-steps`) debriyaja **ilk basıldığında** başlar; o ana dek
   pencerede "Telefon bekleniyor / debriyaja basın" yazar ve kare kaydedilmez. Süre dolarsa
   bölüm atılır ve beklemeden sıradaki sahne gelir. Terminalde saniyede bir `[Telefon] ...` tanı
   satırı paket hızını, debriyajı, telefon deltasını ve hedef/gerçek TCP'yi gösterir.
8. Pencerede hedef **kabul bölgesi** yarı saydam siyah daireyle (yarıçap 2,5 cm, beyaz nokta =
   tam hedef) iki kamerada da gösterilir; başarıda kenarı yeşile döner. İşaret sahneye eklenmez,
   yalnızca ekrana çizilir: kaydedilen görüntüler işaretsizdir (`--no-goal-marker` ile kapatılır).
   Kaydırıcı: %100 tam açık, %0 kapalı. Nesneyi kavrayıp hedefe koyun, kaydırıcıyı açarak bırakın.
9. Başarı algılanınca pencere yeşile döner; kıskaç açıkken telefonu yukarı kaldırıp kolu nesneden uzaklaştırın.
   Kayıt durunca **Enter** kaydet, **R** at. Telefondaki "Sıfırla"
   düğmesi bölümü atıp yeniden başlatır.
10. Ters giden bir eksen varsa `src/mahut_kol/teleop/phone_webxr.py` içindeki `CONFIG["axis_signs"]`
    / `tilt_from` / `roll_from` işaretlerini değiştirin.

### Çalışma alanı ve kavrama
Yeni kolun erişimi ~48 cm ve masada dikey kavrayabiliyor. Kıskacın parmak uçları 25 mm nesneye
her yanda ~1.2 mm pay bıraktığından kavrama dike yakın (0–30°, parmaklar yatay, `joint4 = 0`).
Taşıma yüksekliği aynı eğimde çözülmek zorunda olduğundan güvenli alan büyümedi. Nesne/hedef alanı
x ∈ [0.10, 0.22], y ∈ [−0.14, 0.14] m (`scripts/arm/compute_workspace.py`, spawn erişilebilirliği
`--spawn-check`). Kinematik `src/mahut_kol/robots/kinematics.py`: URDF'ten saf numpy
FK (SAPIEN TCP pozuyla birebir), eğim kısıtlı DLS IK; telefon teleopu ve scripted demolar aynı
çözücüyü kullanır.

Scripted politika prizmayı bir yüzünden ve karşı köşesinden tutar; köşe iki dişli parmağa gelir. Kıskacın iki
parmağı gerçekte tek servoya bağlı olduğu için simülasyonda da birlikte hareket eder. Fizik çözücüsü 50
yinelemeyle çalışır (`SOLVER_POSITION_ITERATIONS`): ManiSkill varsayılanı 15'te kavranan nesne elde yavaşça dönüyordu.

---

## 9. ☁️ Modal'da VLA Eğitimi (SmolVLA ve ACT)

Kod: `cloud/` (`modal_app.py` imaj + uzak fonksiyonlar, `train_entry.py` koşu/devam mantığı,
`mahut_cloud.py` komut satırı, `modal_yardim.py` ortak Modal yardımcıları). Koşu ayarları tek yerde: `configs/training/smolvla.yaml`, `act.yaml`
(politika, adım, batch, kaydetme sıklığı, GPU, timeout, veri adı). Wandb varsayılan kapalı.

### Kurulum (bir kez)
`~/.venvs/lerobot` içinde `modal` kurulu (1.6.3). Kimlik doğrulamayı **siz** yapın (anahtar hiçbir dosyaya yazılmaz):
```bash
~/.venvs/lerobot/bin/modal setup
~/.venvs/lerobot/bin/python cloud/mahut_cloud.py check     # profil + Volume'lar
```
Volume'lar: `mahut-datasets` (sürümlü veri kümeleri) ve `mahut-runs` (`runs/<koşu>/`, HF model önbelleği `hf_cache/`).

### Veri yükleme (sürümlü; var olan ad ASLA ezilmez)
```bash
# SmolVLA: ham veri kümesi
python cloud/mahut_cloud.py upload --src ~/vla_data/mahut_smoke_v1 --name mahut_smoke_v1_r1
# ACT (dilsiz kıyas): önce türev veri kümesi, sonra yükle
mahut-act-dataset --src ~/vla_data/mahut_smoke_v1 --dst ~/vla_data/mahut_smoke_v1_act
python cloud/mahut_cloud.py upload --src ~/vla_data/mahut_smoke_v1_act --name mahut_smoke_v1_r1_act
```
Veri güncellenirse yeni ad kullanın (`..._r2`). Yalnızca `meta/`, `data/`, `videos/` yüklenir.
**Gerçek teleop verisi (`~/vla_data/mahut_multishape`) bu hat denemelerinde yüklenmedi**; yüklemeden önce karar sizin.

### Eğitim, devam, indirme
```bash
python cloud/mahut_cloud.py train --config configs/training/smolvla.yaml --run smolvla_x_01 --steps 300   # YENİ koşu
python cloud/mahut_cloud.py train --config configs/training/smolvla.yaml --run smolvla_x_01 --steps 600 --resume  # kaldığı yerden
python cloud/mahut_cloud.py ls [--run smolvla_x_01]
python cloud/mahut_cloud.py download --run smolvla_x_01              # ~/vla_runs/smolvla_x_01/checkpoints/last/pretrained_model
python cloud/mahut_cloud.py download --run smolvla_x_01 --with-training-state   # devam/taşıma için optimizer durumu dahil
modal billing report --for today --show-resources                    # GERÇEK harcama (on_tahmin_usd yalnızca ön tahmin)
```
**Asıl eğitim kaç adım?** Ayar dosyalarındaki `steps: 300` boru hattını deneyen kısa koşu içindir. Aşağıdaki adımlar
LeRobot belgelerinin önerisinden; süre ve ücret, A10'da batch 16 ile ölçülmüş kısa koşulardan hesaplandı, denenmedi:

| Politika | Adım | Tahmini süre | Tahmini ücret |
|---|---|---|---|
| SmolVLA | `--steps 30000` (öğrenme hızı takvimi 30.000 adımda biter) | 4,5 saat | 6 USD |
| ACT | `--steps 100000` | 3 saat | 5 USD |

2000 gösterim yaklaşık 400.000 karedir; batch 16 ile 30.000 adım veriyi bir kereden biraz çok görür. Son checkpoint en
iyisi olmayabilir: birkaçını `mahut-eval` ile karşılaştırın.

SmolVLA koşusunu küçük `--steps` değerleriyle bölmeyin: öğrenme hızı takvimi verilen adım sayısına göre kısalır ve
model erken yavaşlar. Yarıda kalan koşuyu **aynı** `--steps` ile `--resume` ederek sürdürün.

* Koşu adı benzersizdir: var olan koşu `--resume` olmadan HATA verir; silme/ezme yoktur.
* `--detach` ile başlar (terminal kapansa da sürer). Her fonksiyonda `timeout_min` (varsayılan 30) ve en fazla 30 dk sınırı
  (`--max-timeout-min` ile bilerek yükseltilir). `max_retries: 2`: zaman aşımı/preemption sonrası Modal aynı girdiyle
  yeniden başlatır, `train_entry.py` son checkpoint'ten sürdürür (gerçek zaman aşımıyla doğrulandı).
* Checkpoint `save_freq` adımda bir yazılır, Volume'a 45 sn'de bir ve çıkışta `commit` edilir.
* GPU: `--gpu L4`; kapasite yoksa yedekli liste `--gpu "L4,A10"` (deneme sırasında L4 kapasitesi 13 dk beklendi).
* Video okuma: `pyav` açıkça seçili (`video_backend: pyav`).
* SmolVLA: `top`→`camera1`, `wrist`→`camera2`, `empty_cameras: 1` (smolvla_base 3 kamera ile eğitildi).
* ACT: komut 5 slottan 17 boyutlu one-hot (`observation.environment_state`); türev veri kümesi gerekir.

### Colab alternatifi (Modal kredisi yokken)
`cloud/colab_train.ipynb`: depoyu git'ten çeker, Modal imajıyla aynı sürümleri kurar ve aynı `train_entry.py`'yi çalıştırır
(benzersiz koşu adı, `RESUME=True` ile son tam checkpoint'ten devam, silme/ezme yok). Veri `MyDrive/MahutKol/datasets/<ad>/`,
çıktı `MyDrive/MahutKol/runs/<koşu>/` (Volume ile aynı düzen). Colab'ı açıp ilk hücredeki ayarları doldurun, GPU çalışma
zamanı seçip tüm hücreleri çalıştırın. Hedef: Colab Pro, A100, aylık 200 işlem birimi (CU); A100 en pahalı GPU, saatlik CU'yu Kaynaklar panelinden okuyun ve iş bitince çalışma zamanını silin. Oturum koparsa `RESUME=True`.

### Yerel değerlendirme
```bash
mahut-eval --checkpoint ~/vla_runs/<koşu>/checkpoints/last/pretrained_model --episodes 5 --heldout-episodes 1 --language-scenes 1
python scripts/task/open_loop_check.py --checkpoint ... --root ~/vla_data/mahut_smoke_v1[_act] --episodes 0-9   # ezber hatası
```
Rapor `policy_stats` içinde eylem aralığı, çıkarım gecikmesi ve GPU bellek tepe noktasını verir.

### Imaj / yerel venv farkları
Aynı: Python 3.10 (Modal 3.10.17, yerel 3.10.12), torch 2.6.0, torchvision 0.21.0, lerobot 0.4.4, transformers 4.57.6,
numpy 2.2.6, av 15.1.0, datasets 4.8.5, diffusers 0.35.2, accelerate 1.15.0, safetensors 0.8.0, huggingface-hub 0.35.3.
Farklı: Modal imajında ManiSkill/SAPIEN ve `mahut_kol` YOK (yalnızca eğitim); yerel venv sistem paketlerini de görür;
ffmpeg Debian 5.1.9 (apt); yalnızca `opencv-python-headless`; torchcodec kurulu ama kullanılmıyor.

### Ölçüm tablosu (kısa denemeler, 250 scripted bölüm, batch 16)
Ayrıntılar `YAPILANLAR.md` §16.

---

## 10. 🔁 Eğitimi Kişiler Arasında Devretme (Data_Model + `cloud/devir.py`)

Arkadaşların adım adım izleyeceği kılavuz: [docs/EGITIM_DEVIR_KILAVUZU.md](docs/EGITIM_DEVIR_KILAVUZU.md).
Herkes **kendi** Modal hesabını kendi bilgisayarında kullanır (`modal setup`); token paylaşımı, profil değiştirme ya da
çoklu hesap özelliği yoktur. Model Drive'da durur, dosyalar tarayıcıdan elle yüklenip indirilir (rclone/Drive API yok).
Kod Drive'a konmaz: herkes aynı git commit'inden çalışır.

```text
Data_Model/                         # git'e girmez (yalnızca README.md izlenir)
├── sabit/sabit_v1.tar              # veri kümesi (+ACT türevi, videolar tek kopya); bir kez indirilir, değişmez
└── iterasyonlar/<hat>/iter_0002_step_010000_ali.tar   # pretrained_model + training_state + train.log + attempts.jsonl + manifest.json
```
Manifest: format sürümü, hat, iterasyon, adım, kişi (kısa ad), **parent**, politika, git commit, `configs/training` içeriği,
sabit sürümü, paket sürümleri, GPU, tur süresi, her dosyanın sha256'sı. Tar'lar sıkıştırmasız ve yalnızca
`.safetensors/.json/.jsonl/.log` düz dosyalarından oluşur; pickle, mutlak yol, `..`, sembolik/sert bağ reddedilir.

| Komut | İş |
|---|---|
| `devir.py durum --hat H` | sabit, son iterasyon, profil (kimliksiz), bu ayki harcama, sıradaki no, azami adım |
| `devir.py sabit-olustur --surum 1 --veri V [--act-veri A]` | `Data_Model/sabit/sabit_v1.tar` |
| `devir.py kur` | sabit tar'ı doğrular, kendi Volume'una yükler (özet aynıysa atlar) |
| `devir.py basla --hat H --config configs/training/act.yaml --kisi K --adim N` | ebeveynsiz ilk tur |
| `devir.py devam --hat H --kisi K --adim N [--sec dosya]` | son tar'ı doğrular, Volume'a geri yükler, hedef = mevcut adım + N |
| `devir.py paketle --hat H --kisi K` | tam checkpoint'i indirir, tar'ı üretir ve doğrular |
| `devir.py temizle --hat H [--onayla]` | paketlenmiş eski checkpoint'leri KENDİ Volume'undan siler (en sonuna dokunmaz) |

**Geri yükleme (restore):** koşu adı = hat adı ve veri adları sabit pakette sabit olduğundan `train_config.json`
içindeki mutlak yollar (`/runs/runs/<hat>/train`, `/tmp/ds/<veri>`) her hesapta aynıdır; yollar yeniden yazılmaz.
Checkpoint `/runs/<hat>/train/checkpoints/<adım>/` altına konur, `launch.json` yoksa yazılır, `checkpoints/last`
bağı gerekmez. Aynı adım Volume'da varsa özet aynıysa atlanır, farklıysa hata verilir.

**`devam` öncesi denetimler (biri başarısızsa eğitim başlamaz):** tar okunur + tüm sha256 tutar + güvenli üyeler; git
temiz (Data_Model/ hariç) ve `cloud/`, `configs/training/`, `src/mahut_kol/commands/` manifest commit'iyle aynı; Modal
imajındaki paket sürümleri manifest ile aynı; sabit sürümü ve hat eşleşir; çatallanma yok (`--sec` ile çözülür);
`--adim` kredi sınırı ve zaman aşımı tavanı içinde.

**Kredi:** `modal billing summary --json` ile bu ayki gerçek harcama (kredi + faturalanan) okunur; 30 USD'den 5 USD
güvenlik payı düşülür. Politika bazında maliyet `configs/training/*.yaml` → `maliyet` bölümündedir (SmolVLA ≈ 0,20,
ACT ≈ 0,05 USD/1000 adım + sabit pay). `save_freq`: ACT 5000 (~9 dk), SmolVLA 1500 (~13 dk).
`timeout_min` `--adim`'den hesaplanır, `--max-timeout-min` (varsayılan 90) hâlâ geçerlidir.
