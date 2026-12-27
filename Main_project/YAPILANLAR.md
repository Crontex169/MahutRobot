# 📋 MahutKol Projesinde Yapılanlar (Changelog & Aktivite Günlüğü)

Bu dosya, projenin başlangıcından bu yana gerçekleştirilen tüm araştırma, dokümantasyon, kodlama, donanım entegrasyonu ve hata giderme adımlarını kronolojik ve kategorik olarak özetler.

---

## 1. 📚 Proje İncelemesi ve Dokümantasyon Kurulumu
* **Kod Tabanı ve STL Analizi:**
  * `assets/tasarım/` altındaki 22 STL parçası incelendi; parçaların **SO-100 (SO-ARM100)** 6-DOF açık kaynaklı robot koluna ait olduğu tespit edildi.
  * Mevcut iskelet kodlar (`robots/`, `envs/`, `teleop/`, `datasets/`, `train/`, `eval/`) tarandı.
* **Resmi Kütüphane Kılavuzları Oluşturuldu (`docs/`):**
  * `docs/MANISKILL_GUIDE.md`: ManiSkill 3 / SAPIEN GPU simülasyonu, `BaseAgent`, kontrolcüler ve görev yapısı belgelendi.
  * `docs/LEROBOT_GUIDE.md`: Hugging Face LeRobot veri mimarisi (`LeRobotDataset`), ACT ve Diffusion Policy eğitim kılavuzu hazırlandı.
  * `docs/MAHUTKOL_PIPELINE.md`: CAD ➔ URDF ➔ Simülasyon ➔ LeRobot ➔ Değerlendirme veri akışı şemalaştırıldı.
  * `docs/VR_TELEOPERATION_GUIDE.md`: Meta Quest 2/3/Pro başlıkları ile 6-DoF el takibi ve ALVR/WebXR akış rehberi eklendi.
  * `docs/GAMEPAD_TELEOP_GUIDE.md`: PS4 DualShock 4 ve genel joystick tuş haritası belgelendi.
  * `docs/README.md`: Dokümantasyon merkezi için ana içindekiler tablosu oluşturuldu.

---

## 2. 🎮 PS4 Kolu (DualShock 4) ve Teleoperasyon Entegrasyonu
* **Kontrolcü Mantığı Yazıldı ([teleop_agent.py](src/mahut_kol/teleop/teleop_agent.py)):**
  * Pygame tabanlı `TeleopController` sınıfı sıfırdan implemente edildi.
  * Sol Analog (X/Y), Sağ Analog (Z/Yaw), D-Pad (Pitch/Roll) ve L2/R2 tetikleri (Gripper açma/kapatma) haritalandı.
  * Analog çubukların doğal titremelerini (drift) sıfırlamak için `deadzone = 0.08` filtresi entegre edildi.
  * Üçgen/Options tuşlarına "Bölüm Sıfırlama (Reset)", Çarpı (X) tuşuna "Başarılı Kayıt" fonksiyonları atandı.
* **Gösterim Kaydedici Tamamlandı ([record_demos.py](src/mahut_kol/teleop/record_demos.py)):**
  * Daha önce `NotImplementedError` olan `record_demonstrations` döngüsü dolduruldu.
  * Aksiyonları ortama iletme, epizotları tamponlama ve başarılı gösterimleri HDF5 formatında diske yazma altyapısı kuruldu.
* **Donanım Test Aracı Eklendi ([scripts/test_ps4.py](scripts/test_ps4.py)):**
  * Simülasyondan bağımsız, bağlı gamepad cihazlarını tespit edip anlık analog ve buton değerlerini terminalde canlı gösteren test betiği yazıldı ve kullanıcının koluyla doğrulandı.

---

## 3. 🤖 SO-100 (SO-ARM100) Robot Entegrasyonu
* **URDF Dosyası Üretildi ([assets/urdf/so100.urdf](assets/urdf/so100.urdf)):**
  * Robotun 6 eklemi (`Rotation`, `Pitch`, `Elbow`, `Wrist_Pitch`, `Wrist_Roll`, `Jaw`) doğru eksenler, atalet matrisleri ve hareket limitleriyle URDF formatında tanımlandı.
* **Konfigürasyonlar Güncellendi:**
  * [configs/robot/mahut_kol.yaml](configs/robot/mahut_kol.yaml) dosyası `so_arm100` ismi ve 6 eklemli yapıya uyarlandı.
  * [src/mahut_kol/robots/mahut_robot.py](src/mahut_kol/robots/mahut_robot.py) sınıfı SO-100 URDF ve eklem listeleriyle eşleştirildi.

---

## 4. 🕹️ İnteraktif 3D Simülasyon Araçları Geliştirildi
* **Hafif 3D Simülatör ([scripts/sim_so100_ps4.py](scripts/sim_so100_ps4.py)):**
  * Harici ağır fizik motoru gerekmeden, sadece `pygame` ile 60 FPS çalışan 3D projeksiyon motoru yazıldı.
  * SO-100 ileri kinematik modeli (FK), hareketli eklemler, çift parmaklı kıskaç, zemin ızgarası ve hedef küp çizildi.
  * Fare ile 360° kamera döndürme ve yakınlaştırma (orbit/zoom) eklendi.
  * Ekranın köşesinde her eklemin anlık açısını derece cinsinden gösteren HUD paneli kuruldu.
* **ManiSkill Yerleşik Ortam Teleoperasyonu ([scripts/teleop_maniskill_ps4.py](scripts/teleop_maniskill_ps4.py)):**
  * ManiSkill 3'ün resmi olarak desteklediği yerleşik `PickCubeSO100-v1` ve `PickCube-v1` (Franka Panda) ortamlarını doğrudan PS4 koluyla kontrol eden betik yazıldı.

---

## 5. 🛠️ Giderilen Hatalar ve Uyumluluk Düzeltmeleri
1. **Pygame Joystick Metot İsimleri:**
   * Pygame 2.x API standardına uygun olarak `get_num_axes()`, `get_num_buttons()`, `get_num_hats()` çağrıları `get_numaxes()`, `get_numbuttons()`, `get_numhats()` şeklinde düzeltildi.
2. **NumPy 2.x / OpenCV Çakışması:**
   * OpenCV (`cv2`) ve ManiSkill C-API'sinin NumPy 2.x (`2.2.6`) ile yaşadığı `_ARRAY_API not found` hatası analiz edildi.
   * [requirements.txt](requirements.txt) ve [pyproject.toml](pyproject.toml) dosyalarında `numpy<2` kuralı getirilerek çözüm belgelendi.

---

## 6. 🧩 Model ve Varlıkların Tek Dosyada / Bütünleşik Yapıda Birleştirilmesi
* **Tek Bağımsız Sahne Modeli ([assets/mahut_kol_scene.xml](assets/mahut_kol_scene.xml)):**
  * `Kol_model/robot.xml` ve `scene.xml` dosyaları hiçbir dış `<include>` bağımlılığı kalmayacak şekilde tek bir MuJoCo MJCF dosyasında birleştirildi.
  * Kameralar (`cam_top`, `cam_side`), çalışma masası, kırmızı hedef küp, yeşil bırakma kutusu ve 4-DOF + Gripper-v2 robot gövdesi tek çatı altında toplandı.
* **Tek Bağımsız Robot Modeli ([assets/mahut_kol_robot.xml](assets/mahut_kol_robot.xml)):**
  * Ortamdan bağımsız sadece robotu içeren MJCF modeli üretildi.
* **Gerçek Mesh'li URDF Üretildi ([assets/urdf/mahut_kol.urdf](assets/urdf/mahut_kol.urdf)):**
  * İlkel kutu/silindirler yerine gerçek `assets/meshes/*.stl` parçalarını ve paralel tutucuyu kullanan tam URDF dosyası oluşturuldu.
* **Yol Çözümleme ve Konfigürasyonlar:**
  * `Kol_model/meshes` sembolik bağı kurularak eski dosyalardaki bağıl yollar onarıldı.
  * `configs/robot/mahut_kol.yaml` ve `configs/task/pick_place.yaml` yeni eklem isimleri ve ortam koordinatlarına göre güncellendi.

---

## 7. 🦾 ManiSkill 3 Simülasyon Entegrasyonu ve Pick & Place Ortamı
* **URDF Dosya Yolu Uyumluluğu ([assets/urdf/mahut_kol.urdf](assets/urdf/mahut_kol.urdf)):**
  * SAPIEN 3 motorunun doğrudan yükleyebilmesi için ROS `package://mahut_kol/assets/meshes/` yolları `../meshes/` bağıl yollarına dönüştürüldü.
* **ManiSkill Robot Sınıfı Tamamlandı ([src/mahut_kol/robots/mahut_robot.py](src/mahut_kol/robots/mahut_robot.py)):**
  * `MahutRobot(BaseAgent)` sınıfı `@register_agent()` dekoratörüyle `"mahut_kol"` UID'si altında tescil edildi.
  * 4 kol eklemi (`joint1`..`joint4`) ve 2 tutucu parmak (`finger_left`, `finger_right`) için PD pozisyon ve delta kontrolcüleri (`PDJointPosControllerConfig`), keyframe pozisyonları ve çift parmak kavrama denetimi (`is_grasping`) implemente edildi.
* **Pick & Place Ortamları Kuruldu ([src/mahut_kol/envs/pick_place_task.py](src/mahut_kol/envs/pick_place_task.py)):**
  * `MahutKol-PickCube-v0`: Masa, kırmızı hedef küp, yeşil bırakma hedefi ve çoklu kameralar içeren bağımsız Pick & Place görevi kaydedildi.
  * `PickCubeMahutKol-v1`: ManiSkill 3 yerleşik masaüstü görevine `mahut_kol` robotu entegre edildi.
* **İnteraktif Simülasyon ve Görselleştirme Aracı ([scripts/sim_mahut_kol.py](scripts/sim_mahut_kol.py)):**
  * İster interaktif GUI penceresi (`--render-mode human`), ister video/resim kaydı (`--render-mode rgb_array`, `--save-video`, `--save-snapshot`) alabilen test betiği yazıldı.
  * Robotun masadaki küpe uzanıp kavrama sekansı başarıyla koşturulup `docs/mahut_kol_maniskill_sim.png` ve `docs/mahut_kol_reach.png` görselleri üretildi.
* **URDF Doğrulama Aracı Tamamlandı ([scripts/check_urdf.py](scripts/check_urdf.py)):**
  * SAPIEN 3 üzerinde link hiyerarşisini, aktif eklemleri ve limitleri doğrulayan test aracı hazırlandı.

---

## 8. 🎯 Özel Görev (Custom Task: PushCube) Modülü Oluşturuldu
* **ManiSkill 3 Özel Görev Sınıfı Eklendi ([src/mahut_kol/envs/push_cube_task.py](src/mahut_kol/envs/push_cube_task.py)):**
  * `MahutKolPushCubeEnv(BaseEnv)` sınıfı `@register_env("MahutKol-PushCube-v0")` ile tescillendi.
  * Masaya 3cm dinamik kırmızı küp (`cube`) ve kinematik hedef halkası (`goal_region`) yerleştirildi.
  * Epizot başında robot çalışma pozisyonuna ve küp hafif rassal koordinatlara konumlandırıldı.
  * End-effector, küp ve hedef pozisyonlarını kapsayan ek durum gözlemleri (`_get_obs_extra`, 29 boyutlu state) entegre edildi.
  * Başarı kriteri (`evaluate`) ve RL eğitimine uygun iki aşamalı ödül fonksiyonu (`compute_dense_reward`) yazıldı.
* **Görselleştirici ve Simülasyon Çalıştırıcı ([scripts/sim_custom_task.py](scripts/sim_custom_task.py)):**
  * PS4/Gamepad teleoperasyon, otomatik sinüs testi (`--mode sine`) ve anlık görsel alma (`--save-snapshot`) destekli betik eklendi.
  * Özel görevin simülasyon çıktısı [docs/mahut_kol_push_cube.png](docs/mahut_kol_push_cube.png) olarak belgelendi.
* **Birim Testler Genişletildi ([tests/test_custom_task.py](tests/test_custom_task.py)):**
  * `MahutKol-Minimal-v0` geriye dönük uyumluluk testi, `MahutKol-PushCube-v0` gözlem/aksiyon boyutu, ödül ve hedef başarı koşulunu doğrulayan testler yazıldı ve 9/9 başarıyla geçti.

---

## 9. 🚀 Yeni Robot Kol Modeli Entegrasyonu (5-DOF + Gripper)
* **Yeni CAD / MJCF Modelinin Sisteme Dahil Edilmesi (`assemble_new` Entegrasyonu):**
  * Robot koluna 100mm Lazy-Susan rulmanlı ve `joint0` taban dönüş motorlu (`base_rotate`) yeni gövde eklendi; kol 4-DOF'tan 5-DOF'a (taban yaw, omuz pitch, dirsek pitch, bilek pitch, bilek roll) ve 2 parmak paralel kıskaç ile toplam 7 aktif ekleme yükseltildi.
  * 5 adet yeni taban mesh dosyası (`base_rotate-v1_*.stl`) `assets/meshes/` dizinine aktarıldı.
  * Bağımsız robot modeli (`assets/mahut_kol_robot.xml`) ve ManiSkill için optimize edilmiş MJCF (`assets/mahut_kol_maniskill.xml`) güncellendi.
  * Çalışma masası, kırmızı küp ve hedef alanını içeren simülasyon sahnesi (`assets/mahut_kol_scene.xml`) yeni robot kinematiğine uyarlandı.
* **Matematiksel Birebir URDF Üretimi ([assets/urdf/mahut_kol.urdf](assets/urdf/mahut_kol.urdf)):**
  * `scripts/generate_exact_urdf.py` aracı yenilendi; MuJoCo modelinden gerçek kütle, kütle merkezi ve atalet tensörlerini (`inertial`) ve eklem sınırlarını çekerek SAPIEN uyumlu 10 link ve 7 aktif eklemli URDF üretildi ve `scripts/check_urdf.py` ile doğrulandı.
* **Robot ve Görev Sınıflarının Güncellenmesi:**
  * [configs/robot/mahut_kol.yaml](configs/robot/mahut_kol.yaml): 5 kol eklemi ve kıskaç için güncel tork limitleri, servo PID kazançları ve başlangıç pozisyonu yapılandırıldı.
  * [src/mahut_kol/robots/mahut_robot.py](src/mahut_kol/robots/mahut_robot.py): `MahutRobot` sınıfı 7 eklemli yeni modele uyarlandı.
  * [src/mahut_kol/envs/minimal_task.py](src/mahut_kol/envs/minimal_task.py) ve [push_cube_task.py](src/mahut_kol/envs/push_cube_task.py): Başlangıç pozisyonları ve durum gözlem boyutları (31-dim) güncellendi.
  * [src/mahut_kol/envs/pick_cube_task.py](src/mahut_kol/envs/pick_cube_task.py): Ters kinematik (IK/FK) hesaplayıcı ve otonom gösterim (scripted policy) içeren Pick & Place ortamı (`MahutKol-PickCube-v1`) eklendi.
* **Teleoperasyon ve Araçların Genişletilmesi:**
  * [src/mahut_kol/utils/teleop_ps4.py](src/mahut_kol/utils/teleop_ps4.py): 7 boyutlu aksiyon haritalaması yapıldı (Sol stick: `joint0`/`joint1`, Sağ stick: `joint2`/`joint3`, D-Pad/Droll: `joint4`, Tetikler: Kıskaç).
  * Yeni analiz ve eğitim araçları eklendi: `scripts/test_robot.py` (eklem limit testi), `scripts/load_test.py` (statik taşıma kapasitesi analizi), `scripts/collect_demos.py` (LeRobot veri kümesi toplayıcı), `scripts/train_smolvla.sh` (SmolVLA eğitim başlatıcı).
* **Test Doğrulaması:**
  * [tests/test_custom_task.py](tests/test_custom_task.py) ve [tests/test_teleop.py](tests/test_teleop.py) güncellendi; 11 birim testin tamamı (11/11) hatasız geçti.

---

## 10. ⚡ Donanım Spesifikasyonu (FT5330M & ESP32-S3) ve Fizik Motoru Dengeleme
* **Fiziksel Donanım Dokümantasyonu Eklendi ([docs/DONANIM_BILGILERI.md](docs/DONANIM_BILGILERI.md)):**
  * **Feetech FT5330M 35Kg (7.4V)** motor verileri (stall torku: 35 kg·cm = 3.432 Nm, stall akımı: ~3.5A, gerilim sınırları) belgelendi.
  * **ESP32-S3-N16R8** kontrolcü kartı (16MB Flash, 8MB PSRAM, MCPWM servo kontrolü, Wi-Fi/BLE) entegrasyonu açıklandı.
  * Kramayer-pinyon mekaniği ($m=0.8$, $z=18$, $r=7.2\text{mm}$) üzerinden teorik 477 N kuvvet ile fiziksel emniyetli kavrama kuvveti (15 N) arasındaki Sim-to-Real ilişkisi belgelendi.
* **Kıskaç Kontrolcü Parametreleri Dengeledi ([src/mahut_kol/robots/mahut_robot.py](src/mahut_kol/robots/mahut_robot.py)):**
  * Kol eklemlerinde FT5330M'nin gerçek stall torku (`3.432 Nm`) korunarak kıskaç kuvvet limiti `477.0 N`'dan gerçekçi ve emniyetli `15.0 N`'a, sertlik `2000.0`'dan `150.0`'a, sönümleme `15.0`'a çekildi.
  * Kıskaç kapandığında veya küp sıkıştırıldığında oluşan aşırı reaksiyon kuvvetlerinin kolu geriye savurması engellendi.
* **URDF İç Çarpışmaları Temizlendi ([assets/urdf/mahut_kol.urdf](assets/urdf/mahut_kol.urdf)):**
  * `gripper_gear_link` içindeki hatalı `<collision>` kaldırıldı; parmakların iç dişli parçasına çarparak `joint4` bilek dönüşünü kendi kendine döndürmesi (%90+ sarsıntı) tamamen giderildi.
  * `scripts/generate_exact_urdf.py` güncellenerek gelecekteki üretimlerde dahili dişli ve mekanizma parçalarının collision alması engellendi.
* **Scripted Actions ve Veri Toplama Boyut Uyumluluğu:**
  * [src/mahut_kol/envs/pick_cube_task.py](src/mahut_kol/envs/pick_cube_task.py) içindeki `scripted_actions` 7 eklemli modele tam uyarlanarak 7-boyutlu (`np.r_[q, 0, finger, finger]`) eylem üretir hale getirildi; `collect_demos.py` güncellendi.
* **Doğrulama:**
  * Tüm birim testler (11/11) ve kıskaç dinamik kararlılık testleri başarıyla doğrulandı.

---

## 11. 🛡️ Küp Tutma Sırasında Kolun Kayması (Drifting) ve Küpün Düşmesi Sorununun Çözümü
* **Kök Neden Tespiti (Root Cause Analysis):**
  1. **`pd_joint_delta_pos` Kontrolcüsünün Hedef Hafızası Olmaması (`use_target=False`):** ManiSkill'in bu modunda `target_qpos = current_qpos + action` formülü çalışır. Tetik veya analog çubuk bırakıldığında (`action = 0`), hedef pozisyon anlık mevcut açıya eşitlenir ($e = \text{target} - \text{current} = 0$). Pozisyon hatası sıfırlandığı için PD motor torku **0 Nm**'ye düşer; kıskaç küpü sıkıştırmayı anında bırakır ve küp yerçekimiyle düşer. Kol da yerçekimi/temas itmesiyle her adımda itildiği açıyı yeni hedef kabul ederek yana/aşağı doğru pasif olarak kayar (passive drifting).
  2. **Eklem Hedef Aşımı (Target Wind-Up):** Tetik basılı tutulduğunda `_target_qpos` eklem limitlerini aşarak $-10\text{ rad}$ veya $+12\text{ rad}$ gibi aşırı değerlere fırlamakta, bu da PhysX temas çözücüsünde binlerce Newtonluk temas reaksiyon kuvveti oluşturup kolu masada savurmaktaydı.
  3. **Küpün Düşük Sürtünmesi:** `actors.build_cube` varsayılan sürtünmesi ($0.3$) ıslak teflon gibi davranmaktaydı; katı parmaklar en ufak titreşimde küpü kaydırmaktaydı.
  4. **Z-Kot Masa Penetrasyonu:** Robot masanın $3.6\text{ cm}$ içine gömülerek (`z = 0`) başlatıldığı için gövde masayla temas halinde reaksiyon kuvveti üretiyordu.
* **Uygulanan Çözümler:**
  * **`pd_joint_target_delta_pos` Moduna Geçildi:** `use_target = True` yapıldı. Artık tetik veya analog bırakıldığında (`action = 0`), hedef pozisyon kilitli kalır ($\Delta q = 0$). Kontrolcü tam torkla küpü sıkıştırmaya ve kolu havada sabit tutmaya devam eder.
  * **Target Clamping Eklendi:** Her simülasyon adımında `controller._target_qpos` değeri robotun gerçek eklem limitlerine (`agent.robot.get_qlimits()`) sınırlandırıldı (clamp). Wind-up patlaması ve geri dönüş gecikmesi tamamen engellendi.
  * **Küp Sürtünmesi Arttırıldı:** Küp temas geometrisine silikon/kauçuk kavrama sürtünmesi ($\mu_{\text{static}} = 2.0, \mu_{\text{dynamic}} = 2.0$) atandı.
  * **Z-Kot ve Self-Collision Düzeltildi:** Taban yüksekliği `sapien.Pose(p=[0, 0, 0.0558])` olarak düzeltildi ve `MahutRobot.disable_self_collisions = True` yapıldı.
  * **Teleoperasyon Betiği ([scripts/teleop_maniskill_ps4.py](scripts/teleop_maniskill_ps4.py)):** Hem MahutKol (7 DoF) hem SO-100 (6 DoF) için SAPIEN 3 `set_drive_properties` motor tork güvenliği ve klavye/gamepad eşleşmeleriyle yeniden yapılandırıldı.
* **Doğrulama Sonuçları:**
  * **MahutKol Kayma Testi:** 50 adım boyunca havada sıfır eylemle tutulduğunda eklem kayması: **`0.00000589 rad`** (neredeyse sıfır).
  * **SO-100 Kayma Testi:** 50 adım boyunca havada tutulduğunda kayma: **`0.000001 rad`**.
  * **Birim Testler:** 11/11 birim test başarıyla geçti.

---

## 12. 🔄 Model Yapılandırmasının Özel Modele (MahutKol 5-DOF + Kıskaç) Tam Geçirilmesi
* **Kök Neden:**
  * Kod tabanında ve teleoperasyon betiğinde (`scripts/teleop_maniskill_ps4.py`) varsayılan ortam olarak SO-100 robotu (`PickCubeSO100-v1`) kalmıştı; ayrıca proje rehberinde robot modeli hatalı olarak SO-100 olarak anılmaktaydı.
* **Yapılan Düzeltmeler:**
  1. **Teleoperasyon Betiği ([scripts/teleop_maniskill_ps4.py](scripts/teleop_maniskill_ps4.py)):**
     * Varsayılan ortam `--env-id` değeri doğrudan kullanıcının özel robot modeli olan `MahutKol-PickCube-v1` yapıldı.
     * Konsol raporları ve kontroller 7-DOF MahutKol (`joint0`..`joint4` + `finger_left`/`finger_right`) modelini birincil kabul edecek şekilde güncellendi.
  2. **Veri Toplama ve Değerlendirme Betikleri:**
     * `src/mahut_kol/teleop/record_demos.py` ve `src/mahut_kol/eval/evaluate_policy.py` içerisindeki varsayılan ortam `MahutKol-PickCube-v1` olarak güncellendi.
     * `configs/task/pick_place.yaml` içindeki `env_id` değeri `MahutKol-PickCube-v1` ile senkronize edildi.
  3. **Dokümantasyon Temizliği ([PROJE_REHBERI.md](PROJE_REHBERI.md)):**
     * SO-100 tabanlı eski ifadeler kaldırıldı; projenin kullanıcının kendi özel 5-DOF kol + 2-parmak paralel kıskaçlı modeli, FT5330M servo motorları ve ESP32-S3 mimarisi üzerinde çalıştığı netleştirildi.
     * Proje ağacı ve hızlı başlangıç komutları güncel MahutKol araçlarıyla (`teleop_maniskill_ps4.py`, `sim_custom_task.py`, `view_mujoco.py`, `collect_demos.py`, `train_smolvla.sh`) güncellendi.
  4. **Doğrulama:**
     * Tüm birim testler (11/11) ve ortam başlatma testleri başarıyla doğrulandı.

---

## 13. 🎮 Teleoperasyon Kodlarının `Teleoperasyonlar/` Klasöründe Toplanması
* **Yapılan İşlemler:**
  1. **Yeni Klasör:** Proje kök dizininde `Teleoperasyonlar/` klasörü açıldı.
  2. **Taşınan ve Merkezi Hale Getirilen Kodlar:**
     * `Teleoperasyonlar/teleop_maniskill_ps4.py`: PS4 / Gamepad ve klavye ile canlı simülasyon kontrolü sağlayan ana teleoperasyon betiği.
     * `Teleoperasyonlar/test_ps4.py`: Gamepad eksen ve buton donanım test aracı.
     * `Teleoperasyonlar/record_demos.py`: Teleoperasyonla insan gösterimi (demonstration) toplayıp HDF5 formatına kaydedici.
     * `Teleoperasyonlar/teleop_agent.py`: Pygame tabanlı Kartezyen `TeleopController` sınıfı.
     * `Teleoperasyonlar/teleop_ps4.py`: 7-DoF eklem uzayı delta pozisyon `MahutPS4Controller` sınıfı.
     * `Teleoperasyonlar/__init__.py`: Python paketi olarak dışa aktarım desteği.
     * `Teleoperasyonlar/README.md`: Hızlı başlangıç komutları ve PS4/klavye tuş haritası dokümantasyonu.
  3. **Geriye Dönük Uyumluluk:**
     * `scripts/teleop_maniskill_ps4.py` ve `scripts/test_ps4.py` yönlendirici (forwarder) betikler haline getirildi.
     * `src/mahut_kol/utils/teleop_ps4.py` ve `src/mahut_kol/teleop/` modülleri `Teleoperasyonlar/` paketini dışa aktaracak şekilde köprülendi; mevcut testlerin ve importların kesintisiz çalışması sağlandı.

---

## 14. 🎙️ Yerel (Offline) Türkçe Speech-to-Text ve Robot Komut Çözücü Modülü
* **Geliştirilen Mimari ve Bileşenler (`src/mahut_kol/speech/`):**
  1. **Komut Çözücü ve Normalizasyon ([command_parser.py](src/mahut_kol/speech/command_parser.py)):**
     - Türkçe büyük/küçük harf (`İ`/`i`, `I`/`ı`) normalizasyonu (`turkish_lower`).
     - Morfolojik ek çözümleme (akkusatif, yönelme, tamlayan ekleri: "küpü", "silindirin", "prizmaya", "sağına", "önüne").
     - Renkler (`red`, `green`, `blue`), şekiller (`cube`, `cylinder`, `triangular_prism`), uzamsal yönler (`FRONT`, `BACK`, `LEFT`, `RIGHT`, `TOP`) ve eylemler (`pick_and_place`, `pick`, `push`) için deterministik slot extraction kural tabanı.
     - `multi_shape_task.py` ortamının nesne kimlikleri ve hedef slot formatlarıyla (`green_cylinder_RIGHT` vb.) tam uyumlu JSON çıktısı.
  2. **Ses Kayıt Modülü ([audio_recorder.py](src/mahut_kol/speech/audio_recorder.py)):**
     - 16 kHz Mono ses standardı (`sounddevice` + `numpy`).
     - Hem Bas-Konuş (Push-to-Talk) hem de Enerji Tabanlı Sessizlik Tespiti (VAD) kayıt modları.
     - Root iznine gerek kalmadan `~/.local/lib/libportaudio.so.2` kütüphanesini otomatik keşfeden PortAudio dinamik bağlama kancası.
  3. **STT Motoru ([stt_engine.py](src/mahut_kol/speech/stt_engine.py)):**
     - `faster-whisper` CTranslate2 model sarmalayıcısı (`language="tr"`).
     - Otomatik donanım seçimi: RTX 4060 GPU üzerinde CUDA `float16`, arıza/OOM durumunda otomatik CPU `int8` fallback desteği.
  4. **Orkestrasyon Sınıfı ([voice_commander.py](src/mahut_kol/speech/voice_commander.py)):**
     - Ses yakalama, transkripsiyon ve komut çözümlemeyi tek bir uçtan uca arayüzde birleştiren ana sınıf (`listen_and_parse`, `process_text`, `process_audio_file`, `run_interactive_loop`).
  5. **Canlı Doğrulama Aracı ([scripts/test_voice_command.py](scripts/test_voice_command.py)):**
     - CLI üzerinden `--mode text`, `--mode push_to_talk`, `--mode vad` ve `--mode file` seçenekleriyle renkli formatta canlı test aracı.
* **Test ve Doğrulama:**
  - 4 yeni birim ve entegrasyon test modülü yazıldı (`test_command_parser.py`, `test_audio_recorder.py`, `test_stt_engine.py`, `test_voice_commander.py`).
  - Projedeki toplam 71 birim testin tamamı (`python3 -m unittest discover -s tests`) hatasız geçti.

---

## 15. 🗣️ VLA Eğitim Verisi Toplama Hattı (Çok Şekilli İlişkisel Yerleştirme)
Ayrıntılar: [docs/VLA_GOREV_TANIMLARI.md](docs/VLA_GOREV_TANIMLARI.md), [PROJE_REHBERI.md](PROJE_REHBERI.md) §8.

* **Aşama 1 – Ortam ([multi_shape_task.py](src/mahut_kol/envs/multi_shape_task.py), [kinematics.py](src/mahut_kol/robots/kinematics.py)):**
  * URDF'ten saf numpy FK/IK yazıldı; SAPIEN TCP pozuyla farkı < 1e-5 m. Kol düzlemi joint0 ekseninden (−0.0037, −0.0323) yanal −1.14 cm kaçık; yaklaşma yönü joint4 ekseni (link4 x'inden 10° eğik).
  * Çalışma alanı FK örnekleme + IK doğrulamasıyla hesaplandı ([compute_workspace.py](scripts/compute_workspace.py), [workspace_map.txt](docs/workspace_map.txt)): MahutKol tam aşağı bakarak yalnızca tabana çok yakın erişebiliyor; kavrama düşeyden 45–55° eğik. Yeni alan x ∈ [0.10, 0.22], y ∈ [−0.16, 0.12] (eski SO-100 değerleri x 0.12–0.22, y ±0.10). `ROBOT_REST_QPOS` MahutKol'a göre yeniden hesaplandı.
  * Δ 0.045 → 0.06 m; başarı toleransı xy 0.025 m (komşu yön bölgeleri örtüşmez), `MIN_PAIRWISE_DISTANCE` 0.05 → 0.065 m (açık parmak payı).
  * TOP + üçgen prizma referansı Türkçe `ValueError`; 336 geçerli komut doğrulandı. Hedef noktası boş ve çalışma alanında tutuluyor.
  * Başarı = yerleşti (xy + z + dik) ∧ bırakıldı (parmak açık, temas yok) ∧ 3 adım durağan. `max_episode_steps` 600.
  * Kameralar: `front` (operatör tarafında, görüntü sağı = +y = RIGHT) + `wrist` (TCP'ye monte), ikisi 224×224; yön etiketli görsel [docs/vla_kameralar.png](docs/vla_kameralar.png).
  * Spawn yaw'ı kol yönüne hizalı (küp 90°, prizma 120° simetri, ±15° gürültü); `object_poses` seçeneğiyle sahne birebir kurulabiliyor (değerlendirme dil testi için).
  * `tests/test_multi_shape_task.py`'deki prizma + TOP örneği yeni kural gereği silindir referansla değiştirildi.
* **Aşama 2 – Komut katmanı ([src/mahut_kol/commands/](src/mahut_kol/commands)):** `Command` (parser JSON ↔ reset options), İngilizce şablon + seed'li paraphrase, 5 sayısal slot, kapsama garantili ve devam ettirilebilir `BalancedCommandQueue`, 30 komutluk sabit held-out ([heldout_commands.json](configs/commands/heldout_commands.json)), queue/text/voice komut kaynakları (geçersiz komutta bölüm başlamaz).
* **Aşama 3 – Telefon teleopu ([phone_webxr.py](src/mahut_kol/teleop/phone_webxr.py)):** Side_project'e dokunmadan FastAPI/uvicorn WebSocket protokolü ManiSkill'e uyarlandı; eğim kısıtlı DLS IK, eksen eşlemesi (telefon ileri → −x, sağ → +y, yukarı → +z), kırpma, adım sınırı, EMA, debriyaj, parmak-masa koruması. Cihazdan bağımsız `ActionSource` (telefon, PS4/klavye, scripted). Sayfa kopyası [web/index.html](src/mahut_kol/teleop/web/index.html) görev talimatını gösteriyor.
* **Aşama 4 – Kayıt ([record_vla_demos.py](scripts/record_vla_demos.py), [src/mahut_kol/recording/](src/mahut_kol/recording)):** LeRobotDataset (0.4.4) doğrudan yazılıyor; var olan veri kümesine ekleme doğrulandı, şema uyuşmazlığında dokunmadan hata. Sidecar `mahut_episodes.jsonl`. Enter/R/Q onayı.
* **Aşama 5 – Scripted demolar ([scripted_policy.py](src/mahut_kol/envs/scripted_policy.py), [generate_scripted_demos.py](scripts/generate_scripted_demos.py)):** yaklaş-kavra-kaldır-taşı-indir-bırak-geri çekil; eğim {50, 45, 55}° içinden seçiliyor, bırakmada kıskaç kısmen açılıyor. Bilek roll telafisi denendi, parmakları masaya indirdiği için kapalı. Başarı oranı ve hata nedenleri raporlanıyor.
  * Ölçüm (60 bölüm, 2 distractor): 66 denemede 60 başarı (%91). Hatalar: IK erişilemez 5 (4 alma, 1 bırakma), yerleştirme ıskası 1. Prizma + TOP en zayıf hücre (4/7). Çalıştırılabilen planlarda başarı 60/61. Hız ~8 s/bölüm (iki kamera render + video kodlama dahil). 60 bölümlük küme `validate_dataset.py` ile doğrulandı: 9561 kare, tüm kapsama hücreleri dolu, held-out sızıntısı yok.
* **Aşama 6 – Doğrulama ([validate_dataset.py](scripts/validate_dataset.py)):** şema, kare sayıları, NaN, video okunabilirliği (pyav), sidecar tutarlılığı, kapsama tabloları, held-out sızıntısı.
* **Aşama 7 – Değerlendirme ([eval_policy.py](scripts/eval_policy.py)):** 7 boyutlu state (`qpos[:, :6]` hatası düzeltildi), iki kamera, komut JSON'undan reset; nesne/yön ve held-out başarısı, aynı sahne + farklı komutla dil duyarlılığı. `--policy scripted` duman testi.
* **Testler:** 139 test geçiyor (yeni: `test_vla_env_rules`, `test_commands`, `test_phone_teleop`, `test_recording`, `test_scripted_pipeline`).
* **Notlar:** `numpy 2.2.6` lerobot venv'inde sorun çıkarmadı. Yerelde torchcodec FFmpeg kütüphanelerini bulamıyor; video okumada `pyav` kullanılıyor. `scripts/train_smolvla.sh` hâlâ eski PickCube veri kümesine bağlı (eğitim bu görevin kapsamı dışında).

## 16. ☁️ Modal Eğitim Hattı ve Uçtan Uca Kısa Deneme (2026-11-09)
Kullanım: [PROJE_REHBERI.md](PROJE_REHBERI.md) §9. Amaç iyi model değil, **verinin Modal'da eğitilebildiğinin ve çıkan checkpoint'in yerelde kapalı çevrim çalıştığının kanıtı**.

* **Deneme veri kümesi:** `~/vla_data/mahut_smoke_v1` (repo `local/mahut_smoke_v1`), 250 scripted bölüm, 39 895 kare, 269 denemede %92,9 başarı, ~8–9,7 sn/bölüm (yaklaşık 36 dk). `validate_dataset.py` geçti: tüm kapsama hücreleri dolu (manipüle nesne × yön en az 4), held-out sızıntısı yok, 20 bölümün videosu okundu. Hatalar: IK erişilemez 14, yerleştirme ıskası 4, kavrama 1.
* **Teleop / scripted uzunluk farkı:** scripted 154–181 adım (ort. 159,6 = 8,0 sn, neredeyse sabit); teleop (`mahut_multishape`, şu an 3 bölüm) 294–424 adım (ort. 376 = 18,8 sn). Teleop ~2,4× uzun ve değişken (duraklama, düzeltme). Davranış değiştirilmedi.
* **Hat ([cloud/](cloud)):** Modal imajı yerel sürümlerle aynı sabitlenmiş paketlerle (torch 2.6.0, lerobot 0.4.4, transformers 4.57.6, numpy 2.2.6, av 15.1.0 …; Python 3.10.17 vs yerel 3.10.12; ffmpeg 5.1.9; Modal imajında SAPIEN/ManiSkill yok). Volume'lar `mahut-datasets`, `mahut-runs` (HF önbelleği dahil). Yükleme/indirme/başlatma [mahut_cloud.py](cloud/mahut_cloud.py); koşu ve devam mantığı [train_entry.py](cloud/train_entry.py); ayarlar [configs/training/](configs/training). Var olan veri/koşu adı hata verir, silme yok.
* **Politikalar:** SmolVLA (`lerobot/smolvla_base`, `front→camera1`, `wrist→camera2`, `empty_cameras=1`); ACT (dilsiz, 17 boyutlu one-hot `observation.environment_state`). ACT için **türev veri kümesi** seçildi ([make_act_dataset.py](scripts/make_act_dataset.py)): lerobot 0.4.4 ENV girdisini yalnızca `observation.environment_state` sütunundan alır; sarmalayıcı `make_dataset/__getitem__` monkeypatch'i gerektirir (sürüme kırılgan), türev küme ise standart `lerobot-train` ile yamasız çalışır. Kaynak değişmez, videolar sabit bağlantıyla paylaşılır.
* **Doğrulanan riskler:** (1) `command.slots` (int64, `observation.` öneksiz) `dataset_to_policy_features` tarafından atlanıyor; batch'te kalıyor ama stats/collate/politika hatası vermedi (iki politikada da). (2) smolvla_base yapılandırması state shape (6,) ve 3 kamera taşıyor; eğitimde kaydedilen config'te state (6,) kalıyor, gerçek veri 7 boyutlu (pad edildiği için sorunsuz çalıştı ve eval hatasız). (3) Video arka ucu `pyav` açıkça seçili. (4) Modal Volume'da `checkpoints/last` sembolik bağı sorunsuz; yine de devam mantığı sayısal checkpoint klasörlerini tarar.
* **Kesilme/devam:** `Retries` + sabit `launch_id`. 1 dk timeout'lu ACT koşusunda gerçek zaman aşımı iki kez yaşandı, koşu her seferinde son checkpoint'ten (500, 800) devam edip 800 adımı tamamladı.

### Ölçümler (batch 16; maliyet sütunu = liste fiyatı × süre ÖN TAHMİNİDİR, aşağıdaki gerçek faturaya bakın)
| Koşu | GPU | Adım | Süre (konteyner) | Adım/sn | Tahmini maliyet | Loss |
|---|---|---|---|---|---|---|
| act_duman_01 | L4 | 300 | 68 sn | 9,8 | $0,015 | 25,4 → 2,68 |
| act_duman_01 devam | A10 | 300→500 | 58 sn | 9,4 | $0,018 | 2,57 → 2,17 (adım sayacı 320'den devam) |
| smolvla_duman_01 | A10 | 300 | 204 sn | 1,88 | $0,063 | 0,224 → 0,056 |
| smolvla_duman_01 devam | A10 | 300→400 | 87 sn | 1,92 | ~$0,027 | 0,051 → 0,054 |
| act_timeout_01 (1 dk timeout, 3 deneme) | A10 | 800 | ~140 sn | 9,3 | ~$0,04 | – |
| act_ezber_01 (10 bölüm) | A10 | 3000 | 369 sn | 9,9 | $0,114 | 25 → 0,373 |
| smolvla_ezber_01 (10 bölüm) | A10 | 2000 | 1135 sn | 1,90 | $0,351 | 0,357 → 0,008 |

**Gerçek harcama** (`modal billing report --for today --show-resources`, 2026-11-09): toplam **$0,749** = A10G $0,620 + L4 $0,016 + CPU $0,092 + bellek $0,019 + ağ $0,002 (ön tahminim $0,63 idi; fark açılış/model yükleme süresi, kesilen denemeler ve gerçek CPU/RAM). Örn. smolvla_ezber_01 gerçek $0,392 (tahmin $0,351), 1 dk timeout'lu act_timeout_01 gerçek ≈ $0,147 (tahmin ~$0,04). `modal billing summary` aylık: hesaplama $0,75, Volume $0,70 (ücretsiz depolamayla sıfırlanıyor), krediyle ödenen: fatura $0. Tahmin için çarpan ≈ 1,2 kullanın. Raporlanan `on_tahmin_usd` yalnızca ön tahmindir.
Not: L4 kapasitesi bir denemede 13 dk bulunamadı (ücret işlemez); iş durdurulup yedekli `"L4,A10"` listesiyle yeniden başlatıldı, sonraki tüm koşular A10'da çalıştı.

**Ezber (açık çevrim, ilk 10 bölüm, 10 adımlık eylem parçası, MAE rad):** ACT ezber 0,023, SmolVLA ezber 0,019; ortalama-eylem tabanı 0,187, sıfır eylem 0,442. Duman checkpoint'leri: ACT (500 adım) 0,093, SmolVLA (300 adım) 0,056. Yani loss düşüşü veri/normalizasyon/eylem eşlemesinde hata olmadığını gösteriyor (model tabanın ~%10'una iniyor).

### Yerel kapalı çevrim (RTX 4060 8 GB)
Dört checkpoint (ACT/SmolVLA × duman/ezber) `eval_policy.py` ile 5 eğitim komutu bölümü (duman olanlarda + 1 held-out + 1 dil sahnesi) hatasız tamamlandı; hepsi **başarı 0/5** (beklenen: yeni sahneler, çok kısa eğitim). Eylemler sonlu, eklem aralıklarında (ör. joint1 0,04–1,79; parmak 0–0,062). Kamera adı/boyut/normalizasyon ve komut girdisi hatası yok.
* Bellek: SmolVLA çıkarım torch tepe 925 MiB (ayrılan 958), tüm GPU (SAPIEN + masaüstü dahil, boşta 577) tepe 1860 MiB; ACT 227 MiB, toplam 1160 MiB.
* Hız: simülasyon dahil döngü SmolVLA ~125 adım/sn, ACT ~250 adım/sn (hedef 20 Hz); eylem parçası hesaplanan adımda tek seferlik sıçrama SmolVLA ≈ 370 ms, ACT ≈ 170–230 ms (50 adımda bir).
* `eval_policy.py` düzeltmeleri: ACT için one-hot girdi (eğitimle aynı `commands/onehot.py`), SmolVLA kamera eşlemesi checkpoint'teki ön işlemciden (çift eşleme yok), `policy_stats` (eylem aralığı, gecikme, GPU belleği), `--checkpoint latest` artık `~/vla_runs` altındaki en yenisi.

### Fizibilite notları (doğrulanmadı = belirtildi)
* **pi0 ailesi yerelde:** Hugging Face model kartları pi0_base ve pi05_base için "4B params", F32 gösteriyor (bellek gereksinimi yazmıyor). bf16'da yalnızca ağırlıklar ≈ 8 GB: 8 GB'lık 4060'a sığmaz (SAPIEN ve aktivasyonlar ayrı). Yerel çıkarım için nicemleme ya da daha büyük GPU gerekir; denenmedi.
* **Modal'da SAPIEN render:** Modal dokümanları yalnızca CUDA/hesaplama destekliyor; Vulkan/OpenGL/EGL (başsız render) için bir ifade yok. **Test edilmedi**; sim değerlendirmesi Modal'da kurulmadı (yerel yol engelli değil).
* Yerel eğitim hatları (A10) SmolVLA ~1,9 adım/sn: smolvla_base için 2000 bölümlük tam eğitim tahmini aşağıdaki bitiş raporunda.

### Bağımsız inceleme sonrası düzeltmeler
* **Yarım checkpoint:** `train_entry.checkpoint_is_complete`: `pretrained_model/{model.safetensors,train_config.json}` + `training_state/{training_step.json, rng_state.safetensors, optimizer_state.safetensors, optimizer_param_groups.json}` ve zamanlayıcı kullanılıyorsa `scheduler_state.json`. ACT zamanlayıcı kullanmaz (ölçüldü: ACT'te `scheduler_state.json` YOK), bu yüzden bu dosya koşullu aranır. Eksikse bir önceki tam checkpoint'e düşülür; hiç tam yoksa yeni deneme klasörü açılır (yarım klasör silinmez).
* **Hard link:** `make_act_dataset.py` artık yalnızca `videos/` dosyalarını bağlar; `meta/` ve sidecar'lar kopyalanır. Önceki sürümle `~/vla_data/mahut_multishape` üzerinde yapılan ACT türev denemesinde (scratchpad `act_test/`) `mahut_episodes.jsonl`, `command_queue_state.json`, `meta/*` kullanıcının gerçek verisine **hard link** olarak bağlanmıştı (veriye yazılmadı, hasar yok; o klasöre dokunulmuyor). `~/vla_data/mahut_smoke_v1_act` ise kendi smoke verimle aynı şekilde bağlı (yalnızca benim verim).
* **Kalıcı hata:** config/veri/koşu adı hatası (`FileNotFoundError`, `FileExistsError`, `ValueError`, `KeyError`) ya da ilk adımdan önce çıkış (rc≠0 ve hiç adım yok) artık yeniden denenmez (`status: failed_permanent`, yerel çıkış kodu 1). Adım atıldıktan sonraki hatalar (OOM, kesinti) hâlâ retry + checkpoint'ten devam. Sınır: ilk adımdan önceki geçici hatalar (ör. ağ) da kalıcı sayılır, elle yeniden başlatılır.
* **Testler:** `test_cloud_train_entry` (checkpoint tamlığı, ACT/SmolVLA, yarım checkpoint düşüşü), `test_mahut_cloud` (var olan koşu/veri adı, timeout tavanı, detach+GPU env, indirme koruması), `test_make_act_dataset` (yalnızca video bağı).
* **Checkpoint boyutu ve Drive ile taşıma:** ACT 592 MB (pretrained_model 198 + training_state 394 MB), SmolVLA 1,26 GB (865 + 394 MB). Devam için gereken: `checkpoints/<adım>/pretrained_model/` (7 dosya) + `checkpoints/<adım>/training_state/` (ACT 4, SmolVLA 5 dosya) + aynı sürümlü veri kümesi (ACT için `_act` türevi) + `configs/training/*.yaml`. `download --with-training-state` ikisini de indirir ve `checkpoint_is_complete` ile doğrulandı. **Eksik:** indirilen checkpoint'i başka bir Modal hesabındaki Volume'a geri yükleyip `--resume` etmek için bir `restore` komutu yok (train_config.json içindeki yollar `/runs/runs/<koşu>/train/...`); bu bir sonraki iş.

### Testler ve temizlik
`pytest tests/` → 184 test geçti; eklenenler: test_onehot, test_cloud_train_entry, test_mahut_cloud, test_make_act_dataset eklendi. Eski, `rm -rf "$OUT"` içeren `scripts/train_smolvla.sh` kaldırıldı; `scripts/collect_demos.py` duruyor. Gerçek teleop verisi (`~/vla_data/mahut_multishape`) yalnızca okundu (ACT türev denemesi ve bir yerel SmolVLA hata ayıklama koşusu için), değiştirilmedi ve Modal'a yüklenmedi.

## 17. 🔁 Eğitim Devir Sistemi: `Data_Model` + `cloud/devir.py` (2026-11-09)
Kullanım: [PROJE_REHBERI.md](PROJE_REHBERI.md) §10, arkadaş kılavuzu [docs/EGITIM_DEVIR_KILAVUZU.md](docs/EGITIM_DEVIR_KILAVUZU.md). Dal: `feat/data-model-devir` (`feat/modal-egitim-hatti` üstünde).

* **Kod:** [cloud/devir_lib.py](cloud/devir_lib.py) (saf mantık: manifest, güvenli tar, çatallanma, git, kredi; yalnızca stdlib), [cloud/devir.py](cloud/devir.py) (`durum, sabit-olustur, kur, basla, devam, paketle, temizle`), [modal_app.py](cloud/modal_app.py) (`volume_sha`, tur kaydı `round_<launch_id>.json`, test için `MAHUT_VOLUME_SUFFIX`), `train_entry` (attempts'e `launch_id`), [Data_Model/README.md](Data_Model/README.md), `.gitignore` (`Data_Model/*`, README hariç; model tar'ı `git status`'te görünmediği doğrulandı).
* **Restore:** koşu adı = hat adı, veri adları sabit pakette sabit → `train_config.json` mutlak yolları (`/runs/runs/<hat>/train`, `/tmp/ds/<veri>`) **yeniden yazılmadan** çalıştı. `checkpoints/last` bağı olmadan lerobot sürdürdü; adım sayacı `training_step.json`'dan (120'den) devam etti, optimizer/zamanlayıcı durumu lerobot'un `load_training_state` çağrısıyla `training_state/`'ten yüklenir (özetleri tar'la aynı). Aynı adım Volume'da varsa özet aynıysa atlanır (denendi), farklıysa hata (birim testi), geri yükleme sonrası özet yeniden doğrulanır.
* **Gerçek uçtan uca (ACT, `mahut_smoke_v1`, 100'er adım; tek hesap, ikinci kişi = ayrı `_test2` Volume'lar):**

| Tur | Kişi / Volume | Adım | Loss (ilk → son) | Süre | Not |
|---|---|---|---|---|---|
| 1 `basla` | deniz / varsayılan | 0→100 | 25,81 → 3,877 | 38,5 sn (A10) | iter_0001 (619 MB) |
| 2 `devam` | ali / `_test2` | 100→200 | **3,670 (adım 120)** → 2,954 | 33,4 sn | tar `kur`+restore sonrası; parent=iter_0001 |
| 3 `devam` | veli / `_test2` | 200→300 | 2,942 (adım 220) → 2,666 | (süre kaydedilmedi) | adım 200 zaten vardı: restore atlandı; parent=iter_0002 |

  Adım sayacı kaldığı yerden sürdü, loss sıçramadı (3,877→3,670, 2,954→2,942). `parent`/`parent_iterasyon` zinciri doğru. iter_0002 checkpoint'i `eval_policy.py` ile yerelde hatasız açıldı (5 bölüm, 0/5 başarı beklenen; eylemler sonlu). Paketler e-posta, profil adı ya da yerel yol içermiyor (taranarak doğrulandı).
* **Hatalı senaryolar (canlı):** yarım tar → "tar okunamıyor"; tek bit bozuk → "sha256 tutmuyor"; kirli git → durdu; farklı `sabit` sürümü → durdu; sabit tar yok → durdu; kredi sınırı → azami adım söylendi. Hiçbirinde Modal'a iş gönderilmedi. Çatallanma, yol kaçışı, pickle, sembolik/sert bağ, kötü ad, `temizle` kuralları birim testlerinde. `temizle --onayla` yalnızca `_test2` Volume'unda denendi (200 ve 100 silindi, 300 ve yerel tar'lar kaldı).
* **Bulunan hata:** sert bağlı dosyalar (eski `make_act_dataset` sürümünün bıraktığı) tar'a bağ olarak yazılıp sabit tar'ı bozuyordu; düz dosya yazılacak şekilde düzeltildi ve tar artık doğrulanmadan son ada taşınmıyor (testli).
* **Boyutlar:** `sabit_v1.tar` 341 MB (250 bölüm + ACT türevi, videolar tek kopya), ACT iterasyon tar'ı 619 MB (SmolVLA ≈ 1,26 GB). Volume ücretsiz depolama: Modal fiyat sayfası "Volumes … 1 TiB / ay ücretsiz" diyor, sonrası 0,09 USD/GiB-ay; `modal billing summary` Volume 0,70 USD'yi `free_storage` ile sıfırlıyor.
* **Harcama:** bu görev ≈ **0,08 USD** (`modal billing summary --json` ephemeral_apps 0,747 → 0,824; ay toplamı 0,82 USD, kredi ile ödendi, fatura 0).
* **Test Volume'ları (silinmedi):** `mahut-runs_test2`, `mahut-datasets_test2`; ayrıca varsayılan `mahut-runs` içinde `act_e2e` koşusu ve `mahut-datasets` içinde `mahut_smoke_v1_s1`, `mahut_smoke_v1_act_s1`. Yerelde `Data_Model/_test_artifaktlari/` (bilerek yarım/bozuk tar'lar) ve 3 iterasyon dosyası `Data_Model/iterasyonlar/act_e2e/`.
* **Testler:** `test_devir_lib`, `test_devir_cli` (48 test, Modal gerektirmez).
* **Doğrulanamayanlar:** gerçek ikinci hesap (yalnızca ayrı Volume adlarıyla taklit), Windows/macOS, Drive'a gerçek yükleme-indirme, SmolVLA ile `devir` hattı (yalnızca ACT çalıştırıldı; SmolVLA yapılandırması ve maliyet modeli birim düzeyinde), kredi bitince Modal davranışı (dokümanda yok), kartsız hesap: Modal faturalama belgesi "kullanmak için ödeme yöntemi gerekir" diyor (kullanıcı karar versin).

## 18. 🦾 Yeni Kol Entegrasyonu (2026-11-18)
Dal: `feat/yeni-kol` (main'den; `feat/eval-teshis` birleştirilmedi, `feat/heldout-merdiveni` yok). Eski kol tamamen bırakıldı (git geçmişinde).

* **Model:** `Yeni_model/arm_mujoco.xml` (Fusion MJCF, git'te yok) → `scripts/mjcf_to_urdf.py` → `assets/urdf/mahut_kol.urdf` + 10 tekil STL (`assets/meshes/`, 5,2 MB). Kol +x'e döndürüldü, `joint0` ekseni orijinde, taban masa üstünde (z = 0). 5 kol eklemi (FT5330M, ±90°), tek servolu kıskaç → iki prismatik parmak. Eski MJCF/STL'ler, `pick/push/minimal` görevleri ve eski deneme betikleri silindi (kullanıcı onayı).
* **Eylem/state 6 boyut** (kullanıcı onayı): 5 kol (rad) + kıskaç servo açısı (rad, 0 açık / π kapalı). Robot qpos 7 (parmaklar m); `robot_state()` dönüştürür, kıskaç değeri parmak konumundan geri hesaplanır (temas anında servo da durur). `GripperServoController` açıyı iki parmak hedefine çevirir.
* **⚠️ CAD'den bilinçli sapmalar (gerçek kol buna göre kurulmalı):**
  1. **Kıskaç roll servosuna 90° döndürülmüş monte** (`GRIPPER_ROLL_DEG`). CAD'de `j5 = 0`'da parmaklar kol düzleminde açılıyordu; yatay kavrama için servo limitine (±90°) gitmek gerekiyor, yaw düzeltme payı tek taraflı kalıyor ve bilek kamerası bazı kavramalarda alta geçiyordu. Şimdi `joint4 = 0`'da parmaklar yatay, ±90° simetrik pay, kamera hep üstte.
  2. **Açık kıskaç 46 mm** (CAD 38 mm; parmak ofseti/strok 0.026/0.022 m). 38 mm'de eğik kavramada ±15° dönük 35 mm küp sığmıyor, parmaklar kapanmadan sıkışıyordu (scripted toplam %80, küp 5/16). 46 mm'de 59/60. Alternatif (yaw gürültüsü ±3°) de 59/60 verdi ama görev kuralını değiştirdiği için seçilmedi.
* **Kinematik:** bilek (`joint4` → TCP) 18,5 cm, kol + önkoldan uzun; ±90° limitlerle masada dikey kavrama yok → kavrama 40–55° eğik (`GRASP_TILTS_DEG`), `GRASP_ROLL = 0`, `wrap_roll` (180° simetri). Kol düzleminin yanal kaçıklığı yok (`ARM_YAW_PIVOT_XY`/`ARM_PLANE_LATERAL_OFFSET` kaldırıldı). FK, SAPIEN TCP ile 500 rastgele pozda en çok 0,0002 mm.
* **Ortam:** çalışma alanı x 0.10–0.22, y −0.14..0.14 (simetrik), `ROBOT_REST_QPOS` yeni, ön kamera (0.50, 0, 0.42) → (0.12, 0, 0.06), FOV 55°, bilek kamerası TCP çerçevesinde eskisi gibi. "Bırakıldı" eşiği `GRIPPER_RELEASED_RAD = 0.4`.
* **Scripted:** 6 boyutlu plan, kesin roll telafisi (parmak ekseni yaw'a hizalanır), roll parmak köşesini masaya indirirse kavrama noktası en fazla 1 cm yükseltilir.
* **Yeni doğrulama betikleri:** `check_urdf.py` (kütle/atalet, çarpışma şekli, kendi kendine çarpışma), `check_robot_control.py` (adım cevabı + 3 şekil kavrama), `compute_workspace.py --spawn-check N`, `render_task_cameras.py` (çalışma alanı köşeleri, kavrama anında bilek görüntüsü). Görüntüler `docs/yeni_kol/`.
* **Kapılar:** G1–G9 geçti (sayılar `Fikirler/Raporlar/05_yeni_kol.md`). Scripted 59/60 (eski kol %91), spawn erişilebilirliği %99,7, `eval_policy --policy scripted` %100, duman verisi `~/vla_data/mahut_yenikol_smoke` (20 bölüm) + `_act` türevi doğrulandı.
* **Testler:** `pytest tests/` (lerobot venv) 227 geçti. `test_custom_task.py` silinen görevlerle birlikte kaldırıldı; diğer testler yeni değerlere güncellendi.
* **Doğrulanmadı:** gerçek teleop cihazıyla elle deneme, SmolVLA/ACT eğitimi (Modal'a iş gönderilmedi), gerçek kolda kalibrasyon (servo sıfırı = MJCF sıfırı varsayıldı), mesh kütle/atalet değerlerinin gerçekle uyumu.
* **Sonradan (aynı gün):** `Teleoperasyonlar/teleop_maniskill_ps4.py` ve `record_demos.py` görev ortamına ve 6 boyutlu `GamepadKeyboardActionSource`'a taşındı (eski `PS4TeleopController`, eski kazançları ezen `configure_gripper_safety`, SO-100/Panda dalları kaldırıldı); HDF5 kaydedici testi `tests/test_record_demos_h5.py`. Eski kol verisi yerelde silindi (kullanıcı onayı): `~/vla_data/{mahut_multishape, mahut_smoke_v1, mahut_smoke_v1_act}`, `~/vla_runs/{act_ezber_01, smolvla_ezber_01}`. Modal Volume'larındaki eski kopyalara dokunulmadı.

## 2026-11-21: Depo dört hatta ayrıldı, Main_project sadeleştirildi

* Kök: `Main_project/` (bu hat), `Real-Sim/`, `Paper/` (eski `Paper_belki`), `Side_project/`; ortak `Fikirler/`. Komutlar artık `Main_project/` içinden çalışır.
* `Teleoperasyonlar/` kaldırıldı: `teleop_ps4.py`, `teleop_agent.py` → `src/mahut_kol/teleop/`; `teleop_maniskill_ps4.py`, `test_ps4.py` → `scripts/`. Yönlendirici kabuklar ve `mahut_kol.utils` silindi.
* HDF5 kaydedici (`record_demos.py`, testi, `h5py` bağımlılığı) ve `setup.py` silindi.
* Dokümanlar: eski kol görselleri, genel ManiSkill/LeRobot/VR kılavuzları, `MAHUTKOL_PIPELINE.md`, `GAMEPAD_TELEOP_GUIDE.md`, `docs/README.md` silindi; içerikleri `PROJE_REHBERI.md` §4–5'e alındı. Bitmiş promptlar (`VLA_*_PROMPT.md`, `ORIGINAL_REQUEST.md`, superpowers planları) `Fikirler/Promptlar/tamamlanan/`'a taşındı (2026-12-25'te silindi).
* `cloud/devir_lib.py`: git temizlik kontrolü yalnızca `Main_project/` alt ağacına bakar.

## 2026-11-21: Kod sadeleştirme (fazla kod, bölme/birleştirme)

* Ölü kod silindi: `TeleopController` (`teleop_agent.py`), `get_distractor_objects`, `discard_buffer`, `finger_axis_of`, `check_audio_device`, `tcp_target`, `get_controller_name`, `estimate_cost`.
* Betik/testlerdeki `sys.path` yamaları kaldırıldı (paket `pip install -e` ile kurulu); betikler repo dışından da çalışır.
* Prizma: `scripts/generate_prism_mesh.py` 416 → 53 satır (aynı OBJ çıktısı, bayt bayt); `test_prism_mesh/_stress/_physics_stress.py` (~900 satır) → `tests/test_prism.py` (depodaki OBJ = üreteç çıktısı kontrolü dahil); fizik düşme testi `test_shape_objects.py`'de zaten vardı. `scripts/test_shapes_env.py` silindi (pytest kapsıyor).
* `cloud/modal_yardim.py`: `mahut_cloud.py` ile `devir.py`'nin ortak Modal yardımcıları (CLI yolu, Volume açma/listeleme/okuma/indirme); Volume adları tek yerden (`devir_lib.volume_names`).
* `teleop/phone_webxr.py` bölündü: `phone_server.py` (protokol, `TeleopSharedState`, FastAPI/uvicorn sunucu, `quat_rel_rotvec`) + `phone_webxr.py` (eşleme, `PhoneActionSource`).
* `recording/session.py` bölündü: `ui.py` (`TerminalUI`, `PygameUI`, hedef bölge işareti) + `session.py` (`make_env`, bölüm döngüsü).
* Testler: 210 geçti (prizma testleri birleştiği için sayı azaldı).

## 2026-11-21: scripts/ yalnızca giriş noktası

* Mantık `src/`'ye taşındı (`git mv`, kod aynı): `eval_policy` → `mahut_kol.evaluation`, `validate_dataset` → `recording.validate`, `make_act_dataset` → `recording.act_dataset`, `record_vla_demos` → `recording.record_teleop`, `generate_scripted_demos` → `recording.record_scripted`, `generate_prism_mesh` → `envs.prism_mesh`. `scripts/` altındaki aynı adlı dosyalar 8 satırlık sarmalayıcı; komutlar değişmedi.
* Testler betikleri dosya yolundan (`importlib`) yüklemeyi bıraktı, normal `import` kullanıyor (yalnızca `cloud/` testleri hâlâ dosyadan yükler: `cloud/` paket değil, Modal'a ayrı gönderiliyor).
* 210 test geçti; prizma OBJ çıktısı bayt bayt aynı.

## 2026-11-21: Açık kaynak paketleme

* `scripts/` altındaki 6 sarmalayıcı silindi; komutlar `pyproject.toml` `[project.scripts]` ile paketle gelir: `mahut-record`, `mahut-generate`, `mahut-validate`, `mahut-act-dataset`, `mahut-eval`. Prizma: `python -m mahut_kol.envs.prism_mesh`.
* Paketin çalışma anında okuduğu dosyalar paket içine alındı: `assets/` → `src/mahut_kol/assets/`, `configs/commands/heldout_commands.json` → `src/mahut_kol/commands/`; `package-data` ile wheel'e girer (doğrulandı). Kod artık depo köküne göreli yol kullanmıyor.
* `view_multi_shape --save-snapshot` görüntüyü paket içine değil çalışma dizinine yazar.
* 210 test geçti; komutların hepsi `--help` ile açılıyor.

## 2026-12-07: Yeni kol v2 (uzun kol + gerçek 4-çubuk kıskaç)
`Yeni_model/arm_mujoco.xml` güncellendi: üst kol ve önkol 13 cm (L130), yatay erişim ~48 cm, toplam 1,14 kg (gerçekçi kütleler); kıskaç artık gerçek tasarım (`Yeni_model/gripper/`): j6 (0–120°) diski 4-çubukla iki taşıyıcıyı 0–30 mm sürer, tutma yüzeyleri görünmez kutular.

* **Yükleme:** MJCF MuJoCo'da hatasız derlendi; j6 süpürmesinde taşıyıcılar simetrik 0→30,1 mm. URDF `scripts/mjcf_to_urdf.py` ile yeniden üretildi (eski kolun mesh'leri silindi, 19 tekil mesh); `check_urdf.py` geçti.
* **Kararlar (kullanıcı):** kıskaç roll servosuna 90° döndürülmüş montaj sürüyor (`joint4 = 0`'da parmaklar yatay); 46 mm açıklık sapması kalktı (yeni kıskaç açıkken pedler arası 60 mm). **Nesneler 25 mm** oldu: kıskacın parmak uçları açıkken yalnızca 27 mm, 35 mm nesneler cebe giremiyordu. Kütle 35 g kaldı, yoğunluklar buna göre; prizma meshi yeniden üretildi.
* **Kıskaç eşlemesi:** servo açısı → kayma doğrusal değil; MuJoCo'da ölçülen 13 noktalı tablo (`GRIPPER_MAP_RAD/M`, `gripper_to_finger`, `finger_to_gripper`). Eylem/state hâlâ 6 boyut, kıskaç 0..2.094 rad. "Bırakıldı" eşiği 0.05 rad (25 mm nesneye uç V'sinde 0.09–0.28 rad'da temas).
* **Kavrama:** masada dikey kavrama artık mümkün; `GRASP_TILTS_DEG = (0, 10, 20, 30)`, `GRASP_DEPTH = -0.004` (parmak ucu masadan ~5,6 mm yukarıda). 30°+ eğimde ped köşesi masaya iniyor, 40–50° alanı genişletmedi.
* **Çalışma alanı:** kullanıcı genişletilmesini istedi, ancak 0–30° eğimle (taşıma yüksekliği aynı eğimde) güvenli dikdörtgen yine x 0.10–0.22, y ±0.14. x 0.10–0.26, y ±0.16 adayında 137/153 hücre (`docs/workspace_map.txt`). Kol fiziksel olarak çok daha uzağa uzanıyor; sınırlayan kıskacın dike yakın kavrama gereği.
* **Kapılar:** G1 URDF geçti; G2 adım cevabı 0,15 s / aşım 0 / hata 0,00°, üç şekil dikey ve 10–20° eğimle tutulup 6 cm kaldırıldı; G4 spawn 200/200; G5 kameralar (`docs/yeni_kol/kameralar.png`, ön kamera (0.62, 0, 0.56) → (0.14, 0, 0.10)); G6 scripted 59/60 (%98,3; tek hata prizma LEFT). `pytest tests/` 210 geçti. Telefon teleopunda eğim alt sınırı 25° → 0°, dinlenme duruşu ve IK ilk tohumu yeni kola göre.
* **Açık:** scripted planlayıcı uzak noktalarda başarısız eğimleri (0°, 10°) tek tek denediği için yavaş (spawn kontrolü 200 sahnede ~50 dk); eğim sırası/erken eleme ayrı iş. Gerçek kolda doğrulanmadı; 25 mm gerçek nesneler gerekiyor. `Yeni_model/fusion_mesh/` içindeki eski uzunluk STL'leri (L130 olmayan) kullanılmıyor, dokunulmadı.

## 2026-12-07: Gerçekçi servo modeli (yerçekimi + hız sınırı) ve kapasite ölçümü
Erişim benchmark'ı (`scripts/reach_benchmark.py`, `scripts/grasp_benchmark.py`, rapor `Fikirler/Raporlar/08_kol_erisim_benchmark.md`) ve kol kapasitesi/bilek kamerası ölçümü (`scripts/arm_capacity.py`, rapor `09_kol_kapasite_kamera.md`) yapıldı. Ardından sim gerçeğe yaklaştırıldı (kullanıcı onayı):

* **Yerçekimi açık:** ManiSkill varsayılanı (`balance_passive_force`) kol linklerinde yerçekimini kapatıyordu; servolar kolun ağırlığını taşımıyordu. Artık `balance_passive_force=False`.
* **Servo modeli (`ServoArmController`):** iç hedef komuta en çok `ARM_MAX_VEL` = 4,4 rad/s hızla yaklaşır, alt adımlarda doğrusal ara değer; tork sınırı `ARM_STALL_TORQUE` = 2,82 Nm. Besleme bilinmediği için temkinli FT5330M 6 V değerleri (7,4 V: 3,43 Nm, 5,45 rad/s).
* **Sönüm 20 → 5:** yerçekimi açıkken PhysX TGS durağan kolda ~0,1 rad/s hayalet eklem hızı raporluyor; yüksek sönüm buna karşı çalışıp 0,4–1,4° sarkma yaratıyordu (G6 53/60). D=5'te sarkma 0,1°, adım cevabı %90'a 0,10 s, aşım ≤%0,5.
* **Scripted:** IK dal değişimi Kartezyen çizgilerde tek adımda 0,37 rad'a kadar sıçratıyordu; plan, adım başına eklem değişimi servo hızının %80'ini aşmayacak şekilde ara adımlarla sıklaştırıldı (`MAX_JOINT_STEP`).
* **Kapılar:** G2 geçti (üç şekil tutulup 55–57 mm kaldırıldı); G6 60 bölüm 57/60 = %95,0 (2 prizma placement_miss, 1 not_settled); `pytest tests/` 210 geçti.
* **7,4 V (kullanıcı):** servolar gerçekte 7,4 V ile besleniyor; `ARM_STALL_TORQUE` 3,43 Nm, `ARM_MAX_VEL` 5,45 rad/s yapıldı. G6 bu ayarla 56/60 = %93,3 (4 hatanın hepsi prizma placement_miss, xy 12–24 mm; kapı ≥%95'in bir bölüm altında). Prizma bırakma ayrı iş.
* **Not:** bundan önce kaydedilen veriler yerçekimsiz, hız sınırsız simle üretildi; yeni veriyle karıştırılmamalı. 

## 2026-12-26: Kol tek kaynaktan okunuyor, hızlı IK, bağlı parmaklar, sürücü güvenliği
Kol tasarımı üç kez değişti ve yine değişebilir. Bu turda kola ait değerler koddan çıkarıldı; bu sırada bulunan hatalar düzeltildi.

* **Tek kaynak:** kolun tanımı `assets/urdf/mahut_kol.urdf` + yanındaki `mahut_kol.json` (kıskaç tablosu, kavrama derinliği). İkisini de `mjcf_to_urdf.py` yazar; ortam, politika, teleop, kayıt ve gerçek kol sürücüsü `robots/kinematics.py` üzerinden okur. Eklem adları, sayısı, limitler, servo sınırları ve dinlenme duruşu buradan türer. Bugünkü kolda bütün sabitler eskisiyle birebir aynı. `MAHUT_URDF` ortam değişkeni başka bir tasarımı dener.
* **Yeni kol denetimi:** `scripts/check_arm.py` var olan denetimleri tek komutta çalıştırır, kalan denetimde hangi sabitin değişeceğini yazar. Bugünkü kolda ve 6 kol eklemli, başka ölçülü sentetik bir kolda geçti; sentetik kol kod değişmeden al-bırak yapıyor (`tests/test_other_arm.py`). Adımlar: `PROJE_REHBERI.md` §6.
* **IK:** bütün başlangıç duruşları tek numpy yığınında çözülüyor. 24 sahnenin planı 1056 s → 15 s, 200 sahnelik spawn kontrolü 118 s (200/200). Seçilen eğimler 24/24 aynı.
* **Parmak bağlaşımı:** simülasyonda iki parmak birbirinden bağımsızdı; taşırken biri kapanıp öteki açılabiliyordu (fark ortanca küpte 2,4 mm, prizmada 11,8 mm). Gerçekte tek servo ikisini birlikte sürer. `GripperServoController` artık parmakları ortak konuma bağlıyor: fark en çok 0,82 mm, parmak başına temas kuvveti 9,1–9,9 N (önce 10 N). `FINGER_STIFFNESS` 10000, `FINGER_DAMPING` 35.
* **Çözücü yinelemesi 15 → 50:** parmaklar bağlanınca küp elde yavaşça dönüp düşmeye başladı. Neden fizik değil: PhysX 15 yinelemede sürtünmeyi yakınsatamıyor. Bir parmağın "tam açık" durdurucusuna dayanması bunu gizliyordu. Adım süresi 2,7 → 3,5 ms.
* **Prizma kavraması:** parmaklar taban kenarına paralel kapanmak yerine bir yüze ve karşı köşeye basıyor; köşe iki dişli parmağa geliyor. Bağlı parmaklarla iki kavrama da hatasız koşulda yeterli (180/180 ve 179/180). Fark zor koşulda: ±0,007 rad eklem hatasıyla 180/180'e karşı 164/180, ayrıca sürtünme 2,0 yerine 0,5 olunca 179/180'e karşı 60/180.
* **Al-bırak (şekil başına 60 sahne × 3 yürütme, 2 distractor):**

| | Küp | Silindir | Prizma |
|---|---|---|---|
| Önce | 180/180 | 176/180 | 163/180 |
| Şimdi | 180/180 | 177/180 | 180/180 |
| Şimdi, sürtünme 0,5 ve ±0,007 rad hata | 180/180 | 179/180 | 179/180 |

* **Gerçek kol sürücüsü:** kıskaç mekanik sınırın ötesine sürülebiliyordu, NaN eylem kolu yürütüyordu, yeni oturumun ilk komutu joint0'ı +90°'ye gönderebiliyordu (servo PWM almadan pot 0,02 V okuyor), hatalı bağlantıda port açık kalıyordu. Hepsi düzeltildi; kurallar `Real-Sim/HATIRLATICI.md`'de. Karttaki firmware'le uyumlu.
* **Diğer düzeltmeler:** `mahut-eval` eğitilmiş modelde ilk adımda çöküyordu (7 boyutlu dizi, 6 boyutlu eylem). Veri kümesinin her bölümüne kolun parmak izi yazılıyor, başka kolun kümesine ekleme reddediliyor. Scripted üretimde devrilen nesne ayrı neden (`toppled`). `mahut-record` ve `mahut-eval` `--render-backend` alıyor. `grasp_benchmark.py` ve `check_robot_control.py` kolu ışınladıktan sonra servo hedefini sıfırlıyor (hız sınırı eklendiğinden beri `grasp_benchmark` yanlış düşük sonuç veriyordu).
* **Testler:** `tests/` 224, `Real-Sim` sürücü testleri 31; hepsi geçti (lerobot 0.4.4, dosya başına ayrı süreç).
* **Doğrulanmadı:** sürücü ve firmware değişiklikleri donanımda denenmedi. Prizma kavraması ve parmak bağlaşımının sertliği gerçek kıskaçta ölçülmedi. Bırakırken prizma köşesi dişlerin arasında birkaç mm sürükleniyor; gerçekte sıkışıp sıkışmadığına bakılmalı. Silindirin seyrek de olsa (3/180) elde dönüp düşmesi sonraki bölümde çözüldü.
* **Not:** parmak bağlaşımı ve çözücü ayarı simülasyonun davranışını değiştirir. Bundan önce kaydedilen veriyle karıştırılmamalı; eski bölümlerde kol parmak izi olmadığı için kayıt betiği yalnızca uyarır.

## 2026-12-26: Kavrama temas yerine göre ortalanıyor, dikey iniş, sürücüde güvenli başlangıç
Üstteki bölümün kodu, refactor sonrası `main`'in yerleşimine taşındı. Ardından:

* **Silindirin elde dönmesi:** V biçimli parmaklar nesneye yalnızca uçlarıyla, kavrama noktasının 8,5 mm ilerisinde değiyor. Kıskaç eğikken nesnenin dik ekseni orada dişlerin ortasından 3 mm (20°'de) kayıyordu; iki dişten biri değiyor, silindir kalan iki temas noktasının çevresinde sarkaç gibi dönüyordu. `solve_grasp_ik` artık kavrama noktasını temas yerinin tam üstüne getiriyor. Temas derinliği URDF'teki parmak şekillerinden hesaplanır (`MahutKinematics.contact_depth`); düz pedli kolda düzeltme sıfırdır.
* **Dikey iniş:** açık parmak uçları nesneye ~1,2 mm pay bırakıyor. Parmaklar nesneye eğik çizgide iniyordu; bilek dönükken bir uç nesneye çarpabiliyordu (yukarıdaki düzeltmeden sonra 2/60 prizma sahnesinde devirdi, önceki kaçıklık bunu gizliyordu). Artık nesnenin tam üstünden, taşıma yüksekliğinden dikey iniyor; `PREGRASP_BACK` ve `PREGRASP_UP` kalktı.
* **Al-bırak (şekil başına 60 sahne × 3 yürütme, 2 distractor):**

| | Küp | Silindir | Prizma |
|---|---|---|---|
| Önce | 180/180 | 178/180 | 180/180 |
| Şimdi | 180/180 | 180/180 | 180/180 |
| Şimdi, sürtünme 0,5 ve ±0,007 rad hata | 180/180 | 180/180 | 180/180 |

* Aynı sahnenin yürütmeleri neredeyse aynı olduğundan başka sahneler de ölçüldü. Zor koşulda silindir önceki kodda 117/120, şimdi 180/180; normal koşulda silindir ve prizma 120/120. Silindirin elde en büyük dönmesi normal koşulda 48° → 12°.
* **Kalan zayıf nokta:** ±0,007 rad eklem hatasıyla silindir hâlâ 37°'ye kadar dönebiliyor (düşmüyor). Neden sürtünme değil: sürtünme 0,5 tek başına dönmeyi artırmıyor. Birkaç mm'lik hatada yine tek diş değiyor; kavrama yüksekliğini değiştirmek işe yaramadı.
* **Sürücü `start()`:** `connect()` ne olacağını yazar, ENTER bekler, kolu simülasyondaki bölüm başı duruşuna götürür; onaydan önce darbe yazılmaz. İlk gözlem artık geçerli, politika ilk adımda `nan` görmez. `start_on_connect=False` yalnız okuma içindir. Dinlenme duruşu (`REST_TCP_POS`, `rest_posture`) sürücü de okuyabilsin diye `robots/kinematics.py`'ye taşındı. Ayrıntı: `Real-Sim/HATIRLATICI.md`.
* **Testler:** `tests/` dosya başına ayrı süreçte, sürücü testleri 35/35; `test_stt_engine` içindeki 2 test huggingface.co erişimi olmadığı için çalıştırılamadı. `check_arm.py` bugünkü kolda ve 6 eklemli sentetik kolda geçti.
* **Doğrulanmadı:** `start()` ve yeni kavrama gerçek kolda denenmedi.
* **Not:** kavrama ve iniş değişti; bundan önceki scripted verinin hareketleri farklıdır.

## 2026-12-27: Yeniden bağlanınca sıçramayan sürücü
* **Firmware `MAHUT 2`:** `P` komutu servolara yazılı darbeleri bildirir. Kart kolu tutmaya devam ettiyse sürücü yeni oturumda sıfır duruşuna sıçramaz, bulunduğu yerden 0,5 rad/s ile gider. Eski firmware'le sürücü önceki gibi çalışır. Kalibrasyon da artık önce sıfır duruşuna gider, konum biliniyorsa yavaşça.
* Konum bilinse de `start()` onayı olmadan `send_action` hata verir. Sürücü testleri 38/38; **donanımda denenmedi**, karta yeni `firmware/main.py` yüklenmeli.
* `half presentation/iki_kup.py kontrol` geçen denetimde de 1 çıkış kodu veriyordu; artık 0.
* `CLAUDE.md`'ye `check_arm.py`, `MAHUT_URDF` ve `start()` eklendi.

## 2026-12-27: Geri çekilme veriye giriyor, değerlendirme nedenini söylüyor
* **Sorun:** kayıt başarı görülür görülmez kesiliyordu. Bu an hep bırakma aşamasıydı: parmaklar hâlâ nesnenin iki yanındayken. Geri çekilme hiçbir bölümde yoktu; model bırakınca ne yapacağını öğrenemezdi. `mahut-eval` de aynı anda durduğu için bu simülasyonda görünmezdi.
* **Bölümün bitişi:** teleop, scripted kayıt ve `mahut-eval` artık aynı kuralı kullanıyor (`envs/episode_progress.py`): kıskaç nesneden 4 cm uzaklaşıp 1 s kalınca biter, başarı o anda ölçülür. Scripted bölüm ~157 yerine ~193 adım. İlk başarı adımı sidecar'da `success_step`.
* **Neden sınıflandırması:** plan aşamalarına bağlı `classify_failure` yerine bölümün kendisini izleyen `EpisodeProgress`; böylece planı olmayan eğitilmiş modelde de çalışıyor. `mahut-eval` geçilen aşamaları, nedenleri ve başarısız bölümlerin videosunu veriyor (`--save-video failures|all|none`). Nedenlerin anlamı: `PROJE_REHBERI.md` §6.
* **Ölçüm:** normal koşulda 160 sahnenin 160'ında başarı plan sonuna dek bozulmadı. Zor koşulda (sürtünme 0,5 ve ±0,007 rad hata) şekil başına 90 yeni sahnede küp, silindir ve prizma 90/90, geri çekilmeden sonra ölçüldü.
* **Değişen davranış:** `half presentation/iki_kup.py` aynı döngüyü kullandığı için yeni kayıtlarında geri çekilme de olur (`kontrol` 8/8). `degerlendir.py` kendi döngüsünü kullanır, değişmedi.
* **Testler:** `tests/` 24 dosyanın 23'ü geçti; `test_stt_engine` içindeki 2 test huggingface.co erişimi olmadığı için çalıştırılamadı. **Doğrulanmadı:** teleopta geri çekilme gerçek telefon ve pencereyle denenmedi (sahte cihazla denendi).
* **Not:** bundan önce kaydedilen bölümler geri çekilme içermez; yeni veriyle karıştırılmamalı.

## 2026-12-27: Scripted veride hareket çeşitliliği, ayrı sahne tohumları
* **Çeşitlilik:** `mahut-generate` her bölümde kavrama eğimini çözülebilenler arasından, hareket temposunu 0,75–1,25 aralığından rastgele seçiyor (sahne tohumuyla, yani yeniden üretilebilir). Önceden hep çözülebilen ilk eğim ve aynı hız kullanılıyordu. Tempo, süresini alt sınırın belirlediği kısa hareketlere (iniş, kaldırma, geri çekilme) de uygulanır. Sidecar'a `grasp_tilt_deg` yanında `pace` yazılır; `--fixed-motion` eski davranıştır (kıyas için).
* **Neden güvenli:** ölçülen 100 sahnenin hepsinde en az 2 eğim çözülebiliyor; zor koşulda 0/10/20/30° ayrı ayrı denendiğinde 274 yürütmenin 273'ü başarılı.
* **Al-bırak, rastgele eğim ve tempoyla (şekil başına 90 yeni sahne, geri çekilmeden sonra ölçüldü):**

| | Küp | Silindir | Prizma |
|---|---|---|---|
| Normal koşul (üretim koşulu) | 90/90 | 90/90 | 90/90 |
| Sürtünme 0,5 ve ±0,007 rad hata | 90/90 | 89/90 | 89/90 |

* Seçilen eğimler (540 bölüm): 0° 10, 10° 120, 20° 204, 30° 206. 0° az, çünkü çoğu sahnede dikey kavrama taşıma yüksekliğinde çözülemiyor.
* **Tohumlar:** kayıt tohumları 1 milyarın altında, `mahut-eval` tohumları üstünde (`EVAL_SEED_BASE`). Önceden telefonla kayıt ~120 bölümden sonra değerlendirme tohumlarına (12345...) denk gelebiliyordu. `mahut-eval` sahneleri bu yüzden değişti; eski raporlarla aynı sahneler değildir.
* **Doğrulanmadı:** çeşitliliğin model başarısını artırdığı ölçülmedi; eğitim gerektirir. Aynı sahnede birden çok doğru hareket olması ACT gibi modellerin işini zorlaştırabilir de; `--fixed-motion` bu kıyas için var.

## 2026-12-27: PS Move + PS Eye ile teleoperasyon
* **Ne:** `mahut-record --device psmove`. PS Eye kumandanın ışıklı küresini izler (konum), dönüş kumandanın jiroskop ve ivmeölçeriyle bulunur. MOVE basılı = debriyaj, tetik = kıskaç, ✕/○ = kaydet/at. Kurulum ve sorun giderme: `docs/PSMOVE.md`; kolsuz canlı denetim: `scripts/test_psmove.py`.
* **Nasıl:** telefon ve PS Move aynı `ClutchActionSource`'u kullanıyor; eklem hedefi yine kolun kendi kinematiğinden gelir, kol değişirse burada değişecek bir şey yok. Kumanda [psmoveapi](https://github.com/thp/psmoveapi) ile okunur. Konum ve yönelim bizde hesaplanır: kitaplığın `psmove_fusion`'ı kamera açısını derece verip radyan olarak kullanıyor, yönelim süzgeci jiroskop kaymasını düzeltmiyor (kaynak kodda ve sayıyla doğrulandı).
* **Telefonda da düzelen hata:** debriyaj basılıyken yeni bölüme geçilirse kol önceki hareketi yineleyip sıçrıyordu (0,32 rad); artık yeniden çapalanıyor.
* **Doğrulama (donanımsız):** kamera görüntüsü küre çizilerek, sensör verisi harekete göre üretildi. Kola bakarak titreyen elini oynatan sanal operatör 24 farklı görevin 24'ünü tamamladı (15'i `wrist`, 9'u `world` kontrolüyle; kamera 15° eğik). Operatörden scripted kavrama yüksekliğine 6 mm'den yakın durması istendiğinde görev bitmiyordu: teleop kıskacı masaya 2 cm'den fazla yaklaştırmaz, scripted plan 1,4 cm'e iner. 2 cm'den kavramak yetiyor. Kitaplık bağlantısı gerçek `libpsmoveapi.so` ve sahte bir ağ kumandasıyla, eksen yönleri kitaplığın kendi süzgeciyle karşılaştırılarak sınandı. `tests/` 26 dosyanın 25'i geçti; `test_stt_engine` içindeki 2 test huggingface.co erişimi olmadığı için çalıştırılamadı.
* **Doğrulanmadı:** gerçek PS Move, gerçek PS Eye (pozlama ayarı dahil) ve Bluetooth eşleştirme denenmedi; bu ortamda donanım yok. Telefon kodu yeniden düzenlendi, gerçek telefonla denenmedi (testleri geçiyor).

## 2026-12-27: Kılavuz sitesi, sıfırdan kurulum düzeltmesi
* **Site:** kökteki `docs/index.html`; tek sayfa, Türkçe, çevrimdışı da açılır. Projenin ne olduğu, kurulum, kolu sürme (telefon, PS Move, oyun kolu), veri, VLA eğitimi, sınama, gerçek kol ve sık sorunlar. Görselleri `scripts/render_site_media.py` simülasyondan üretir; kol değişince yeniden çalıştırmak yeter (`iskalama.mp4` hariç: `half presentation/iskalama.gif`'ten çevrildi).
* **Kurulum bozuktu:** `pip install -r requirements.txt` sıfırdan çalıştırılınca lerobot 0.1.0 kuruyordu. `numpy<2` kuralı, kodun gerektirdiği lerobot 0.4.4 (numpy ≥ 2) ile çelişiyordu. Artık `lerobot[smolvla]==0.4.4`, `numpy>=2,<2.3`; paket Python 3.10–3.12 ister (`mplib` 3.13 için yok).
* **Doğrulama:** boş bir Python 3.11 ortamında belgedeki komutlarla kuruldu; `mahut-eval --policy scripted`, `mahut-generate` ve `mahut-validate` çalıştı, `tests/` 26 dosyanın 25'i geçti (kalan `test_stt_engine`, huggingface.co erişimi yok). Bu ortamda torch 2.10 kuruldu, önceki denemeler 2.6 ileydi. Site 390, 760 ve 1280 piksel genişlikte, açık ve koyu temada denetlendi.
* **Doğrulanmadı:** Python 3.10 ve 3.12'de yalnızca paket çözümü denendi. Sitedeki Modal komutlarının seçenekleri sınandı, iş gönderilmedi.

## 2026-12-27: Denavit–Hartenberg tablosu ve çizimleri
* `src/mahut_kol/robots/dh.py` DH parametrelerini URDF'ten türetir (klasik ve Craig düzeni); `scripts/dh_parameters.py` tabloyu ve iki çizimi `docs/DH.md` ile `docs/dh/`ye yazar (PNG + PDF). Ölçü elle yazılmaz; kol değişince betik yeniden çalıştırılır.
* **Doğrulama:** 300 rastgele duruşta uç pozu SAPIEN ile ve Robotics Toolbox'ın `DHRobot`'uyla (iki düzende) aynı, fark < 0,001 mm. `tests/test_dh.py` 5 ve 6 eklemli, aykırı eksenli ve CAD gürültülü kolları da dener.
* Tablo CAD ölçüleridir; basılmış kolda ölçüm yapılmadı.

## 2026-12-27: Görüntü çeşitliliği (ışık, masa, kamera)
* **Ne:** `mahut-record` ve `mahut-generate` artık her bölümü başka ışık, gölge, masa, zemin ve biraz kaymış kamerayla çeker (`envs/look.py`, aralıklar `docs/VLA_GOREV_TANIMLARI.md`). Amaç, modelin tek bir masayı ezberlememesi. Tohum sidecar'da `look_seed`; `--fixed-look` eski davranıştır. **Büyük veri toplamadan önce eklendi; bundan önceki bölümler tek görünümlüdür.**
* **Değerlendirme:** `mahut-eval` varsayılan olarak standart görünümle ölçer, eski raporlarla kıyaslanabilir. `--varied-look` aynı sahneleri değişen görünümle koşar; dil testinde aynı sahnenin bütün komutları aynı görünümü alır.
* **Doğrulama:** görünüm fiziği değiştirmiyor (aynı sahnede eklem ve nesne pozu birebir). 40 görünümde 9 nesnenin hepsi ön kamerada görünüyor; 180 görünümde görünen her nesne kendi renginde (kendi kanalı öbürlerinin en az 1,5 katı). 200 görünümde çalışma alanının köşeleri ön kameranın içinde. En zor ayrım, standart görünümde olduğu gibi, turuncu ahşap üstünde kırmızı nesne.
* **Hız:** gölge, işlemcide çizimi yaklaşık iki kat yavaşlatıyor (görüntü başına 63 → 125 ms); ekran kartında ölçülmedi.
* **Testler:** `tests/` 28 dosyanın 27'si geçti; `test_stt_engine` içindeki 2 test huggingface.co erişimi olmadığı için çalıştırılamadı.
* **Doğrulanmadı:** çeşitliliğin gerçek kameradaki başarıyı artırdığı ölçülmedi; eğitim ve gerçek kol gerektirir.

## 2026-12-27: Eğitilmiş modeli gerçek kolda çalıştıran program (`mahut-run`)
* **Ne:** `Real-Sim/lerobot_robot_mahut/lerobot_robot_mahut/run_policy.py`. Türkçe komutu (yazı ya da ses) alır, iki kamerayı ve eklem açılarını okur, modeli `mahut-eval` ile aynı kodla (`LeRobotPolicy.predict`) çalıştırır, hedefleri sürücüye yazar. `--camera-check` kameraları simülasyondaki görüntüyle karşılaştırır, `--hz 10` aynı yolu yarı hızda izletir. Kullanım ve durma kuralları: `Real-Sim/HATIRLATICI.md`.
* **Bu sırada bulunan iki tehlike, ikisi de düzeltildi:**
  * Kalibrasyon eklemleri sıfır duruşunda tarıyordu; omuz taranırken parmaklar masanın 87 mm altına isteniyordu. Tam kolda çarpardı. Artık başlangıç duruşunda taranıyor, parmaklar en az 22 mm yukarıda.
  * Servoların yeri bilinmezken ilk hareket masaya 1 cm yakın sıfır duruşuna gidiyor; masada nesne varsa 30 sahnenin yarısında çarpıyor. Sürücü artık masayı boşaltmayı söylüyor, `mahut-run` nesneleri kol yerine geçince istiyor.
* **Doğrulama:** program + sürücü + gerçek firmware kodu, ucunda simülasyondaki kolla: şekil başına 30, toplam 90 farklı sahnenin 90'ında görev tamamlandı (model yerine otomatik sürücü; yarısında pot gürültüsü 0,012 rad). Rastgele ağırlıklı gerçek bir ACT ve LeRobot'un kamera koduyla (sahte aygıt) uçtan uca çalıştı. Sürücü ve program testleri 51/51.
* **`mahut-eval`:** başka eklem sayılı kolla eğitilmiş checkpoint artık anlaşılır hatayla reddediliyor.
* **Doğrulanmadı:** gerçek kol, gerçek kameralar, mikrofon ve ekran kartındaki gecikme denenmedi. Eğitilmiş model olmadığı için modelin gerçek kameradaki başarısı bilinmiyor.

## 2026-12-27: Her push'ta GitHub'da otomatik test
* **Ne:** `.github/workflows/test.yml`. Boş bir makinede kılavuzdaki komutlarla sıfırdan kurar (Python 3.10 ve 3.12), sonra ana paketin ve `Real-Sim` sürücüsünün bütün testlerini koşar. `lerobot 0.1.0` kuran bozuk `requirements.txt` gibi hataları push anında yakalar. `Paper/`, `docs/` ve `.md` değişiklikleri testi başlatmaz.
* **İlk sonuç:** iki sürümde de 354 test geçti, 4'ü atlandı (PS Move kitaplığı `libpsmoveapi` kurulu değil). Bu geliştirme ortamında huggingface.co kapalı olduğu için koşamayan 2 ses testi de orada geçti. Süre yaklaşık 5 dakika.
* **Kapsamadığı:** ekran kartı, gerçek kol, kameralar ve Modal eğitimi. Kurulumdan tek farkı torch'un ekran kartsız sürümü.

## 2026-12-27: İki kamera: kıskaç (`wrist`) ve tepe (`top`)
* **Ne:** operatör tarafındaki `front` kamerasının yerini tepedeki `top` aldı (masadan 46 cm yukarıda, 30° eğik, görüş açısı 45°). Veri anahtarı `observation.images.top` oldu; `mahut-run --front` artık `--top`. **`front` ile toplanmış veri kümesine ekleme yapılamaz**, eski modeller de bu kamerayla kullanılamaz.
* **Neden 30°:** bugünkü kolla 30 sahnede ölçüldü. Tam dik bakışta taşınan nesne adımların %42'sinde kolun arkasında kalıyor; 10°'de %6, 20°'de %4, 30°'de %3. Bu sayılar o kolundur; 6 eklemli başka bir kolla (15 görev) iki açıda da kapanma yok, 30°'de nesne daha büyük görünüyor. Yani 30° bugünkü kola göre ayarlanmış bir değer değil, güvenli bir seçim. Tablo: `docs/VLA_GOREV_TANIMLARI.md`.
* **Doğrulanmadı:** ölçümler simülasyonda. Kol değişince `check_arm.py` kameraları da denetler; gerçek kamerayı yerleştirince `mahut-run --camera-check`.

## 2026-12-27: `mahut-generate` paralel, `mahut-eval --replay`
* **Paralel üretim:** `--workers N` sahneyi N süreçte aynı anda oynatır (varsayılan en çok 4). Veri kümesine ve kuyruğa tek süreç yazar; Ctrl+C'den sonra aynı komut kaldığı yerden sürer. Süreç başına ~1,1 GB bellek.
* **Hız:** ekran kartsız 4 çekirdekte bölüm başına ~26 s'den ~17–19 s'ye indi; burada sınır, çizimin zaten bütün çekirdekleri kullanması. Ekran kartında ölçülmedi.
* **`--replay <veri kökü>`:** kaydedilen sahneleri aynı komut, tohum ve görünümle oynatır. Burada da başarısızsa model öğrenmemiştir; burada iyi, yeni sahnede kötüyse genelleyememiştir.
* **Eğitim girişinde iki düzeltme:** cihaz artık ayardan seçilir (`device: cpu`); ayardaki `null` değeri lerobot'a `None` yazısı olarak gidip hata veriyordu.

## 2026-12-27: Kod temizliği
* `scripts/` işe göre `arm/`, `task/` ve `devices/` klasörlerine ayrıldı; liste `scripts/README.md`. Bu günlükteki daha eski kayıtlarda geçen `scripts/<ad>.py` yolları taşınmadan önceki yerlerdir.
* `kinematics.py`'nin dosya okuma kısmı `robots/urdf.py`'ye çıktı. Planlayıcıda ve `mahut-record`'da uzun fonksiyonlar bölündü.
* Ortak kod denetimi: `ruff check .` (ayar `pyproject.toml`'da), GitHub testinde de koşar. `CLAUDE.md` baştan yazıldı.
* Davranış değişmedi: planlayıcı, IK, komut çözücü ve doğrulayıcı çıktısı `tests/snapshots/behavior.json` ile aynı. 367 test geçti; 2 ses testi bu ortamda huggingface.co kapalı olduğu için koşamadı.

## 2026-12-27: Zincirin tamamı başka bir kolla denendi
* **Neden:** kolun tasarımı değişebilir; hiçbir adım bugünkü kola göre ayarlanmış olmamalı.
* **Nasıl:** `tests/synthetic_arm.py` ile 6 kol eklemli, ölçüleri farklı bir kol yazıldı ve `MAHUT_URDF` ile seçildi. Kod değişmeden: `check_arm.py` geçti, `mahut-generate` 3/3, `mahut-validate` ve `mahut-act-dataset` geçti (eylem 7 boyutlu), `mahut-eval --replay` 1/1.
* **Gerçek kol tarafı:** aynı kolun ±90° sınırlı hâliyle sürücü ve `mahut-run` testlerinin 54'ü de geçti; değişen yalnızca firmware'deki `SERVO_PINS` ve `POT_MAP`. Sürücü servoların 180° döndüğünü varsayar (`US_PER_RAD`).
* **`check_arm.py`** artık kameraların görüşünü de denetler. Bilerek uygunsuz (uzun) bir kolla denendi: üç denetim kaldı, her birinin yanında bakılacak sabit yazdı.

## 2026-12-27: Boru hattı baştan sona çalıştırıldı (8 gösterim, işlemcide)
Amaç adımların birbirine bağlandığını görmekti, işe yarar bir model değil. Bugünkü kolla, simülasyonda, tek eğitim.
* **Zincir:** `mahut-generate` 8/8 → `mahut-validate` → `mahut-act-dataset` → `train_entry.py` (ACT, 3000 adım, ekran kartsız ~65 dk; kayıp 1,01 → 0,15) → açık çevrim → `mahut-eval` → `mahut-run`.
* **Açık çevrim:** ortalama hata 0,059 rad; hep ortalama eylemi veren tahminin hatası 0,407 rad.
* **`mahut-eval`:** eğitimdeki 8 sahnede 3/8 (kalanların 4'ü kavrama hatası), yeni 12 sahnede 0/12. 8 gösterimle beklenen sonuç.
* **`mahut-run`** (sürücü ve gerçek firmware kodu, ucunda simülasyondaki kol): kaydedilmiş eylemlerle 8/8. Modelle, `mahut-eval` ile aynı ölçüde 3/8 ve başarılan sahneler aynı.
* **Model iş bitince durmuyor:** `mahut-run` bütün 8 sahnede 600 adımın sonuna kadar sürdü ve 3 başarının 2'sinde nesneyi sonradan bozdu. Program başarıyı bilmez; yalnızca kol 60 adım kıpırdamazsa durur. Daha çok veriyle eğitilen modelde yeniden bakılmalı; o zamana dek iş bitince Ctrl+C.
* **Hata düzeltildi:** testlerdeki sahte kart, boş kapanan kıskaçta eksi gerilim veriyordu; sürücü doğruydu.
* **Doğrulanmadı:** gerçek kol, kameralar ve mikrofon; ekran kartında eğitim; yüzlerce gösterimle modelin başarısı.

## 2026-12-27: Kol kesinleşmeden yapılabilecekler
Hiçbiri bugünkü kola göre ayarlanmadı; kolu ilgilendirenler 6 eklemli başka bir kolla da denendi.

* **Ayrılmış komutlar üç kademe:** H1 (24) yalnızca yön yeni; H2 (37) nesne çifti yeni; H3 (37) taşınan nesne yeni (yeşil silindir eğitimde hiç taşınmaz). 336 komutun 98'i ayrıldı, 238'i eğitime kaldı. **Liste büyüdüğü için eski listeyle toplanmış veri artık `mahut-validate`'te sızıntı verir**; şu anki kameralarla toplanmış böyle bir veri yok.
* **`mahut-eval`:** oranların yanında %95 güven aralığı ve kademe başına sonuç. `--n-action-steps` ve `--temporal-ensemble` modelin kaç adımda bir yeniden bakacağını seçer (`mahut-run`'da da var). 8 gösterimle eğitilmiş küçük modelle, eğitimdeki 8 sahnede: 50 adımda bir 3/8, 25'te 1/8, 10'da 0/8, eylem ortalamasıyla 0/8. Aralıklar üst üste biniyor; gerçek modelle yeniden ölçülmeli.
* **`mahut-run` iş bitince durur:** kıskaç nesneyi bırakıp 3 cm uzaklaşınca. Otomatik sürücüyle iki kolda toplam 180 sahnenin 180'inde başarıdan sonra durdu, hiçbirinde erken durmadı. Yukarıdaki küçük modelle 8 sahnede: başarılan 3 sahnenin 3'ünde durdu ve yerleştirme bozulmadı (önceden 2'si sonradan bozuluyordu); başarılamayan 5 sahne adım sınırına kadar sürer.
* **Sesli komut:** Whisper'ın kendisinin emin olmadığı ses doğrudan uygulanmaz, onay ister. Eşikler Whisper'ın kendi varsayılanlarıdır; gerçek sesle denenmedi.
* **İtilen bölümler:** `mahut-generate` bölümlerin yarısında kolu kısa süre yolundan iter; kaydedilen eylem doğru yola döneni gösterir (`--push-share`, sidecar'da `pushed`). İtme, gösterimlerin başarısını düşürmedi (iki kolda itmeli ve itmesiz 260'ar bölümün hepsi başarılı). **Modele yararı görülmedi:** nesne yerlerini doğrudan bilen küçük bir ağ, 200 gösterimle eğitilip yeni sahnelerde denendi: itmesiz 20/240, yarısı itmeli 21/240. Bu ağ iki durumda da çok zayıf olduğundan ölçüm fark olmadığını kanıtlamaz. Asıl modelde `pushed` alanına göre iki ayrı eğitimle karşılaştırılmalı.
* **`mahut-record-real`:** aynı kumandalar, komutlar ve veri şemasıyla gerçek kolda kayıt; ayrı veri kümesine yazar. Sahte kart ve simülasyondaki kolla sınandı; 6 eklemli kolla da `Real-Sim` testlerinin 72'si geçti (değişen yalnızca firmware'deki `SERVO_PINS` ve `POT_MAP`). Telefon sunucusunun seçeneği `mahut-record`'da da `--phone-port` oldu.
* **`check_arm.py` öneri verir:** çalışma alanı uymuyorsa kolun ulaştığı en büyük dikdörtgeni, dinlenme duruşu uymuyorsa en yakın uygun yeri, hiçbir yer uymuyorsa nedenini yazar. Yalnızca öneri: `compute_workspace.py --suggest` (~30 s).
* **Asıl eğitimin adım sayısı, süresi, ücreti** `PROJE_REHBERI.md` bölüm 9'da. SmolVLA koşusunu küçük `--steps` ile bölmeyin: öğrenme hızı takvimi verilen adım sayısına göre kısalır.
* **Doğrulanmadı:** gerçek kol, gerçek kameralar, mikrofon, ekran kartında eğitim. Süre ve ücret kısa koşulardan hesaplandı.
