# MahutKol: Bütün Bulgular ve Yapılanlar (tek dosya)

Güncelleme: **2026-12-18**. Bu dosya depodaki bütün `.md` belgeleri, raporlar (`Fikirler/Raporlar/`), sonuç dosyaları (`Paper/results/`) ve git geçmişi taranarak yazıldı. Amaç: ekipteki herkesin **bir bilgiyi tek yerden arayıp bulabilmesi**.

**Nasıl kullanılır:** `Ctrl+F` ile anahtar kelime ara (ör. `K9`, `kıskaç`, `Modal`, `eşleyici`, `LIBERO-Para`, `yay`, `HRI`, `ADS1115`). Her bölümün sonunda **Kaynak** satırı ayrıntının hangi dosyada olduğunu söyler. Sayıların hepsi kaynak dosyalardan kopyalandı; bu dosya için yeniden hiçbir deney koşulmadı.

> 🆕 **En yeni sonuçlar:** eşleyicinin çevrimdışı testi (§4.9) ve Türkçe LIBERO-Para kapalı çevrim koşuları (§4.10), 2026-12-12 ile 12-18 arasında yapıldı. Tabloları `Paper/docs/other/result_tables.md` B14 ve B15'te.

---

## İçindekiler

0. [Tek bakışta](#0-tek-bakışta)
1. [Depo haritası: ne nerede](#1-depo-haritası-ne-nerede)
2. [Zaman çizelgesi](#2-zaman-çizelgesi)
3. [Main_project: simülasyon, veri, eğitim](#3-main_project-simülasyon-veri-eğitim)
4. [Paper: Türkçe talimatla VLA (LIBERO)](#4-paper-türkçe-talimatla-vla-libero)
5. [Real-Sim: gerçek kol köprüsü](#5-real-sim-gerçek-kol-köprüsü)
6. [Side_project: HRI teleop deneyi (SO-100, MuJoCo)](#6-side_project-hri-teleop-deneyi-so-100-mujoco)
7. [Fikirler: araştırma, planlar, kararlar](#7-fikirler-araştırma-planlar-kararlar)
8. [Bütçe ve harcamalar](#8-bütçe-ve-harcamalar)
9. [Kurulum tuzakları ve çözülmüş sorunlar](#9-kurulum-tuzakları-ve-çözülmüş-sorunlar)
10. [Eskimiş / birbiriyle çelişen belgeler](#10-eskimiş--birbiriyle-çelişen-belgeler)
11. [Yapılmayanlar ve açık işler](#11-yapılmayanlar-ve-açık-işler)
12. [Sözlük](#12-sözlük)

---

## 0. Tek bakışta

**Proje:** Kendi tasarımımız 5 serbestlik dereceli (5-DOF) robot kol + paralel kıskaç. Simülasyonda (ManiSkill 3) "kırmızı küpü yeşil silindirin sağına koy" gibi ilişkisel yerleştirme görevini öğrenen bir VLA (görme-dil-eylem modeli) eğitmek, Türkçe (yazılı ve sesli) komutla çalıştırmak ve sonunda gerçek kola taşımak. Yanında bir makale çalışması: **VLA'lar Türkçe anlıyor mu, nasıl düzeltilir?**

**Makalenin tek cümlesi (2026-12-07 kararı):** "VLA'lar Türkçe anlamıyor. Nedenini LIBERO'da gösteriyoruz, düzeltme yollarını karşılaştırıyoruz ve en iyisini gerçek kolda doğruluyoruz."

| Hat | Durum (2026-12-18) |
|---|---|
| Simülasyon (yeni kol v2) | Hazır. Gerçekçi servo modeli (yerçekimi + hız/tork sınırı). Scripted başarı 56/60 (%93,3). |
| Veri hattı | Hazır (teleop telefon/PS4 + scripted → LeRobot v3 → doğrulama). Yeni kol v2 ile büyük veri **henüz toplanmadı**. |
| Eğitim | Modal + Colab hattı ve kişiler arası "devir" sistemi hazır. Yalnız duman/ezber koşuları yapıldı (eski kolda). **Gerçek eğitim yok.** |
| Türkçe ses hattı | Hazır (faster-whisper + kural tabanlı ayrıştırıcı). Gerçek mikrofonla sistematik test yok. |
| Paper (LIBERO) | Teşhis bitti: doğrudan Türkçe 4 modelde de çalışmıyor (yanlış talimatla aynı). Çeviri, nesne adları korunursa çalışıyor. **Yeni:** eşleyici (LaBSE) Türkçe LIBERO-Para'da VLA-Adapter'ı %2'den **%81'e** çıkarıyor. |
| Real-Sim | ESP32-S3 + tek motorla LeRobot sürücüsü uçtan uca çalıştı (2026-11-20). Tam kol yok. |
| Side_project (HRI) | Bitti: 8 katılımcı × 3 arayüz (PS4, telefon, kamera). Telefon en kullanışlı (SUS 76). |

---

## 1. Depo haritası: ne nerede

| Klasör | Ne var | İlk okunacak dosya |
|---|---|---|
| `Main_project/` | Ana hat: ManiSkill sim, `mahut_kol` Python paketi, teleop, kayıt, Modal eğitimi, değerlendirme | `Main_project/PROJE_REHBERI.md`, günlük `Main_project/YAPILANLAR.md` |
| `Paper/` | Türkçe talimatla LIBERO deneyleri. Her klasör `real/` (makaleye girecek) + `other/` (ön test, notlar) | `Paper/docs/README.md` |
| `Real-Sim/` | ESP32-S3 MicroPython firmware, LeRobot robot sürücüsü `lerobot_robot_mahut` | `Real-Sim/HATIRLATICI.md` |
| `Side_project/` | SO-100 MuJoCo teleop (telefon WebXR, webcam, PS4) ve HRI deneyi. Ana pakete bağlı değil, **dosyalarına dokunulmaz**; git deposunda yok | `Side_project/README_HRI.md`, `Side_project/ORAL_EXAM_DENIZ.md` |
| `Fikirler/` | PM notları, görev promptları, raporlar, literatür taraması | `Fikirler/Raporlar/`, `Fikirler/Arastirma/00_OZET.md` |
| `graphify-out/` | Otomatik bilgi grafı (elle düzenleme) | `graphify-out/GRAPH_REPORT.md` |

**Önemli dosyalar (kim neyi arar):**

| Aranan | Dosya |
|---|---|
| Komutlar, kurulum, klasör yapısı | `Main_project/PROJE_REHBERI.md` |
| Görev kuralları (yönler, başarı, kameralar) | `Main_project/docs/VLA_GOREV_TANIMLARI.md` (bazı sayılar eski, bkz. §10) |
| Donanım (servo, ESP32) | `Main_project/docs/DONANIM_BILGILERI.md` |
| Arkadaşlara eğitim devri kılavuzu | `Main_project/docs/EGITIM_DEVIR_KILAVUZU.md` |
| Yeni kol raporları | `Fikirler/Raporlar/05_yeni_kol.md`, `07_yeni_kol_v2.md`, `08_kol_erisim_benchmark.md`, `09_kol_kapasite_kamera.md` |
| Faz 0 değerlendirme teşhisi | `Fikirler/Raporlar/01_faz0_eval_teshis.md` |
| 4 VLA'nın Türkçe karşılaştırması | `Fikirler/Raporlar/06_vla_karsilastirma.md` |
| Bütün sonuç tabloları (Paper) | `Paper/docs/other/result_tables.md` |
| Makale planı | `Paper/docs/other/makale_plani.md` |
| Eşleyici fikri | `Paper/docs/other/fikir_gorev_eslestirici.md` |
| 109 makalelik katalog + notlar | `Paper/docs/other/kaynak_katalogu.md`, `makale_notlari.md` (tam metinler yalnızca yerelde: `Paper/docs/other/kaynaklar/*.txt`) |
| Danışman sunumu notları (27 Kas) | `Paper/docs/other/SUNUM_NOTLARI.md` |
| Talimat yazanlara kılavuz (HUM-TR) | `Paper/docs/real/TALIMAT_YAZIM_KILAVUZU.md` |
| Ham sonuçlar (CSV) | `Paper/results/real/libero_summary.csv`, `results/real/matcher_offline/summary.csv`, `results/real/translation/summary.csv`, `results/other/backbone_pretest.csv` |

---

## 2. Zaman çizelgesi

| Tarih | Ne oldu |
|---|---|
| ~2026-10 | Başlangıç: SO-100 STL'leri incelendi, PS4 teleop, SO-100 URDF, ManiSkill entegrasyonu, PushCube/PickCube görevleri. Kayma (drift) sorunu çözüldü. (`YAPILANLAR.md` §1–13) |
| 2026-10-15 | Fizik motoru ve donanım düzeltmesi (FT5330M tork, kıskaç kuvveti 477 N → 15 N). |
| 2026-11-06 | Türkçe ses hattı (ses kaydı, faster-whisper, ayrıştırıcı, `VoiceCommander`). İlk commit. |
| 2026-11-07 | VLA veri toplama hattı: 9 nesneli `MultiShapeRelationalTask`, komut katmanı, telefon teleopu, LeRobot kaydı, scripted demolar, doğrulama, değerlendirme. |
| 2026-11-09 | Modal eğitim hattı + uçtan uca duman/ezber koşuları ($0,75). Eğitim devir sistemi (`cloud/devir.py`). Literatür taraması (`Fikirler/Arastirma/`). |
| 2026-11-13 | İyileştirme planı (`Fikirler/IYILESTIRME_PLANI.md`). |
| ~2026-11-15 | Faz 0 değerlendirme teşhisi (`01_faz0_eval_teshis.md`): ACT bırakmayı öğrenmemiş. |
| 2026-11-18 | **Yeni kol v1** entegrasyonu (FT5330M ×5, 6 boyutlu eylem). Paper: 3 yakın makale okundu. |
| 2026-11-20 | Real-Sim: tek motorla LeRobot sürücüsü çalıştı. Telefonla yeni kolda 2 başarılı teleop bölümü. |
| 2026-11-21 | Depo 4 hatta ayrıldı, Main_project sadeleştirildi, açık kaynak paketleme (`mahut-*` komutları). Paper Aşama 0 (omurga ön testi) ve Aşama 1 (SmolVLA ilk gözlem). |
| 2026-11-27 | Danışman sunumu (`SUNUM_NOTLARI.md`). |
| 2026-11-28 | Çevirmen karşılaştırması (5 çevirmen, chrF). |
| 2026-11-30 | Eşleyici fikri ilk taslak. |
| 2026-12-03 | X-VLA, VLA-Adapter (yerel), π0.5 (Modal, $1,26) × 8 kol × 2 suite; X-VLA ve VLA-Adapter n = 50 tekrarı. |
| 2026-12-04 | 6 makalenin tam metni okundu; katalog 109 makaleye çıktı. |
| 2026-12-07 | **Yeni kol v2** (uzun kol + gerçek 4-çubuk kıskaç, 25 mm nesneler). Erişim benchmark'ı, kapasite/kamera raporu, gerçekçi servo modeli. **Tek makale kararı** (LIBERO + gerçek kol), modeller VLA-Adapter, X-VLA, π0.5. |
| 2026-12-10 | Omuz yayı (yerçekimi dengeleme) tasarımı ve sim doğrulaması. |
| 2026-12-12 → 17 | Türkçe LIBERO-Para (4.092 ifade) ve LangGap Türkçe çevirisi; eşleyici çevrimdışı testi (e5, LaBSE, Qwen). |
| 2026-12-17 → 18 | Türkçe LIBERO-Para kapalı çevrim: VLA-Adapter 5 kol tamam, X-VLA 4 kolun 3'ü tamam, 1'i yarım. |

---

## 3. Main_project: simülasyon, veri, eğitim

### 3.1 Robot kol: geçmiş sürümler

| Sürüm | Ne | Akıbet |
|---|---|---|
| SO-100 (SO-ARM100) | İlk STL'ler aslında bu açık kaynak kola aitti; URDF yazıldı, ManiSkill'de kullanıldı | Bırakıldı; `Side_project/`'te MuJoCo sürümü duruyor |
| Eski MahutKol (4-DOF → 5-DOF + kramayer kıskaç) | Lazy-Susan tabanlı, 7 eklem, 7 boyutlu eylem. Faz 0 ve ilk Modal koşuları bunda yapıldı | 2026-11-18'de bırakıldı, verisi yerelde silindi |
| **Yeni kol v1** (2026-11-18) | FT5330M ×5 (±90°), tek servolu kıskaç → iki prizmatik parmak, 6 boyutlu eylem | v2 ile değiştirildi |
| **Yeni kol v2** (2026-12-07, güncel) | Üst kol ve önkol 13 cm (L130), yatay erişim ~48 cm, toplam 1,14 kg, gerçek 4-çubuk kıskaç | Güncel |

**Güncel kolun (v2) özellikleri:**
- URDF: `src/mahut_kol/assets/urdf/mahut_kol.urdf`, `scripts/mjcf_to_urdf.py` ile `Main_project/Yeni_model/arm_mujoco.xml`'den üretilir. `Yeni_model/` **git'te yok**: URDF'i yeniden üretmek için bu klasör gerekir. URDF elle düzenlenmez.
- Eklemler: `joint0..4` (FT5330M, ±90°) + `finger_left/right` (0 = açık, 0,0301 m = kapalı).
- **Eylem/state 6 boyut:** 5 kol eklemi (rad) + kıskaç servo açısı (rad, 0 = açık, 2,094 = kapalı). Robot qpos 7 boyut; `robot_state()` çevirir. Servo açısı → parmak kayması doğrusal değil, 13 noktalı tablo (`GRIPPER_MAP`).
- Kıskaç: j6 servosu 0–120° → taşıyıcılar 0–30 mm. Açıkken pedler arası 60 mm, **parmak uçları arası 27 mm** → görev nesneleri **25 mm**.
- **CAD'den bilinçli sapma:** kıskaç bilek roll servosuna **90° döndürülmüş** monte (`joint4 = 0`'da parmaklar yatay). Gerçek kol da böyle monte edilmeli. (v1'deki "46 mm açıklık" sapması v2'de kalktı.)
- FK/IK: `robots/kinematics.py`, saf numpy; SAPIEN TCP ile 500 pozda en çok 0,0002 mm fark. Eğim kısıtlı DLS IK.
- Kavrama: masada dikey kavrama mümkün; eğim 0–30° (`GRASP_TILTS_DEG = (0, 10, 20, 30)`), 30°+ eğimde ped köşesi masaya iniyor.

**Gerçekçi servo modeli (2026-12-07, kullanıcı onayı):**
- ManiSkill varsayılanı kol linklerinde **yerçekimini kapatıyordu** (`balance_passive_force`). Artık açık (`balance_passive_force=False`).
- `ServoArmController`: hız sınırı **5,45 rad/s**, tork sınırı **3,43 Nm** (FT5330M, 7,4 V). Sönüm 20 → 5 (PhysX "hayalet hız" sorunu yüzünden; yüksek sönüm 0,4–1,4° sarkma yapıyordu).
- Scripted planda adım başına eklem değişimi servo hızının %80'iyle sınırlandı (`MAX_JOINT_STEP`; IK dal değişimi tek adımda 0,37 rad sıçratıyordu).
- ⚠️ Bu tarihten önce kaydedilen veriler yerçekimsiz, hız sınırsız simle üretildi; yeni veriyle **karıştırılmamalı**.

**Kapılar (v2):** G1 URDF geçti (9 link, 1,139 kg) · G2 adım cevabı %90'a 0,15 s, aşım 0, üç şekil 6 cm kaldırıldı · G3 FK–SAPIEN testi geçti · G4 spawn 200/200 · G5 kameralar geçti · G6 scripted **56/60 = %93,3** (7,4 V ayarıyla; 4 hatanın hepsi prizma yerleştirme ıskası, xy 12–24 mm; kapı ≥ %95'in bir bölüm altında). Önceki ayarlar: v2 yerçekimsiz 59/60, 6 V servo 57/60.

**Kaynak:** `Fikirler/Raporlar/05_yeni_kol.md`, `07_yeni_kol_v2.md`, `Main_project/YAPILANLAR.md` (2026-12-07 bölümleri).

### 3.2 Görev ortamı: `MultiShapeRelationalTask`

- Dosya: `src/mahut_kol/envs/multi_shape_task.py`. 9 nesne = 3 şekil (küp, silindir, üçgen prizma) × 3 renk (kırmızı, yeşil, mavi). Prizma meshi `assets/objects/triangular_prism.obj` (`python -m mahut_kol.envs.prism_mesh` ile yeniden üretilir).
- Komut: "manipüle nesneyi referans nesnenin FRONT/BACK/LEFT/RIGHT/TOP'una koy". Δ = 0,06 m.
- Kurallar: manipüle ≠ referans; **referans prizma ise TOP geçersiz** (sivri tepe). Geçerli komut sayısı: 9 × 8 × 5 − 24 = **336**.
- Yönler front kameraya göre: front kamera operatör tarafında, **görüntünün sağı = +y = RIGHT**, FRONT = referansın robota bakan tarafı (karar: olduğu gibi kalır).
- Başarı = **yerleşti** (hedefe yatay < 0,025 m, |Δz| < 0,012 m, ≤ 20° eğim) ∧ **bırakıldı** (servo < 0,05 rad, temas yok) ∧ **durağan** (3 adım).
- Kayıtta 2 distractor (toplam 4 aktif nesne). Aktif olmayanlar z = −10'a "park" edilir (PhysX'in zeminden fırlatmasını önlemek için). Yerleşim çakışmasız (rejection sampling), hedef nokta boş tutulur.
- Kameralar: `front` + `wrist` (224 × 224). Bölüm en çok 600 adım (20 Hz'de 30 s).
- Çalışma alanı (v2): **x 0,10–0,22, y ±0,14** (336 cm²).

### 3.3 Erişim benchmark'ı (rapor 08)

- Kol ~48 cm'ye uzanıyor ama bugünkü görev alanı, yazılımla erişilebilecek alanın yalnızca **~%25'ini** kullanıyor.
- Sınırlayan kavrama değil, **taşıma yüksekliğine (8,5 cm) aynı eğimde çıkmak**.

| Durum | En büyük dikdörtgen | Alan |
|---|---|---|
| Bugünkü görev alanı | x 0,10–0,22, y ±0,14 | 336 cm² |
| Tek eğim 0–30° | x 0,06–0,22, y ±0,20 | 640 cm² |
| Eğim serbest 0–90° | x 0,06–0,32, y ±0,26 | 1352 cm² |

- Donanım varyantları: en etkili değişiklik **üst kolu uzatmak** (cm başına ~+1,5 cm erişim, +%12 alan). İkisi birlikte +3 cm → alan ×1,65. Tabanı +8 cm'den fazla yükseltmek doymuş. Bileği kısaltmak ve eklem aralığını ±135°'ye açmak işe yaramıyor.
- Öneri: (1) yazılımla 30°'yi açıkça kullan (×1,3), (2) alma ve bırakmada ayrı eğim, taşımada eğim değişimi (×4'e kadar), (3) gerekirse üst kolu +2–4 cm uzat.
- **Kaynak:** `Fikirler/Raporlar/08_kol_erisim_benchmark.md`, betikler `scripts/reach_benchmark.py`, `scripts/grasp_benchmark.py`.

### 3.4 Kol kapasitesi, bilek kamerası, omuz yayı (rapor 09)

- **Bilek kamerası (XIAO ESP32S3 Sense, 10–25 g) sorun değil:** statik torku en çok ~0,1 Nm artırıyor, dinamikte ölçülebilir fark yok. 50 g'a kadar da olur.
- **Asıl zayıf nokta omuz (j1):** uzakta yatay kolda statik 1,2–1,45 Nm; FT5330M'in **sürekli torku 1,16 Nm**. Dinamikte omuz RMS torku 1,41 Nm (sürekli sınırın üstünde → uzun çalışmada ısınma).
- Taşıma kapasitesi (kamera 25 g, en kötü poz): pratik sınır (stall'ın yarısı, 1,72 Nm) ile **108 g**; stall 7,4 V ile 553 g.
- **Omuz yayı (sıfır boylu yay, Anglepoise ilkesi):** önerilen **eksik dengeli** ayar (k·a·b = 0,81 Nm, 32° geri) omuz yükünü −0,24…+1,43 Nm'den **+0,05…+0,65 Nm**'ye indiriyor; yük hep pozitif kalıyor, dişli boşluğu kapalı. Tam denge önerilmiyor (yük yön değiştirip dişli boşluğunu açıyor). Pratik taşıma kapasitesi 108 g → ~308 g.
- Simde (90 bölüm): yay görevi bozmuyor (89/90 → 85/90, fark anlamlı değil, Fisher p ≈ 0,2).
- Son yapım tasarımı: makara V623, omuz ekseninin 34 mm arkası 83 mm üstü; k 0,20–0,42 N/mm arası yaylar; örnek k = 0,29 N/mm, a = 40 mm. Yapım kılavuzu: https://claude.ai/artifact/B4mEnui5humNevfoJiiTKq
- **Kaynak:** `Fikirler/Raporlar/09_kol_kapasite_kamera.md`, betik `scripts/arm_capacity.py`.

### 3.5 Komut katmanı ve Türkçe ses hattı

- `commands/`: `Command` (ayrıştırıcı JSON ↔ reset seçenekleri), İngilizce talimat şablonları (+ seed'li yeniden ifade), 5 sayısal slot, `BalancedCommandQueue` (kapsama garantili, devam ettirilebilir), **30 komutluk held-out** (`commands/heldout_commands.json`), komut kaynakları queue/text/voice.
- ACT dil almaz: `commands/onehot.py` 5 slotu **17 boyutlu one-hot**'a çevirir (`observation.environment_state`).
- `speech/` (tamamen yerel): `audio_recorder` (16 kHz mono, push-to-talk/VAD) → `stt_engine` (faster-whisper, CUDA float16 / CPU int8) → `command_parser` (kural tabanlı, Türkçe ekleri tanır: "küpü", "silindirin", "sağına") → `voice_commander`. Whisper'a alan kelimeleri `initial_prompt` + hotwords ile veriliyor; bulanık eşleme + onay yedeği var.
- Deneme: `python3 scripts/test_voice_command.py --mode text --input-text "Kırmızı küpü al yeşil silindirin sağına koy"`.
- ⚠️ Araştırma uyarısı (`Fikirler/Arastirma/00_OZET.md`): komut örnekli `initial_prompt` + Whisper halüsinasyonu + RMS VAD + bulanık ayrıştırıcı zinciri gürültüden geçerli komut üretebilir. Ölçülmedi.
- Whisper Türkçe WER (Fleurs): base 27,5, small 15,9, large-v2 8,4 → demo için en az `small`.

### 3.6 Teleoperasyon

- `teleop/`: cihazdan bağımsız `ActionSource` (6 boyutlu `pd_joint_pos`), `MahutPS4Controller` (gamepad/klavye), telefon (`phone_webxr.py` + `phone_server.py` + `web/index.html`, Side_project'ten uyarlanmış kopya).
- Telefon: FastAPI/uvicorn WebSocket, `adb reverse`, eğim kısıtlı DLS IK, debriyaj, EMA, adım sınırı, parmak–masa koruması. Kontrol bilek kamerası çerçevesinde.
- 2026-11-20: yeni kol v1'de telefonla **2 başarılı bölüm** (küp → prizmanın sağı 13,7 s; prizma → silindirin solu 19,2 s), `~/vla_data/mahut_yenikol_deneme`.
- PS4/klavye yeni kolda elle denenmedi.
- Teleop bölümleri scripted'tan ~2,4 kat uzun (eski kol: teleop ort. 376 adım, scripted 160).

### 3.7 Kayıt ve veri

- Doğrudan **LeRobot v3** formatı (lerobot 0.4.4), fps 20. Var olan veri kümesine ekler, şema uyuşmazsa dokunmadan hata verir. Yan dosya `mahut_episodes.jsonl`.
- Komutlar: `mahut-record` (teleop), `mahut-generate` (scripted), `mahut-validate` (şema/kapsama/held-out sızıntısı), `mahut-act-dataset` (ACT türev kümesi), `mahut-eval` (kapalı çevrim). Hepsi `pip install -e .` ile gelir.
- Varsayılan veri kökü `~/vla_data/mahut_multishape`; **veri asla silinmez, yalnızca eklenir**.
- Diskteki kümeler (2026-12-18): `~/vla_data/mahut_yenikol_deneme` (telefon, 2 bölüm), `mahut_yenikol_smoke` (20 scripted) + `_act`. ⚠️ Bunlar **35 mm nesneli, eski kıskaç aralıklı, yerçekimsiz** simle kaydedildi; yeni veriyle karıştırılmamalı. `~/vla_runs` boş.

### 3.8 Scripted (otomatik) politika başarısı: zaman içinde

| Tarih / kol | Sonuç | Not |
|---|---|---|
| Eski kol (11-07) | 60/66 = %91 | IK erişilemez 5, yerleştirme ıskası 1; ~8 s/bölüm |
| Eski kol duman verisi (11-09) | 250 bölüm, 269 denemede %92,9 | `mahut_smoke_v1` |
| Yeni kol v1, CAD kıskacı 38 mm | 48/60 = %80 | Küp 5/16; döndürülmüş küp sığmıyordu |
| Yeni kol v1, 46 mm kıskaç | **59/60 = %98,3** | Spawn erişimi %99,7 |
| Yeni kol v2, yerçekimsiz | 59/60 = %98,3 | Spawn 200/200 |
| v2, servo 6 V | 57/60 = %95,0 | |
| **v2, servo 7,4 V (güncel)** | **56/60 = %93,3** | 4 hata da prizma |
| v2 + omuz yayı (sim, 90 bölüm) | yaysız 89/90, yaylı 85/90 | Fark anlamlı değil |

Bilinen sorun: scripted planlayıcı uzak noktalarda başarısız eğimleri sırayla denediği için yavaş (200 sahne spawn kontrolü ~50 dk).

### 3.9 Eğitim: Modal ve Colab

- `cloud/`: `modal_app.py` (imaj + Volume'lar `mahut-datasets`, `mahut-runs`), `train_entry.py` (koşu/devam), `mahut_cloud.py` (CLI). Colab alternatifi `cloud/colab_train.ipynb` (veri/çıktı Drive `MyDrive/MahutKol/`).
- Politikalar: **SmolVLA** (`lerobot/smolvla_base`, front → camera1, wrist → camera2) ve **ACT** (dilsiz, 17 boyutlu one-hot; türev veri kümesiyle standart `lerobot-train`).
- Kesilmeye dayanıklı: yarım checkpoint'e düşmez, kalıcı hatada yeniden denemez, zaman aşımında son checkpoint'ten devam eder (denendi).
- Checkpoint boyutları: ACT 592 MB, SmolVLA 1,26 GB.

**Ölçümler (eski kol, 250 scripted bölüm, batch 16):**

| Koşu | GPU | Adım | Süre | Adım/s | Loss |
|---|---|---|---|---|---|
| act_duman_01 | L4 | 300 | 68 s | 9,8 | 25,4 → 2,68 |
| smolvla_duman_01 | A10 | 300 | 204 s | 1,88 | 0,224 → 0,056 |
| act_ezber_01 (10 bölüm) | A10 | 3000 | 369 s | 9,9 | 25 → 0,373 |
| smolvla_ezber_01 (10 bölüm) | A10 | 2000 | 1135 s | 1,90 | 0,357 → 0,008 |

- Gerçek fatura (2026-11-09): **$0,749**. Tahmin için **×1,2 çarpanı** kullan.
- Açık çevrim ezber hatası (MAE, rad): ACT 0,023, SmolVLA 0,019; ortalama-eylem tabanı 0,187 → hat doğru.
- Yerel çıkarım (RTX 4060 8 GB): SmolVLA tepe ~1,9 GB GPU, ~125 adım/s; ACT ~1,2 GB, ~250 adım/s.
- π0 / π0.5 yerelde sığmaz (bf16 ağırlık ~7–8 GB).
- **Kaynak:** `Main_project/YAPILANLAR.md` §16, `PROJE_REHBERI.md` §9.

### 3.10 Eğitimi kişiler arasında devretme (`cloud/devir.py`)

- Fikir: herkes **kendi** Modal hesabıyla (ücretsiz kredi) sırayla kısa eğitim turu yapar; son checkpoint'i Drive'dan indirir, devam ettirir, yeni tar'ı Drive'a yükler.
- Komutlar: `durum`, `sabit-olustur`, `kur`, `basla`, `devam`, `paketle`, `temizle`. Güvenli tar + manifest/sha256, çatallanma koruması, kredi sınırı.
- Uçtan uca denendi (ACT, 3 tur, 3 "kişi"): adım sayacı ve loss kaldığı yerden sürdü (3,877 → 3,670 → 2,954 → 2,666). Harcama ≈ $0,08.
- Hatalı senaryolar (yarım tar, bozuk bit, kirli git, farklı sürüm) doğru şekilde durdu.
- Boyut: `sabit_v1.tar` 341 MB, ACT iterasyon tar'ı 619 MB.
- Kurallar: token paylaşılmaz, karta bilgi girilmez, aynı anda iki kişi aynı iterasyondan devam etmez, herkes aynı git commit'inden çalışır.
- **Kaynak:** `Main_project/docs/EGITIM_DEVIR_KILAVUZU.md`, `Main_project/Data_Model/README.md`.

### 3.11 Faz 0: kapalı çevrim değerlendirme teşhisi (eski kol)

Soru: ezber checkpoint'lerinin 0/5 başarısı hat hatası mı, eğitim mi, yürütme ayarı mı?

| Politika | Ayar | Eğitim sahnesi (10) | Yeni sahne (10) |
|---|---|---|---|
| scripted | – | 10/10 | 8/10 |
| ACT | n_action_steps 50 | 0/10 (yaklaştı 8, kavradı 9, taşıdı 6, bıraktı 0) | – |
| ACT | temporal ensemble 0,01 | 0/10 | 0/10 |
| **SmolVLA** | **n_action_steps 10** | **3/10** | 0/10 |

- **Hat hatası yok.** ACT yaklaşıyor, kavrıyor, taşıyor ama **bırakmıyor**: demolar başarı anında kesildiği için bırakma fazı eğitimde çok az kare.
- Öneri: bölüm sonuna başarı sonrası ~15–20 kare "parmak açık, kol durağan" ekle; ACT için `n_action_steps` 25–50 ya da ensembling, SmolVLA için 10.
- **Kaynak:** `Fikirler/Raporlar/01_faz0_eval_teshis.md`, ham çıktı `Fikirler/Raporlar/ev/`.

### 3.12 Testler

- `pytest tests/` (lerobot venv'inde): son tam koşu **210 geçti** (2026-12-07). (Kasım'da 227'ydi; prizma testleri birleşince sayı azaldı.)
- 9 nesneli ortam: `pytest tests/test_multi_shape_task.py tests/test_shape_objects.py tests/test_prism.py`.
- Robot doğrulama betikleri: `scripts/check_urdf.py`, `scripts/check_robot_control.py`, `scripts/compute_workspace.py --spawn-check N`, `scripts/render_task_cameras.py`.

---

## 4. Paper: Türkçe talimatla VLA (LIBERO)

### 4.1 Soru, plan, katkı

- **Soru:** Türkçe (yazılı, sesli) talimatla çalışan bir VLA en iyi nasıl elde edilir?
- **Plan (2026-12-07):** tek makale. (1) Teşhis (LIBERO, büyük ölçüde bitti) → (2) düzeltmelerin karşılaştırılması: en iyi çeviri, **eşleyici**, Türkçe bilen omurga, küçük Türkçe ince ayar → (3) gerçek kol, prizma görevi.
- **Modeller:** VLA-Adapter, X-VLA, π0.5. SmolVLA ana kollardan çıkarıldı (en kırılgan); sonuçları teşhis bölümünde destek.
- **Katkı iddiası:** ilk Türkçe VLA değerlendirmesi, Türkçe dışı bir dilde düzeltme yollarının ilk karşılaştırması, ilk **insan yazımı Türkçe** test seti (HUM-TR). Not: insan yazımı **İngilizce** set zaten var (2610.10526); kapalı listeye eşleme İngilizcede denenmiş (2610.19438 Ek M). Eşleyici "ilk" diye yazılmamalı.
- **Eşleyicinin rolü:** ana katkı değil, **güçlü ucuz taban**. Türkçe eğitilmiş modelin geçmesi gereken çıta. Yalnız Türkçe eğitilmiş model listede olmayanı yapabilir.
- **Kaynak:** `Paper/docs/other/makale_plani.md`, `yapilacaklar.md`.

### 4.2 Kollar (deney koşulları)

| Kol | Talimat |
|---|---|
| K0 | Özgün İngilizce eğitim cümlesi (taban) |
| K1 | Türkçe, doğrudan (elle çeviri, `data/real/<suite>_tr.json`) |
| K2 | TR → EN, Qwen3-VL-2B ("zayıf çevirmen") |
| K2_nllb | TR → EN, NLLB-200 1.3B |
| K2_tgemma | TR → EN, TranslateGemma |
| K2_tgemma_gloss | TR → EN, TranslateGemma + terim sözlüğü |
| K2_google | TR → EN, Google Translate |
| K9 | **Yanlış görevin** Türkçesi (kontrol: dil okunmuyorsa "tahminle" ne kadar başarılır) |
| K9en / empty | Yanlış görevin İngilizcesi / boş talimat (`empty` tanımlı ama hiç koşulmadı) |
| SC_* | Tek kelime değişimi (SmolVLA) |
| PARA_EN / PARA_TR / PARA_TR2EN / PARA_MATCH | LIBERO-Para İngilizce ifade / Türkçesi / NLLB ile geri çeviri / LaBSE eşleyici (§4.10) |

**Margin** = başarı(doğru talimat) − başarı(K9). **Dil payı** = (K0 − K9) / K0.

### 4.3 Aşama 0: dil omurgası ön testi (50 soru, yerel)

| VLA | Omurga | Token şişmesi TR/EN | VQA EN | VQA TR | Açık |
|---|---|---|---|---|---|
| SmolVLA | SmolVLM2-500M | 2,01 | 0,56 | 0,32 | 0,24 |
| Qwen3-VL tabanlı | Qwen3-VL-2B | 1,51 | 0,58 | 0,50 | 0,08 |
| π0.5 | PaliGemma-3B (mix) | 1,21 | 0,68 | 0,62 | 0,06 |

Not: π0.5'in kullandığı "pt" sürümünün Türkçesi "mix"ten zayıf olabilir. **Kaynak:** `Paper/results/other/backbone_pretest.csv`.

### 4.4 Aşama 1: SmolVLA ilk gözlem (2026-11-21, Goal, n = 10)

K0 **%80** · K1 **%0** · K2 (Qwen) %0 · K9 %0. Türkçe talimat model için yanlış talimatla aynı. **Kaynak:** `Paper/docs/other/ASAMA1.md`.

### 4.5 SmolVLA tek kelime testi (SC)

| Değişim | Goal (K0 %80) | Spatial (K0 %90) |
|---|---|---|
| İsim (stove → cooktop, rack → shelf) | **%10** | **%30** |
| the → a | %20 | %90 |
| "please" ekleme | %30 | %60 |
| Fiil (put → place) | %70 | %30 |

Checkpoint cümleyi **ezberliyor**, anlamıyor. Sebep: `smolvla_libero` `train_expert_only=True` (dil modeli donuk). **Kaynak:** `Paper/structral_change_test/`, `fikir_gorev_eslestirici.md` §2.

### 4.6 Dört model × 8 kol (n = 10, görevler [1,4,6,8,9] × 2 bölüm)

**LIBERO-Goal (başarı %)**

| Model | K0 | K1 | K2 Qwen | nllb | tgemma | tgemma_gloss | google | K9 |
|---|---|---|---|---|---|---|---|---|
| SmolVLA | 80 | 0 | 0 | 60 | 30 | 50 | 20 | 0 |
| X-VLA | 100 | 0 | 40 | 100 | 60 | 70 | 90 | 0 |
| VLA-Adapter | 100 | 0 | 40 | 100 | 60 | 60 | 80 | 10 |
| π0.5 | 90 | 0 | 40 | 90 | 80 | 90 | 80 | 0 |

**LIBERO-Spatial (başarı %)**

| Model | K0 | K1 | K2 Qwen | nllb | tgemma | tgemma_gloss | google | K9 |
|---|---|---|---|---|---|---|---|---|
| SmolVLA | 90 | 0 | 0 | 0 | 0 | 0 | 10 | 0 |
| X-VLA | 100 | 40 | 60 | 70 | 60 | 80 | 100 | 40 |
| VLA-Adapter | 80 | 0 | 20 | 60 | 40 | 30 | 70 | 0 |
| π0.5 | 100 | 30 | 90 | 90 | 90 | 100 | 80 | 50 |

n = 10'da güven aralıkları 30–50 puan genişliğinde; tek hücreyi sıralama olarak okuma. **Kaynak:** `Fikirler/Raporlar/06_vla_karsilastirma.md` §1, `Paper/results/real/libero_summary.csv`.

### 4.7 X-VLA ve VLA-Adapter, n = 50 (ana sonuçlar)

| Model | Suite | K0 | K1 | K2 Qwen | nllb | tgemma | tgemma_gloss | google | K9 |
|---|---|---|---|---|---|---|---|---|---|
| X-VLA | goal | 98 | 4 | 52 | **100** | 66 | 66 | 88 | 2 |
| VLA-Adapter | goal | 98 | 4 | 30 | 86 | 60 | 64 | 80 | 6 |
| X-VLA | spatial | 98 | 30 | 70 | 68 | 68 | 76 | **92** | 36 |
| VLA-Adapter | spatial | 94 | 10 | 22 | 58 | 46 | 40 | 62 | 6 |

(Wilson %95 aralıkları `result_tables.md` B4'te.) π0.5 yalnızca n = 10'da (n = 50 Modal'da ~$5–6, yapılmadı).

**Ana bulgular (teşhis):**
1. **Doğrudan Türkçe (K1) 4 modelde de çalışmıyor:** her hücrede K9 aralığında. Türkçe talimat = yanlış talimat. Çok dilli omurgalı π0.5 ve VLA-Adapter (Qwen2.5) dahil: omurganın Türkçe bilmesi, yalnız İngilizce LIBERO ile ince ayarlanmış eylem kafasına geçmiyor.
2. **Spatial'de K1 > 0 dil değil sahne tahmini:** X-VLA spatial K9 = 36'nın tamamı görev 1 ve 8'den (9/10, 9/10). Goal'de her şey 0'a yakın → **Goal dili ölçen tek suite**.
3. **Çeviri yalnızca nesne adları korunursa çalışıyor.** Qwen "bowl → case", "stove → oven", "plate → table" yapınca en iyi model de 0/2. NLLB'nin Goal çevirilerinin 3'ü eğitim cümlesinin birebir aynısı → %100.
4. **Hiçbir kol K0'ı geçmiyor** (eşleştirilmiş: en çok +1 bölüm).
5. **Model sırası İngilizce yeniden ifade sağlamlığıyla aynı:** π0.5 > X-VLA > VLA-Adapter > SmolVLA (çeviri kollarının ortalaması K0'ın Goal %84 / %72 / %68 / %40'ı).
6. VLA-Adapter spatial K0'ın n = 10'daki %80'i gürültüymüş (n = 50'de %94; 220 → 280 adım değiştirmedi).

### 4.8 Çevirmen: metin kalitesi ↔ robot başarısı

| Çevirmen | Robot başarısı (n = 80) | chrF | Terim doğruluğu | Birebir cümle |
|---|---|---|---|---|
| NLLB-200 1.3B | **71** | 72 | 79,8 | %10 |
| Google | 66 | 73 | 79,8 | %5 |
| TranslateGemma + sözlük | 60 | **78,9** | **99,0** | %12,5 |
| TranslateGemma | 52 | 62,2 | 72,7 | %5 |
| Qwen3-VL-2B | 36 | 56 | 39,4 | %2,5 |

**Metin kalitesi robot başarısını öngörmüyor:** sözlüklü TranslateGemma terimleri %99 doğru veriyor ama "on top of the plate" gibi eğitim cümlesinden sapan kalıplar modeli kaydırıyor. Çevirmen seçmek şansa bağlı → **eşleyici fikri**. **Kaynak:** `Paper/results/real/translation/summary.csv`, rapor 06 §7.

### 4.9 🆕 Eşleyici: çevrimdışı test (2026-12-12 → 17, robotsuz)

**Fikir:** VLA'yı değil, önüne giden metni düzelt. Türkçe komutu checkpoint'in kapalı görev listesindeki **birebir İngilizce eğitim cümlesine** eşle; emin değilsen reddet ("anlamadım"). Kod: `Paper/scripts/real/matcher.py`.
- **M1 (gömme):** çok dilli cümle gömmesi, en yakın eğitim cümlesi (kosinüs), eşik altında reddet. `e5` = `intfloat/multilingual-e5-large`, `labse` = `sentence-transformers/LaBSE`.
- **M2 (LLM):** `Qwen/Qwen2.5-3B-Instruct` listeden numara seçer (0 = hiçbiri).

**Test kümeleri:** `orig` (suite'lerin kendi Türkçe cümleleri), `para_tr` (**Türkçe LIBERO-Para**, 4.092 ifade, TranslateGemma + sözlükle çevrildi, `data/real/libero_goal_para_tr.json`), `para_tr_ascii` (ı → i, ş → s), `para_en` (İngilizce LIBERO-Para), `outside` (başka suite'lerin görevleri: reddedilmeli), `langgap_*` (LangGap'in aynı sahnedeki **yeni** görevleri: reddedilmeli).

**Doğruluk (reddetmesiz, top-1):**

| Küme | LaBSE | e5 | Qwen2.5-3B |
|---|---|---|---|
| orig, Goal (10) | **100** | 80 | 30 |
| orig, Spatial (10) | 70 | 40 | 20 |
| orig, 40 görev tek listede | **90** | 77,5 | 17,5 |
| para_en, Goal (4.092) | 87,9 | **91,8** | 45,6 |
| **para_tr, Goal (4.092)** | **83,1** | 76,7 | 26,0 |
| para_tr_ascii, Goal | 59,7 | 46,0 | 22,4 |

**Reddetme (eşik: LaBSE 0,7255, e5 0,8319):**

| Küme | LaBSE reddetti | e5 reddetti | Doğru davranış |
|---|---|---|---|
| outside (başka suite'lerin 30 görevi) | %93,3 | %93,3 | reddetmek ✓ |
| langgap_tr Goal (9 yeni görev) | **%0** | %11 | reddetmek ✗ |
| langgap_tr Spatial (28 yeni görev) | %28,6 | %35,7 | reddetmek ✗ |
| para_tr Goal (geçerli ifadeler) | %71,8 (fazla) | %55,8 | kabul etmek |

**Okuma:**
- **En iyi eşleyici LaBSE:** Türkçe LIBERO-Para'da %83 doğru, kendi Türkçe cümlelerimizde Goal %100. Yerel LLM (Qwen 3B) belirgin kötü.
- **ASCII'ye katlanmış Türkçe** (klavyede Türkçe karakter yok) doğruluğu ~25 puan düşürüyor: ön işlemde geri katlama ya da normalizasyon gerek.
- **Reddetme sorunlu:** başka suite'in görevleri reddediliyor (%93), ama **aynı sahnedeki yeni görevler (LangGap) neredeyse hiç reddedilmiyor**; aynı eşik geçerli ifadelerin %72'sini de reddediyor. Tek bir kosinüs eşiği yetmiyor → konformal kalibrasyon / VISA tarzı kapı / LLM yedeği gerekli (açık iş).
- **Kaynak:** `Paper/docs/other/result_tables.md` B14; ham `Paper/results/real/matcher_offline/summary.csv`, `items/`, log'lar aynı klasörde.

### 4.10 🆕 Türkçe LIBERO-Para, kapalı çevrim (2026-12-17 → 18)

LIBERO-Goal'ün 10 görevi × görev başına 40 ifade (türlere dengeli örneklem, `para_sample.py`, tohum 0); bölüm i = ifade i = başlangıç durumu i → hücre başına **n = 400**. Kod: `para_sample.py`, `para_arms.py`, `para_runs.sh`. Sonuç: `Paper/results/real/libero_para/`; görev bazında tablo `Paper/docs/other/result_tables.md` B15.

| Kol | VLA-Adapter (n = 400) | X-VLA (n = 400) |
|---|---|---|
| K0 (özgün İngilizce) | 95,8 (93–97) | 99,5 (98–100) |
| PARA_EN (İngilizce yeniden ifade) | 51,5 (47–56) | 61,8 (57–66) |
| PARA_TR (Türkçe yeniden ifade, doğrudan) | **2,3** (1–4) | **6,0** (4–9) |
| PARA_TR2EN (NLLB ile İngilizceye) | 51,5 (47–56) | 57,5 (51–64) ⚠️ yalnız görev 0–5, n = 240 (aynı görevlerde PARA_EN 62,1) |
| **PARA_MATCH (LaBSE eşleyici, reddetmesiz)** | **81,3 (77–85)** | koşulmadı |

(Parantez içi Wilson %95, bu rapor için hesaplandı.)

**Okuma:**
- **Literatürle tutarlı taban:** PARA_EN X-VLA 61,8 (LIBERO-Para makalesi 62,1), VLA-Adapter 51,5 (makale 46,3–46,8). Kurulumumuz doğru.
- **Türkçe yeniden ifade doğrudan verilince çöküyor** (%2–6). X-VLA'nın %6'sının çoğu tek görevden (görev 7 "turn on the stove", %37,5); nedeni incelenmedi.
- **Çeviri, İngilizce yeniden ifade kadar iyi, daha iyi değil:** VLA-Adapter TR2EN = EN = 51,5. Çeviri Türkçe sorununu çözüyor ama ezber sorununu çözmüyor.
- **Eşleyici en iyi kol:** VLA-Adapter %2 → **%81**, İngilizce yeniden ifadenin bile 30 puan üstünde. Bu örneklemde eşleme doğruluğu %84 (336/400); **başarı ≈ eşleme doğruluğu × K0** (0,84 × 95,8 = 80,4 ≈ 81,3) tahmini tutuyor.
- **Eksik:** X-VLA PARA_TR2EN görev 6 yarıda kaldı, görev 7–9 koşulmadı; X-VLA PARA_MATCH yok; π0.5 yok; reddetmeli eşleyici kolu yok.

### 4.11 Literatürden en önemli bulgular

| Makale | Bulgu | Bizim için |
|---|---|---|
| Beyond English (2606.15714) | π0.5 Goal EN 94 → ZH 16, FR 9,5. Omurga dili biliyorsa açık kapanıyor (Qwen3-VL ZH 96), ama yalnız o dil için. MPCA kazancının çoğu VQA ortak eğitiminden | Çok dilli omurga tek başına yetmez (bizde de doğrulandı) |
| When Does Language Matter? (2606.11906, ACL 2026) | EN ~97 → diğer 9 dil 51–65. Eğitimsiz gizli durum kaydırma π0.5 57 → 81, ama **Goal'de çözüm yok** | Goal'de eşleyici K0'ı birebir geri verebilir |
| Greek on Cosmos3 (2609.07470) | Tohumlar arası 31 puan oynama; başka çevirmen −23 puan; yanlış talimat kontrolü (margin) | İstatistik şablonu, K9 |
| LIBERO-Para (2603.28301) | Yeniden ifadede 22–52 puan düşüş; hataların %80–96'sı **yanlış görev**; en büyük etki nesne kelimesi. MIT, HF `HAI-Lab/LIBERO-Para` | Türkçe LIBERO-Para'yı bundan ürettik |
| GSR / ParaVLA (2608.02497) | SmolVLA Para 4,5 → 49,1 yeniden eğitimle. Checkpoint'ler açık (`AutoLab-SJTU/GSR`) | Eğitimli kıyas kolu adayı |
| Rephrase Before You Act (2610.10526) | π0.5 "switch on the stove" 100 ↔ "hot plate" 2; LLM yeniden yazıcı 93,6 → 97,8; insan yazımı 363 İngilizce ifade | HUM-TR protokolü için şablon |
| Paraphrase Consensus (2610.19438) | Ek M: kapalı listeye en yakın komşu eşleme İngilizcede %95,5 (Spatial %63–76); itiraz: "dağıtımda kapalı liste yok" | **En kritik öncül**, makalede ayrıca tartışılmalı |
| 2611.24076 (GR00T) | Eğitim kelimesinin vektörünü yapıştırmak tamamlamayı 158 → 244/250 yapıyor | Eşleyicinin iç temsildeki karşılığı |
| DROM (2609.37348) | MiniLM gömme + konformal + LLM yedeği, OOD 100/100 ama geçerlilerin %37'si tek seçim | Reddetme kıyas tabanı |
| LFP (2606.12299) | Konformal reddetme zararlı müdahaleyi %38,9 → %9,3 | Eşik seçimi için |
| Speech-π0.5 (2610.33866) | LIBERO'da ASR kaskadı uçtan uca modelden iyi (95,6 vs 89,2) | Eğitimsiz kaskad tasarımımızı destekler |
| 2602.24143 | ManiSkill + SmolVLA tam rastgele yerleşimde %2, görülmemiş nesne–bölge eşleşmesinde %0 | Kendi görevimiz için uyarı |

Goal'de dilin belirleyici olduğuna 4 bağımsız kanıt: boş talimatla π0.5 11,4 (RSS), rastgele cümleyle 98 → 11,7 (2610.06235), dil kaldırılınca π0.5 %10,2 (LIBERO-CF), görev-ID permütasyonu 10,0 (MINERVA).

**Kaynak:** `Paper/docs/other/literatur.md`, `kaynak_katalogu.md` (109 makale), `makale_notlari.md`, `result_tables.md` A1–A7, `Fikirler/Arastirma/`.

### 4.12 Danışman sunumundaki (27 Kas) sorular ve sonrası

Sorular: dil modeli eğitilsin mi (LoRA)? kapsam çekirdeğe daraltılsın mı? ikinci model π0.5 mi? bütçe? yayın yeri ACL/EMNLP mi ICRA/CoRL mi? HUM-TR kaç yazar? → Sonrasında (12-07) tek makale, 3 model (VLA-Adapter, X-VLA, π0.5) kararı alındı; danışman hem LIBERO hem gerçek kol istiyor. Yayın yeri hâlâ hocanın kararı.

---

## 5. Real-Sim: gerçek kol köprüsü

- Kart: **ESP32-S3** (N16R8), MicroPython 1.24.1, `/dev/ttyACM0`. Seri port için `dialout` grubu gerekir.
- `firmware/main.py` satır protokolü: `W u0..u5` (µs yaz), `R` (pot mV oku, ~210 Hz), `D` (PWM kes), `I` (kimlik).
- Pinler: servo PWM GPIO13–18 (joint0..4 + kıskaç, 50 Hz, 500–2500 µs varsayımı); I2C SDA = GPIO2, SCL = GPIO42; iki **ADS1115** (0x48, 0x49), 3,3 V beslemeli, gain ±4,096 V. joint0 şimdilik GPIO1 ADC'den.
- Pot kalibrasyonu (tek motor, 11-20): doğrusal, `açı ≈ −0,0660 × mV + 108,2` (rms 0,75°, en çok 2,9°; gidiş-dönüş ~2,3°). İç pot yalnız servo PWM alırken çalışıyor.
- LeRobot eklentisi `lerobot_robot_mahut` (`robot.type=mahut_kol`), şema sim ile aynı (`joint0..4, gripper`, radyan). Kalibrasyon ±0,5 rad tarama, JSON `~/.cache/huggingface/lerobot/calibration/robots/mahut_kol/<id>.json`. joint0: −873 mV/rad, hata 1,4°.
- `max_relative_target` 0,2 rad/adım. Sıfır duruşu = servo 1500 µs; sim'deki 0 ile eşleşme montajda sağlanır.
- **Henüz yok:** 6 motorun hepsi, ADS1115 kodu ile tam okuma, gerçek kalibrasyon (servo sıfırı = MJCF sıfırı varsayılıyor), gerçek kolda teleop/politika.
- Donanım: FT5330M 35 kg·cm = 3,43 Nm (7,4 V), sürekli 1,16 Nm, 0,18–0,19 s/60°. Servolar 7,4 V ile besleniyor (kullanıcı).
- **Kaynak:** `Real-Sim/HATIRLATICI.md`, `Main_project/docs/DONANIM_BILGILERI.md` (kıskaç bölümü eski, bkz. §10).

---

## 6. Side_project: HRI teleop deneyi (SO-100, MuJoCo)

- **Soru:** "Hangi düşük maliyetli arayüz bir robot kolu en iyi kontrol eder?" Herkesin elinde olan 3 arayüz: PS4 kumandası, telefon (WebXR/ARCore), web kamerası (MediaPipe Hands).
- Görev: MuJoCo'da SO-100 kolu ile 3 cm küpü alıp yeşil hedefe bırakmak. Denekler içi tasarım; n = 8 katılımcı × 3 arayüz × 5 deneme = **120 deneme**, 24 anket (NASA-TLX + SUS, Türkçe).
- Ekip: kamera teleop + sim/görev Deniz, PS4 + deney tasarımı Ali Mert, telefon + ölçüm/analiz Mahmut.

| | PS4 | Telefon | Kamera | Friedman p |
|---|---|---|---|---|
| Başarı | 40/40 | 40/40 | 37/40 | – |
| Süre (s) | 32,2 | 27,7 | 36,9 | 0,61 |
| Düşürme / kişi | 4,75 | **0,4** | 2,0 | **0,003** |
| Yerleştirme hatası (mm) | **12,9** | 17,9 | 22,7 | **0,005** |
| NASA-TLX (↓) | 31,4 | 32,3 | 53,5 | 0,20 |
| SUS (↑) | 62,8 | **76,3** | 50,0 | 0,07 |

**Özet:** PS4 en hassas ama en çok düşürüyor; telefon en kullanışlı ve en az düşüren; kamera en zor (en yüksek hata ve iş yükü, tek başarısızlıklar). Süre farkı anlamlı değil. Kısıtlar: n = 8, sıra tam dengeli değil, yalnız simülasyon.

Bu deneyin telefon teleopu sonradan ana pakete uyarlandı (`Main_project/src/mahut_kol/teleop/`). **Side_project dosyalarına dokunulmaz.**

**Kaynak:** `Side_project/ORAL_EXAM_DENIZ.md`, `README_HRI.md`, `DENEY_KOMUTLARI.md`, veri `Side_project/sonuclar/{denemeler,anketler}.csv`.

---

## 7. Fikirler: araştırma, planlar, kararlar

### 7.1 Araştırma özeti (2026-11-09, `Fikirler/Arastirma/`)

1. 0/5 sonucu yorumlanamıyordu (kısa eğitim + yeni sahne + `n_action_steps=50` karışık) → Faz 0 ile çözüldü.
2. En yakın kanıt (2602.24143) kötü haber: tam rastgele yerleşimde SmolVLA %2.
3. **Held-out testi kolay:** 30 komutun hepsinde (nesne, referans) çifti eğitimde de geçiyor; kompozisyon kanıtı değil → H1/H2/H3 merdiveni önerildi (`feat/heldout-merdiveni`, yapılmadı).
4. Yön çerçevesi karışık (LEFT/RIGHT kameraya göre, FRONT robota doğru) → karar: olduğu gibi kalır.
5. Türkçeyi modele vermemek (ayrıştırıcı → one-hot) çok dilli düşüşü atlıyor.

En iyi 5 fırsat: F1 kapalı çevrim ezber + yürütme ufku (yapıldı = Faz 0), F2 değerlendirme v2 (kısmen yapıldı), F3+F4 held-out merdiveni ve yön çerçevesi, F5 hedef temsili merdiveni (~$6–19), F6 Türkçe ses hattı ölçümü. Tam liste F1–F14: `Fikirler/Arastirma/Firsatlar.md`.

### 7.2 İyileştirme planı (2026-11-13) ve alınan kararlar

| Konu | Karar |
|---|---|
| Hedef | Önce çalışan güçlü demo, sonra aynı altyapıyla özgün katkı |
| Dil | ACT (yapısal hedef) ve SmolVLA (dil) yan yana |
| Yön çerçevesi | FRONT/BACK olduğu gibi (FRONT = robota bakan taraf) |
| Held-out | H1 (mevcut 30) + H2 (görülmemiş çift) + H3 (görülmemiş manipüle nesne) |
| Veri | Scripted ağırlıklı, teleop küçük karışım |
| Süre | 2 ay simülasyon, sonra 3–4 ay fiziksel kol |
| Eylem boyutu | 6 (5 kol + kıskaç servo açısı) |
| Nesne boyutu | 25 mm (v2 kıskacı yüzünden) |
| Makale | Tek makale (LIBERO + gerçek kol), modeller VLA-Adapter, X-VLA, π0.5 |

Fazlar: 0 teşhis (yapıldı) → 1 veri v1 → 2 küçük genelleme (≤ $3, kapı yeni sahnede ≥ %30) → 3 kıyaslı eğitim (kapı ≥ %80) → 4 temizlik → 5 gerçek kola hazırlık. Yeni kol geldiği için Faz 1'den sonrası bekledi. **Kaynak:** `Fikirler/IYILESTIRME_PLANI.md`.

---

## 8. Bütçe ve harcamalar

- **Modal:** aylık **$30** ücretsiz kredi, ay başı sıfırlanır. Her işten önce maliyet tahmini söylenir; tahmine ×1,2 eklenir.
- **Colab Pro:** A100, 200 compute unit; Modal alternatifi `cloud/colab_train.ipynb`.
- Harcananlar (hepsi krediyle, fatura $0):

| Tarih | İş | Tutar |
|---|---|---|
| 2026-11-09 | Modal duman + ezber koşuları | $0,749 |
| 2026-11-09 | Devir sistemi uçtan uca | ≈ $0,08 |
| 2026-12-03 | π0.5 LIBERO 8 kol × 2 suite (Modal) | $1,26–1,28 |
| Diğer tüm LIBERO koşuları (X-VLA, VLA-Adapter, SmolVLA, LIBERO-Para) | yerel RTX 4060 | $0 |

- Planlanan: Türkçe ince ayar (~$20, koşmadan önce yeniden hesaplanacak), π0.5 n = 50 (~$5–6).

---

## 9. Kurulum tuzakları ve çözülmüş sorunlar

| Sorun | Çözüm |
|---|---|
| NumPy 2.x ile OpenCV/ManiSkill `_ARRAY_API not found` | Ana pakette `numpy<2`. lerobot venv'inde numpy 2.2.6 sorunsuz |
| LeRobot ve VLA için ayrı ortam | `~/.venvs/lerobot` (lerobot 0.4.4 + smolvla). LIBERO `Paper/.venv_libero`. VLA-Adapter `~/.venvs/vla_adapter` |
| torchcodec FFmpeg'i bulamıyor | LeRobot videolarında `video_backend="pyav"` |
| Testte birden fazla ortam | `render_backend="cpu"` verme (SAPIEN ikinci renderer'ı açamaz) |
| `.gitignore` `datasets/` kuralı | Yeni kodu `datasets/` adlı klasöre koyma |
| ManiSkill kol yerçekimini kapatıyor | `balance_passive_force=False` |
| PhysX durağan kolda ~0,1 rad/s hayalet hız | Sönüm 5 |
| `pd_joint_delta_pos` bırakınca tork 0, kol kayıyor (eski kol) | `pd_joint_target_delta_pos` + hedef kırpma |
| X-VLA eylemleri delta sanılıyor | `--env.control_mode=absolute` |
| π0.5 8 GB'a sığmıyor (bf16 6,96 GiB), NF4 sürümü HF'de yok | Modal'da `--policy.compile_model=false`; kapılı PaliGemma tokenizer'ı yerel önbellekten imaja kopyalanır |
| VLA-Adapter LeRobot'ta yok | Ayrı venv + `Paper/scripts/real/vla_adapter_eval.py`; başlangıç durumları LeRobot ile birebir (≤ 1,5e−8) doğrulandı |
| LIBERO `--eval.use_async_envs=true` EGL hatası, paralel kol bellek hatası | Kollar sırayla (`PARALLEL=1`) |
| Talimatın gerçekten doğru verildiğini doğrulama | Yerelde log'daki `[instruction] '<en>' -> '<verilen>'`, Modal'da JSON'daki `instruction` alanı |
| Disk doldu | HF önbelleği `/home/deniz/Ortak/hf_cache`'e taşındı, `~/.cache/huggingface` sembolik bağ |
| arXiv API "Rate exceeded" | `arxiv.org/abs/<id>` meta etiketleri; tam metin `arxiv.org/html/<id>` + `scripts/other/arxiv_html_to_text.py` |
| NLLB en→tr "bowl"u jar/tray, "stove"u oven yaptı | Türkçe LIBERO-Para TranslateGemma + sözlükle üretildi |
| SmolVLA config state boyutu 6, istatistik 7 | Eğitimi etkilememiş; config'ten boyut okuma |
| `results/real/libero_modal/oracle_v1_INVALID/` | Geçersiz koşu, kullanma |

---

## 10. Eskimiş / birbiriyle çelişen belgeler

Arama yaparken bu dosyalardaki eski sayılara dikkat:

| Dosya | Eski bilgi | Güncel |
|---|---|---|
| `Main_project/docs/VLA_GOREV_TANIMLARI.md` | Çalışma alanı y −0,16..0,12; kavrama 45–55° eğik; front kamera (0,46, −0,03, 0,36) | y ±0,14; kavrama 0–30°; front kamera (0,62, 0, 0,56) → (0,14, 0, 0,10) |
| `Main_project/docs/DONANIM_BILGILERI.md` | Kıskaç kramayer-pinyon, kuvvet 15 N | v2'de 4-çubuk kıskaç; simde parmak başına 10 N, servo 0,1146 Nm |
| `Main_project/YAPILANLAR.md` §1–15 | SO-100 / eski kol ayrıntıları, eski dosya yolları (`scripts/eval_policy.py` vb.) | Dosyalar `src/mahut_kol/` altına taşındı, komutlar `mahut-*` |
| `CLAUDE.md` | "227 test" | Son koşu 210 |
| `Paper/docs/other/yapilacaklar.md` | K0–K10 geniş kol planı, SmolVLA ana model | `makale_plani.md` (12-07) geçerli |
| `Paper/docs/other/vla_aday_secimi.md` | "8 GB'a sığar mı, ölçülmedi", NF4 var | Ölçüldü; NF4 yok |

---

## 11. Yapılmayanlar ve açık işler

**Main_project / gerçek kol**
- [ ] Yeni kol v2 ile büyük veri toplama (scripted + teleop) ve gerçek eğitim (SmolVLA/ACT).
- [ ] Bölüm sonuna bırakma kareleri ekleme (Faz 0 önerisi).
- [ ] Held-out merdiveni (H1/H2/H3).
- [ ] Scripted planlayıcıyı hızlandırma (eğim sırası/erken eleme), prizma yerleştirme hataları, alma/bırakmada ayrı eğim (alanı ×4'e kadar büyütür).
- [ ] PS4/klavye ile yeni kolda elle teleop denemesi.
- [ ] Gerçek kol: 6 motor, ADS1115 kodu, kalibrasyon, montaj (kıskaç 90° döndürülmüş), 25 mm gerçek nesneler, omuz yayı yapımı.
- [ ] Gerçek mikrofonla Türkçe ses hattı ölçümü (komut düzeyi doğruluk, yanlış kabul).

**Paper**
- [ ] X-VLA PARA_TR2EN görev 6–9, X-VLA PARA_MATCH, π0.5 LIBERO-Para kolları.
- [ ] Reddetmeli eşleyici: eşik kalibrasyonu (konformal / VISA), LangGap yeni görevlerinde reddetme.
- [ ] Eşleyici için ASCII Türkçe normalizasyonu.
- [ ] Spatial'de eşleyici (çevrimdışı LaBSE orig %70).
- [ ] HUM-TR: insan yazımı Türkçe test seti (kılavuz hazır, toplanmadı; 5–6 arkadaş, önce Goal'ün 10 görevi, görev başına 2 komut).
- [ ] Türkçe ince ayar kolu (~$20), Türkçe bilen omurga kolu, 2606.11906 tarzı kaydırma, Türkçe adaptör ("Tasarım B").
- [ ] π0.5 n = 50; `empty` kolu.
- [ ] Gerçek kol bölümü: prizma görevi, serbest Türkçe komutlar (şablon değil), birkaç komut × 10–20 deneme.
- [ ] Yayın yeri kararı (danışman).
- [ ] `Paper/` yeniden düzenlemesinin ve 12-12 sonrası sonuçların commit edilmesi.

---

## 12. Sözlük

| Terim | Anlamı |
|---|---|
| VLA | Vision-Language-Action: görüntü + talimat alıp robot eylemi üreten model |
| LIBERO | Simülasyonda robot manipülasyon benchmark'ı. Suite'ler: Goal (dil belirleyici), Spatial, Object (dil gereksiz), Long/10 |
| LIBERO-Para | LIBERO-Goal talimatlarının 4.092 İngilizce yeniden ifadesi (MIT) |
| LangGap | LIBERO sahnelerinde eğitimde olmayan yeni görevler; eşleyicinin reddetme testi |
| K0 … K9 | Deney kolları, bkz. §4.2 |
| Margin / dil payı | Doğru − yanlış talimat başarısı / bunun K0'a oranı |
| Eşleyici (matcher) | Türkçe komutu eğitim listesindeki birebir İngilizce cümleye oturtan, gerekirse reddeden ön katman |
| HUM-TR | İnsan yazımı Türkçe test seti (planlı) |
| Wilson GA | İkili başarı oranı için %95 güven aralığı |
| SmolVLA / X-VLA / VLA-Adapter / π0.5 | Kullanılan VLA'lar: 0,45B / 0,9B / 0,5B omurga / ~3,5B |
| ACT | Dil almayan küçük imitasyon politikası; komut 17 boyutlu one-hot ile verilir |
| Scripted politika | IK ile planlanan otomatik gösterim politikası (veri üretimi ve üst sınır) |
| Teleop | İnsanın kolu uzaktan sürmesi (telefon, PS4, kamera) |
| Held-out | Eğitimde hiç görülmeyen komutlar (genelleme testi) |
| Devir | Eğitimin kişiler arasında sırayla, her biri kendi Modal hesabıyla sürdürülmesi |
| FT5330M | Kolun servosu: 3,43 Nm stall (7,4 V), 1,16 Nm sürekli |
| Faz 0 / G1–G9 kapıları | Değerlendirme teşhisi / yeni kol entegrasyonunun geçiş testleri |
| `n_action_steps` | Politikanın bir tahminle kaç adım yürüttüğü (yeniden planlama sıklığı) |
