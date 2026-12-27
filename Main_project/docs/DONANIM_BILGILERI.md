# 🔌 MahutKol Fiziksel Donanım Spesifikasyonları ve Sim-to-Real Kılavuzu

Bu belge, **MahutKol** robotunun fiziksel prototipinde kullanılan elektronik ve elektromekanik bileşenlerin teknik özelliklerini, matematiksel hesaplamalarını ve bu donanımların simülasyon ortamındaki (ManiSkill 3 / MuJoCo) karşılıklarını detaylandırır.

---

## 1. 🦾 Aktüatörler: Feetech FT5330M 35Kg Digital Servo

Robotun 5 kol eklemi ve paralel kıskaç mekanizmasında yüksek torklu **Feetech FT5330M** dijital servo motorlar kullanılmaktadır.

### Teknik Veriler:
* **Çalışma Gerilimi:** 6.0V - 7.4V (Tavsiye edilen: 7.4V 2S LiPo veya regüle güç kaynağı)
* **Kilitlenme Torku (Stall Torque @ 7.4V):** $35.0\text{ kg}\cdot\text{cm}$
* **Uluslararası Tork Değeri (SI):**
  $$\tau = 35.0\text{ kg}\cdot\text{cm} \times 0.0980665 = \mathbf{3.432\text{ N}\cdot\text{m}}$$
* **Boştaki Dönüş Hızı (@ 7.4V):** $0.18\text{ sn} / 60^\circ$ ($\approx 5.8\text{ rad/s}$)
* **Kilitlenme Akımı (Stall Current):** $\approx 3.5\text{A} - 4.0\text{A}$
* **Boşta Çalışma Akımı:** $\approx 150\text{ mA}$
* **Dişli Yapısı:** Güçlendirilmiş Çelik / Bakır Metal Dişli
* **Geri Bildirim / Kontrol:** Standart 50Hz PWM veya Seri Bus (model varyantına göre)

### Simülasyondaki Karşılığı:
Tork ve hız sınırları URDF'teki `<limit effort velocity>` değerleridir (`3.43 Nm`, `5.45 rad/s`; `scripts/arm/mjcf_to_urdf.py` başındaki `ARM_EFFORT` ve `ARM_VELOCITY`). Simülasyon bunları `src/mahut_kol/robots/kinematics.py` üzerinden okur.

---

## 2. 🧠 Ana Kontrol Kartı (MCU): ESP32-S3-N16R8

Robotun tüm eklem yörünge kontrolü, ters kinematik çözümleri ve teleoperasyon haberleşmesi ESP32-S3 çipi üzerinde koşacaktır.

### Teknik Veriler:
* **İşlemci:** Xtensa® 32-bit LX7 Çift Çekirdek (240 MHz frekans)
* **Flash Bellek:** 16 MB SPI Flash (`N16`)
* **PSRAM:** 8 MB Octal PSRAM (`R8`) — *Büyük yörünge tamponları ve kinematik matrisler için*
* **Kablosuz Bağlantı:** 2.4 GHz Wi-Fi (802.11 b/g/n) & Bluetooth 5 (LE / Mesh)
* **Arayüzler:** USB OTG (Yerleşik programlama ve doğrudan PC teleoperasyon akışı), MCPWM (Yüksek hassasiyetli servo motor donanım zamanlayıcıları), UART, I2C, SPI.
* **Besleme:** 3.3V mantık seviyesi (LDO veya buck converter ile harici 5V/7.4V'tan indirilir).

---

## 3. 🦀 Kıskaç Mekaniği: Tek Servo + 4-Çubuk

Tek servo (MJCF'te j6, 0–120°) bir diski çevirir; disk 4-çubukla iki parmağı **birlikte** ve simetrik olarak 0–30,1 mm sürer. Açıkken pedler arası 60 mm, parmak uçları arası 27 mm'dir. Servo açısı ile parmak kayması doğrusal değildir; ölçülen tablo `src/mahut_kol/assets/urdf/mahut_kol.json` içindedir.

### Simülasyondaki Karşılığı:
* URDF'te iki parmak ayrı prizmatik eklemdir. `GripperServoController` onları her adımda ortak bir konuma bağlar; taşırken aradaki fark 1 mm'nin altında kalır.
* Parmak başına kuvvet sınırı **10 N** (`scripts/arm/mjcf_to_urdf.py` içinde `FINGER_EFFORT`). MJCF'teki 0,1146 Nm servo sınırı kaldıraçla parmakta ~3–7 N eder; gerçek kıskaçta ölçülmedi.
* Sertlik `10000 N/m`, sönüm `35 N·s/m`.
* Bir parmağın iki dişi, ötekinin tek dişi vardır. Üçgen prizma bu yüzden bir yüzünden ve karşı köşesinden tutulur; köşe iki dişin arasına oturur.

---

## 4. 📐 Fiziksel Montaj ve Koordinat Referansı

* **Masaüstü Montajı:** Robotun taban flanşı masanın üzerine oturtulduğunda, motor gövdesinin alt kısmı tabla flanş yüksekliği kadar zeminden yukarıda kalır.
* **Simülasyon Z Kotu:** Taban masa üstündedir (z = 0) ve `joint0` ekseni orijindedir (`ROBOT_BASE_POS`, `src/mahut_kol/robots/kinematics.py`).
