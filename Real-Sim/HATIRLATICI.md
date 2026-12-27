# Real-Sim hatırlatıcı

Gerçek kol ↔ simülasyon bağlantısı için notlar. Bu klasöre yazmaya devam ediyoruz.

## Şu anki durum (2026-11-20)

- Kart: **ESP32-S3**, `/dev/ttyACM0`, üzerinde **MicroPython 1.24.1**.
- `blink.py` kartta `main.py` olarak yüklü (test amaçlı).
- Motorlar güçte değil, şimdilik sadece 1 motor var.
- **Potansiyometre okunabiliyor:** ESP32'nin 1. pininden (GPIO1, ADC1_CH0) geliyor.

- Servo sinyali GPIO13 (50 Hz, 500-2500 us varsayımı), ayrı adaptör, GND ortak.
- İç pot yalnızca servo PWM alırken çalışıyor (sinyalsiz 0.02 V).
- Ölçülen pot voltajı: -90° → 3.06 V, 0° → 0.82 V, +90° → 0.30 V (ters yönlü, doğrusal değil gibi; kalibrasyonla netleşecek).
- **pot_test.py sonucu (2026-11-20, GPIO1 ADC):** doğrusal, `açı ≈ -0.0660 * mV + 108.2`
  (-15.2 mV/derece, -90° = 2990 mV, 0° = 1653 mV, +90° = 278 mV). Doğrusal uyum hatası rms 0.75°, en fazla 2.9°;
  gidiş-dönüş farkı en fazla 35 mV (~2.3°). Multimetrenin 0°'deki 0.82 V ölçümü ADC ile uyuşmuyor (1.65 V).
- 3.06 V, 3.3 V sınırına yakın: ADS1115'e geçince besleme/gain seçimini buna göre yap.

## Plan

- Potlar doğrudan ESP32'ye değil, **ADS1115** (harici ADC) üzerinde toplanacak.
- Kullanıcının ilk fikri: 3 ADS1115 × 2 pot, her birinden 1 çıkış = ESP32'de 3 pin.
  Önerilen: ADS1115 analog çıkış vermez, I2C ile konuşur. 2 ADS1115 (ADDR farklı, ör. 0x48 ve 0x49)
  6 potu kapsar (8 kanal), ikisi aynı SDA+SCL hattına bağlanır → ESP32'de toplam 2 pin.
- ADS1115'i **3.3 V** ile besle (VDD 2-5.5 V destekler ama 5 V'ta I2C pull-up'ları ESP32 pinlerini 5 V'a çeker).
- **I2C pinleri:** SDA = GPIO2, SCL = GPIO42 (iki ADS1115 aynı hatta).
- **Servo PWM pinleri (öneri, onay bekliyor):** joint0..4 + gripper = GPIO13, 14, 15, 16, 17, 18.
  Girişler VDD'yi aşmamalı; pot en fazla 3.06 V ölçüldü, uygun. Gain ±4.096 V (PGA=1).

## LeRobot entegrasyonu (2026-11-20, tek motorla uçtan uca çalıştı)

- `firmware/main.py`: ESP32 programı, kartta `main.py`. Satır protokolü: `W u0..u5` (us yaz), `R` (pot mV oku,
  okunamayan -1), `P` (yazılı darbeler), `D` (PWM kes), `I` (kimlik). Servo pinleri GPIO13-18, I2C SDA=2 SCL=42, ADS 0x48/0x49.
  `R` ~210 Hz. **joint0 şimdilik GPIO1'den okunuyor** (`POT_MAP`), ADS gelince değiştir.
- `lerobot_robot_mahut/`: LeRobot eklentisi, `robot.type=mahut_kol`. Kurulum:
  `~/.venvs/lerobot/bin/pip install -e Real-Sim/lerobot_robot_mahut` (pip>=23 gerekir; venv'de yükseltildi).
  Şema sim ile aynı: `joint0..4, gripper`, radyan. Potu olmayan/kalibre edilmemiş eklem `nan` döner.
- Kalibrasyon: her eklem başlangıç duruşunun çevresinde ±0.5 rad taranır (2026-12-27'ye kadar sıfır duruşunda taranıyordu; tam kolda parmaklar masaya çarpardı), `mV = mv_zero + mv_per_rad * rad` doğrusu, JSON
  `~/.cache/huggingface/lerobot/calibration/robots/mahut_kol/<id>.json`. Sıfır duruşu = servonun 1500 us konumu; sim'deki 0 duruşuyla eşleşmesi montajda (servo kolu takılırken) sağlanır, kalibrasyonda elle bir şey yapılmaz.
  joint0 sonucu: -873 mV/rad, sıfırda 1650 mV, en büyük hata 1.4°; komut→pot farkı < 1°.
- Varsayım: 500-2500 us = 180°, kıskaç 0 rad = 500 us. `max_relative_target` varsayılan 0.2 rad/adım.

## Sürücü kuralları (2026-12-26)

Hepsi gerçek `firmware/main.py` ve sahte seri portla sınandı, **donanımda henüz denenmedi**.

- Eklem adları, limitler ve kıskaç aralığı simülasyonla aynı kol tanımından okunur. Bunun için `mahut_kol` paketi
  gerekir; simülatör paketleri gerekmez: depo kökünde `pip install --no-deps -e Main_project`.
- `send_action` hedefi adım sınırına ve eklem limitlerine kırpar, servoya gerçekten yazılan açıları döner.
  NaN ya da sonsuz değer içeren eylemde hiçbir şey yazmadan hata verir; servolar son konumunu tutar.
- **Kol habersiz oynamaz:** `connect()` sonunda `start()` çağrılır. Ne olacağını yazar ve ENTER bekler; Ctrl+C ile
  vazgeçilirse hiçbir darbe yazılmaz ve port kapanır. Onaydan sonra kol başlangıç duruşuna gider (simülasyondaki
  bölüm başı, kıskaç açık; `robots/kinematics.py` içindeki `REST_TCP_POS`). `start()` bölüm arasında da çağrılabilir.
- **Sinyal yokken ilk hareket tam hızlıdır:** servonun konumu PWM almadan bilinmez. Bu yüzden kol önce sıfır
  duruşuna sıçrar, sonra 0.5 rad/s ile başlangıç duruşuna gider. Kolu elle sıfır duruşuna yakın bırakın.
  **Masa boş olmalı:** sıfır duruşunda parmaklar masanın 1 cm üstündedir; simülasyonda 30 sahnenin yarısında
  masadaki nesnelere çarptı. Nesneleri kol başlangıç duruşuna gittikten sonra koyun.
- **Yeniden bağlanınca sıçramaz:** kart servoları tutmaya devam ettiyse (`disconnect_release=False`, kart yeniden
  başlamadı) sürücü yazılı darbeleri `P` komutuyla okur ve kol bulunduğu yerden yavaşça gider. Bunun için karta yeni
  `firmware/main.py` (kimlik `MAHUT 2`) yüklenmeli; eski sürümle (`MAHUT 1`) sürücü önceki gibi çalışır.
- Servo PWM almadan potunu beslemediği için (0.02 V) `start()`tan önce bütün eklemler `nan` döner; sonrasında ilk
  gözlem geçerlidir. Potu okunamayan eklem kalırsa `start()` adını yazarak uyarır: kol o hâliyle politikayla sürülemez.
- `start_on_connect=False` ile bağlanınca kol oynamaz, yalnızca okunur; `start()` çağrılana kadar `send_action` hata verir.
- Eklem limitini 0.15 rad'dan fazla aşan pot değeri ölçüm sayılmaz (`nan`), adım sınırı son komuta göre uygulanır.
- Eklem sayısı değişince firmware'de yalnız `SERVO_PINS` ve `POT_MAP` güncellenir. Kanal sayısı kolla uyuşmuyorsa
  sürücü hareket etmeden hata verir. Karttaki eski firmware 6 kanallı kolla çalışmaya devam eder.
- Test: `lerobot_robot_mahut/tests/` (çalıştırma komutu `test_driver.py`nin başında).

## Eğitilmiş modeli kolda çalıştırma: `mahut-run` (2026-12-27)

`lerobot_robot_mahut/run_policy.py`. **Donanımda henüz denenmedi**; firmware, sürücü ve program birlikte, ucuna
simülasyondaki kol bağlanarak sınandı. Model yerine otomatik sürücüyle 90 farklı sahnenin 90'ında görev tamamlandı
(yarısında pot ölçümüne 0.012 rad gürültü eklendi).

Kurulum: `Main_project`in tam kurulumu (simülatör dahil), sonra depo kökünde `pip install -e Real-Sim/lerobot_robot_mahut`.

```bash
mahut-run --top 0 --wrist 2 --camera-check bakis.png   # 1) kameraları yerleştir, kol oynamaz
mahut-run --top 0 --wrist 2 --checkpoint latest --hz 10  # 2) yarı hızda dene, komutu Türkçe yaz
mahut-run --top 0 --wrist 2 --checkpoint latest        # 3) eğitimdeki hız (20 adım/s); --voice: sesle komut
```

- **Kameralar:** `bakis.png`de üstteki gerçek görüntü alttaki simülasyona benzemeli: masa, kolun tabanı ve parmaklar
  aynı yerde. Eğitim verisi tepe kamerasında ±2 cm ve ±2° kaymaya alışıktır, daha fazlasına değil. Simülasyondaki yerler:
  `top` taban ekseninin 40 cm önünde, 46 cm yukarıda, 15 cm öndeki noktaya bakar, dikey görüş açısı 45°; `wrist`
  kıskacın üstünde, 35° aşağı bakar, dikey görüş açısı 80° (geniş açılı mercek ister). Görüntünün ortasındaki kare kullanılır.
- **Sıra:** masa boşken başlat → kol başlangıç duruşuna gider → nesneleri koy → komutu ver → onayla. Her komuttan önce
  onay istenir ve kol başlangıç duruşuna döner; bu dönüş 90 sahnenin hiçbirinde nesnelere değmedi.
- **`--hz` yalnızca hızı değiştirir:** hedefler mutlak açı olduğu için kol aynı yolu daha yavaş izler. Yavaşlatmak için
  `max_relative_target`ı küçültmeyin: kol hedefin gerisinde kalır ve köşeleri keser, nesneye ya da masaya çarpabilir.
- **Durma:** kıskaç tuttuğu nesneyi bırakıp 3 cm uzaklaşınca (1 s sonra); kol 60 adım kıpırdamazsa; adım sınırı dolunca;
  Ctrl+C. Tuttuğunu, kapanması istenen parmakların geride kalmasından anlar: boş kapanan kıskaç durdurmaz, model yeniden
  deneyebilir. Nesnenin doğru yere konduğunu bilmez. Açısı ölçülemeyen eklem, 0.5 s'den eski görüntü,
  sonlu olmayan hedef ya da masanın 5 mm'den fazla altına giden parmak hedefi programı hatayla bitirir. Hepsinde
  servolar son hedefi tutar.
- **Korumadığı durumlar:** kolun nesneye, kameraya ya da kendine çarpması algılanmaz; ilk denemelerde eliniz güçte olsun.

## Gerçek kolda gösterim kaydı (`mahut-record-real`)

Simülasyondaki `mahut-record`ın kumandaları (telefon, PS Move, gamepad), komutları ve veri şemasıyla gerçek kolda kayıt.
Sahte kart ve simülasyondaki kolla sınandı; **gerçek kolda denenmedi**.

```bash
mahut-run --top 0 --wrist 2 --camera-check bakis.png      # önce kameralar
mahut-record-real --top 0 --wrist 2 --device phone        # ya da psmove, gamepad
mahut-validate --root ~/vla_data/mahut_real --video-check sample
```

- **Sıra:** komutu oku, nesneleri koy → ENTER, kol başlangıç duruşuna gider → kumandayla görevi yap → bırakıp
  uzaklaşınca kayıt kendiliğinden biter (pencerede Enter de bitirir) → doğru yere konduysa Enter, değilse R.
- **Veri ayrı kümeye yazılır** (`~/vla_data/mahut_real`, sidecar'da `source: real`). Kol aynıysa `--root` ile
  simülasyon kümesine de eklenebilir. `mahut-eval --replay` bu bölümleri kabul etmez: sahneleri simülasyonda kurulamaz.
- **Masa:** kumanda parmakları masanın 5 mm'den fazla altına isterse kol son hedefinde bekler.
- **Hız:** adımların %5'inden fazlası 50 ms'ye sığmazsa uyarır; o kayıttaki hareketler gerçekte olduğundan hızlı görünür.

## Komutlar

```bash
# karta kod yükle ve yeniden başlat
~/.venvs/pio/bin/mpremote cp blink.py :main.py + reset
# seri çıktıyı izle
~/.venvs/pio/bin/mpremote repl
```

Not: seri porta erişim için kullanıcının `dialout` grubunda olması gerekir.
