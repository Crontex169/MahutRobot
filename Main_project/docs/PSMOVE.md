# PS Move ile teleoperasyon

PlayStation Move'un ışıklı küresini PS Eye kamerası izler; küre nereye giderse kıskacın ucu oraya gider. Kumandanın içindeki jiroskop ve ivmeölçer de elin dönüşünü verir. Bir kumanda yeter; iki kumanda bağlıysa MOVE'a önce basan sürer.

> **Durum:** gerçek kumanda ve kamerayla **henüz denenmedi**. Yazılım sahte kumanda ve üretilmiş kamera görüntüsüyle sınandı. İlk kullanımda önce 4. adımdaki denetimi yapın.

Gerekenler: Linux bilgisayar, Bluetooth, PS Move, PS Eye (PS3 kamerası), eşleştirme için mini USB kablo.

## 1. Kitaplığı derleyin (bir kez)

```bash
sudo apt install build-essential cmake pkg-config libudev-dev libbluetooth-dev libdbus-1-dev libusb-dev libusb-1.0-0-dev
git clone --recursive https://github.com/thp/psmoveapi ~/psmoveapi
cd ~/psmoveapi
cmake -S . -B build -DPSMOVE_BUILD_TRACKER=OFF -DPSMOVE_BUILD_EXAMPLES=OFF && cmake --build build -j4
echo 'export PSMOVEAPI_LIBRARY_PATH=~/psmoveapi/build' >> ~/.bashrc && source ~/.bashrc
```

Kumandaya `sudo` olmadan erişmek için:

```bash
sudo cp contrib/99-psmove.rules /etc/udev/rules.d/ && sudo udevadm trigger
```

## 2. Kumandayı eşleştirin (her kumanda için bir kez)

1. Kumandayı USB ile bağlayın, `sudo ~/psmoveapi/build/psmove pair` çalıştırın. Bu adım sensörün fabrika ayarını da kaydeder; ayar yalnızca USB'den okunabilir.
2. Kabloyu çıkarın, PS tuşuna basın. Kırmızı ışık yanıp sönmeyi bırakıp sabit kalmalı.
3. `~/psmoveapi/build/psmove list` kumandayı "Bluetooth" olarak göstermeli.

**Işık yanıp sönmeye devam ediyorsa:** yeni BlueZ sürümleri şifresiz bağlanan eski kumandaları reddeder. `/etc/bluetooth/input.conf` içinde `[General]` altına `ClassicBondedOnly=false` yazıp `sudo systemctl restart bluetooth` çalıştırın. Bu, bir [güvenlik düzeltmesini](https://github.com/advisories/GHSA-qjcj-xg77-6c32) geri alır: yakındaki biri klavye gibi bağlanabilir. Yalnızca kullanırken açın, işiniz bitince `true` yapın.

## 3. Kamerayı yerleştirin

- Lensi **mavi noktaya** (geniş açı) çevirin.
- Kamerayı ekranın üstüne ya da altına, size bakacak biçimde koyun. Eliniz kameradan **50–100 cm** uzakta olsun; uzadıkça ileri-geri ölçümü bozulur (üretilmiş görüntüde titreme 70 cm'de 1 mm'nin altında, 1,4 m'de 2–3 mm).
- Kamera aşağı bakıyorsa eğimini derece olarak verin: `--camera-tilt 15`.
- Arkanızda parlak pembe ya da camgöbeği nesne, karşıdan güneş olmasın.

## 4. Denetleyin (kol ve simülasyon olmadan)

```bash
python scripts/devices/test_psmove.py --camera-tilt 0
```

Küreyi kameraya gösterip MOVE'a bir kez basın: küre yanıp söner, rengi ölçülür, çevresine yeşil daire çizilir. Sonra MOVE'u basılı tutup eli sağa, yukarı ve kameraya doğru götürün; pencerede yazan yön elinizle aynı olmalı.

## 5. Kayıt yapın

```bash
mahut-record --device psmove --camera-tilt 0
```

| Tuş | İş |
|---|---|
| **MOVE** (basılı) | Kol eli izler. Bırakınca kol durur; elinizi rahat bir yere alıp yeniden basın. |
| **T** (tetik) | Kıskaç: bastıkça kapanır, bırakınca açılır |
| **✕ / ○** | Biten bölümü kaydet / at ve yeniden dene (○ kayıt sırasında da bölümü atar) |

Kumandayı kaldırınca (burun yukarı) kıskaç yatıklaşır, burnu aşağı eğince dikleşir; tornavida gibi çevirince bilek döner. Hareket, telefonda olduğu gibi pencerede yeşil çerçeveli görüntüye göredir (`--control-frame wrist|world`).

## Sorunlar

| Belirti | Çözüm |
|---|---|
| "psmoveapi bulunamadı" | `PSMOVEAPI_LIBRARY_PATH` klasöründe `libpsmoveapi.so` var mı bakın (1. adım). |
| "Bluetooth ile bağlı PS Move yok" | PS tuşuna basın. Kumanda USB'deyken sensör verisi gelmez, kabloyu çıkarın. |
| "sensör kalibrasyonu yok" | USB ile bağlayıp `sudo psmove pair` çalıştırın. |
| "PS Eye bulunamadı" | Kamerayı USB 2.0 kapısına takın; başka kamera için `--camera N`. |
| Basınca kumanda titriyor, kol gitmiyor | Küre görünmüyor ya da rengi ölçülemedi. Küreyi kameraya gösterin, MOVE'u bırakıp yeniden basın. |
| Daire kayboluyor ya da küre beyaz görünüyor | `test_psmove.py --exposure 0.15` deneyin. İyi gelen değeri `teleop/psmove.py` içindeki `CONFIG["camera_exposure"]`'a yazın. |
| Mesafe hep fazla ya da eksik | Lens kırmızı noktada kalmış olabilir; mavi noktaya çevirin. |
| Yukarı kaldırınca kol ileri de gidiyor | `--camera-tilt` kameranın gerçek eğimiyle aynı değil. |

## Nasıl çalışıyor

`psmove_device.py` kumanda ve kamerayı okur, `psmove_tracking.py` görüntü ve sensörden konum ve yönelimi hesaplar, `psmove.py` bunu telefonun kullandığı eşleyiciye verir (kol geometrisi yalnızca oradan gelir). Kitaplıktan yalnızca kumanda okuması alınır. Konum ve yönelimi kendimiz hesaplıyoruz, çünkü kitaplığın `psmove_fusion` kısmı kamera açısını derece verip radyan olarak kullanıyor, yönelim süzgeci de jiroskop kaymasını ivmeölçerle düzeltmiyor (Ağustos 2026 sürümünde bakıldı).

Kaynaklar: [psmoveapi](https://github.com/thp/psmoveapi), [eşleştirme belgesi](https://psmoveapi.readthedocs.io/en/latest/pairing.html).
