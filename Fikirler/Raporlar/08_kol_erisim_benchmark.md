# 08 Kol erişim benchmark'ı: eğim bazlı kapsama ve alanı büyütme seçenekleri

Tarih: 2026-12-07. Kol: yeni kol v2 (L130, 4-çubuk kıskaç), nesneler 25 mm.
Betikler: `Main_project/scripts/reach_benchmark.py` (kinematik, varyantlar), `Main_project/scripts/grasp_benchmark.py` (fizik). Ham çıktılar: `Main_project/docs/yeni_kol/{reach,grasp}_benchmark.txt`.

## Yöntem
- Kol düzlemi taban ekseninden geçiyor, bu yüzden erişim yalnızca yarıçapa (r) bağlı. r 0.04–0.50 m arası 1 cm adımla, eğim 0–90° arası 10° adımla tarandı.
- Bir (r, eğim) noktası, aynı eğimde şunların hepsi çözülüyorsa "görev için kullanılabilir" sayıldı:
  - **alma:** z 0.017; roll 0/45/90°'de parmak masaya girmiyor; gerekirse kavrama noktası en fazla 1 cm yükseltiliyor (scripted plan da bunu yapıyor).
  - **ön-kavrama**
  - **TOP bırakma:** z 0.046
  - **taşıma:** z 0.085
  - **geri çekilme:** z 0.091
- **Fizik testi:** nesne masada, kıskaç kapanıyor, 6 cm kaldırılıyor. Eğim 0–60°, r 8–32 cm, 3 şekil, roll 0° ve 90°.
- "Tek eğim": bugünkü scripted plan, alma ve bırakma aynı eğimde. "Eğim serbest": taşıma sırasında eğim değişebilir.
- Dikdörtgenler x ≥ 0.06'dan başlıyor, y simetrik. **x < 0.10'da kolun tabana çarpması kontrol edilmedi.**

## 1. Mevcut kol: hangi eğimde nereye ulaşıyor

| Eğim | Alma r (m) | Tam görev, aynı eğimde r (m) |
|---|---|---|
| 0° | 0.04–0.23 | 0.04–0.16 |
| 10° | 0.04–0.27 | 0.04–0.20 |
| 20° | 0.04–0.30 | 0.04–0.25 |
| 30° | 0.04–0.34 | 0.04–0.29 |
| 40° | 0.04–0.10, 0.13–0.38 | 0.04–0.09, 0.13–0.34 |
| 50° | 0.16–0.41 | 0.16–0.38 |
| 60°+ | yok (parmak ya da bilek masaya iniyor) | yok |

Fiziksel kavrama (3 şeklin 3'ü de tutulup 6 cm kaldırıldı = T):

```
roll 0°       8   12   16   20   24   28   32 cm
   0°         T    T    T    i    i    i    i
  10°         T    T    T    T    i    i    i
  20°         T    2    T    T    T    i    i
  30°         T    T    T    T    T    T    i
  40°         i    T    T    T    T    T    T
  50°         i    i    T    T    T    T    T
  60°         i    i    i    T    T    T    T
roll 90°: 0–40° aynı; 50°'de 5 hücrenin 3'ünde 2/3; 60° hiç yok (parmak masada)
```
(i = IK yok ya da parmak masaya giriyor; sayı = tutulan şekil sayısı)

**Okuma:** Kol yakını dike yakın eğimle (0–30°), uzağı 40–60°'lik eğik kavramayla tutuyor. Erişimi kavrama sınırlamıyor; **taşıma yüksekliğine (8,5 cm) aynı eğimde çıkmak** sınırlıyor. Örneğin 0°'de alma 23 cm'ye kadar çözülüyor, ama taşıma 16 cm'de bitiyor.

## 2. Çözüm uzayının ne kadarı kullanılıyor

| Durum | En büyük dikdörtgen | Alan |
|---|---|---|
| Bugünkü görev alanı | x 0.10–0.22, y ±0.14 | 336 cm² |
| Tek eğim, 0–30° | x 0.06–0.22, y ±0.20 (x ≥ 0.10 ile: x 0.10–0.24, y ±0.16 = 448) | 640 cm² |
| Eğim serbest, 0–90° | x 0.06–0.32, y ±0.26 | 1352 cm² |

**Bugün, yalnızca yazılımla erişilebilecek alanın ~%25'i kullanılıyor.**

Raporda (07) "30° IK çözülmüyor" denmişti. Bunun nedeni parmak ucunun masaya 2 mm'den fazla yaklaşmasıydı. Kavrama noktası 2–10 mm yükseltilince 30° de çalışıyor (fizik testi: 30°'de r 8–28 cm, 3/3).

## 3. Kol değişiklikleri (yazılım değişmeden, tek eğim 0–30°)

| Varyant | Tam görev r (30°'de) | Dikdörtgen | Alan | Eğim serbest 0–90° |
|---|---|---|---|---|
| mevcut | 0.29 | x 0.06–0.22, y ±0.20 | 640 | 1352 |
| **üst kol +2 cm** | 0.32 | x 0.06–0.26, y ±0.20 | 800 | 1560 |
| **üst kol +4 cm** | 0.35 | x 0.06–0.28, y ±0.22 | 968 | 1680 |
| önkol +2 cm | 0.32 | x 0.06–0.26, y ±0.20 | 800 | 1560 |
| önkol +4 cm | 0.35 (yakını 30°'de kaybeder) | x 0.06–0.24, y ±0.20 | 720 | 1680 |
| **ikisi +3 cm** | 0.37 | x 0.06–0.30, y ±0.22 | 1056 | 1800 |
| taban +4 cm | 0.32 | x 0.06–0.26, y ±0.20 | 800 | 1352 |
| taban +8 cm | 0.34 | x 0.06–0.28, y ±0.20 | 880 | 1352 |
| taban +12 cm | 0.36 (30°'de delik) | x 0.06–0.26, y ±0.20 | 800 | 1248 |
| taban −4 cm | 0.25 | x 0.06–0.20, y ±0.16 | 448 | 1248 |
| bilek −2 / −4 cm | 0.29 | aynı | 640 | 1248 / 1152 |
| eklem ±120° / ±135° | 0.29 | aynı | 640 | 1352 |
| taban +8 + önkol +4 | 0.39 | x 0.06–0.28, y ±0.22 | 968 | 1680 |
| taban +8 + ±135° | 0.34 | x 0.06–0.28, y ±0.20 | 880 | 1352 |

**Sonuçlar:**
- **En etkili donanım değişikliği üst kolu uzatmak.** Her cm yaklaşık +1,5 cm erişim ve +%12 alan getiriyor. Önkolu uzatmak uzak erişimi aynı ölçüde artırıyor, ama 30°'de yakın alanı (r < 0,13 m) kaybettiriyor; üst kolda bu kayıp yok. İkisini birlikte +3 cm uzatmak alanı 1,65 katına çıkarıyor.
- **Tabanı yükseltmek işe yarıyor, ama +8 cm'den sonra doyuyor.** +12 cm'de 30°'de delik açılıyor. Tabanı masaya gömmek kötüleştiriyor.
- **Bileği kısaltmak ve eklem aralığını ±135°'ye açmak 0–30°'de hiçbir şey kazandırmıyor.** Eklem sınırı 40–50°'deki yakın boşluğu kapatıyor, alanı büyütmüyor.
- Uzatmanın maliyeti: omuz torku artar ve 3,4 Nm sınırına yaklaşılır (bugünkü tork payı ölçülmedi), görüntü küçülür ve ön kamera yeniden konumlandırılmalı.

## 4. Öneri (kolaydan zora)
1. **Yazılım, donanımsız (×1,3):** kavrama noktası yükseltme dahil 30°'yi açıkça kullan. Çalışma alanı x 0.10–0.24, y ±0.16 olur. Spawn ve scripted kontrolüyle doğrulanmalı.
2. **Yazılım (×4'e kadar):** scripted plan alma ve bırakmada ayrı eğim seçsin, taşımada eğimi değiştirsin; eğim aralığı 0–50° olsun. Yakın nokta dik, uzak nokta 40–50° ile alınır. Teleop zaten 0–85° serbest. Ön kamera ve alan sabitleri yeniden ayarlanmalı.
3. **Donanım:** gerekirse üst kolu +2–4 cm uzat (ikisi birlikte +3 cm en iyisi), tabanı ~+4–8 cm yükselt. Bileği kısaltmak ve eklem aralığını açmak gereksiz.

## Kısıtlar
- Kinematik testte yalnızca parmak–masa çarpışmasına bakıldı. Bilek ya da önkolun diğer nesnelere ve tabana çarpması, ayrıca tork kontrolü yapılmadı.
- Fizik testi tek nesneyle yapıldı (y = 0 ekseninde), nesne kola dönük; tam görev (taşı + bırak) koşulmadı.
- Varyantlarda kütle ve tork değişmedi; yalnızca geometri değişti.
