# VLA Görev Tanımları: Çok Şekilli İlişkisel Yerleştirme

Ortam: `MahutKol-MultiShapeRelational-v1` (`src/mahut_kol/envs/multi_shape_task.py`).
Tüm sabitler bu dosyanın başındadır; burada yazan değerler onların açıklamasıdır.

## Koordinatlar ve yönler

- Dünya çerçevesi: masa üstü z = 0, robot tabanı orijinde (z = 0), robot **+x**'e bakar.
- Tepe kamerası (`top`) masaya **operatörün gözünden** bakar: **görüntünün sağı = +y**, üstü = robota doğru (−x).

| Yön | Hedef (referans merkezine göre) | Görüntüde (top) | İngilizce şablon |
|---|---|---|---|
| FRONT | (x − Δ, y, z) | referansın üstü (robota doğru) | `in front of` |
| BACK | (x + Δ, y, z) | referansın altı (operatöre doğru) | `behind` |
| LEFT | (x, y − Δ, z) | referansın solu | `to the left of` |
| RIGHT | (x, y + Δ, z) | referansın sağı | `to the right of` |
| TOP | (x, y, z + h) | referansın üstünde | `on top of` |

Δ = 0.06 m, h = 0.025 m (nesneler 25 mm, 2026-12). FRONT "robota doğru" olarak tanımlıdır: operatör masaya robotun
karşısından bakar, referansın "önü" robotun tarafıdır.

![top ve wrist kameraları](yeni_kol/kameralar.png)

Sarı noktalar referansın (kırmızı silindir) 5 yön hedefidir; görsel
`python3 scripts/task/render_task_cameras.py --out docs/yeni_kol/kameralar.png` ile üretilir ve betik
RIGHT'ın görüntüde LEFT'in sağında, FRONT'un BACK'in üstünde olduğunu doğrular (çıkış kodu 0).

### Görüntü çeşitliliği

![aynı sahnenin altı görünümü](../../docs/gorsel/gorunumler.jpg)

`reset(options={"look_seed": n})` sahnenin yalnızca görüntüsünü değiştirir (`envs/look.py`); fizik, nesneler ve görev
aynı kalır. `mahut-record` ve `mahut-generate` her bölümde sahne tohumunu kullanır, `mahut-eval` varsayılan olarak
standart görünümle (soldaki) ölçer.

| Değişen | Aralık |
|---|---|
| Işık | parlaklık 0,65–1,35 kat, sıcak/soğuk ton ±%12, her yönden; bölümlerin %70'inde gölge |
| Masa | yarısı düz renk, yarısı boyanmış ahşap; soluk renkler (doygunluk ≤ 0,3), nesneler ayırt edilsin diye |
| Zemin | düz, soluk renk |
| `top` kamerası | her eksende ±2 cm, ±2°, görüş açısı ±%3 |
| `wrist` kamerası | her eksende ±3 mm, ±2°, görüş açısı ±%3 |

## Komut kuralları

- Manipüle nesne ≠ referans nesne.
- Referans **üçgen prizma** ise **TOP geçersizdir** (sivri tepe): `validate_command` ve
  `reset(options)` açık Türkçe mesajla `ValueError` fırlatır.
- Geçerli kombinasyon sayısı: 9 × 8 × 5 − 24 = **336** (`valid_command_combinations()`).
- Komut verilmeden `reset` çağrılırsa bu 336 kombinasyondan biri bölüm RNG'si ile seçilir.

## Sahne yerleşimi

- Çalışma alanı (nesne merkezleri ve hedefler): x ∈ [0.10, 0.22], y ∈ [−0.14, 0.14] m.
  `scripts/arm/compute_workspace.py` ile FK örnekleme + IK doğrulamasıyla hesaplandı
  (çıktı: `docs/workspace_map.txt`). Kavrama düşeyden 0–30° eğik yapılır
  (`GRASP_TILTS_DEG`). Kol değişince alanın
  hâlâ geçerli olup olmadığını `scripts/arm/check_arm.py` söyler.
- Kayıtta 2 distractor (toplam 4 aktif nesne). Aktif olmayanlar z = −10'da park.
- Nesne merkezleri arası ≥ 0.065 m (açık kıskacın pedleri nesne merkezinden ~0.035 m'ye uzanır).
- **Hedef boş:** manipüle nesne ve distractor'lar hedef noktasından da ≥ 0.065 m uzakta;
  olmazsa yeniden örneklenir. Referans, hedef çalışma alanında kalacak bölgeden seçilir.
- Başlangıç yaw'ı kavranabilir yönelimde: küp 90°, prizma 120° simetrisiyle tabana göre
  radyal yöne hizalı ± 15° gürültü (`yaw_noise_deg` seçeneği); silindir serbest.

## Başarı kriteri

`success = is_placed ∧ is_released ∧ is_static`

- `is_placed`: hedefe yatay uzaklık < 0.025 m, |Δz| < 0.012 m, nesne dik (≤ 20° eğim).
- `is_released`: kıskaç servo açısı < 0.05 rad (0 = açık, 2.094 = kapalı) ve temas kuvveti yok.
- `is_static`: nesne ardışık 3 kontrol adımı boyunca hız < 0.02 m/s ve < 0.5 rad/s.

**Bölümün bitişi** (`envs/episode_progress.py`; teleop, scripted kayıt ve `mahut-eval` aynı kuralı kullanır):
bölüm başarı görülünce bitmez. Kavrama noktası nesne merkezinden 4 cm uzaklaşıp 20 adım (1 s) öyle kalınca
biter; başarı o anda ölçülür. Böylece geri çekilme veriye girer, geri çekilirken nesneyi bozmak başarı sayılmaz.
Başarının ilk görüldüğü adım sidecar'da `success_step`'tir.

Tolerans gerekçesi: komşu iki yönün hedefleri arası Δ√2 = 0.085 m; başarı daireleri örtüşmesin
diye yarıçap < 0.042 m. Ayrıca hedefe r uzaktaki nesne referansa en az Δ − r yakındır; iki 25 mm
nesne iç içe geçmesin diye r ≤ 0.035 m; r = 0.025 m ile 1 cm pay kalır. Bu durumda bir nesne yalnızca kendi yönünün ±25°
diliminde başarılı sayılır.

## Kameralar

| Ad | Konum | Çözünürlük | FOV |
|---|---|---|---|
| `top` | göz (0.40, 0, 0.46) → hedef (0.15, 0, 0.03): 50 cm uzakta, düşeyden 30° eğik | 224 × 224 | 45° |
| `wrist` | `link_gripper_center`'a monte, TCP çerçevesinde (−0.02, 0, 0.045), 35° aşağı eğik | 224 × 224 | 80° |

Değerler `multi_shape_task.py` başındaki `CAMERA_*`, `TOP_CAMERA_*`, `WRIST_CAMERA_*` sabitlerinden değiştirilir. Gerçek
kameralar takılınca `mahut-run --camera-check` iki görüntüyü yan yana koyar.

**Tepe kamerası neden 30° eğik?** 30 scripted görevde (3 şekil × 5 yön × 2), 2026-12-27'deki kolla, alınan nesnenin görünen
pikselleri ölçüldü:

| Düşeyden eğim | Nesne neredeyse görünmüyor (başlangıcının < %20'si) | Başlangıçta en küçük nesne | Nesnenin ortalama boyu |
|---|---|---|---|
| 0° (tam tepeden) | adımların %42'si | 0 piksel | 89 piksel |
| 10° | %6 | 0 | 123 |
| 20° | %4 | 8 | 180 |
| **30°** | **%3** | **52** | **205** |
| 40° | %0 | 144 | 230 |
| eski ön kamera (46°, 67 cm) | %0 | 49 | 73 |

Kol tabanı arkada olduğu için kamera öne kaydıkça kıskacın altı açılır. 40° daha iyi görür; 30° tepeye en yakın yeterli
açıdır. Kol bu kameraya çarpmaz: 6000 rastgele duruşta kavrama noktası ona en çok 10 cm yaklaştı.

Bunlar o kolun sayılarıdır, seçim ona özgü değildir: 6 eklemli başka bir kolla (15 görev) nesne ne 0°'de ne 30°'de
kapandı ve 30°'de daha büyük göründü. Yeni kolda `scripts/arm/check_arm.py` kameraları da denetler; uzun bir kol kameraya
yaklaşabileceği için yüksekliğe ayrıca bakın.

## Süre

`max_episode_steps = 600` (20 Hz'de 30 sn). `gym.make(..., max_episode_steps=N)` ile değişir.
