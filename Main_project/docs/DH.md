# Denavit–Hartenberg parametreleri

> Bu dosyayı ve çizimleri `python scripts/arm/dh_parameters.py` URDF'ten üretir; elle düzenlemeyin, kol değişince
> yeniden çalıştırın. Hesap: `src/mahut_kol/robots/dh.py`.

## Tablo (klasik düzen)

| i | Eklem | θᵢ | dᵢ (mm) | aᵢ (mm) | αᵢ |
|---|---|---:|---:|---:|---:|
| 1 | `joint0` | q₁ | 91,00 | −9,87 | 90,0° |
| 2 | `joint1` | q₂ + 85,0° | 0,00 | 130,00 | 180,0° |
| 3 | `joint2` | q₃ + 85,0° | 0,00 | 130,00 | 180,0° |
| 4 | `joint3` | q₄ + 20,0° | 0,00 | 10,04 | 90,0° |
| 5 | `joint4` | q₅ | 216,38 | 0,00 | 0,0° |

`qᵢ`, motorun URDF'teki açısıdır (radyan, 0 = çizimdeki duruş). Sınırlar: q₁: −90°…90°, q₂: −90°…90°, q₃: −90°…90°, q₄: −90°…90°, q₅: −90°…90°.

Her satır bir dönüşümdür, uç bunların çarpımıdır:

```text
Aᵢ = Rz(θᵢ) · Tz(dᵢ) · Tx(aᵢ) · Rx(αᵢ)          uç = A₁ · A₂ · A₃ · A₄ · A₅
```

## Çizimler

![Kolun üzerinde DH çerçeveleri](dh/cerceveler.png)

![Ölçülü yan görünüş](dh/olculer.png)

İki çizim tek dosyada, yazdırmaya uygun: [`dh/dh_cizimler.pdf`](dh/dh_cizimler.pdf)

## Okurken

- `zᵢ₋₁`, i. eklemin dönme eksenidir. `xᵢ`, iki komşu eksenin ortak dikmesi boyuncadır.
- Çerçeveler motorların üzerinde değil, eksenlerin üzerindedir: paralel eksenlerde yer serbesttir, `d = 0`
  olan yer seçildi.
- Negatif `a`, sonraki eksenin `xᵢ`nin ters yönünde kaldığını söyler. Bu seçim açı kaymalarını 90°'yi aşmayacak
  biçimde tutar.
- `α = 180°`, ardışık iki paralel motorun artı yönlerinin birbirine ters olmasındandır.
- Son çerçevenin `z`si kıskacın yaklaşma yönüdür. URDF'in uç çerçevesine (`link_gripper_center`, yaklaşma = x)
  geçmek için sonuç sabit `tool` matrisiyle çarpılır.

Sağlama: bütün eklemler 0 iken uç x = 214,91, y = 0,00, z = 20,60 mm noktasındadır (tabanın merkezi 0, 0, 0).

`tool`:

```text
  0.0000    0.0000    1.0000    0.0000
  0.0000   -1.0000    0.0000    0.0000
  1.0000    0.0000    0.0000    0.0000
  0.0000    0.0000    0.0000    1.0000
```

## Craig (değiştirilmiş) düzeni

Aynı sayılar; `a` ve `α` bir satır aşağı kayar. `Tᵢ = Rx(αᵢ₋₁) · Tx(aᵢ₋₁) · Rz(θᵢ) · Tz(dᵢ)`

| i | Eklem | θᵢ | dᵢ (mm) | aᵢ₋₁ (mm) | αᵢ₋₁ |
|---|---|---:|---:|---:|---:|
| 1 | `joint0` | q₁ | 91,00 | 0,00 | 0,0° |
| 2 | `joint1` | q₂ + 85,0° | 0,00 | −9,87 | 90,0° |
| 3 | `joint2` | q₃ + 85,0° | 0,00 | 130,00 | 180,0° |
| 4 | `joint3` | q₄ + 20,0° | 0,00 | 130,00 | 180,0° |
| 5 | `joint4` | q₅ | 216,38 | 10,04 | 90,0° |

## Kodda kullanım

```python
from mahut_kol.robots.dh import dh_model
from mahut_kol.robots.kinematics import get_kinematics

model = dh_model(get_kinematics())
model.rows      # tablo (m, rad)
model.fk(q)     # ucun 4x4 pozu; get_kinematics().fk(q) ile aynı
```
