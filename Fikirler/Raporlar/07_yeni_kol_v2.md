# 07 Yeni kol v2 entegrasyonu: rapor

Tarih: 2026-12-07. Dal: `feat/yeni-kol` (commit atılmadı; çalışma ağacında kullanıcının commit'lenmemiş yeniden yapılandırması var).

## Model
`Main_project/Yeni_model/arm_mujoco.xml`: üst kol ve önkol 13 cm (L130), erişim ~48 cm, 1,14 kg; gerçek 4-çubuk kıskaç (j6 0–120°, taşıyıcılar 0–30 mm; açıkken pedler arası 60 mm, parmak uçları arası 27 mm).

## Kararlar
- Kıskaç 90° döndürülmüş montaj sürüyor (j5 = 0'da parmaklar yatay). Gerçek montaj da böyle olmalı.
- 46 mm açıklık sapması kalktı (gerek yok).
- **Nesneler 25 mm** (kıskaç ucu 27 mm; 35 mm nesneler giremiyordu). Gerçekte de 25 mm nesneler gerekir.
- Çalışma alanı genişletilmek istendi; ölçüm sonucu güvenli dikdörtgen değişmedi (aşağıda).

## Kapılar
| # | Ölçüm | Sonuç |
|---|---|---|
| G1 | URDF yüklenir, 9 link, 1,139 kg, çarpışma şekilleri var, dinlenme/sıfır/kapalı kıskaçta kendi kendine çarpışma yok | GEÇTİ |
| G2 | 5 eklem %90'a 0,15 s, aşım %0, 1 sn hata 0,00°; küp/silindir/prizma 0°, 10°, 20° eğimle tutulup 6 cm kaldırıldı (temas 0,09–0,28 rad) | GEÇTİ |
| G3 | FK–SAPIEN testi (`test_fk_matches_sapien`) geçti; IK ızgarası güvenli dikdörtgende tam | GEÇTİ |
| G4 | x 0.10–0.22, y ±0.14; spawn 200/200 = %100 | GEÇTİ |
| G5 | Ön kamera kolu ve alanı tümüyle görüyor, kavrama anında nesne bilek görüntüsünün %14,9'u (`Main_project/docs/yeni_kol/kameralar.png`) | GEÇTİ |
| G6 | 60 bölüm, 2 distractor: 59/60 = %98,3 (plan hatası 0; tek hata prizma → silindirin LEFT'i, xy 5 mm) | GEÇTİ |

`pytest tests/` (lerobot venv): 210 geçti. G7–G9 (kayıt, telefon, duman verisi, eval) bu turda yeniden koşulmadı; şema değişmedi (6 boyut), yalnız kıskaç aralığı 0..2.094 rad oldu.

## Çalışma alanı neden büyümedi
Kol ~48 cm'ye uzanıyor, ama V uçlu kıskaç 25 mm nesneye her yanda ~1,2 mm pay bıraktığından kavrama dike yakın olmalı (0–30°). 30°+ eğimde ped köşesi masaya iniyor; taşıma yüksekliği (+5,5 cm) aynı eğimde çözülmek zorunda. 0–30° birleşimi x 0.10–0.26, y ±0.16 adayında 137/153 hücre; tam erişilen en büyük dikdörtgen x 0.10–0.22, y ±0.14 (alternatif x 0.10–0.20, y ±0.18; FRONT/BACK için x'te dar). Büyütmek için scripted planın taşımada eğimi değiştirmesine izin vermek gerekir (ayrı iş).

## Açık sorunlar
- Scripted planlayıcı yavaş: uzak noktalarda başarısız eğimleri sırayla deniyor (spawn kontrolü 200 sahnede ~50 dk). Veri üretimi öncesi eğim sırası/erken eleme düzeltilmeli.
- Kıskaç kuvveti: MJCF servo sınırı 0,1146 Nm; simde parmak başına 10 N sınırı kullanılıyor, gerçekle karşılaştırılmadı.
- Bağlantı kolları (g_link) görselde sabit (q = 0 açısı); fiziğe etkisi yok.
- Eski `~/vla_data/mahut_yenikol_*` kümeleri 35 mm nesneli ve eski kıskaç aralığıyla kaydedildi; yeni veriyle karıştırılmamalı.
