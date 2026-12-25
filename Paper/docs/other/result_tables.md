# Sonuç tabloları (tek yerde)

Bu sohbette bulunan ya da ölçülen bütün sonuç tabloları. Her tablonun üstünde: **ne ölçüyor**, **kaynak**, **örneklem**. Yeni bir bulgu çıktıkça buraya eklenir. Ayrıntı ve yorum için kaynak dosyaya git.

Kısaltmalar (bizim kollar, `docs/other/ASAMA1.md`):
- **K0**: özgün İngilizce eğitim cümlesi.
- **K1**: Türkçe cümle, doğrudan.
- **K2_***: Türkçe → İngilizce çeviri. `K2` = Qwen3-VL-2B, `nllb` = NLLB-200 1.3B, `tgemma` = TranslateGemma, `tgemma_gloss` = TranslateGemma + sözlük, `google` = Google Translate.
- **K9**: yanlış görevin Türkçesi (dil okunmuyorsa ne kadar "tahminle" başarılır).
- **✓ / ·**: bir görevin bölümlerinde başarı / başarısızlık.

Bizim ölçümlerde "n = 10" = görevler [1, 4, 6, 8, 9] × 2 bölüm, tohum 1000. Parantez içi Wilson %95 aralığı. n = 10'da aralıklar 30–50 puan genişliğinde; tek hücreyi sıralama olarak okuma.

---

## A. Literatür (başkalarının ölçümleri)

### A1. LIBERO-Para: İngilizce yeniden ifadede düşüş
**Ne:** LIBERO-Goal'de özgün cümle ↔ İngilizce yeniden ifade edilmiş cümle, başarı %. **Kaynak:** arXiv 2603.28301, Tablo 2 (proje sayfasından doğrulandı). SmolVLA ve Türkçe yok.

| Model | Goal | Para | Düşüş |
|---|---|---|---|
| Xiaomi-Robotics-0 | 98,8 | 76,0 | −22,8 |
| π0.5 | 97,6 | 71,4 | −26,2 |
| OpenVLA-OFT (mixed) | 96,1 | 63,7 | −32,4 |
| OpenVLA-OFT (goal) | 97,9 | 64,7 | −33,2 |
| X-VLA | 97,8 | 62,1 | −35,7 |
| π0.5 (yalnız uzman, VLM donuk) | 78,6 | 39,1 | −39,5 |
| VLA-Adapter | 98,2 | 46,3 | −51,9 |

Okuma: dil modeli donuk olanlar en çok düşüyor. X-VLA'nın 52,7'si PRIDE puanı, başarı değil.

### A2. GSR / ParaVLA: dil yolunu değiştirip yeniden eğitmek
**Ne:** LIBERO-Goal (özgün) / LIBERO-Para (yeniden ifade), yöntemsiz ↔ GSR ile. **Kaynak:** arXiv 2608.02497, Tablo 2. Yalnız İngilizce, yalnız LIBERO-Goal; her model yeniden eğitiliyor (SmolVLA: 25k adım, 8×RTX 4090).

| Model | Yöntemsiz Goal / Para | GSR ile Goal / Para |
|---|---|---|
| SmolVLA | 72,0 / **4,5** | 78,0 / 49,1 |
| VLA-Adapter | 98,2 / 46,8 | 98,0 / 70,9 |
| π0.5 | 93,0 / 73,6 | 91,0 / 75,6 |
| ParaVLA (0,33B, kendi modelleri) | — | 92 / 91 (tam Para 72,5) |
| Gerçek robot PiPER (6 görev × 5 deneme) | 0 / 0 | 50 / 40 |

Ek: ParaVLA'da T5 yerine SmolVLM metin kodlayıcısı → yeniden ifade başarısı 91'den 41'e.

### A3. Rephrase Before You Act: tek kelime hassasiyeti ve yeniden yazma
**Ne:** π0/π0.5'te ifade değişince başarı; LLM'in kural tabanlı yeniden yazmasının etkisi. **Kaynak:** arXiv 2610.10526. Yalnız İngilizce, simülasyon.

| Ölçüm | Sonuç |
|---|---|
| π0.5 LIBERO, tek kelime | "switch on the stove" 100 ↔ "hot plate" 2; "fire up the stove" 100 ↔ "turn on the stove" 6 |
| plate → dish | π0 −19, π0.5 −56 |
| "pepsi" ↔ "soda" | +39 ("Pepsi" → "pepsi" yalnız büyük harf: +44) |
| ≥18 puan sıçrayan çiftler | ince ayar içi görevlerde %44, dışında %5 |
| π0.5, ince ayar içi görevler | özgün 97 · en kötü arama 47 · en iyi bulunan 99 |
| π0.5, ince ayar dışı görevler | özgün 52 · doğal 50 · en kötü 48 · en iyi 66 |
| π0, ID–OOD farkı | 21 puan → en iyi ifadeyle 3 |
| π0.5 LIBERO, doğal yeniden ifade + kurallı yeniden yazıcı | 93,6 → **97,8** (ince ayar dışında değişmiyor) |
| π0 SIMPLER, kurallı yeniden yazıcı | taban ~%23–26, göreli +%16–27 (mutlak ~4–7 puan) |

Okuma: en kötü sayılar 426 çift içinden **aranarak** bulunmuş (çoklu karşılaştırma düzeltmesi yok); doğal ifadede π0.5 ~%94.

### A4. Çok dilli VLA (Türkçe hiçbirinde yok)
**Ne:** LIBERO'da İngilizce ↔ diğer diller, başarı %. **Kaynak:** `Fikirler/Arastirma/11_VLA_Karsilastirma.md` §4.

| Model | EN | Diğer diller | Not | Kaynak |
|---|---|---|---|---|
| OpenVLA-OFT | 97,1 | 50,8–65,3 | Goal'de ZH 9,8 | 2606.11906 |
| π0.5 | 96,9 | 55,4–61,2 | Goal'de göreli −78 … −88,5 | 2606.11906, 2606.15714 |
| Qwen3-VL + OFT başı | — | ZH −7; diğerleri −39 … −49 (göreli) | omurga dili biliyorsa açık küçük | 2606.15714 |
| Cosmos3 (Yunanca eklenmiş) | ~96 | EL 48,6–80,2 (3 tohum) | iki dilli eğitim en iyi kol | 2609.07470 |
| SmolVLA | — | — | iki çalışmada da test edilmemiş | — |

### A5. Modeller: boyut, LIBERO ortalaması, bellek
**Ne:** genel bakış; ölçenler farklı olduğu için LIBERO ortalamaları birbiriyle tam kıyaslanamaz. **Kaynak:** `Fikirler/Arastirma/11_VLA_Karsilastirma.md` §1, `docs/other/vla_aday_secimi.md`.

| Model | Boyut | LIBERO ort. (%) | Bellek / hız | LeRobot |
|---|---|---|---|---|
| ACT | küçük, dil almaz | — | sorun yok | var |
| Diffusion Policy | — | 72,4 (SmolVLA T2) | — | var |
| SmolVLA | 0,45B | 87,3 (kendi); 88,8 (Evo-1 T.) | 8 GB'a sığar | var |
| Evo-1 | 0,77B | 94,8 (kendi) | 2,3 GB, 16,4 Hz | yok |
| VLA-Adapter | 0,5B omurga | Goal 98,2 | **ölçtük: 3,3 GiB** | yok |
| X-VLA | 0,9B | LeRobot belgesi ~93 | **ölçtük: 5,5 GiB** | var |
| Octo | — | 75,1 (SmolVLA T2) | — | — |
| OpenVLA | 7B | 76,5 (SmolVLA T2) | 15 GB+ | — |
| OpenVLA-OFT | — | EN 97,1 | — | — |
| π0 | 3,3B | 86,0 (SmolVLA T2); 94,2 (Evo-1 T.) | 8 GB'a sığmaz | var |
| π0.5 | ~3,5B | 97,5 | **ağırlık 6,96 GiB, 8 GB'a sığmaz** | var |

### A6. Az veri ve gerçek robot
**Kaynak:** `Fikirler/Arastirma/11_VLA_Karsilastirma.md` §2.

| Kıyas | Sonuç (%) | Kaynak |
|---|---|---|
| SO-100, görev başına 50 demo | SmolVLA 78,3; π0 61,7; ACT 48,3 | 2506.01844 T3 (yazarın modeli) |
| SO-101 | SmolVLA ID 90 / OOD 50; ACT 70 / 40 | 2506.01844 T4 |
| SmolVLA ön eğitim etkisi | ön eğitimsiz 51,7 → ön eğitimli 78,3 | 2506.01844 T5 |
| **SO-101, bağımsız** (100 demo/görev) | π0.5 56,25; Wall-X 51,25; ACT 33,75; SmolVLA 32,5; renk seçimli görev hepsinde 0–10 | 2606.08881 |
| Gerçek dünya (Evo-1 yazarları) | Evo-1 78; OpenVLA-OFT 55; SmolVLA 50 | 2511.04555 |
| HSR 11-DOF | π0.5 4,0/4; SmolVLA yalnız uzman 3,75/4 | 2606.00253 |

### A7. Dil ve talimat sağlamlığı
**Kaynak:** `Fikirler/Arastirma/11_VLA_Karsilastirma.md` §3.

| Test | Sonuç | Kaynak |
|---|---|---|
| ManiSkill görev merdiveni | SmolVLA küçük sapma 90 → tam rastgele 2; π0.5 büyük sapma 10, tam rastgele 6 | 2602.24143 |
| Held-out nesne–bölge eşleşmesi | SmolVLA başarı 0 | 2602.24143 T3 |
| Karşı-olgusal talimat (LIBERO-CF) | π0.5 13,2; OpenVLA-OFT 0,4 | 2602.17659 |
| Talimat anlamı değişimi (LangGap) | π0.5: hedef değişimi 0, uzamsal 11, nesne değişimi 29,3 (özgün >95) | 2603.00592 |
| `smolvla_libero` yeniden ifade | eğitim cümlesi 40/40; yeniden ifade 50/160 | lerobot#4548 (hakemsiz) |

---

## B. Bizim ölçümler (LIBERO, kapalı çevrim)

### B1. SmolVLA tek kelime testi
**Ne:** İngilizce cümlede tek kelime değişince SmolVLA başarısı. **Kaynak:** `structral_change_test/results/sim/`, `docs/other/fikir_gorev_eslestirici.md` §2. n = 10; her kolda o kategorinin en yıkıcı kelimesi (en kötü durum). Kayıp/kazanç: K0'a göre aynı başlangıçlar.

| Değişim | Goal (K0 %80) | Spatial (K0 %90) |
|---|---|---|
| İsim (stove → cooktop, rack → shelf, ramekin → cup) | **%10** (7 kayıp / 0 kazanç) | **%30** (6/0) |
| the → a | %20 (7/1) | %90 |
| "please" ekleme | %30 | %60 |
| Fiil (put → place, pick → lift) | %70 | %30 (6/0) |

### B2. Dört model × 8 kol (n = 10)
**Ne:** her model ve kol için başarı %. **Kaynak:** `results/real/libero_summary.csv`, `../Fikirler/Raporlar/06_vla_karsilastirma.md` §1. Bütün koşular denetlendi (rapor §8): doğru model, doğru JSON, aynı çeviriler.

**LIBERO-Goal**

| Model | K0 | K1 | K2 (Qwen) | nllb | tgemma | tgemma_gloss | google | K9 |
|---|---|---|---|---|---|---|---|---|
| SmolVLA | 80 (49–94) | 0 (0–28) | 0 (0–28) | 60 (31–83) | 30 (11–60) | 50 (24–76) | 20 (6–51) | 0 (0–28) |
| X-VLA | 100 (72–100) | 0 (0–28) | 40 (17–69) | 100 (72–100) | 60 (31–83) | 70 (40–89) | 90 (60–98) | 0 (0–28) |
| VLA-Adapter | 100 (72–100) | 0 (0–28) | 40 (17–69) | 100 (72–100) | 60 (31–83) | 60 (31–83) | 80 (49–94) | 10 (2–40) |
| π0.5 | 90 (60–98) | 0 (0–28) | 40 (17–69) | 90 (60–98) | 80 (49–94) | 90 (60–98) | 80 (49–94) | 0 (0–28) |

**LIBERO-Spatial**

| Model | K0 | K1 | K2 (Qwen) | nllb | tgemma | tgemma_gloss | google | K9 |
|---|---|---|---|---|---|---|---|---|
| SmolVLA | 90 (60–98) | 0 (0–28) | 0 (0–28) | 0 (0–28) | 0 (0–28) | 0 (0–28) | 10 (2–40) | 0 (0–28) |
| X-VLA | 100 (72–100) | 40 (17–69) | 60 (31–83) | 70 (40–89) | 60 (31–83) | 80 (49–94) | 100 (72–100) | 40 (17–69) |
| VLA-Adapter | 80 (49–94) | 0 (0–28) | 20 (6–51) | 60 (31–83) | 40 (17–69) | 30 (11–60) | 70 (40–89) | 0 (0–28) |
| π0.5 | 100 (72–100) | 30 (11–60) | 90 (60–98) | 90 (60–98) | 90 (60–98) | 100 (72–100) | 80 (49–94) | 50 (24–76) |

### B3. Model başına özet (n = 10)
**Ne:** dil ne kadar okunuyor (K0 − K9), doğrudan Türkçe, en iyi çevirmen, çeviriyle K0'ın ne kadarı korunuyor. **Kaynak:** rapor §2.

| Model | Suite | K0 − K9 | K1 | K1 − K9 | En iyi K2 | 5 K2 ort. (K0'ın %'si) |
|---|---|---|---|---|---|---|
| SmolVLA | goal | 80 | 0 | 0 | nllb 60 | 32 (%40) |
| X-VLA | goal | 100 | 0 | 0 | nllb 100 | 72 (%72) |
| VLA-Adapter | goal | 90 | 0 | −10 | nllb 100 | 68 (%68) |
| π0.5 | goal | 90 | 0 | 0 | nllb / tgemma_gloss 90 | 76 (%84) |
| SmolVLA | spatial | 90 | 0 | 0 | google 10 | 2 (%2) |
| X-VLA | spatial | 60 | 40 | 0 | google 100 | 74 (%74) |
| VLA-Adapter | spatial | 80 | 0 | 0 | google 70 | 44 (%55) |
| π0.5 | spatial | 50 | 30 | −20 | tgemma_gloss 100 | 90 (%90) |

### B4. X-VLA ve VLA-Adapter, n = 50
**Ne:** B2'nin aynısı, görev başına 10 bölüm (hücre başına 50). **Kaynak:** `results/real/libero_n50/`, rapor §6. Bölüm 0–1 n = 10 koşusuyla aynı başlangıç; bağımsız örneklem değil.

| Model | Suite | K0 | K1 | K2 (Qwen) | nllb | tgemma | tgemma_gloss | google | K9 |
|---|---|---|---|---|---|---|---|---|---|
| X-VLA | goal | 98 (90–100) | 4 (1–13) | 52 (39–65) | 100 (93–100) | 66 (52–78) | 66 (52–78) | 88 (76–94) | 2 (0–10) |
| VLA-Adapter | goal | 98 (90–100) | 4 (1–13) | 30 (19–44) | 86 (74–93) | 60 (46–72) | 64 (50–76) | 80 (67–89) | 6 (2–16) |
| X-VLA | spatial | 98 (90–100) | 30 (19–44) | 70 (56–81) | 68 (54–79) | 68 (54–79) | 76 (63–86) | 92 (81–97) | 36 (24–50) |
| VLA-Adapter | spatial | 94 (84–98) | 10 (4–21) | 22 (13–35) | 58 (44–71) | 46 (33–60) | 40 (28–54) | 62 (48–74) | 6 (2–16) |

Okuma: K1 her yerde K9 aralığında. Spatial'de X-VLA çeviriyle K0'ın %76'sını, VLA-Adapter %49'unu koruyor (aralıklar ayrık). VLA-Adapter spatial K0 n = 10'daki 80 gürültüymüş (n = 50'de 94).

### B5. Türkçe (K1) ↔ yanlış görev (K9), spatial, görev bazında
**Ne:** K1'deki %30–40'ın Türkçe anlamaktan mı, sahneden tahminden mi geldiği. **Kaynak:** n = 10 `eval_info.json`'ları (2026-12-03). Spatial'de her görev "siyah kaseyi al, tabağa koy"; yalnız hangi kase değişiyor.

| Görev | X-VLA K1 | X-VLA K9 | π0.5 K1 | π0.5 K9 |
|---|---|---|---|---|
| t1 ramekin yanındaki kase | ✓✓ | ✓✓ | ·✓ | ·· |
| t4 üst çekmecedeki kase | ·✓ | ·· | ·· | ✓✓ |
| t6 kurabiye kutusu yanındaki kase | ·· | ·· | ·✓ | ·✓ |
| t8 tabağın yanındaki kase | ✓· | ✓✓ | ✓· | ✓✓ |
| t9 ahşap dolabın üstündeki kase | ·· | ·· | ·· | ·· |
| **toplam** | **40** | **40** | **30** | **50** |

Okuma: doğru Türkçe, yanlış görevi anlatan Türkçeden iyi değil → Türkçe okunmuyor, başarı sahneden tahmin. Goal'de ikisi de 0/10.

### B6. En iyi çeviri neden %100: Goal, NLLB, X-VLA
**Ne:** çevirinin eğitim cümlesine ne kadar yakın olduğu ↔ başarı. **Kaynak:** `data/real/tr2en/libero_goal_nllb.json`, n = 10.

| Eğitim cümlesi | NLLB çevirisi | X-VLA | π0.5 |
|---|---|---|---|
| put the bowl on the stove | birebir aynı | ✓✓ | ✓✓ |
| put the bowl on top of the cabinet | …on top of the **cupboard** | ✓✓ | ✓✓ |
| put the cream cheese in the bowl | birebir aynı | ✓✓ | ·✓ |
| put the bowl on the plate | birebir aynı | ✓✓ | ✓✓ |
| put the wine bottle on the rack | put the **bottle of wine** on the **shelf** | ✓✓ | ✓✓ |

Spatial'de Google çevirisi 5/5 farklı ("take", "soufflé dish", "on top of the plate") ama nesne isimleri korunuyor; X-VLA 10/10.

### B7. Kötü çeviri nerede bozuyor: Qwen3-VL-2B (K2)
**Ne:** çevirmen nesne ismini değiştirince ne oluyor. **Kaynak:** `data/real/libero_goal_tr2en.json`, n = 10.

| Eğitim cümlesi | Qwen çevirisi | X-VLA | π0.5 |
|---|---|---|---|
| put the bowl on the stove | place the **case** on top of the **oven** | ·· | ·· |
| put the bowl on top of the cabinet | place the **case** on the top of the cupboard | ·· | ✓· |
| put the cream cheese in the bowl | spread cream cheese inside the **bread** | ✓✓ | ·✓ |
| put the bowl on the plate | place the **case** on the top of the **table** | ·· | ·· |
| put the wine bottle on the rack | put the wine bottle on the shelf | ✓✓ | ✓✓ |

Okuma: isim değişince (bowl → case, stove → oven, plate → table) en iyi model de 0/2. Rephrase'in "plate → dish" bulgusuyla (A3) aynı desen.

### B8. Çevirmen: metin kalitesi ↔ robot başarısı
**Ne:** iyi çeviri metni robotta da iyi mi? **Kaynak:** robot: B2 birleşik (4 model × 2 suite = 80 bölüm/çevirmen); metin: `results/real/translation/summary.csv` (40 cümle). Rapor §7.

| Çevirmen | Robot başarısı | chrF | Terim doğruluğu | Birebir cümle |
|---|---|---|---|---|
| NLLB-200 1.3B | **71** | 72 | 79,8 | %10 |
| Google | 66 | 73 | 79,8 | %5 |
| TranslateGemma + sözlük | 60 | **78,9** | **99,0** | %12,5 |
| TranslateGemma | 52 | 62,2 | 72,7 | %5 |
| Qwen3-VL-2B | 36 | 56 | 39,4 | %2,5 |

Okuma: Qwen ve düz TranslateGemma kesin en zayıf; ilk üçü n = 80 ile ayrılamıyor. En iyi metin (sözlük) robotta en iyi değil: "on top of the plate" gibi kalıplar modeli kaydırıyor.

### B9. İngilizce yeniden ifade (dış) ↔ bizim çeviri kolu
**Ne:** İngilizcede az ezberleyen model çeviride de sağlam mı? **Kaynak:** A1/A2 + B3; rapor §3.

| Model | LIBERO-Para (Goal) | Para düşüşü | Bizim K2 ort. Goal (K0 %'si) | Spatial (K0 %'si) | K1 Goal |
|---|---|---|---|---|---|
| π0.5 | 71,4 | −26,2 | 76 (%84) | 90 (%90) | 0 |
| X-VLA | 62,1 | −35,7 | 72 (%72) | 74 (%74) | 0 |
| VLA-Adapter | 46,8 | −51,4 | 68 (%68) | 44 (%55) | 0 |
| SmolVLA | 4,5 | −67,5 | 32 (%40) | 2 (%2) | 0 |

Okuma: sıra aynı (π0.5 > X-VLA > VLA-Adapter > SmolVLA). Doğrudan Türkçede ilişki yok: hepsi 0.

Not (2026-12-07 denetimi): Para sütunu iki kaynaktan karışık. π0.5 ve X-VLA A1'den (2603.28301), VLA-Adapter ve SmolVLA A2'den (2608.02497). A1'de VLA-Adapter 46,3 (−51,9); A2'de π0.5 73,6. SmolVLA yalnız A2'de var. Sıra her iki kaynakla da aynı.

### B10. π0.5: Rephrase makalesi ↔ bizim sonuç
**Ne:** A3'teki çöküş neden bizde görünmüyor. **Kaynak:** A3 + B2/B3.

| π0.5, LIBERO, ince ayar içi görevler | Başarı |
|---|---|
| Rephrase: özgün cümle | 97 |
| Rephrase: doğal yeniden ifade | 93,6 |
| Rephrase: en kötü arama (426 çift içinden) | 47 |
| LIBERO-Para yeniden ifade | 71,4 |
| **Bizim: iyi çevirmenler** (Qwen hariç 4 çevirmen, goal + spatial) | **~88** |
| Bizim: isim değiştiren çevirmen (Qwen), Goal | 40 |

Okuma: doğal ifade ve iyi çeviri çoğunlukla çalışıyor; bozan şey nesne isminin değişmesi. Bizim 5 Goal görevinde en hassas görev ("turn on the stove") yok.

### B11. VLA-Adapter spatial adım sınırı
**Ne:** spatial K0'daki 2 başarısızlık 220 adım sınırından mı? **Kaynak:** `results/real/libero_s280/`, rapor §5.

| En çok adım | K0 spatial | Başarısız bölümler |
|---|---|---|
| 220 (repo varsayılanı) | 80 (8/10) | görev 4 bölüm 0, görev 9 bölüm 1 |
| 280 (LeRobot değeri) | 80 (8/10) | aynı ikisi |

Okuma: sınırın etkisi yok; n = 50'de K0 94.

### B12. Kurulum: bellek, süre, maliyet
**Kaynak:** rapor §4, Modal faturası.

| | X-VLA | VLA-Adapter | π0.5 |
|---|---|---|---|
| Nerede | yerel | yerel, ayrı venv | Modal (L4 / A10) |
| Tepe GPU belleği | 5,48 GiB | 3,32 GiB | ağırlık 6,96 GiB, 8 GB'a sığmaz |
| Süre | kol başına ~1,5 dk (10 bölüm) | kol başına ~1 dk | iş başına 141–292 s |
| Eylem parçası | 30 / 30 | 8 | 50 / 50 |
| Maliyet | 0 $ | 0 $ | 1,28 $ (smoke + 8 kol × 2 suite) |

### B13. Ek tablo: SmolVLA, LIBERO-Object ve LIBERO-Long (n = 10)
**Ne:** B2'nin aynı kolları, ana tabloya girmeyen iki suite. **Kaynak:** `results/real/libero_summary.csv` (`smolvla_libero_libero_{object,10}_*`). Yalnız SmolVLA koşuldu.

| Suite | K0 | K1 | K2 (Qwen) | nllb | tgemma | tgemma_gloss | google | K9 |
|---|---|---|---|---|---|---|---|---|
| Object | 100 (72–100) | 0 (0–28) | 30 (11–60) | 10 (2–40) | 0 (0–28) | 40 (17–69) | 10 (2–40) | 0 (0–28) |
| Long | 30 (11–60) | 0 (0–28) | 0 (0–28) | 0 (0–28) | 0 (0–28) | 0 (0–28) | 0 (0–28) | 0 (0–28) |

Okuma: Object'te K1 ve K9 0, çeviri kolları K0'ın çok altında: SmolVLA burada da cümleye bağlı. Long'da K0 bile %30, Türkçe kollar yorumlanamaz. Ana tablolara bu yüzden girmedi (`yapilacaklar.md` §0).

### B14. Eşleyici, çevrimdışı (robotsuz, 2026-12-12 → 17)
**Ne:** Türkçe (ve İngilizce) komutu suite'in kapalı eğitim cümlesi listesine eşleme doğruluğu ve reddetme. **Kaynak:** `results/real/matcher_offline/summary.csv` (ayrıntı `items/`, log'lar aynı klasörde), kod `scripts/real/matcher.py`. Yöntemler: `labse` = LaBSE, `e5` = multilingual-e5-large (M1, en yakın cümle, kosinüs eşiği altında ret); `qwen` = Qwen2.5-3B-Instruct listeden numara seçer (M2, 0 = hiçbiri). Eşikler: LaBSE 0,7255, e5 0,8319, Qwen 0,5.

Kümeler: `orig` = `data/real/<suite>_tr.json` kendi listesine; `para_tr` = Türkçe LIBERO-Para (4.092 ifade, TranslateGemma + sözlük, `data/real/libero_goal_para_tr.json`, `scripts/real/para_tr.py`); `para_tr_ascii` = aynısı ı→i, ş→s; `para_en` = İngilizce LIBERO-Para; `outside` = diğer 3 suite'in 30 görevi Goal listesine (ret beklenir); `langgap_*` = LangGap'in aynı sahnedeki yeni görevleri (`data/real/langgap_ext_tr.json`, `scripts/real/langgap_tr.py`; ret beklenir).

**Doğruluk, retsiz top-1 (%)**

| Küme | n | LaBSE | e5 | Qwen |
|---|---|---|---|---|
| orig Goal | 10 | **100** | 80 | 30 |
| orig Spatial | 10 | 70 | 40 | 20 |
| orig Object | 10 | 90 | 100 | 30 |
| orig Long | 10 | 100 | 100 | 60 |
| orig, 40 görev tek liste | 40 | **90** | 77,5 | 17,5 |
| para_en Goal | 4.092 | 87,9 | **91,8** | 45,6 |
| **para_tr Goal** | 4.092 | **83,1** | 76,7 | 26,0 |
| para_tr_ascii Goal | 4.092 | 59,7 | 46,0 | 22,4 |

**Reddetme (eşikle)**

| Küme | Beklenen | LaBSE ret | e5 ret | Qwen ret |
|---|---|---|---|---|
| outside (30) | ret | 93,3 | 93,3 | 40,0 |
| langgap_tr Goal (9) | ret | **0** | 11,1 | 33,3 |
| langgap_tr Spatial (28) | ret | 28,6 | 35,7 | 32,1 |
| para_tr Goal (4.092, geçerli) | kabul | 71,8 | 55,8 | 16,9 |
| para_tr Goal, kabul edilenlerde doğruluk | — | 94,0 | 86,5 | 31,2 |

Okuma: en iyi eşleyici LaBSE (Türkçe Para %83, kendi Goal cümlelerimiz %100). Yerel 3B LLM belirgin kötü. ASCII'ye katlanmış yazım ~25 puan düşürüyor → ön işlemde normalizasyon gerek. Tek kosinüs eşiği yetmiyor: başka suite'in görevini reddediyor ama aynı sahnedeki yeni görevleri (LangGap) neredeyse hiç reddetmiyor, üstelik geçerli ifadelerin %72'sini reddediyor (LaBSE). Eşik kalibrasyonu açık iş (konformal / VISA, `fikir_gorev_eslestirici.md` §9). Spatial en zor küme (LaBSE orig %70), Ek M (2610.19438) ile aynı yön.

### B15. Türkçe LIBERO-Para, kapalı çevrim (2026-12-17 → 18)
**Ne:** LIBERO-Goal'ün 10 görevi × görev başına 40 yeniden ifade; bölüm i = ifade i = başlangıç durumu i (tohum 1000+i), hücre başına n = 400. Örneklem türlere dengeli, tohum 0 (`scripts/real/para_sample.py`, `data/real/para/libero_goal_para_sample.json`). **Kaynak:** `results/real/libero_para/` (X-VLA görev başına `t<i>/`, VLA-Adapter tek klasör), log'lar `results/real/libero_para/log/`; kollar `scripts/real/para_arms.py`, koşucu `scripts/real/para_runs.sh`. Parantez içi Wilson %95.

Kollar: **PARA_EN** İngilizce ifade · **PARA_TR** Türkçesi, doğrudan · **PARA_TR2EN** Türkçe → İngilizce NLLB (B8'deki en iyi çevirmen) · **PARA_MATCH** LaBSE eşleyici, retsiz (en yakın eğitim cümlesi).

| Kol | VLA-Adapter | X-VLA |
|---|---|---|
| K0 (özgün cümle, aynı başlangıçlar) | 95,8 (93–97) | 99,5 (98–100) |
| PARA_EN | 51,5 (47–56) | 61,8 (57–66) |
| PARA_TR | **2,3** (1–4) | **6,0** (4–9) |
| PARA_TR2EN | 51,5 (47–56) | 57,5 (51–64), **yalnız görev 0–5, n = 240** (aynı görevlerde PARA_EN 62,1) |
| **PARA_MATCH** | **81,3 (77–85)** | koşulmadı |

**Görev bazında (%, görev başına n = 40)**

| Görev | VA K0 | VA EN | VA TR | VA TR2EN | VA MATCH | eşleme doğr. | X K0 | X EN | X TR | X TR2EN |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 orta çekmeceyi aç | 95 | 57,5 | 0 | 30 | 92,5 | 98 | 100 | 77,5 | 0 | 50 |
| 1 kase → ocak | 100 | 55 | 0 | 80 | 82,5 | 75 | 100 | 47,5 | 0 | 62,5 |
| 2 şarap → dolap üstü | 87,5 | 47,5 | 0 | 67,5 | 62,5 | 100 | 100 | 70 | 2,5 | 70 |
| 3 üst çekmece + kase | 85 | 27,5 | 0 | 17,5 | 67,5 | 78 | 100 | 60 | 0 | 47,5 |
| 4 kase → dolap üstü | 100 | 75 | 0 | 65 | 82,5 | 82 | 97,5 | 85 | 2,5 | 82,5 |
| 5 tabağı ocağın önüne it | 100 | 92,5 | 2,5 | 95 | 100 | 82 | 100 | 32,5 | 0 | 32,5 |
| 6 krem peynir → kase | 92,5 | 45 | 0 | 52,5 | 82,5 | 90 | 100 | 60 | 0 | yarım |
| 7 ocağı aç | 100 | 17,5 | 0 | 10 | 90 | 75 | 100 | 62,5 | 37,5 | — |
| 8 kase → tabak | 100 | 47,5 | 20 | 72,5 | 77,5 | 70 | 100 | 70 | 2,5 | — |
| 9 şarap → raf | 97,5 | 50 | 0 | 25 | 75 | 90 | 97,5 | 52,5 | 15 | — |

(VA = VLA-Adapter, X = X-VLA; "eşleme doğr." = LaBSE'nin bu örneklemde doğru cümleyi seçme oranı, `data/real/para/libero_goal_para_match.json`. Görev sırası `data/real/libero_goal_tr.json` anahtar sırası = LIBERO görev kimliği.)

Okuma:
- Kurulum literatürle tutarlı: PARA_EN X-VLA 61,8 (A1: 62,1), VLA-Adapter 51,5 (A1: 46,3, A2: 46,8).
- Türkçe ifade doğrudan verilince çöküyor (2–6). X-VLA'nın 6'sının çoğu görev 7 (37,5) ve 9'dan (15); nedeni incelenmedi, bu deneyde K9 yok.
- Çeviri İngilizce yeniden ifade kadar iyi, daha iyi değil (VLA-Adapter 51,5 = 51,5): Türkçe sorununu çözüyor, ezber sorununu çözmüyor.
- **Eşleyici en iyi kol:** VLA-Adapter 2,3 → 81,3, İngilizce ifadenin ~30 puan üstünde. Örneklemde eşleme doğruluğu %84 (336/400); **başarı ≈ eşleme doğruluğu × K0** tahmini tutuyor (0,84 × 95,8 = 80,4). Eşleyici çoğu görevde TR2EN'i geçiyor; görev 2'de (62,5 ↔ 67,5) eşleme %100 doğru olduğu halde altında kalıyor (fark n = 40'ta gürültü düzeyinde).
- Eksik: X-VLA PARA_TR2EN görev 6 yarıda, 7–9 koşulmadı (`bash scripts/real/para_runs.sh xvla PARA_TR2EN` kaldığı yerden sürer); X-VLA PARA_MATCH; π0.5; retli eşleyici kolu.
