# Faz 0: Kapalı çevrim değerlendirme teşhisi

Dal: `feat/eval-teshis`. Ham çıktılar ve başarısız bölüm videoları: `Fikirler/Raporlar/ev/` (`*.json`, `videos/`).
Veri: ezber 10 bölümü = `~/vla_data/mahut_smoke_v1` bölüm 0-9 (scripted, 155 adım). Yeni sahne = aynı komutlar, seed + 5000.
Değerlendirme: 10 bölüm/hücre, max 600 adım. GA = Wilson %95.

## Sonuç tablosu (eğitim sahnesi replay, 10 bölüm)

| Politika | n_action_steps | Ensembling | Başarı (GA95) | yaklaştı | kavradı | kaldırdı | taşıdı | bıraktı |
|---|---|---|---|---|---|---|---|---|
| scripted (kontrol) | – | – | **10/10** (%72-100) | 10 | 10 | 10 | 10 | 10 |
| ACT | 50 | – | 0/10 (%0-28) | 8 | 9 | 7 | 6 | 0 |
| ACT | 25 | – | 0/10 | 9 | 10 | 9 | 8 | 0 |
| ACT | 10 | – | 0/10 | 2 | 3 | 2 | 2 | 0 |
| ACT | 5 | – | 0/10 | 0 | 0 | 0 | 0 | 0 |
| ACT | 1 | katsayı 0,01 | 0/10 | 9 | 10 | 9 | 9 | 0 |
| SmolVLA | 50 | – | 2/10 (%6-51) | 4 | 3 | 3 | 3 | 2 |
| SmolVLA | 25 | – | 2/10 | 6 | 3 | 3 | 3 | 2 |
| **SmolVLA** | **10** | – | **3/10 (%11-60)** | 8 | 7 | 6 | 6 | 3 |
| SmolVLA | 5 | – | 2/10 | 5 | 4 | 3 | 3 | 2 |

Hata nedenleri (ACT n50): placement_miss 6, grasp_failed 3, dropped 1. ACT te0.01: placement_miss 6, not_released 3, grasp_failed 1. SmolVLA n10: grasp_failed 4, placement_miss 3.

## Yeni sahne (aynı komutlar, seed+5000, en iyi ayar)

| Politika | Başarı | yaklaştı/kavradı/kaldırdı |
|---|---|---|
| scripted (tavan) | 8/10 (2 plan hatası) | 8/8/8 |
| SmolVLA n10 | 0/10 (%0-28) | 3/2/0 |
| ACT te0.01 | 0/10 | 3/1/0 |

Ezber (3/10, 0/10) ile genelleme (0/10) arasındaki fark küçük örneklemde anlamlı değil, ama yön tutarlı: yeni sahnede kavrama bile başlamıyor (10 bölümlük ezber verisi için beklenen).

## K1a sonucu
* En iyi ayar 3/10 (SmolVLA n10): **3-6 bandı → ezber koşusu uzatılmalı** (öneri, başlatmadım). ACT 0/10 (< 3) ama aşağıdaki nedenle bunu hat hatası saymıyorum.
* **Hat hatası aradım, bulmadım:** açık çevrim MAE (horizon 50) ACT 0,029 / SmolVLA 0,021, ortalama-eylem tabanının %14 / %10'u. Kapalı çevrimde ACT n50/n25/te0.01 yaklaşıyor, kavrıyor, kaldırıyor ve hedefe taşıyor (ör. te0.01'de 7/10 bölüm hedefe xy < 2,5 cm'de bitti). Yani eylem-gözlem hizası, state/eylem boyutu, kamera eşlemesi ve normalizasyon çalışıyor. Sahne yeniden kurulumu da doğrulandı (aşağıda).
* **Asıl neden (ACT): bırakma fazı öğrenilmemiş.** Taşıma sonrası parmaklar 0,04'te kalıyor, hiç açılmıyor ("bıraktı" 0/10). Demolarda açılma yalnızca son ~10-15 karede (0,042→0,032→0,016), çünkü scripted/teleop bölümler başarı anında kesiliyor, bırakma eğitimde çok az kare. Açık çevrimde bile eğitim karelerinde ACT son 14 karede parmağı 0,036-0,04 tahmin ediyor (gerçek 0,016-0,021). Ortalama MAE bunu gizliyor.
* n_action_steps küçüldükçe ACT bozuluyor (n10: 2/10 yaklaşma, n5: 0/10; ensembling'siz sık yeniden planlama titreşim/duraksama yapıyor); n50 ve n25 ya da ensembling iyi. SmolVLA ise n10'da en iyi.

## Bulunan hatalar / değişenler
1. `eval_policy.py` state'i `qpos[:, :7]` ile sabit kesiyordu (yeni kolda kırılırdı). Artık tam `qpos` verilir. (SmolVLA `config.json` state boyutunu 6 yazıyor, normalizer istatistikleri 7: lerobot/eğitim kaynaklı tuhaflık, eğitimi etkilememiş görünüyor; ilk denememde config'ten boyut okuyunca bu yüzden çöktü.)
2. Eylem min/max istatistiği 7'ye sabitti, ilk çağrıdan öğreniliyor.
3. Hat hatası bulunmadı (yukarıda).

## Yöntem notları
* Sidecar'da `object_poses` YOK; sahne `seed` + komut ile yeniden kuruluyor. Doğrulama: yeniden kurulan sahnenin front/wrist görüntüsü veri kümesi 0. karesiyle karşılaştırıldı: ortalama |fark| 4,1/3,4 (video sıkıştırma artığı), seed+1 kontrolünde 6,7/9,3-11,7. Yani aynı sahne (piksel düzeyinde birebir kanıtlanamadı). `object_poses` varsa kullanılıyor.
* Yeni bayraklar: `--n-action-steps`, `--temporal-ensemble-coeff`, `--replay-sidecar/--replay-episodes/--replay-seed-offset`, `--save-video failures|all|none`, Wilson GA, faz metrikleri. `classify_failure` `src/mahut_kol/eval_metrics.py`'a taşındı (scripted üretici de oradan içe aktarıyor). `open_loop_check.py --horizon` varsayılan 50.
* Faz tanımları: yaklaştı = TCP-nesne < 5 cm; kavradı = is_grasped; kaldırdı = kavranmış ve z > 4 cm; taşıdı = kavranmış, kaldırılmış ve hedefe xy < 5 cm; bıraktı = taşıdı + yerleşti + parmak açık. Hata sınıfı için "kaldırdı/taşıdı" scripted probe'ların karşılığı olarak kullanıldı.
* Kol modeli değişecek: kodda eklem sayısı/parmak ölçeği sabit yok (state tam qpos, eylem boyutu çalışma anında). Doğrulanmadı: yeni kolla çalıştırma.

## Önerilen sonraki adım
1. **Veri: bölümlerin sonuna başarı sonrası ~15-20 kare "parmak açık, kol durağan" ekle** (kesmeden kaydet) ya da bırakma karelerini ağırlıklandır. Yeni kolun verisini zaten baştan toplayacağız, bunu kayıt hattına şimdi koymak en ucuz yol.
2. Ezber koşusunu uzat (ACT/SmolVLA, 3000 adımdan fazla) ve bırakma düzeldi mi diye `released` metriğine bak.
3. Yürütme ayarı: ACT için n_action_steps 25-50 veya ensembling 0,01; SmolVLA için 10.

## Doğrulayamadıklarım
* 10 bölüm/hücre: GA geniş (örn. 3/10 → %11-60); ayarlar arası fark (2/10 vs 3/10) anlamsız.
* Sahne birebirliği yalnızca görüntü farkıyla kanıtlandı, poz karşılaştırması yapılamadı (sidecar'da yok).
* Bırakma öğrenilmemişliği iki bölüm üzerinde açık çevrim + bir kapalı çevrim izlemeyle gösterildi, veri-kesme hipotezi (neden) deneyle sınanmadı.
* Videolar `Fikirler/Raporlar/ev/videos/` altında, izlenmedi.
* Scripted oracle yeni seed'lerde 8/10: 2 bölümde plan hatası (nedeni incelenmedi).
