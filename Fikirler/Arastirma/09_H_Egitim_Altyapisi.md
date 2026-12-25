# H. Eğitim altyapısı ve araçlar (kısa)

> 1–4. başlıklar araştırma aşamasının, 5. başlık ("MahutKol için anlamı") fikir yürütme aşamasının ürünüdür.
> Etiketler: `[Kaynak]` · `[Sonraki çalışma]` · `[Çıkarım]`.

## 1. Temel kaynaklar

**LeRobot sürüm notları** — [GitHub Releases](https://github.com/huggingface/lerobot/releases) (API ile okundu). `[Kaynak]`

| Sürüm | Tarih | Bizi ilgilendiren |
|---|---|---|
| 0.4.2 | 2025-11-27 | RTC (Real Time Chunking) Pi0, SmolVLA, Pi0.5 için eklendi |
| 0.4.4 | 2026-02-27 | SmolVLA torch.compile desteği; `device_map` kaldırıldı |
| 0.5.0 | 2026-03-09 | Python ≥3.12 zorunlu; transformers v5 |
| 0.5.1 | 2026-04-07 | SmolVLA eylem dolgu anahtarı düzeltmesi |
| 0.6.0 | 2026-07-06 | **fix(smolvla): padded action için loss normalizasyonu (#3434)**; image_transforms temizliği |
| 0.6.1 | 2026-08-03 | **fix(smolvla): train_expert_only=False iken doğru VLM katmanlarını dondurma (#4019)**; 8 yeni görüntü artırması; `lerobot.types` yeniden adlandırma |
| 0.7.0 | 2026-11-05 | transformers 5.22; **fix(smolvla): uint8 görüntüleri yeniden boyutlandırmadan önce normalize (#4292)**; 7 görüntü dönüşümü uint8'de önceden no-op |
| 0.7.1 | 2026-11-09 civarı | Repoda sürüm atlaması |

**Veri formatı**: v0.4.0 LeRobotDataset v3.0 ile geldi. 0.4.4 ve 0.5.x'in aynı v3.0 biçimi yazdığı üçüncü taraf bir blogda bildirilmiş, doğrulanmadı.

**SmolVLA çıkarım çalışmaları:**
- *When Faster VLA Deployment Changes Closed-Loop Behavior* — Islam, 2026, [arXiv:2609.14146](https://arxiv.org/abs/2609.14146) (Ö + kısım). `smolvla_libero`, RTX 2060 6 GB, LeRobot 0.6.1. PyTorch+AMP Spatial %70 / Object %88, p99 1181 ms. ONNX (istenen FP16/INT8) p99 601 / 532 ms ama **Spatial %41 / %40**, Object %89. Statik **dil genişliği** ablasyonu 16/24/32 token: Spatial 41/75/71. Grafik denetiminde iki ONNX çıktısının aynı olduğu notu var. `[Kaynak]`
- *vla.cpp* — Nguyen ve ark., 2026, [arXiv:2606.08094](https://arxiv.org/abs/2606.08094) (kısım). RTX 5070'te SmolVLA medyan 74,11 ms (PyTorch eager 175,99; graph capture 76,26). `[Kaynak]`
- [lerobot#4633](https://github.com/huggingface/lerobot/issues/4633): `DynamicCache` kırpma ile compile engelleniyor; PR #4634 sonrası `sample_actions` 193,98 → 39,78 ms (kullanıcı ölçümü, compile etkisi). `[Sonraki çalışma, hakemsiz]`

**`lerobot/smolvla_base` yapılandırması** ([config](https://huggingface.co/lerobot/smolvla_base/raw/main/config.json)): `chunk_size 50`, `n_action_steps 50`, `num_steps 10`, `tokenizer_max_length 48`, `freeze_vision_encoder true`, `train_expert_only true`, `load_vlm_weights true`, `optimizer_lr 1e-4`, görüntü 3×256×256 ×3 kamera, state/action 6 boyut (max 32 pad). `[Kaynak]` Temel yapılandırmada VLM eğitilmiyor. `[Kaynak]`

**Modal üzerinde LeRobot eğitim deneyimi:** Yayınlanmış/karşılaştırılabilir kaynak **bulamadım** (bkz. Arama Günlüğü). Proje kendi ölçümleri `YAPILANLAR.md` §16.

## 2. Eksikler ve kötü olduğu yerler

- 0.4.4 sürümü sonraki SmolVLA kritik düzeltmelerini içermiyor (loss, dondurma, normalizasyon). `[Kaynak]` Bu düzeltmelerin **fiili etkisi** (0.4.4'te ölçülen eğitim üzerinde) ölçülmemiş. `[Çıkarım]`
- Yükseltme: Python ≥3.12, transformers 5.x; yerel/Modal imajlar 3.10 + 4.57.6. `[Kaynak + proje]`
- Çıkarım optimizasyonu kapalı çevrimi bozabilir (ONNX Spatial %70→%41). `[Sonraki çalışma]`
- Sabit dil genişliğinin Spatial'i etkilediği bulgusu (16→24 token kritik) tek çalışmada, tek modelde. `[Sonraki çalışma]`
- Görüntü artırma varsayılanı: uint8 no-op sorunu 0.7.0 öncesi sürümlerde. `[Kaynak]`

## 3. Çözüm girişimleri

| Sorun | Çalışma | Sonuç | Açık |
|---|---|---|---|
| Gecikme | torch.compile, vla.cpp, RTC | 2–5 kat | Kapalı çevrim korunmalı |
| Sürüm borcu | Sürüm yükseltme | Düzeltmeler | Python/transformers kırılması |
| Değerlendirme eşliği | Paired runs | Ayar hatalarını yakalar | Standart yok |

## 4. GitHub taraması

- [huggingface/lerobot](https://github.com/huggingface/lerobot): bkz. A §4. İlgili issue'lar: #1369, #2354, #3433, #4548, #4614, #4633, #2282 (0.3.4'te GPU kullanım düşüşü), #1488 (SmolVLA veri yükleme yavaşlığı), #2680 (birleşik veri setlerinde çerçeve indeksi).
- `[Sonraki çalışma, hakemsiz]` Issue başlıkları ve seçilmiş gövdeler okundu; tümü okunmadı.

**Yüzeysel kaldı:** Görev tanımı gereği kısa; Modal özelinde kaynak yok.

## 5. MahutKol için anlamı

> İkinci aşama. Kaynaklar v0.4.4 etiketindeki kod ve ilgili PR'lar üzerinden kontrol edildi. Kod okundu, çalıştırılmadı.

**Sonuç: 0.4.4'te kalın; yükseltme bugün kârlı değil.** Sürüm notlarındaki düzeltmeleri bizim yolumuzla karşılaştırdım:

| Düzeltme | Bizim yolumuzda etkisi | Kanıt |
|---|---|---|
| Eylem dolgusu anahtarı | **Geçerli, etkisi küçük olmalı.** v0.4.4 `batch.get("actions_id_pad")` okuyor, ACT ise `action_is_pad` kullanıyor. SmolVLA'da dolgu maskesi uygulanmıyor gibi görünüyor; son kareler "son eylemi tut" olarak öğretiliyor. Bölümlerimiz `hold` ile bittiği için davranış makul. | v0.4.4 kaynağı `[Doğrulandı]` |
| #3434 kayıp normalizasyonu | Yalnızca kayıp ölçeği. #3916'daki yorum "dolgular sıfırlanıyordu" diyor; v0.4.4 kodu bununla uyuşmuyor. Her durumda sürümler arası **kayıp değerleri karşılaştırılamaz**. | #3916 `[Doğrulandı]`, kod |
| #4019 VLM dondurma | Yalnızca `train_expert_only=False` için. Bizde `true`. Omurgayı açan bir deney yapılırsa önem kazanır. | PR açıklaması `[Doğrulandı]` |
| #4292 uint8 normalize | ROCm üzerinde elle kurulan uint8 batch hatası. `eval_policy.py` float [0,1] veriyor. | Arama özeti |
| 7 dönüşüm no-op | Bizde görsel artırma kapalı. | Sürüm notu |

Yükseltmenin bedeli: Python ≥3.12, transformers 5.x, Modal imajı ve devir hattındaki sürüm eşleşmesi. Karşılığında bugün için ölçülebilir kazanç yok. Yükseltme ancak belirli bir özellik gerekirse gündeme gelmeli. `[Çıkarım]`

**Gecikme optimizasyonu şimdi gereksiz.** Simülasyon senkron olduğundan torch.compile, ONNX ve RTC değerlendirme sonucunu iyileştirmez. 2609.14146'daki ONNX sonucu tersine risk gösteriyor (Spatial %70→%41). Gerçek kolda 370 ms sıçrama önem kazanır; `n_action_steps` düşürülünce sıklığı da artar.

**Eğitim darboğazı model tarafında.** ACT aynı veriyi aynı batch ile 9,5 adım/sn işliyor, SmolVLA 1,9. Yani veri yükleme SmolVLA'yı sınırlamıyor (`YAPILANLAR.md` §16 üzerinden çıkarım). Batch büyütmenin maliyeti nasıl değiştirdiği ölçülmemiş (→ F8).

**Dil genişliği bulgusu bizi etkilemiyor.** `tokenizer_max_length=48`; 16-token sorunu statik ONNX ihracına özgü. Şablonlarımızın gerçek token sayısı F2'de küçük bir kontrol.

**Bir uyarı.** #5082, ~100 bölümlük SmolVLA ince ayarında eylem genliğinin neredeyse sabite çöktüğünü bildiriyor; yorumlarda istatistik değişimi ve öğrenme hızı tartışılıyor, kesin neden yok `[Doğrulandı; hakemsiz]`. Bizde de eylem aralığı izlenmeli; `policy_stats` bunu zaten yazıyor.
