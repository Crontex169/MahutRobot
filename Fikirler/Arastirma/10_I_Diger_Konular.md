# I. Listede olmayan ama ilgili konular

> 1–4. başlıklar araştırma aşamasının, 5. başlık ("MahutKol için anlamı") fikir yürütme aşamasının ürünüdür.
> Etiketler: `[Kaynak]` · `[Sonraki çalışma]` · `[Çıkarım]`.

## 1. Temel kaynaklar

### I.1 Eylem yürütme: gecikme, yumuşatma, RTC — halka: çıkarım döngüsü, `eval_policy.py`

**Real-Time Chunking (RTC)** — Black, Galliker, Levine, NeurIPS 2025, [arXiv:2506.07339](https://arxiv.org/abs/2506.07339) (Ö + arama). Asenkron chunking'de yeni eylemi "inpainting" gibi üretir; flow/diffusion VLA'lara yeniden eğitimsiz uygulanır. π0.5 ile 6 gerçek görev + 12 Kinetix simülasyon görevi. Gerçek robotta RTC +100/+200 ms enjekte gecikmede verim kaybı göstermiyor; senkron yürütme doğrusal bozuluyor; temporal ensembling varyantları yüksek salınım nedeniyle robotun koruyucu durdurmasını tetikliyor. Simülasyonda TE sıfır gecikmede bile zayıf (çok kipli görevlerde ortalama alma geçerli eylem vermeyebilir). LeRobot'a 0.4.2'de eklendi (PR #1698). `[Kaynak]`

Sıçrama/ufuk: SmolVLA Tablo 13 ve [#4614](https://github.com/huggingface/lerobot/issues/4614). `[Kaynak + hakemsiz]`

### I.2 Başarısızlık algılama ve belirsizlik — halka: değerlendirme, toparlanma

**FAIL-Detect** — Xu ve ark., 2025, [arXiv:2503.08558](https://arxiv.org/abs/2503.08558) (Ö). Başarısızlık verisi olmadan akış tabanlı skor ve konformal eşik. `[Kaynak]`

**Hide-and-Seek** — Park ve ark., 2026, [arXiv:2605.30834](https://arxiv.org/abs/2605.30834) (Ö). OpenVLA, π0, π0.5; zaman etiketleri olmadan arıza sinyali. `[Kaynak]`

**GUARD** — Hegde, Katta, 2026, [arXiv:2608.04510](https://arxiv.org/abs/2608.04510) (Ö). Diffusion VLA'larda KV-önbellek ablasyonu; hafif sınıflandırıcı, konformal eşik. `[Kaynak]`

**Shifting Uncertainty to Critical Moments** — Tang ve ark., 2026, [arXiv:2603.18342](https://arxiv.org/abs/2603.18342) (Ö). Ortalama almak kısa belirsizlik zirvelerini seyreltir; pencere tabanlı. `[Kaynak]`

**Evaluating Uncertainty and Quality of VLA Robots** — Valle ve ark., 2025, [arXiv:2507.17049](https://arxiv.org/abs/2507.17049) (Ö). Sekiz belirsizlik metriği; çoğu çalışma zamanı için hafif. `[Kaynak]`

**Early Warning Signals for OpenVLA Failure** — Mahato, Ren, 2026, [arXiv:2606.29699](https://arxiv.org/abs/2606.29699) (Ö + TM başlıkları). OpenVLA, LIBERO-10. Doğrusal prob AUROC 0,972 / AUPRC 0,352; eylem uyuşmazlığı AUROC 0,496. Sınır: fit ve değerlendirme aynı görev/reset/seed; yazarlar "geriye dönük ayrılabilirlik, bağımsız tahmin değil" diyor; temiz bölüm başına ortalama 3,32 yanlış uyarı başlangıcı. `[Kaynak]`

### I.3 Görsel işaret ile komut iletimi — halka: dil → görev bağlaması

**Point-VLA** — Yu ve ark., 2025, [arXiv:2512.18933](https://arxiv.org/abs/2512.18933) (Ö + arama). İlk kareye kutu çizme; metin + kutu; altı referans-duyarlı görevde ort. %92,5 (metin-only'den yüksek). `[Kaynak]`

**VP-VLA** — Wang ve ark., 2026, [arXiv:2603.22003](https://arxiv.org/abs/2603.22003) (Ö). İkili sistem: planlayıcı → görsel işaret → kontrolcü; +%5 / +%8,3. `[Kaynak]`

**LIBERO-VIFO** — Qian ve ark., 2026, [arXiv:2608.17600](https://arxiv.org/abs/2608.17600) (Ö). Yetkili/yetkisiz görsel işaret izleme ve güvenlik. `[Kaynak]`

### I.4 Dil token genişliği — halka: SmolVLA ön işleme

Bkz. H: ONNX ablasyonunda 16 token Spatial %41, 24 token %75, 32 token %71 ([arXiv:2609.14146](https://arxiv.org/abs/2609.14146)). `[Kaynak]`

### I.5 Güvenlik katmanı — halka: eylem → kontrolcü

**VLSA/AEGIS** — Hu ve ark., 2025, [arXiv:2512.11891](https://arxiv.org/abs/2512.11891) (Ö). CBF tabanlı QP, VLA çıkışı ile yürütme arasında. `[Kaynak]` Eklem limiti/düşük maliyet kol özel yayını **bulamadım**. `[Çıkarım]`

### I.6 Gripper durum belirsizliği ve kritik faz — halka: gözlem, başarısızlık

**Disambiguate Gripper State** — [arXiv:2503.23835](https://arxiv.org/abs/2503.23835) (arama özeti). Kapalı gripper başarılı kavrama anlamına gelmeyebilir; demolardaki korelasyon pertürbasyonla kırılır. `[Kaynak, Ö]` Gripper olay ağırlıklı kayıp için doğrudan kanıt **bulamadım**. `[Çıkarım]`

### I.7 Dil dilüsyonu — halka: veri karışımı

LangGap: 6→45 görev %28→%4 (bkz. B). `[Kaynak]`

### I.8 Üçüncü kamera boşluğu — halka: `empty_cameras: 1`, `rename_map`

SmolVLA'da eksik kameraları boş doldurma: `lerobot/smolvla_base` 3 kamera. Etkisini ölçen makale **bulamadım**. `[Çıkarım]` Yanlış rename_map'in değerlendirmeyi bozduğu: [#4548](https://github.com/huggingface/lerobot/issues/4548). `[Sonraki çalışma, hakemsiz]`

## 2. Eksikler ve kötü olduğu yerler

- Sıralı senkron çıkarımda chunk sınırında duraksama/sıçrama; naif ortalama geçerli eylem garantilemez (RTC). `[Kaynak]`
- Başarısızlık tespiti yayınları çoğunlukla büyük VLA ve Ön Baskı; SmolVLA üzerinde az. `[Çıkarım]`
- Görsel işaret yöntemleri ek algı/kutulama ister; ses komutu ile doğrudan birleştiren iş bulamadım. `[Çıkarım]`
- Kapalı gripper belirsizliği (bkz. I.6).

## 3. Çözüm girişimleri

| Konu | Yaklaşım | Durum |
|---|---|---|
| Gecikme | RTC (LeRobot'ta var) | 0.4.2+ mevcut; SmolVLA'da etkisi LeRobot üzerinden sınırlı ölçülmüş |
| Arıza tespiti | Akış skoru, probe, KV ablasyon | Gerçek zamanlı; eşik kalibrasyonu gerekli |
| Görsel işaret | Point-VLA, VP-VLA | Metin + kutu; ek annotasyon |
| Güvenlik | CBF SC katmanı | Çarpışma odaklı |

## 4. GitHub taraması

Ayrı repo incelemesi yapılmadı (GitHub API sınırı ve görev önceliği). RTC LeRobot içinde, PR [#1698](https://github.com/huggingface/lerobot/pull/1698). 

**Yüzeysel kaldı:** Bu bölüm özet düzeyinde tarama; kaynakların büyük kısmı yalnızca arXiv özeti ile okundu.

## 5. MahutKol için anlamı

> İkinci aşama. **Bu başlıkta kanıt ince.** Kaynakların çoğu yalnızca özet düzeyinde ve büyük VLA'lar üzerinde. Hiçbiri ilk tur iş olarak önerilmedi.

| Konu | Bize etkisi | Karar |
|---|---|---|
| I.1 RTC, temporal ensembling | Simülasyonda gecikme yok; RTC sonucu değiştirmez. ACT'de temporal ensembling bir yapılandırma ayarı (`n_action_steps=1` zorunlu `[Doğrulandı: v0.4.4]`), F1'de bedava denenir. | RTC: gerçek kola kadar ertele. TE: F1 |
| I.2 Başarısızlık algılama | Bu işlerin çoğu büyük VLA'lar için; 2606.29699 kendi uyarısıyla geriye dönük ayrılabilirlik. Önce başarılı politika gerekir. | Ertele |
| I.3 Görsel işaret | Dil→görev bağlamasının en doğrudan alternatifi; ayrıştırıcı nesneyi ve hedefi zaten biliyor. | F5 |
| I.4 Dil genişliği | Bizde geçerli değil (bkz. H §5). | Kapat |
| I.5 Güvenlik katmanı | Sim için gereksiz. Gerçek kolda ilk ihtiyaç CBF değil, eklem limiti kırpma ve hız sınırı; donanımla gelir. | Ertele |
| I.6 Tutucu durum belirsizliği | Simde `is_grasped` ile kapalı parmak ayrımı ölçülebilir. Düzeltme için kanıt yok. | F2'de izle |
| I.7 Dilüsyon | Teleop karışımında geçerli olabilir (bkz. E §5). | F13 |
| I.8 Üçüncü kamera boşluğu | `empty_cameras: 1` kullanılmayan bir görsel girdi; etkisi ölçülmedi. Hedef görüntüsü taşımak için değerlendirildi. | F5 |

**Sistem düzeyinde bir not.** Başarısız bölümü sıfırlayıp yeniden deneyen bir döngü simülasyonda başarıyı yapay yükseltir; değerlendirmeye eklenmemeli. Demoda kullanılacaksa ayrı raporlanmalı. `[Çıkarım]`
