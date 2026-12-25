# A. Robot politikaları ve VLA modelleri

> 1–4. başlıklar araştırma aşamasının, 5. başlık ("MahutKol için anlamı") fikir yürütme aşamasının ürünüdür.
> Etiketler: `[Kaynak]` · `[Sonraki çalışma]` · `[Çıkarım]`. Erişim: **TM** tam metin, **Ö** yalnızca özet. Hakemsiz topluluk ölçümleri işaretlidir.

## 1. Temel kaynaklar

> Modelleri yan yana gösteren özet tablo: [11_VLA_Karsilastirma.md](11_VLA_Karsilastirma.md).

### 1.1 Kullanılanlar

**ACT / ALOHA** — Zhao, Kumar, Levine, Finn, RSS 2023, [arXiv:2304.13705](https://arxiv.org/abs/2304.13705) (TM ar5iv üzerinden kısmen, özet)
- CVAE + Transformer, eylem dizisi (chunk) üretir; temporal ensembling. Düşük maliyetli çift kolla 6 ince görev gerçek dünyada. Chunking'i bileşik hatayı ve non-Markov demoları azaltmak için öneriyor. `[Kaynak]`
- Sınır: tek görevli eğitim; dil almaz; insan verisi. `[Kaynak]`

**Action chunking neden işe yarıyor?** — Lazzati ve ark., 2026, [arXiv:2608.02547](https://arxiv.org/abs/2608.02547) (Ö)
- Zamansal tutarlılık, ufuk azaltma ve temsil öğrenme açıklamalarının yetmediğini; yararın büyük kısmının non-Markov ifade gücü ve azalan bileşik hatadan geldiğini; bunların çoğunun gecikmeli politikalarla yakalanabildiğini; ek olarak "örtük topluluk" etkisini gösteriyor. `[Sonraki çalışma]`

**SmolVLA** — Shukor ve ark., 2025, [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) (TM)
- SmolVLM-2 (SigLIP + SmolLM2) + flow matching eylem uzmanı; ~0,45B parametre. Ön eğitim: 23k bölümlük topluluk verisi, **yalnızca SO-100**. `[Kaynak]`
- Tasarım ablasyonları: VLM katmanı atlama, görsel token azaltma, çapraz+öz dikkat. `[Kaynak]`
- Simülasyon sonuçları (%, Tablo 2): LIBERO Ortalama SmolVLA 0,45B **87,3** (Spatial 90, Object 96, Goal 92, Long 71), π0 3,3B 86,0, OpenVLA 76,5, Octo 75,1, Diffusion Policy 72,4; Meta-World SmolVLA 57,3, π0 47,9. Değerlendirme **görev başına 10 deneme**. `[Kaynak]`
- Gerçek dünya SO-100 (Tablo 3, %): SmolVLA çoklu görev Pick-Place 75, Stacking 90, Sorting 70, ort. 78,3; π0 çoklu görev ort. 61,7; ACT görev başına ayrı eğitimle 70/50/25, ort. 48,3. SO-101 (Tablo 4): SmolVLA ID 90 / OOD 50; ACT 70 / 40. `[Kaynak]`
- Veri: SO100/101'de görev başına 50 demo. `[Kaynak]`
- Ön eğitim etkisi (Tablo 5, ort.): tek görev ön eğitimsiz 40; çoklu görev ön eğitimsiz 51,7; çoklu görev ön eğitimli 78,3. `[Kaynak]`
- Chunk ayarı (Tablo 12–13): chunk 10–50 iyi denge; 1 veya 10 adımda yeni gözlem örneklemek belirgin iyi. Issue #4614 Tablo 13'ten alıntılıyor: 50 eylem yürütme ort. %51,8; 10 için %82,8; 1 için %80,3. `[Kaynak + Sonraki çalışma]`
- Kendi yazdığı sınırlar (§5.1): tek robot türü (SO-100) ön eğitim; veri küçük (~23k, OpenVLA ~1M); omurga belge/OCR ağırlıklı; robotik + çok kipli ortak eğitim gerekebilir. `[Kaynak]`

**SmolVLM** — Marafioti ve ark., 2025, [arXiv:2504.05299](https://arxiv.org/abs/2504.05299) (Ö)
- En küçük 256M < 1 GB GPU; 2,2B en büyük. Görüntü tokenı azaltma odaklı. `[Kaynak]`

### 1.2 Alternatifler

**Diffusion Policy** — Chi ve ark., RSS 2023, [arXiv:2303.04137](https://arxiv.org/abs/2303.04137) (Ö). 12 görev, ortalama %46,9 iyileşme; çok kipli eylem iyi. Dil için tasarlanmamış, tek görev eğilimli. `[Kaynak]` SmolVLA tablosunda çoklu görev LIBERO %72,4, Meta-World %10,5. `[Sonraki çalışma]`

**Octo** — Team ve ark., RSS 2024, [arXiv:2405.12213](https://arxiv.org/abs/2405.12213) (Ö). 800k yörünge OXE; ~yeni sensör/eylem uzayına birkaç saatte ince ayar iddiası. `[Kaynak]`

**OpenVLA** — Kim ve ark., CoRL 2024, [arXiv:2406.09246](https://arxiv.org/abs/2406.09246) (Ö). 7B, 970k demo; 8 GB'a sığmaz. `[Kaynak]` Evo-1 tablosunda 15 GB+ ve 7–11 Hz. `[Sonraki çalışma]`

**π0 / π0.5** — Black ve ark. 2024, [arXiv:2410.24164](https://arxiv.org/abs/2410.24164); PI ve ark. 2025, [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) (Ö). Flow matching + PaliGemma; π0.5 ortak eğitim ve anlamsal alt görev. LIBERO'da π0.5 97,5 (LeRobot değerleri, 2602.24143 Tablo 1). `[Kaynak]`

**RDT-1B** — Liu ve ark., 2024, [arXiv:2410.07864](https://arxiv.org/abs/2410.07864) (Ö). 1,2B diffusion transformer, çift kol odaklı, birleşik eylem uzayı. `[Kaynak]`

**GR00T N1** — NVIDIA, 2025, [arXiv:2503.14734](https://arxiv.org/abs/2503.14734) (Ö). İnsansı odaklı çift sistem; karma veri. `[Kaynak]`

**RT-1 / RT-2** — Brohan ve ark., [arXiv:2212.06817](https://arxiv.org/abs/2212.06817), [arXiv:2307.15818](https://arxiv.org/abs/2307.15818) (Ö). VLA adlandırmasının kökeni; açık değil. `[Kaynak]`

### 1.3 Daha yeni hafif modeller

**VLA-Adapter** — Wang ve ark., 2025, [arXiv:2509.09372](https://arxiv.org/abs/2509.09372) (Ö). 0,5B omurga, robot ön eğitimi olmadan, Bridge Attention. LIBERO-Para'da LIBERO-Goal %98,2 fakat yeniden ifadede −51,9 puan. `[Kaynak + Sonraki çalışma]`

**Evo-1** — Lin ve ark., CVPR 2026, [arXiv:2511.04555](https://arxiv.org/abs/2511.04555) (TM). 0,77B (InternVL3-1B), robot ön eğitimi yok, 2,3 GB bellek, 16,4 Hz. LIBERO ort. %94,8 (π0 %94,2, SmolVLA %88,8); gerçek dünya %78 (SmolVLA %50, OpenVLA-OFT %55). Yazarların kendi karşılaştırması. `[Kaynak]`

**NanoVLA** — Chen ve ark., 2025, [arXiv:2510.25122](https://arxiv.org/abs/2510.25122) (Ö). Geç füzyon ve önbellek, yönlendirme. `[Kaynak]`

**MolmoAct** — [arXiv:2508.07917](https://arxiv.org/abs/2508.07917) (Ö), bkz. B.

### 1.4 Kinematik aktarım

**LAP** — Zha ve ark., 2026, [arXiv:2602.10556](https://arxiv.org/abs/2602.10556) (Ö + TM başlıkları). Düşük seviyeli eylemi doğal dille temsil ederek sıfır atış aktarım; yeni robotlarda ort. >%50, en iyi rakibin ~2 katı. Birleşik uç-efektör eylem uzayının tek başına yetmediğini vurguluyor. `[Kaynak]`

**Cloak** — Piseno, Tevet, Liu, 2026, [arXiv:2606.22836](https://arxiv.org/abs/2606.22836) (Ö). Bilek kamerasında uç-efektörü geometriyle maskeleme; yeni tutucu/kola sıfır atış aktarım; simde maske render. `[Kaynak]`

**Embodiment Equivariant VLA** — Chen ve ark., 2025, [arXiv:2509.14630](https://arxiv.org/abs/2509.14630) (Ö). Eylem uzayı tasarımının yeni yapılandırmalara genellemeyi sınırladığı savı. `[Kaynak]`

**X-DiffVLA** — Li ve ark., 2026, [arXiv:2605.25044](https://arxiv.org/abs/2605.25044) (Ö + TM başlıkları). Ortak taban + farklı uç-efektör için ortak diffusion eylem başı. `[Kaynak]`

**Per-Group Error, Not Total MSE** — Bofi ve ark., 2026, [arXiv:2606.00253](https://arxiv.org/abs/2606.00253) (TM). 11-DOF HSR'de SmolVLA (yalnızca eylem uzmanı) ve π0.5; en düşük toplam MSE veren kontrol noktası gerçek robotta en iyi değil. 60 gerçek deneme, Mann-Whitney p ≤ 0,010: π0.5 80k 4,0/4, sadece-uzman 3k 3,75/4, HSR-SmolVLA 3,5/4. Eklem grubu başına hata öneriyor. `[Kaynak]`

**LoRA ile 8 GB'ta ince ayar** — Omaisan, Mohamed, 2025, [arXiv:2512.11921](https://arxiv.org/abs/2512.11921) (TM). ~3,1B parametreli model (SigLIP-SO400M + Phi-2) **RTX 4060 8 GB**, LoRA + 4-bit, batch 1, birikim 8. SO101'de düğme basma: 20 bölüm %18; 200 bölüm %76 (donuk görüntü kodlayıcı %74). 200 bölümde hatanın %40'ı salınım. `[Kaynak]` Tek görevli, tek kol, hakem durumu bulunamadı. **Uyarı:** makale modele "SmolVLA" diyor; ancak tanımladığı mimari (Phi-2, 3,1B) SmolVLA'nın resmi tanımıyla (SmolVLM-2, ~0,45B; 2506.01844) uyuşmuyor. Sonuçlar SmolVLA için kanıt sayılmamalı. `[Çıkarım]`

## 2. Eksikler ve kötü olduğu yerler

### 2.1 Az veri
- SmolVLA 50 demo ile çok görevli ön eğitimsiz %51,7, ön eğitimli %78,3 (2506.01844). `[Kaynak]` 
- ACT çok görev için üretilmemiş: SmolVLA kıyasında görev başına ayrı eğitilmiş. Az demoda bağımsız bir karşılaştırma (Pipe1213 model kartları, LIBERO-Object; ACT %17,9, SmolVLA %78) yazarın kendi notuyla farkın ön eğitim, boyut, mimari ve dil girdisinden geldiğini söylüyor. Bu topluluk ölçümü, tam metne bakılmadı. `[Sonraki çalışma, hakemsiz, Ö]`

### 2.2 Çok görev ve dil
- Küçük modelde görev sayısı arttıkça sınır: Project-IRA HF kartı SO-101'de 4 görevde SmolVLA'nın zorlandığını, π0.5'in daha iyi olduğunu söylüyor (kart bildirimi). `[Sonraki çalışma, hakemsiz, arama özeti]`
- Talimat izleme için bkz. B.

### 2.3 Eylem yürütme ufku ve tekrar üretilebilirlik
- `n_action_steps=50` ile chunk'ın tamamı oynatıldığında başarı düşüyor: `smolvla_libero` eşleştirilmiş deneyde 10 adım → 50 adım: libero_object 42/50 → 32/50 (McNemar p=0,031), libero_spatial 115/150 → 80/150 (p=2e-7) ([lerobot#4614](https://github.com/huggingface/lerobot/issues/4614)). `[Sonraki çalışma, hakemsiz]` 
- SmolVLA makalesi Tablo 13 aynı yönde. `[Kaynak]`
- Tekrar üretim bağımlılıkları: mujoco ≥3.4'te LIBERO spatial task-5 başlangıç durumu oturmuyor (o görevde %80→%28, paket düzeyinde ~3,6 puan; [lerobot#2354 yorumu](https://github.com/huggingface/lerobot/issues/2354)). `[Sonraki çalışma, hakemsiz]`

### 2.4 "Loss düştü ama başarı 0" sınıfı
- [lerobot#2259](https://github.com/huggingface/lerobot/issues/2259): RLBench'te 500 demo, loss yakınsıyor, SmolVLA değerlendirmede %0; aynı kullanıcı OpenVLA'da ~%22. Kapalı ama yoruma göre net yanıt yok. `[Sonraki çalışma, hakemsiz]`
- Yanlış dil dağılımı da aynı belirtiyi veriyor: [lerobot#4548](https://github.com/huggingface/lerobot/issues/4548) (doğal dil 0/41, eğitim biçimi 4/9). `[Sonraki çalışma, hakemsiz]`
- Toplam MSE ile gerçek başarı ayrışıyor (2606.00253). `[Kaynak]`

### 2.5 Uygulama hataları ve mimari sapmalar
- Özgün ACT reposunda `[0]` indeksi nedeniyle fiilen yalnızca ilk çözücü katmanı kullanılıyor ([tonyzhaozh/act#52](https://github.com/tonyzhaozh/act/issues/52), #25, #10 ile); LeRobot yapılandırmasında bunun bilinçli korunduğu yorumlarda belirtiliyor. `[Sonraki çalışma, hakemsiz]`
- Maskelenmiş dolgu sonrası `.mean()` kaybı: ACT/Diffusion/MultiTaskDiT #3377 ile, SmolVLA ayrı olarak [lerobot#3433](https://github.com/huggingface/lerobot/issues/3433) ile düzeltilmiş (kapanış 2026-04-23). Dolgu oranı arttıkça etkin kayıp küçülüyor. `[Sonraki çalışma, hakemsiz]`

### 2.6 Çıkarım donanımı
- π0 ve OpenVLA 15 GB+ bellek, 7–11 Hz (Evo-1 ölçümü). `[Sonraki çalışma]`
- SmolVLA çıkarım gecikmesi: [lerobot#4633](https://github.com/huggingface/lerobot/issues/4633) 4,8 Hz sınırı bildiriyor, 10 adımlı Euler + DynamicCache; PR #4634 sonrası `sample_actions` 193,98 ms → 39,78 ms (torch.compile, kullanıcı ölçümü). `[Sonraki çalışma, hakemsiz]`

### 2.7 Farklı kinematiğe aktarım
- Sıfır atış aktarım büyük ölçüde başarısız; LAP'in iddiası bu nedenle yeni. `[Kaynak]`
- 5-DOF kol için doğrudan ince ayar düşüş ölçümü **bulamadım**; sorgular Arama Günlüğü'nde.
- SmolVLA ön eğitimi 6 boyutlu SO-100 üzerinde; `smolvla_base` konfigürasyonu 6 boyut state ve 3 kamera bekliyor. `[Kaynak: HF model yapılandırması ve lerobot belgeleri]`

## 3. Çözüm girişimleri

| Sorun | Çalışma | Sonuç | Açık |
|---|---|---|---|
| Az veride performans | Pretrain + ince ayar (SmolVLA, π0) | Ön eğitim 51,7→78,3 | Ön eğitim verisi tek embodiment |
| 8 GB'a sığma | LoRA + 4-bit (2512.11921) | 200 bölümde %76 | Tek görev; batch 1 |
| Hafif ama güçlü | Evo-1, VLA-Adapter, NanoVLA | Yazarlara göre SmolVLA üstü | Dil sağlamlığı zayıf (VLA-Adapter −51,9) |
| Kinematik aktarım | LAP, Cloak, Equivariant | Sıfır atış >%50, maskeleme | Özellikle düşük DOF, ince görev verisi yok |
| Aktarımda negatif etki | X-DiffVLA, ortak baş tasarımı | Uç efektör değişiminde iyileşme | Taban ortak varsayılıyor |
| Eylem yürütme | n_action_steps sweep, chunk ayarı | 10 ≈ 1 ≫ 50 (LIBERO'da) | Görev ve fps bağımlı |
| Değerlendirme | Eklem grubu başına hata (2606.00253) | Yanlış kontrol noktası seçimi önlenir | Tek robot |

## 4. GitHub taraması

Tarih: 2026-11-09.

| Repo | Ne yapıyor | Canlılık | Sonuç/kanıt | Bilinen sorunlar | Tekrar üretim |
|---|---|---|---|---|---|
| [huggingface/lerobot](https://github.com/huggingface/lerobot) | Politikalar, veri, sim, eğitim | Çok aktif; son commit 2026-11-09, sürüm 0.7.1'e yükseltildi; 921 açık issue+PR | LIBERO lider tablosu, HF kontrol noktaları | smolvla ile ilgili 249 issue; #1369, #2354 LIBERO tekrar sorunu; #4614 n_action_steps; #4548 değerlendirme; #4633 gecikme | Karışık: topluluk bazı sonuçları tutturmuş (`smolvla_libero` tartışmasında LIBERO-Spatial 79/100), bazıları tutturamamış |
| [tonyzhaozh/act](https://github.com/tonyzhaozh/act) | Özgün ACT | Son commit 2024-01-28 (bakımsız); 38 açık | Makale, dağıtım | #18 düşük doğrulama, #52/#25/#10 decoder hatası, #6 aynı eylem tekrarı | Kısmen; topluluk uyarlamaları LeRobot'a kaymış |
| [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | π0, π0.5 | Son commit 2026-08-24; 376 açık | Kontrol noktaları, LIBERO | #379 LoRA bellek tükenmesi, #814 loss patlaması, #687 LIBERO ayar sorusu | LIBERO düzeyinde yaygın kullanılıyor; özel kolda sorunlu |
| [LIBERO-Para / LIBERO-PRO](03_B_Dil_Temellendirme.md) | Dil kıyasları | bkz. B | | | |

Topluluk ince ayar raporları: [Correll lab Medium yazısı](https://medium.com/correll-lab/fine-tuning-smolvla-for-new-environments-code-included-af266c56d632), [J. Tiensmith blog](https://justintiensmith.github.io/vla-research/2026/04/10/are-vlas-overhyped-first-results-on-a-real-robot.html), [Project-IRA kartı](https://huggingface.co/Project-IRA/TPSoSe2026_SmolVLA_LeRobot_SO101_Finetuning_V6_Full). Bunlar blog/kart düzeyindedir; **kanıt sayılmadı**, arama özetinden öte okunmadı.

Bulamadıklarım: Düşük DOF'lu özel kol + dilli çoklu görev + az veri koşullarını birlikte test eden yayımlanmış bir kıyas (sorgular Arama Günlüğü'nde).

## 5. MahutKol için anlamı

> İkinci aşama. `[Doğrulandı]` = kaynak yeniden açıldı.

**Model değiştirme zamanı değil.** Evo-1, VLA-Adapter ve π0.5 karşılaştırmaları büyük ölçüde LIBERO başarısı üzerinden; dil izleme testlerinde daha büyük modeller de düşüyor (2602.24143'te π0.5 tam rastgele %6). Model değiştirmek önce yapılması gereken ölçümü atlamak olur. π0 ailesi yerelde 8 GB'a sığmıyor (`YAPILANLAR.md` §16). `[Çıkarım]`

**ACT ve SmolVLA'nın rolleri ayrışmalı.** SO-101 kıyasında ACT %33,75, SmolVLA %32,5 (2606.08881). ACT'nin 1000 adımı SmolVLA'nın dörtte biri kadar tutuyor. Bu yüzden veri, yürütme ve hedef temsili soruları önce ACT ile, dil sorusu sonra SmolVLA ile sorulmalı (→ F5, F8). `[Çıkarım]`

**`n_action_steps=50` bizde literatürdekinden de kötü durumda.**
- 20 Hz'de 50 adım, 2,5 sn körlemesine yürütmedir. Scripted bölüm 160 adım olduğundan politika **bir bölümde yaklaşık 3,2 kez** yeni gözlem alır; oysa bölümde 9 ayrı faz var (`scripted_policy.py`). Teleopta bu sayı 7,5.
- SmolVLA makalesinin simülasyon skorları **her adımda yeni gözlemle** alınmış; gerçek robotta tüm chunk yürütülmüş `[Doğrulandı]`. Tablo 13'te 50 adım ort. %51,82 `[Doğrulandı]`. Yani LIBERO'daki %87,3 bizim ayarımıza karşılık gelmez.
- `select_action` kuyruk boyutunu yapılandırmadan okuyor `[Doğrulandı: v0.4.4]`, `eval_policy.py` de yapılandırmayı modeli yüklemeden önce elinde tutuyor. Değişiklik **yeniden eğitim gerektirmez** (→ F1).

**0/5 sonucu üç ayrı nedenden olabilir ve şu an ayrılamıyor:** kısa eğitim, yeni sahne, 50 adım körlemesine yürütme. Çözmek için eksik test: eğitimdeki sahnelerin aynısında kapalı çevrim (→ F1). `open_loop_check.py` varsayılan `--horizon 10` kullanıyor ama yürütme 50 adım; açık çevrim ölçüsü yürütmenin yalnızca ilk beşte birini denetliyor.

**Toplam MAE yetersiz** (2606.00253 ile aynı yön): `open_loop_check.py` eklemleri ve zamanı ortalıyor. `scripted_policy.phases` faz sınırlarını verdiği için kavrama anı hatası ayrı ölçülebilir (→ F2).

**7 boyut / 6 boyut.** `smolvla_base` 6 boyutlu ve SO-100 sırasında (5 eklem + tutucu) eğitildi; MahutKol da 5 eklem + tutucu, ama iki parmak ayrı boyut olarak kaydediliyor. Parmaklar eşit olduğundan 7. boyut gereksiz. Etkisi ölçülmedi; kanıt zayıf (→ F12).

**Kamera sırası uyumlu.** Ön eğitim sırası üst–bilek–yan `[Doğrulandı]`; `front→camera1`, `wrist→camera2` eşlememiz buna uygun. `camera3` boş; kullanılmayan kanal olarak F5'te değerlendirildi.

**LoRA + 8 GB çalışması bizi ilgilendirmiyor.** Eğitim Modal'da; 8 GB yalnızca çıkarım. Araştırma aşamasının uyarısı da geçerli: o makalenin mimarisi SmolVLA değil.
