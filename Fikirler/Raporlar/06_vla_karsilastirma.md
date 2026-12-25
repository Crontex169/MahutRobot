# 06: Türkçe talimat, 4 VLA karşılaştırması (LIBERO)

Tarih: 2026-12-03. Eğitim yok, hazır LIBERO checkpoint'leriyle kapalı çevrim değerlendirme.

**Durum:** X-VLA ve VLA-Adapter tamam (yerel, 0 $). **π0.5 tamam** (yerelde sığmıyor; Modal'da, kullanıcı onayıyla, toplam **1,26 $**, bkz. §4). X-VLA ve VLA-Adapter ayrıca n = 50/hücre ile tekrarlandı (yerel, 0 $, §6); ana sonuçlar orada.

Ölçek (SmolVLA ile birebir): `libero_goal` + `libero_spatial`, görevler `[1,4,6,8,9]`, görev başına 2 bölüm, tohum 1000 → hücre başına n = 10, model başına 160 bölüm. Kollar: K0 İngilizce, K1 Türkçe, K2 TR→EN (Qwen3-VL-2B), K2_nllb, K2_tgemma, K2_tgemma_gloss, K2_google, K9 yanlış görevin Türkçesi. Çeviri JSON'ları `Paper/data/real/` içindekiler, değiştirilmedi. Ham sonuç: `Paper/results/real/libero_summary.csv` (`xvla-libero_*`, `vla_adapter_*`, `pi05_libero_finetuned_v044_*` satırları), `Paper/results/real/libero/<koşu>/eval_info.json`.

## 1. Model × kol tablosu (başarı %, Wilson %95 GA, n = 10)

n = 10 küçük: aralıklar 30–50 puan genişliğinde. Tek hücreleri sıralama olarak okumayın; yalnız aralıkları çakışmayan farklar anlamlı.

### LIBERO-Goal

| Model | K0 | K1 | K2 (Qwen) | K2_nllb | K2_tgemma | K2_tgemma_gloss | K2_google | K9 |
|---|---|---|---|---|---|---|---|---|
| SmolVLA | 80 (49–94) | 0 (0–28) | 0 (0–28) | 60 (31–83) | 30 (11–60) | 50 (24–76) | 20 (6–51) | 0 (0–28) |
| X-VLA | 100 (72–100) | 0 (0–28) | 40 (17–69) | 100 (72–100) | 60 (31–83) | 70 (40–89) | 90 (60–98) | 0 (0–28) |
| VLA-Adapter | 100 (72–100) | 0 (0–28) | 40 (17–69) | 100 (72–100) | 60 (31–83) | 60 (31–83) | 80 (49–94) | 10 (2–40) |
| π0.5 | 90 (60–98) | 0 (0–28) | 40 (17–69) | 90 (60–98) | 80 (49–94) | 90 (60–98) | 80 (49–94) | 0 (0–28) |

### LIBERO-Spatial

| Model | K0 | K1 | K2 (Qwen) | K2_nllb | K2_tgemma | K2_tgemma_gloss | K2_google | K9 |
|---|---|---|---|---|---|---|---|---|
| SmolVLA | 90 (60–98) | 0 (0–28) | 0 (0–28) | 0 (0–28) | 0 (0–28) | 0 (0–28) | 10 (2–40) | 0 (0–28) |
| X-VLA | 100 (72–100) | 40 (17–69) | 60 (31–83) | 70 (40–89) | 60 (31–83) | 80 (49–94) | 100 (72–100) | 40 (17–69) |
| VLA-Adapter | 80 (49–94) | 0 (0–28) | 20 (6–51) | 60 (31–83) | 40 (17–69) | 30 (11–60) | 70 (40–89) | 0 (0–28) |
| π0.5 | 100 (72–100) | 30 (11–60) | 90 (60–98) | 90 (60–98) | 90 (60–98) | 100 (72–100) | 80 (49–94) | 50 (24–76) |

## 2. Model bazında özet

Eşleştirilmiş = aynı görev + bölüm (aynı başlangıç durumu) K0 ile karşılaştırma; "−a/+b": K0'da başarılı olup kolda kaybedilen a bölüm, K0'da başarısız olup kolda kazanılan b bölüm.

| Model | Suite | K0 − K9 marjı | K1 | K1 − K9 | En iyi K2 | 5 K2 kolunun ort. (K0'ın %'si) |
|---|---|---|---|---|---|---|
| SmolVLA | goal | 80 | 0 | 0 | nllb 60 | 32 (%40) |
| X-VLA | goal | 100 | 0 | 0 | nllb 100 | 72 (%72) |
| VLA-Adapter | goal | 90 | 0 | −10 | nllb 100 | 68 (%68) |
| π0.5 | goal | 90 | 0 | 0 | nllb / tgemma_gloss 90 | 76 (%84) |
| SmolVLA | spatial | 90 | 0 | 0 | google 10 | 2 (%2) |
| X-VLA | spatial | 60 | 40 | 0 | google 100 | 74 (%74) |
| VLA-Adapter | spatial | 80 | 0 | 0 | google 70 | 44 (%55) |
| π0.5 | spatial | 50 | 30 | −20 | tgemma_gloss 100 | 90 (%90) |

Eşleştirilmiş kayıp/kazanç (K0'a göre):

- **SmolVLA goal:** K1 −8/+0, K2 −8/+0, nllb −2/+0, tgemma −6/+1, tgemma_gloss −4/+1, google −7/+1, K9 −8/+0. **spatial:** her kol −9/+0 (google −8/+0).
- **X-VLA goal:** K1 −10/+0, K2 −6/+0, nllb −0/+0, tgemma −4/+0, tgemma_gloss −3/+0, google −1/+0, K9 −10/+0. **spatial:** K1 −6/+0, K2 −4/+0, nllb −3/+0, tgemma −4/+0, tgemma_gloss −2/+0, google −0/+0, K9 −6/+0.
- **VLA-Adapter goal:** K1 −10/+0, K2 −6/+0, nllb −0/+0, tgemma −4/+0, tgemma_gloss −4/+0, google −2/+0, K9 −9/+0. **spatial:** K1 −8/+0, K2 −6/+0, nllb −2/+0, tgemma −4/+0, tgemma_gloss −5/+0, google −1/+0, K9 −8/+0.
- **π0.5 goal:** K1 −9/+0, K2 −5/+0, nllb −0/+0, tgemma −1/+0, tgemma_gloss −0/+0, google −1/+0, K9 −9/+0. **spatial:** K1 −7/+0, K2 −1/+0, nllb −1/+0, tgemma −1/+0, tgemma_gloss −0/+0, google −2/+0, K9 −5/+0.

Gözlemler:

1. **Doğrudan Türkçe (K1) dört modelde de işe yaramıyor.** K1, her hücrede K9 (yanlış talimat) düzeyinde ya da altında: Goal'de dördü de 0/10. Çok dilli PaliGemma tabanlı π0.5 dahil (Spatial K1 30 < K9 50). VLA-Adapter'ın omurgası Qwen2.5 çok dilli olduğu halde K1 = 0; yani omurganın Türkçe bilmesi, yalnız İngilizce LIBERO ile ince ayarlanmış eylem kafasına geçmiyor. X-VLA spatial K1 = 40 görünüyor ama K9 da 40 ve eşleştirilmiş tablo aynı bölümleri gösteriyor (görev 1 ve 8): bu dil değil sahne tahmini (aşağıda 3. madde). π0.5 Spatial'de de aynı: K9 = 50 (görev 4 ve 8'de 2/2, görev 6'da 1/2), K1 = 30 bunun altında.
2. **Çeviri yolu (K2) X-VLA ve VLA-Adapter'da büyük ölçüde çalışıyor, SmolVLA'da çalışmıyor.** İyi çevirmenle (Goal'de nllb, Spatial'de google) X-VLA K0'a ulaşıyor (100/100), VLA-Adapter Goal'de ulaşıyor (100), Spatial'de 70/80. SmolVLA Spatial'de her çevirmenle 0–10: kelimesi kelimesine aynı olmayan her ifade onu düşürüyor (SC sonucuyla ve LIBERO-Para 4,5 ile tutarlı).
3. **X-VLA Spatial dili tam ölçmüyor:** K9 = 40 (görev 1 ve 8'de yanlış kaseyi tarif eden Türkçe talimatla bile doğru kase tabağa konuyor). Bu iki görevde sahne tek başına yeterli; X-VLA'nın Spatial marjı 60, diğerlerininki 80–90. Spatial'de X-VLA sayıları yorumlanırken bu taban akılda tutulmalı.
4. **Çevirmen sıralaması modelden çok suite'e bağlı:** Goal'de nllb her modelde en iyi (60/100/100), Spatial'de google (10/100/70). Qwen3-VL-2B (K2) her yerde en kötü ya da ona yakın. Çeviri kalitesiyle karşılaştırma §7'de (2026-12-04): metin kalitesi en iyi olan çevirmen robotta en iyi değil.
5. **π0.5 çeviriye en dayanıklı model:** 5 K2 kolunun ortalaması K0'ın %84'ü (Goal) ve %90'ı (Spatial); Qwen (K2) dışındaki çevirmenlerle K0'dan en fazla 2 bölüm kaybediyor. Qwen3-VL-2B çevirisi π0.5'te de Goal'de 40'ta kalıyor (5 bölüm kayıp): zayıf çeviriyi en iyi model de kurtarmıyor.
6. Hiçbir kol K0'a göre bölüm **kazandırmıyor** (X-VLA, VLA-Adapter ve π0.5'te +0); SmolVLA Goal'deki +1'ler K0'ın 2 başarısız bölümünden geliyor (gürültü düzeyinde).

## 3. İngilizce yeniden ifade (LIBERO-Para) ile yan yana

"İngilizcede az ezberleyen model Türkçe/çeviride de iyi mi?" Dış sayılar `Paper/docs/other/vla_aday_secimi.md`'den (LIBERO-Para, GSR 2608.02497); bizim ölçü 5 K2 kolunun ortalaması, K0'ın yüzdesi olarak.

| Model | LIBERO-Para (Goal) | Para düşüşü | Bizim K2 ort. Goal (K0 %'si) | Spatial (K0 %'si) | K1 Goal |
|---|---|---|---|---|---|
| π0.5 | 71,4 | −26,2 | 76 (%84) | 90 (%90) | 0 |
| X-VLA | 62,1 | −35,7 | 72 (%72) | 74 (%74) | 0 |
| VLA-Adapter | 46,8 | −51,4 | 68 (%68) | 44 (%55) | 0 |
| SmolVLA | 4,5 | −67,5 | 32 (%40) | 2 (%2) | 0 |

- **Sıralama tutuyor:** Para'da π0.5 > X-VLA > VLA-Adapter > SmolVLA; bizim çeviri kolu ortalamasında (K0'ın %'si) da aynı sıra: Goal %84 > %72 > %68 > %40, Spatial %90 > %74 > %55 > %2 (Goal'de X-VLA ile VLA-Adapter arası 4 puan, n = 10 ile ayırt edilemez; Spatial'de 30 puan, ama tek tek hücre aralıkları çakışıyor). SmolVLA ile diğer ikisi arasındaki fark net.
- Bu beklenen bir şey: K2, Türkçeyi İngilizce **yeniden ifadeye** çeviriyor; yani K2 aslında "makine üretimi İngilizce parafraz" testi. Para'da sağlam olan model çeviride de sağlam.
- **Doğrudan Türkçe (K1) için bu ilişki yok:** Para'da en iyi üç aday (π0.5, X-VLA, VLA-Adapter) de K1 Goal = 0. İngilizce parafraz sağlamlığı Türkçe anlamaya dönüşmüyor. π0.5 bu sorunun asıl testiydi (çok dilli PaliGemma; yayımlanmış çok dilli LIBERO çalışmasında diğer dillerde 55–61): yalnız İngilizce LIBERO ile ince ayardan sonra Türkçe talimattan görev seçemiyor (Goal 0/10, Spatial 30 < K9 50). Çok dilli omurga tek başına yetmiyor; Türkçe için ya çeviri katmanı ya da Türkçe talimatlı ince ayar gerekiyor.

## 4. Kurulum notları

| | X-VLA | VLA-Adapter | π0.5 |
|---|---|---|---|
| Checkpoint | `lerobot/xvla-libero` (tek checkpoint, iki suite) | `VLA-Adapter/LIBERO-Goal`, `LIBERO-Spatial` (orijinal, Pro değil) | `lerobot/pi05_libero_finetuned_v044` |
| Nerede | yerel, `.venv_libero` + `run_arms.sh` | yerel, ayrı venv, resmi repo kodu + `scripts/real/vla_adapter_eval.py` | Modal (`modal_libero.py --group`), L4 / A10 / A10G (Modal'ın seçtiği) |
| Tepe GPU (`max_memory_allocated`) | 5,48 GiB (rezerve 5,55) | 3,32 GiB | bf16 ağırlık tek başına 6,96 GiB |
| Süre | kol başına (10 bölüm + yükleme) ~1,5 dk | kol başına ~1 dk; başarılı bölüm ~4 s | iş (suite × kol, 10 bölüm) başına 141–292 s, toplam 16 iş 2923 s |
| Eylem parçası | `chunk_size` = `n_action_steps` = 30 (varsayılan) | `num_open_loop_steps` = 8 = `NUM_ACTIONS_CHUNK` (varsayılan) | 50 / 50 (varsayılan) |
| En çok adım | goal 300, spatial 280 (lerobot) | goal 300, spatial **220** (repo'nun kendi değeri) | goal 300, spatial 280 (lerobot) |
| Modal harcaması | 0 $ | 0 $ | **1,26 $** (smoke 0,10 + P3 0,13 + P4 1,03; `modal billing report --for today`) |

Uyumsuzluklar ve çözümler:

- **X-VLA mutlak eylem ister:** `--env.control_mode=absolute` olmadan eylemler delta olarak yorumlanır. LeRobot X-VLA için LIBERO ön/son işlemcisini kendisi kuruyor (`make_xvla_libero_pre_post_processors`: 6B dönme → eksen-açı, kıskaç ±1). `run_arms.sh`'a `EXTRA` ortam değişkeni eklendi (`EXTRA="--env.control_mode=absolute"`), SmolVLA davranışı değişmedi.
- **VLA-Adapter LeRobot'ta yok:** resmi repo (`OpenHelix-Team/VLA-Adapter`, commit `23fa0c9`) `~/.venvs/vla_adapter_src/` altına klonlandı; venv `~/.venvs/vla_adapter` (`--system-site-packages`, torch 2.6 ve LIBERO lerobot/.venv_libero'dan `.pth` ile; venv'e özel: transformers 4.40.1, tokenizers 0.19.1, tensorflow-cpu 2.15, numpy 1.26.4, timm 0.9.10, peft 0.11.1, dlimp, tensorflow_datasets 4.9.3, tensorflow-metadata 1.14.0, tensorflow_graphics). `~/.local` içindeki jax 0.6, TF 2.15'in ml_dtypes 0.2 sürümüyle çakışıyordu; venv'e `jax` adlı, ImportError atan bir saplama kondu (yalnız bu venv). Repo, torch 2.2 istiyor; 2.6 ile koşuldu.
- Repo'nun yükleyicisi model sınıfını yalnız yerel yol için kaydediyor; checkpoint'ler `outputs/LIBERO-<Suite>`'a indirildi (disk dolu olduğu için Goal koşusundan sonra silinip Spatial indirildi).
- **Başlangıç durumu eşleşmesi (A2):** `vla_adapter_eval.py --check-init`, LeRobot `LiberoEnv` (aynı görev, bölüm i → başlangıç durumu i, tohum 1000+i, 10 boş adım) ile repo ortamını karşılaştırıyor: robot + 8–10 nesne konumu, 10/10 bölümde her iki suite'te max fark ≤ 1,5e−8 → **aynı**. Görüntü çözünürlüğü farklı (lerobot 360 px, repo 256 px ve 180° döndürme); bu modelin kendi ön işlemesi.
- Repo'nun `run_episode`'u her istisnayı "başarısız bölüm" sayıyor; sarmalayıcı bu durumda koşuyu durduruyor (hiç olmadı).
- VLA-Adapter istemi talimatı `.lower()` ile küçültüyor (Türkçe "I" → "i", "ı" değil); K1'de çok küçük bir etki olabilir.
- **Spatial en çok adım farkı:** VLA-Adapter 220 adım (repo), LeRobot 280. VLA-Adapter spatial K0'daki 2 başarısızlık da 220. adımda kesildi; 280 adımla geçebilirdi. Kollar arası karşılaştırma aynı sınırla yapıldığı için iç tutarlı, ama modeller arası spatial K0 farkı (80 ↔ 100) kısmen bundan olabilir. 280 adımla ölçüldü: fark değişmedi (§5).
- Yayımlanan sayı: istem VLA-Adapter Goal için 98,2 diyor; indirilen orijinal checkpoint'in kendi logu Goal 97,2, Spatial 97,8 (98,2 muhtemelen Pro sürümü). K0 kapısı (≥ %70) iki suite'te de geçti.

### π0.5 (P1, P2)

- **P1, yerel:** `lerobot/pi05_libero_finetuned_v044` = 3,497 G bf16 + 0,120 G fp32 parametre = 7,47 GB = **6,96 GiB yalnız ağırlık** (safetensors başlığından ölçüldü). Kart 8 GiB, ekran ~0,5 GiB kullanıyor, CUDA bağlamı ~0,3–0,5 GiB → aktivasyon ve MuJoCo EGL için yer kalmıyor. Ayrıca diskte 2–6 GB boş yer vardı, ağırlık indirilemezdi bile. **NF4 sürümü `OpenRAL/rskill-pi05-libero-nf4` HF'de yok (404)**; OpenRAL'ın yalnız `rskill-pi05-franka_panda-libero_spatial` (NF4 değil, yalnız spatial) var. Sonuç: yerelde sığmıyor.
- **P2, Modal smoke geçti (2026-12-03 16:02):** K0, goal görev 1, 1 bölüm → **başarılı** (85 adım), NVIDIA L4, iş süresi 127 s (yükleme ~110 s + bölüm 17 s), `n_action_steps` = 50 (varsayılan), sonuç `Paper/results/real/libero_modal/pi05_smoke/`. İlk deneme model yüklenirken düştü: π0.5, LeRobot'un `pi` ekstrasındaki yamalı transformers'ı istiyor (`fix/lerobot_openpi` dalı; PyPI'daki 0.4.4 metadata'sı git bağımlılığını düşürüyor). İmaja yalnız π0.5 için `transformers@dcddb97` (4.53.3) + scipy eklendi; ikinci deneme geçti.
- Modal betiği: `scripts/real/modal_libero.py` artık `PAPER_POLICY` ortam değişkeniyle politika seçiyor (varsayılan SmolVLA), politika başına gerekli ek repoları imaja alıyor, `--extra` (ek lerobot-eval argümanları) ve `--group` (suite × kol başına tek kapsayıcı, 5 görev tek süreçte; sonuç `results/real/libero/pi05_libero_finetuned_v044_<suite>_<kol>_s1000/` altına da yazılır) seçenekleri var. π0.5'in tokenizer'ı (`google/paligemma-3b-pt-224`) kapılı; Modal'a HF token göndermek yerine yerel önbellekteki tokenizer dosyaları imaja kopyalanıyor, kapsayıcı `HF_HUB_OFFLINE=1` ile koşuyor.
- `compile_model: true, max-autotune` checkpoint varsayılanı; her kapsayıcıda dakikalarca derleme maliyeti olacağı için `--extra=--policy.compile_model=false` öneriliyor (yalnız hız, davranış aynı; `n_action_steps` değişmiyor).
- **Tam koşu maliyeti (smoke ölçümüyle):** `--group` ile 2 suite × 8 kol = 16 iş; iş başına ~110 s yükleme + 10 bölüm × ~15–25 s (başarısız bölüm 300 adım sürer) ≈ 4–6 dk → **~65–95 kapsayıcı-dk × 0,017 $ ≈ 1,1–1,7 $** (oracle_v2'den ölçülen oran, L4/A10). Not: istemdeki formül (bölüm süresi × 320 bölüm) 320 × ~20 s ≈ 107 dk ≈ 1,8 $ verir; ama gerçek bölüm sayısı 2 suite × 8 kol × 5 görev × 2 = 160, yani 160 × ~20 s ≈ 53 dk bölüm + 16 × ~110 s ≈ 29 dk yükleme ≈ 82 dk. Kapı sırası: önce P3 (yalnız K0, 2 iş, ≈ 0,15–0,2 $), K0 ≥ %70 ise P4 (14 iş, ≈ 1,0–1,5 $).
  - Bütçe: Aralık'ta 30 $'a sıfırlandı. Bu ayın tüm geçici uygulama harcaması 1,48 $ (`modal billing summary`; 1,26 $'ı bu iş), krediyle karşılandı, faturalanan 0 $.
- **P3 (K0, 18:19–18:23):** Goal 90 (9/10, görev 6 bölüm 0 başarısız), Spatial 100 → kapı (≥ %70) iki suite'te geçti. **P4 (kalan 7 kol × 2 suite, 18:23–18:29):** 14 iş paralel, hepsi tamam. `--group` doğrulandı: her iş 5 görevi tek süreçte koşup `results/real/libero/pi05_libero_finetuned_v044_<suite>_<kol>_s1000/eval_info.json` yazdı; ham iş çıktıları `results/real/libero_modal/pi05_v1/`.
- Tahminle fark: P4 0,8 $ tahmin edilmişti, 1,03 $ çıktı (A10/A10G kapsayıcıları, kapsayıcı başlatma ve imaj yükleme süresi iş süresine dahil değil). Toplam 1,26 $, ilk tahmin aralığı (1,1–1,7 $) içinde.

## 5. Açık sorunlar ve doğrulanmayanlar

- n = 10/hücre: X-VLA ile VLA-Adapter arasındaki farkların hiçbiri tek hücrede anlamlı değildi → n = 50 ile tekrarlandı (§6). π0.5 n = 10'da kaldı (n = 50, Modal'da ~5× maliyet, ≈ 5–6 $; yapılmadı).
- **220 adım sınırı ölçüldü, etkisi yok:** VLA-Adapter spatial K0, `--max-steps 280` ile tekrarlandı (`results/real/libero_s280/vla_adapter_libero_spatial_K0_s1000/`): yine 80 (8/10), aynı iki bölüm (görev 4 bölüm 0, görev 9 bölüm 1) 280 adımın sonuna kadar başarısız. Yani bu iki başarısızlık sınırdan değil, politikadan; §4'teki "280 adımla geçebilirdi" şüphesi doğrulanmadı.
- `results/real/libero_summary.csv`, `run_arms.sh`, `modal_libero.py`, `summarize_results.py` (yeni `libero*/` kökleri) commit edilmedi: `Paper/` altındaki yeniden düzenleme (veri/sonuçlar taşıma) 2026-11-28'den beri stage'de ve commit edilmemiş; bu dosyalar o işe karışık (yeni yol, ya da hiç izlenmeyen dosya). Commit edilenler: X-VLA ve VLA-Adapter `eval_info.json`'ları ve `vla_adapter_eval.py` (`b4083ec`, `d0db8ad`).
- Disk (2026-12-03 çözüldü): pip önbelleği temizlendi, HF önbelleği (43 GB) `/home/deniz/Ortak/hf_cache`'e taşındı, `~/.cache/huggingface` artık oraya sembolik bağ; kökte ~55 GB boş. Betiklerde yol değişikliği gerekmedi.

## 6. n = 50 tekrarı: X-VLA ve VLA-Adapter

Aynı kollar, suite'ler ve görevler; görev başına **10 bölüm** (bölüm i → başlangıç durumu i, tohum 1000+i) → hücre başına n = 50, model başına 800 bölüm. Yerel, 0 $, 2026-12-03 16:05–19:09. Ayarlar n = 10 ile aynı (X-VLA `--env.control_mode=absolute`, spatial 280 adım; VLA-Adapter repo varsayılanları, spatial 220 adım). Sonuç: `Paper/results/real/libero_n50/<koşu>/eval_info.json`, `libero_summary.csv`'de `libero_n50/...` satırları. Not: bölüm 0–1, n = 10 koşusuyla aynı başlangıç durumu ve tohumu kullanıyor; iki tablo bağımsız örneklem değil.

### Başarı % (Wilson %95 GA, n = 50)

| Model | Suite | K0 | K1 | K2 (Qwen) | K2_nllb | K2_tgemma | K2_tgemma_gloss | K2_google | K9 |
|---|---|---|---|---|---|---|---|---|---|
| X-VLA | goal | 98 (90–100) | 4 (1–13) | 52 (39–65) | 100 (93–100) | 66 (52–78) | 66 (52–78) | 88 (76–94) | 2 (0–10) |
| VLA-Adapter | goal | 98 (90–100) | 4 (1–13) | 30 (19–44) | 86 (74–93) | 60 (46–72) | 64 (50–76) | 80 (67–89) | 6 (2–16) |
| X-VLA | spatial | 98 (90–100) | 30 (19–44) | 70 (56–81) | 68 (54–79) | 68 (54–79) | 76 (63–86) | 92 (81–97) | 36 (24–50) |
| VLA-Adapter | spatial | 94 (84–98) | 10 (4–21) | 22 (13–35) | 58 (44–71) | 46 (33–60) | 40 (28–54) | 62 (48–74) | 6 (2–16) |

### Eşleştirilmiş kayıp/kazanç (K0'a göre, −a/+b) ve özet

| Model | Suite | K1 | K2 | nllb | tgemma | tgemma_gloss | google | K9 | K0 − K9 | 5 K2 ort. (K0 %'si) |
|---|---|---|---|---|---|---|---|---|---|---|
| X-VLA | goal | −47/+0 | −23/+0 | −0/+1 | −16/+0 | −16/+0 | −6/+1 | −48/+0 | 96 | 74 (%76) |
| VLA-Adapter | goal | −47/+0 | −34/+0 | −6/+0 | −20/+1 | −17/+0 | −9/+0 | −46/+0 | 92 | 64 (%65) |
| X-VLA | spatial | −34/+0 | −15/+1 | −16/+1 | −16/+1 | −12/+1 | −4/+1 | −31/+0 | 62 | 75 (%76) |
| VLA-Adapter | spatial | −42/+0 | −36/+0 | −18/+0 | −24/+0 | −27/+0 | −16/+0 | −44/+0 | 88 | 46 (%49) |

K9'un başarıları göreve göre: X-VLA spatial görev 1 → 9/10, görev 8 → 9/10, diğerleri 0; VLA-Adapter spatial yalnız görev 6 → 3/10; goal'de iki model de ≤ 3/50.

### n = 10 sonuçlarından hangileri tutuyor

1. **Doğrudan Türkçe (K1) çalışmıyor: tutuyor, daha kesin.** K1 her hücrede K9'un GA'sı içinde (goal 4 ↔ 2/6; spatial X-VLA 30 ↔ 36, VLA-Adapter 10 ↔ 6). K1'in K0'a göre kazandırdığı bölüm sıfır.
2. **Çeviri yolu iki modelde de çalışıyor: tutuyor.** İyi çevirmenle X-VLA K0'a ulaşıyor (goal nllb 100, spatial google 92). VLA-Adapter goal'de yakın (nllb 86, google 80), spatial'de belirgin geride (en iyi google 62, K0 94).
3. **X-VLA spatial'de K9 tabanı: tutuyor, kaynağı netleşti.** K9 = 36'nın tamamı görev 1 ve 8'den (9/10 ve 9/10): bu iki görevde sahne tek başına doğru kaseyi seçtiriyor. X-VLA spatial'in dil marjı 62, diğer hücrelerin 88–96.
4. **Çevirmen sıralaması: büyük ölçüde tutuyor.** Goal'de nllb, spatial'de google iki modelde de en iyi. Qwen3-VL-2B (K2) goal'de ikisinde de en kötü, VLA-Adapter spatial'de de en kötü; X-VLA spatial'de Qwen (70) nllb/tgemma (68) ile aynı düzeyde.
5. **Hiçbir kol bölüm kazandırmıyor: tutuyor.** En çok +1 (K0'ın 1–3 başarısız bölümünden; X-VLA spatial'de 5 kolda aynı bölüm).
6. **X-VLA > VLA-Adapter (çeviri sağlamlığı): spatial'de artık anlamlı, goal'de değil.** Spatial'de K2 (70 ↔ 22), tgemma_gloss (76 ↔ 40) ve google (92 ↔ 62) hücrelerinde GA'lar çakışmıyor; 5 K2 ortalaması %76 ↔ %49. Goal'de ortalama %76 ↔ %65 ama yalnız nllb'de (100 ↔ 86) aralıklar neredeyse ayrık (93–100 ↔ 74–93); diğer hücreler çakışıyor.
7. **Değişen: VLA-Adapter spatial K0.** n = 10'daki 80, n = 50'de 94 (84–98): o 2 başarısızlık küçük örneklem gürültüsüydü (280 adım kontrolüyle de sınır etkisi yoktu, §5). Modeller arası K0 farkı kalktı; spatial'deki fark yalnız talimat değiştiğinde ortaya çıkıyor.
8. LIBERO-Para ile sıra (π0.5 > X-VLA > VLA-Adapter > SmolVLA, §3) n = 50 oranlarıyla da aynı: X-VLA %76/%76, VLA-Adapter %65/%49 (π0.5 ve SmolVLA yalnız n = 10).

## 7. Çevirmen: metin kalitesi ↔ robot başarısı (2026-12-04)

Robot başarısı: dört model × iki suite, n = 10 tabloları birleştirilmiş (çevirmen başına 80 bölüm). Metin puanları `Paper/results/real/translation/summary.csv` (40 cümle).

| Çevirmen | Robot başarısı | chrF | Terim doğruluğu |
|---|---|---|---|
| NLLB-200 1.3B (`K2_nllb`) | **71** | 72 | 79,8 |
| Google (`K2_google`) | 66 | 73 | 79,8 |
| TranslateGemma + sözlük (`K2_tgemma_gloss`) | 60 | **78,9** | **99,0** |
| TranslateGemma (`K2_tgemma`) | 52 | 62,2 | 72,7 |
| Qwen3-VL-2B (`K2`) | 36 | 56 | 39,4 |

- Kesin olan: Qwen ve düz TranslateGemma en zayıf. NLLB / Google / sözlüklü TranslateGemma n = 80 ile birbirinden ayrılamıyor (Wilson aralıkları çakışıyor).
- **Metin kalitesi robot başarısını öngörmüyor.** Sözlüklü sürüm terimleri %99 doğru veriyor ama "place it **on top of** the plate" gibi eğitim cümlesinden sapan kalıpları sistematik kullanıyor; düşüşün çoğu VLA-Adapter spatial (30) ve SmolVLA'dan. π0.5 en iyi sonucu onunla alıyor (Goal 90, Spatial 100).
- **Belirleyici olan nesne isminin korunması.** Qwen'in başarısız olduğu görevlerde isim değişiyor (bowl → "case", stove → "oven", plate → "table"); π0.5 bile bu görevlerde 0/2. İyi çevirmenler isimleri koruyor; X-VLA Goal nllb 10/10'un 3 cümlesi eğitim cümlesinin birebir aynısı, kalan 2'si yakın eş anlamlı (cabinet → cupboard, rack → shelf).
- Sonuç: çevirmen seçmek eşleyicinin yerini tutmuyor; isim korunup korunmadığı şansa bağlı (`Paper/docs/other/fikir_gorev_eslestirici.md`).

## 8. Doğrulama (2026-12-03)

Yeni 48 koşunun (X-VLA, VLA-Adapter, π0.5 × 2 suite × 8 kol, n = 10) ham dosyaları denetlendi:
- Yüklenen model doğru (log/Modal kaydı; VLA-Adapter her suite için kendi checkpoint'i), görevler [1,4,6,8,9] × 2 bölüm, tohum 1000.
- Robota verilen cümle her koşuda ilgili JSON ile birebir aynı (yerelde log'daki `[instruction] '<en>' -> '<verilen>'` satırları, Modal'da `results/real/libero_modal/pi05_v1/*.json` içindeki `instruction` alanı); K0'da değiştirilmemiş.
- Çeviri JSON'larının son değişimi 2026-11-21 / 11-28: dört model aynı Türkçe ve aynı çevirileri gördü. SmolVLA'nın goal K1/K2/K9 log'larında talimat satırı yok, ama koşular (11-21 15:49–16:20) JSON'ların son hâlinden sonra.
- Başarı oranları `eval_info.json`'dan yeniden sayıldı, tablolarla aynı. Modal faturası 1,28 $ (§4'teki 1,26 fatura gecikmesi).
