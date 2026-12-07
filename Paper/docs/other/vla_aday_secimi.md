# SmolVLA'nın yanına 3 VLA adayı (2026-12-03)

Amaç: Türkçe talimat hattını (K0, K1, K2_*, K9, SC_*) SmolVLA dışında 3 modelde daha koşmak ve hangisinin **az ezberleyen** (yeniden ifadede az düşen) ve bize uygun olduğunu görmek.

Kriterler (kullanıcı): 1) küçük ve işe yarar, 2) gerekirse eğitilebilir, 3) kolay değiştirilebilir, 4) büyükse Modal'da ucuz eğitim + 8 GB'ta çıkarım.

## Kolay değiştirilebilirlik: elimizde zaten var

`libero_eval.py` talimatı ortam tarafında değiştiriyor (`patch_instruction`), modele dokunmuyor. Yani **K0, K1, K2_*, K9, K9en, SC_*, empty kolları her LeRobot politikasında kod değişmeden çalışır**: yalnızca `--policy <hf_id>`. Sadece OS ve FL<k> kolları SmolVLA'ya özel (`patch_model`).

Yerel lerobot 0.4.4'te hazır politikalar: `smolvla`, `pi05`, `pi0`, `pi0_fast`, `xvla`, `groot`, `wall_x`, `act`, `diffusion`.

## Dış ölçüt: LIBERO-Para (yeniden ifade, LIBERO-Goal)

Proje sayfasından birebir ([cau-hai-lab.github.io/LIBERO-Para](https://cau-hai-lab.github.io/LIBERO-Para)); makalede Tablo 2 (arXiv 2603.28301v3, EMNLP 2026). 7 yapılandırma, 0,6B–7,5B; **SmolVLA ve Türkçe yok**. "Yalnız uzman" = π0.5 tabanından VLM donuk, yalnız eylem uzmanı (~300M) eğitilmiş. Bu tablo `Fikirler/Arastirma/03_B` notlarında yalnız "22–52 puan düşüş" ve en üstteki iki satır olarak yer alıyordu.

| Model | Goal | Para | Düşüş |
|---|---|---|---|
| Xiaomi-Robotics-0 | 98,8 | 76,0 | −22,8 |
| π0.5 | 97,6 | 71,4 | −26,2 |
| OpenVLA-OFT (goal) | 97,9 | 64,7 | −33,2 |
| X-VLA | 97,8 | 62,1 | −35,7 |
| π0.5 (yalnız uzman) | 78,6 | 39,1 | −39,5 |
| VLA-Adapter | 98,2 | 46,3 | −51,9 |
| SmolVLA | yok | yok | bizim SC ölçümü: tek isim değişince Goal 80→10 |

Dikkat: "π0.5 yalnız uzman" (dil modeli donuk) tam π0.5'ten 13 puan fazla düşüyor. SmolVLA da donuk dil modeliyle eğitildi; bizim SC sonucuyla uyumlu.

## Adaylar

| Model | Boyut | LeRobot | LIBERO checkpoint | Dil omurgası (Türkçe?) | 8 GB çıkarım | Eğitim |
|---|---|---|---|---|---|---|
| **SmolVLA** (var) | 0,45B | var | `HuggingFaceVLA/smolvla_libero` | SmolLM2 (zayıf) | sığıyor (ölçüldü) | ucuz |
| **X-VLA** | 0,9B | var (`xvla`) | `lerobot/xvla-libero` (LeRobot belgesi ~%93) | Florence-2 (İngilizce ağırlıklı) | büyük ihtimalle sığar, ölçülmedi | ucuz; belge %1 parametreyle (9M) ince ayar diyor |
| **π0.5** | ~3–4B | var (`pi05`) | `lerobot/pi05_libero_finetuned_v044` | PaliGemma/Gemma (çok dilli) | bf16 ağırlık ~7,7 GiB → **sığmaz**; NF4 sürümü var (`OpenRAL/rskill-pi05-libero-nf4`), denenmedi | pahalı (24–40 GB, A100 sınıfı) |
| **VLA-Adapter** | 0,5B | **yok** | `VLA-Adapter/LIBERO-{Spatial,Object,Goal,Long}` (suite başına ayrı) | Qwen2.5-0.5B (çok dilli) | büyük ihtimalle sığar, ölçülmedi | 24,7 GB @ batch 8 (makale) |
| GR00T N1.5 (yedek) | ~3B | var (`groot`) | LeRobot blogunda suite başına, repo adı doğrulanmadı | Eagle VLM, donuk | belirsiz | orta |
| Evo-1 (yedek) | 0,77B | yok | HF'de LIBERO checkpoint bulunamadı | InternVL3-1B | iddia: 2,3 GB | eğitmek gerekir |
| VLA-0-Smol (izle) | küçük | yok | sonuç yayımlanmamış görünüyor | SmolVLM | — | — |

## Öneri: X-VLA, π0.5, VLA-Adapter

1. **X-VLA**: en iyi kriter uyumu. Küçük, LeRobot'ta hazır, tek LIBERO checkpoint, dış Para verisi var (−35,7). Kod değişikliği yok. Omurga İngilizce olduğu için K1 (doğrudan Türkçe) muhtemelen ~0; bu da "omurga dili bilmiyorsa" uç noktası.
2. **π0.5**: literatür çapası (çok dilli makaleler ve Para'da en sağlam). Kod değişikliği yok. Kriter 4'e uymuyor: çıkarım Modal'da veya NF4 ile. Yalnızca değerlendirme; eğitimi bütçe dışı.
3. **VLA-Adapter**: küçük + Türkçe bilen Qwen omurgası + Para'da **en çok düşen** model. "Küçük ama dili bilen omurga ezberi azaltır mı?" sorusunu soruyor. Bedeli: LeRobot'ta yok, OpenVLA-OFT tarzı ayrı yükleyici ve suite başına checkpoint gerekiyor (eval sarmalayıcı yazılmalı).

Böylece 4 model üç ekseni kapsıyor: boyut (0,45–4B), dil modeli donuk/eğitilmiş, omurga Türkçe biliyor/bilmiyor.

GR00T, VLA-Adapter entegrasyonu çok zor çıkarsa yedek (LeRobot'ta hazır, ama SmolVLA gibi donuk VLM; yeni eksen getirmiyor).

## Sıra ve maliyet

1. **X-VLA, yerel, $0**: önce `torch.cuda.max_memory_allocated()` ile 8 GB ölçümü, sonra K0 smoke (1 görev × 1 bölüm), sonra SmolVLA ile aynı kollar (K0, K1, K2_*, K9, SC_*), 5 görev × 2 bölüm.
2. **π0.5**: önce yerelde NF4 denemesi ($0). Olmazsa Modal'da (`modal_libero.py`, L4/A10). Maliyeti tahmin etmeden önce tek bir K0 smoke koşup süresini ölç; Modal bütçesi kısıtlı (2026-11-30'da 12,58 USD kalmıştı).
3. **VLA-Adapter**: eval sarmalayıcı, sonra yerelde aynı kollar ($0).

"Az ezber" ölçüsü her modelde aynı: SC_* kollarında K0'a göre eşleştirilmiş kayıp/kazanç + K9 tabanı + LIBERO-Para dış sayısı.

## Doğrulanmamış (2026-12-03 ölçümleriyle güncellendi, ayrıntı `Fikirler/Raporlar/06_vla_karsilastirma.md`)

- ~~X-VLA ve VLA-Adapter'ın 8 GB'a sığdığı~~ **ölçüldü, sığıyor:** X-VLA tepe 5,48 GiB, VLA-Adapter 3,32 GiB (`torch.cuda.max_memory_allocated`, LIBERO ile birlikte).
- `lerobot/xvla-libero`'nun tek checkpoint olarak 4 suite'i kapsadığı: **goal ve spatial için doğrulandı** (K0 10/10 ikisinde de, `--env.control_mode=absolute` ile); object ve libero_10 denenmedi.
- π0.5 NF4: **`OpenRAL/rskill-pi05-libero-nf4` HF'de yok (404)**; yüklenemedi. bf16 ağırlık 6,96 GiB, 8 GB karta sığmıyor (hesapla; disk dolu olduğu için deneme indirmesi yapılmadı). π0.5 Modal'da koşuldu (L4/A10, `--policy.compile_model=false`, toplam 1,26 $): K0 Goal 90, Spatial 100; K1 Goal 0, Spatial 30 (K9 50'nin altında); 5 çeviri kolunun ortalaması K0'ın %84'ü (Goal) / %90'ı (Spatial), dört modelin en iyisi. Çok dilli omurga, yalnız İngilizce LIBERO ince ayarından sonra doğrudan Türkçeye taşınmıyor.
- VLA-Adapter yayımlanan Goal 98,2: indirilen orijinal (Pro olmayan) checkpoint'in kendi logu Goal 97,2, Spatial 97,8.
- LIBERO-Para: proje sayfası birebir okundu; makale Tablo 2 yalnız özetten eşleştirildi.

## İnternette zaten test edilmiş olanlar (2026-12-03 taraması)

**İngilizce yeniden ifade: 3 aday + SmolVLA zaten ölçülmüş, tekrar koşmuyoruz.** GSR makalesi Tablo 2 (arXiv 2608.02497, birebir okundu), LIBERO-Goal → LIBERO-Para:

| Model | Goal | Para | Düşüş | Kaynak |
|---|---|---|---|---|
| π0.5 | 97,6 | 71,4 | −26,2 | LIBERO-Para |
| π0.5 (GSR'nin kendi koşusu) | 93,0 | 73,6 | −19,4 | 2608.02497 |
| X-VLA | 97,8 | 62,1 | −35,7 | LIBERO-Para (52,7 PRIDE puanı, başarı değil) |
| VLA-Adapter | 98,2 | 46,8 | −51,4 | 2608.02497 |
| **SmolVLA** | 72,0 | **4,5** | −67,5 | 2608.02497; bizim SC sonucuyla (Goal isim değişimi 80→10) uyumlu |

GSR yöntemi (donuk T5 + eylem uzmanını sıfırdan eğitme) SmolVLA'yı 4,5 → 49,1'e, VLA-Adapter'ı 46,8 → 70,9'a çıkarıyor; yalnız İngilizce. Kod: github.com/AutoLab-SAI-SJTU/GSR-ParaVLA. **Checkpoint'ler de açık** (HF `AutoLab-SJTU/GSR`: GSR-SmolVLA/π0.5/VLA-Adapter-LIBERO, ParaVLA; yalnız LIBERO-Goal'da eğitilmiş). GSR-SmolVLA ek aday: "İngilizce yeniden ifadeye sağlam SmolVLA" Türkçe çeviriye (K2) de sağlam mı? (2026-12-04)

**Not (2026-12-04, LIBERO-Para tam metni):** VLM'i donuk π0.5 (yalnız eylem uzmanı, SmolVLA'nın tarifi) Goal 78,6 → Para 39,1; VLM'i eğitilmiş π0.5 97,6 → 71,4. Donuk VLM'li modeller en kırılgan; aday seçiminde bu eksen (donuk / eğitilmiş VLM) korunmalı.

**Çok dilli:** yalnız π0.5 (ve OpenVLA-OFT) test edilmiş: 2606.11906 (10 dil, π0.5 EN 96,9 / diğer 55,4–61,2) ve 2606.15714 (5 dil). **Türkçe hiçbirinde yok.** X-VLA ve VLA-Adapter için İngilizce dışı sonuç bulunamadı.

**Çeviri-sonra-eylem (bizim K2):** yayımlanmış bir kol bulunamadı. 2606.11906 geri çeviriyi yalnız çeviri kalite kontrolü olarak kullanıyor.

**Görev eşleştirici fikrine yakın yeni iş:** "Rephrase Before You Act" (arXiv 2610.10526): donuk π0.5/π0 önüne talimatı yeniden yazan LLM (kurallar rollout'lardan çıkarılıyor, eğitim yok). π0.5 "switch on the stove" %100, "switch on the hot plate" %2; yeniden yazıcı ile 93,6 → 97,8. Kapalı görev listesine eşlemiyor, yalnız İngilizce. Kod: github.com/sttawm/vla-rephrasing-artifacts. `fikir_gorev_eslestirici.md` §3'e eklendi (2026-12-04).

## Test planı: yalnız yeni olanı koş

Yeni olan: **Türkçe (K1), çevirmen karşılaştırması (K2_*), yanlış talimat tabanı (K9)**, üç modelde. İngilizce yeniden ifade (SC_*) koşulmaz; yukarıdaki tablo kullanılır.

- **Kollar:** K0 (kurulum doğru mu, yayımlanan sayıya yakın mı), K1, K2 (Qwen3-VL-2B), K2_nllb, K2_tgemma, K2_tgemma_gloss, K2_google, K9 = 8 kol. Çeviri JSON'ları hazır (`data/real/`), yeniden üretilmez; böylece SmolVLA ile aynı çeviriler.
- **Suite:** libero_goal + libero_spatial (dili ölçenler). Object dili ölçmüyor, libero_10'da SmolVLA K0 zaten %30.
- **Ölçek:** SmolVLA ile aynı 5 görev × 2 bölüm, aynı tohum (1000) → model başına 8 × 2 × 10 = 160 bölüm. Sonuç `summarize_results.py` ile aynı CSV'ye.
- **Rapor:** her model için K0, K1 ve K2_* başarısı, K0−K9 marjı ve K0'a göre eşleştirilmiş kayıp/kazanç.

| Model | Nerede | Ön iş | Maliyet |
|---|---|---|---|
| X-VLA | yerel | yok; `--policy lerobot/xvla-libero`. Önce bellek ölçümü + 1 bölüm smoke | $0 |
| π0.5 | yerelde NF4 denemesi, olmazsa Modal L4/A10 (`modal_libero.py`, `POLICY` değişir) | Modal'da önce tek K0 smoke ile bölüm süresi → toplam maliyet hesabı, sonra onay | smoke ≈ birkaç cent; tam koşu süreye bağlı |
| VLA-Adapter | yerel | LeRobot'ta yok: kendi repo'sunun LIBERO eval betiğine aynı JSON eşlemesini uygulayan küçük sarmalayıcı; suite başına checkpoint | $0 |
