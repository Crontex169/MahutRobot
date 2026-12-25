# Türkçe VLA çalışması: yapılacaklar

Taslak plan. Literatür notları: `literatur.md`. **Güncel makale planı (2026-12-07): `makale_plani.md`**; bu dosyadaki sıra ve kollar onunla çelişirse o geçerli.

**Soru:** Türkçe (yazılı ve sesli) talimatla çalışan bir VLA politikası en iyi nasıl elde edilir? Karşılaştırılan yollar: çok dilli sıfır atış, çeviri, Türkçe ince ayar, karışık eğitim, ses.

**Katkı iddiası:** İlk Türkçe VLA değerlendirmesi. İlk insan yazımı Türkçe test seti. Yazı ve ses kollarının aynı düzenekte karşılaştırılması. Literatürdeki üç makale de yalnızca makine çevirisi kullanıyor ve ses kolu yok.

---

## 0. Ön kararlar
- [ ] **Benchmark:** Ana suite LIBERO-Goal. İkinci olarak LIBERO-Spatial ve LIBERO-Long. LIBERO-Object yalnızca ek tabloda kalsın, çünkü dili ölçmüyor. Kendi `MultiShapeRelationalTask` görevimiz (336 komut, ilişkisel) ikinci benchmark olsun.
- [ ] **Modeller (en az 3, farklı omurgalar):**
  - SmolVLA: elimizde var, küçük ve ucuz.
  - π0.5 veya OpenVLA-OFT: literatürle doğrudan kıyas için.
  - Türkçeyi iyi bilen bir omurga (Qwen3-VL veya Gemma tabanlı): "omurga dili biliyor mu" sorusu için.
  - ACT + kural tabanlı ayrıştırıcı (one-hot): dili hiç kullanmayan üst sınır.
- [ ] **Bütçe:** Modal kredisini `configs/training/*.yaml` içindeki `maliyet` modeliyle tahmin et. Koşu sayısı = model × kol × tohum (≥3).

## 1. Veri: Türkçe talimat setleri
- [ ] **Makine çevirisi (MT-TR):** LIBERO talimatlarını Google Translate ve bir LLM ile iki ayrı yoldan Türkçeye çevir. Terim sözlüğü kullan (nesne ve renk adları sabit). Hangi model ve sürümün kullanıldığını kaydet.
- [ ] **Çoklu ifade:** Her görev için 5–7 Türkçe ifade üret. Tek ifadeyle eğitim, çevirmenin üslubunu ezberliyor.
- [ ] **İnsan yazımı test seti (HUM-TR):** Talimatlar çeviriden değil, video ya da sahne görüntüsünden yazılsın. Görev başına birkaç yazar olsun. **Yalnızca testte kullanılır, asla eğitime girmez.** Bu, bizi literatürden ayıran ana fark.
- [ ] **Türkçe'ye özgü bozma seti:**
  - Çekim ve hal ekleri ("küpün sağına", "kırmızıyı").
  - Serbest söz dizimi.
  - ASCII'ye katlanmış yazım (ı→i, ş→s).
  - Devrik cümle, günlük dil.
  - Kod karıştırma ("red cube'u al").
  - LIBERO-Para tarzı nesne ve eylem kelimesi değişimi.
- [ ] **Kendi görevimiz:** `commands/` şablonlarının Türkçe karşılıkları. `speech/command_parser` zaten Türkçe ekleri tanıyor; buradan şablon üretebiliriz.
- [ ] **Kalite kontrolü:** Örneklenmiş çevirilerde geri çeviri ve insan kontrolü. Anlamı bozulan çevirilerin oranını raporla.
- [ ] **Sürümlü kaydet:** `Data_Model/` düzenine uygun olsun. Veri asla silinmez, yalnızca eklenir.

## 2. Ses verisi
- [ ] **Sentetik Türkçe ses:** HUM-TR ve MT-TR talimatlarını TTS ile sese çevir (birkaç farklı ses, hız ve gürültü seviyesiyle).
- [ ] **Gerçek ses:** Ekipten birkaç kişinin HUM-TR test talimatlarını okuması. `speech/audio_recorder` (16 kHz) kullanılsın. Konuşmacılar ayrı tutulsun (eğitimde olmayan konuşmacılar).
- [ ] **Gürültü koşulları:** Temiz ses, oda gürültüsü ve robot motor sesi.

## 3. Deney kolları
Her kol × her model × en az 3 tohum.

| # | Kol | Eğitim | Test girdisi |
|---|-----|--------|--------------|
| K0 | Yalnızca İngilizce (taban) | EN | EN |
| K1 | Sıfır atış Türkçe | EN | TR |
| K2 | Çeviri ile | EN | TR → EN (MT/LLM) |
| K3 | Yalnızca Türkçe ince ayar | TR | TR |
| K4 | Karışık TR+EN (50/50) | TR+EN | TR ve EN |
| K5 | K4 + görev başına çoklu ifade | TR×7 + EN | TR |
| K6 | K4 + Türkçe VQA ile birlikte eğitim (MPCA tarzı) | TR+EN+VQA-TR | TR |
| K7 | Çıkarım anında hizalama (adım bazlı kaydırma) | EN | TR |
| K8 | Yalnızca kritik adımlarda TR ince ayar (veri verimli) | EN + TR (kritik adımlar) | TR |
| K9 | Dilsiz / yanlış talimat kontrolü | (her kolda) | boş / başka görevin talimatı |
| K10 | Kural tabanlı ayrıştırıcı → one-hot (ACT) | slot | TR metin → slot |

**Ses kolları** (en iyi yazı kolunun üzerine):

| # | Kol | Hat |
|---|-----|-----|
| S1 | ASR → TR metin → VLA | faster-whisper (`speech/stt_engine`) → K4/K5 modeli |
| S2 | ASR çeviri modu → EN metin → VLA | Whisper translate → K0 modeli |
| S3 | ASR → ayrıştırıcı → one-hot | mevcut `VoiceCommander` hattı → ACT |
| S4 | Uçtan uca ses → eylem | VLAS / Speech-π0.5 tarzı. Zaman yeterse, yoksa ileriki iş. |

## 4. Ölçüler
- [ ] **Başarı oranı + Wilson %95 güven aralığı** (`eval_policy.py`'de zaten var).
- [ ] **Margin:** doğru talimatla başarı − yanlış talimatla başarı. Görev düzeyinde bootstrap ve işaret çevirme testi.
- [ ] **İngilizceye göre göreli açık:** (TR − EN) / EN.
- [ ] **İngilizce kaybı:** Türkçe eklemek İngilizce başarıyı düşürüyor mu?
- [ ] **Sağlamlık:** bozma setinde, kategori bazında düşüş.
- [ ] **Ses:** kelime hata oranı (WER) ile başarı arasındaki ilişki, gecikme (ms).
- [ ] **Tokenizer şişmesi:** her model için TR/EN token oranı.
- [ ] **Veri verimliliği eğrisi:** Türkçe demo sayısı 0 / %10 / %25 / %50 / %100 iken başarı.
- [ ] **Faz metrikleri:** `eval_policy.py`'deki faz metrikleri. Hata dilden mi (yanlış nesneye gidiyor), yürütmeden mi (doğru nesneyi düşürüyor)?

## 5. Altyapı
- [ ] `libero` ortamını kur, Türkçe talimatla çalışan bir değerlendirme sarmalayıcısı yaz (`eval_policy.py`'ye `--instruction-lang` / `--instruction-file` ekle).
- [ ] Talimatı eğitimde rastgele dil ya da ifadeyle değiştiren bir veri yükleyici (LeRobot task alanı).
- [ ] Modal eğitim yapılandırmaları: kol başına bir `configs/training/*.yaml`, koşu adları sürümlü.
- [ ] Sonuç toplama betiği: tüm koşular → tek CSV → tablolar ve grafikler.
- [ ] Tohum ve sürüm sabitleme: her koşunun yapılandırması, veri sha256'sı ve çeviri modeli kaydedilsin (`devir_lib` manifest mantığı yeniden kullanılabilir).

## 6. Sıralama (öneri)
1. LIBERO kurulumu + K0 tabanını SmolVLA ile çoğalt (literatürdeki ~%97'ye yakın mı?).
2. MT-TR çevirisi → K1 ve K2. En ucuz kollar, makalenin ilk tablosu bunlardan çıkar.
3. HUM-TR test seti (paralel yürüyebilir, insan emeği gerekiyor).
4. K3, K4, K5 ince ayarları (Modal).
5. Ses kolları S1, S2, S3 (hat büyük ölçüde hazır).
6. K6, K7, K8 (yöntem katkısı; zamana göre).
7. Kendi görevimizde (MahutKol) en iyi kolların tekrarı.
8. Yazım.

## 7. Açık sorular
- Hangi Türkçe bilen omurga? Modal bütçesine ve LeRobot desteğine bakmak lazım.
- HUM-TR için kaç yazar, kaç ifade?
- Hedef dergi ya da konferans: ACL/EMNLP (dil odaklı) mı, ICRA/CoRL (robot odaklı) mı?
- Türkçe LIBERO çevirisini ayrı bir veri kümesi olarak yayınlayacak mıyız?

---

## Güncelleme (2026-11-21): bütçe ve sıra kararları
- **Bütçe:** en az harcama, basitten zora doğru. Bir aşama anlamlı sonuç vermeden sonrakine geçilmez.
  - **Aşama 0 (0 $, yerel):** omurga ön testi (`scripts/other/backbone_pretest.py`). Tamamlandı (PaliGemma hariç).
  - **Aşama 1 (0 $, yerel çıkarım):** hazır LIBERO checkpoint'leriyle K0, K1, K2 (eğitim yok, yalnızca değerlendirme).
  - **Aşama 2 (~20 $):** SmolVLA ile K4 (TR+EN karışık), 1 tohum, LIBERO-Goal.
  - **Aşama 3:** sonuç umut verirse 3 tohum, K3 ve K5. Diğer kollar ve büyük modeller gerektiğinde.
- **Talimat yazarları:** 5–6 arkadaş, kılavuz `docs/real/TALIMAT_YAZIM_KILAVUZU.md`. Önce yalnızca LIBERO-Goal'ın 10 görevi.
- **Yayın yeri:** hocanın kararı; bizim tarafta açık iş yok.

### Omurga ön testi sonuçları (yerel, 50 soru, TR ve EN)
| VLA | Omurga | Token şişmesi (TR/EN) | VQA EN | VQA TR | Açık |
|---|---|---|---|---|---|
| SmolVLA | SmolVLM2-500M | 2.01 | 0.56 | 0.32 | 0.24 |
| Qwen3-VL tabanlı | Qwen3-VL-2B | 1.51 | 0.58 | 0.50 | 0.08 |
| π0.5 | PaliGemma-3B (mix-224) | 1.21 | 0.68 | 0.62 | 0.06 |

Not: PaliGemma "mix" sürümü çok dilli VQA ile ince ayarlı; π0.5'in kullandığı taban (pt) sürümü değil. Yani π0.5 içindeki omurganın Türkçesi bundan zayıf olabilir.

---

## Güncelleme (2026-12-04): 6 makalenin tam metninden çıkan işler
Kaynak: `literatur.md` "Tam metin okuma notları (2026-12-04)", fikir notu `fikir_gorev_eslestirici.md`. Hepsi öneri; karar verilmedi.

**Katkı iddiası düzeltmesi:** "ilk insan yazımı test seti" yalnız Türkçe için doğru; insan yazımı İngilizce set var (2610.10526, 363 ifade). Kapalı listeye eşleme İngilizcede denenmiş (2610.19438 Ek M, yalnız erişim doğruluğu); eşleyici fikri "ilk" diye yazılmamalı.

### Ücretsiz (yerel, 0 $)
- [ ] **Eşleyici çevrimdışı testi, İngilizce:** LIBERO-Para (4.092 etiketli ifade, MIT, HF `HAI-Lab/LIBERO-Para`) ve 2610.19438 ifade setleri üzerinde önce Ek M'nin trigram/gömme sayılarını yeniden üret (Spatial yapısal %63–76), sonra E1/E2/E3. Hücre bazında raporla (eş anlamlı nesne, dolaylı eylem).
- [ ] **Eşleyici çevrimdışı testi, Türkçe:** elimizdeki `data/real/<suite>_tr.json` + LIBERO-Para'nın makine çevirisi Türkçe hâli (MIT izin veriyor). Spatial'ı ayrı raporla (en zor).
- [ ] **GSR-SmolVLA kolu:** HF `AutoLab-SJTU/GSR` içindeki GSR-SmolVLA-LIBERO checkpoint'ini indir, lerobot 0.4.4 ile çalışıyor mu kontrol et, sonra libero_goal'da K0/K1/K2/K9 (yalnız Goal'da eğitilmiş).
- [ ] **Dil payı:** mevcut sonuçlara (K0 − K9)/K0 sütunu ekle (2610.19438 ölçüsü; margin'in normalize hâli).
- [ ] **Seçim / tamamlama ayrımı:** değerlendirmede kavrayıcının hedef nesneye 10 cm yaklaşıp yaklaşmadığını kaydet (2611.24076). Türkçe hatası "yanlış görev" mi "doğru görev, bitmedi" mi ayrılır. Bölüm 4'teki "faz metrikleri" maddesinin somut hâli.
- [ ] **Uydurma kelime kontrol kolu:** nesne yuvasına anlamsız kelime (SC_nonce); eş anlamlı kolların doğru seçiminin anlamdan geldiğini gösterir.

### HUM-TR protokolü
- [ ] Rephrase Before You Act protokolünü uyarlamayı değerlendir: yazar görev videosunu izler, "çocuğa / yetişkine / robota nasıl söylerdin" diye 3 ifade yazar, kanonik cümleyi görmez, yazım hataları korunur. `docs/real/TALIMAT_YAZIM_KILAVUZU.md` ile karşılaştır.

### İstatistik
- [ ] Kollar arası kıyas eşleştirilmiş olsun (aynı başlangıçlar): McNemar veya talimat başına işaret çevirme permütasyon testi; çoklu kıyasta Holm. Örneklem birimi talimat (bölüm değil) olarak tanımlansın (2610.10526).
- [ ] Sonuçları açık döngü skoruyla değil kapalı çevrimle raporla (2611.24076: açık döngü kazancı kaçırabiliyor).

### Maliyetli (önce maliyet hesabı, sonra onay; aylık bütçe 30 $)
- [ ] **Yeniden ifadeli LoRA kıyas kolu** (2610.19438: OpenVLA'da ~1 saat): Türkçe ifadelerle. SmolVLA'da VLM donuk olduğu için kurulum farklı; önce yöntem, sonra maliyet.
- [ ] **İsim çeşitlendirme + yalnız konektör eğitimi** (2611.24076, ~4 GPU saati): SmolVLA'da karşılığı (ayrı konektör yok) önce belirlenmeli.

### Okuma
- [ ] 2606.12299 (Learning What to Say to Your VLA) tam metin: konformal reddetme, eşik seçimi sorusu (fikir notu §9-1).
