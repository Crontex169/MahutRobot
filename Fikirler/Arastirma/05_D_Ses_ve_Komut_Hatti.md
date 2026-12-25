# D. Ses ve komut hattı

> 1–4. başlıklar araştırma aşamasının, 5. başlık ("MahutKol için anlamı") fikir yürütme aşamasının ürünüdür.
> Etiketler: `[Kaynak]` · `[Sonraki çalışma]` · `[Çıkarım]`. Erişim: **TM** tam metin, **Ö** özet.

## 1. Temel kaynaklar

### 1.1 ASR

**Whisper** — Radford ve ark., 2022, [arXiv:2212.04356](https://arxiv.org/abs/2212.04356) (Ö). 680.000 saat çok dilli zayıf etiketli sesle eğitilmiş; sıfır atışta çoğu standart kıyasta rekabetçi. `[Kaynak]`

**faster-whisper / CTranslate2** — [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) (README okundu). Aynı doğrulukta 4 kata kadar hızlı iddiası; tabloda hız ve bellek var, WER yok. Xeon'da küçük model: openai/whisper fp32 10dk31sn / 3101 MB; faster-whisper int8 2dk04sn / 995 MB. `[Kaynak]` int8 ile float16 arasında WER farkını ölçen hakemli kaynak **bulamadım**. Doğruluk eşitliği iddiası ölçülmemiş. `[Çıkarım]`

**Whisper-Small Türkçe karşılaştırması** — Mercan ve ark., 2023, [arXiv:2307.04765](https://arxiv.org/abs/2307.04765) (Ö). Common Voice 11 Türkçe ile ince ayar: Whisper-Small WER 0,16; Wav2Vec2-XLS-R-300M WER 0,28. Çağrı merkezi kayıtlarıyla ek test. `[Kaynak]`

**Polat ve ark., LoRA ile Türkçe Whisper** — Electronics 13(21), 2024, [DOI](https://doi.org/10.3390/electronics13214227) (Ö). Beş Türkçe veri kümesi; LoRA ince ayarla WER "en fazla %52,38" azalma (en iyi durum). Türkçe sorunları: sondan eklemeli yapı, zengin morfoloji, lehçe çeşitliliği. `[Kaynak]`

**Türkçe Whisper model kartları** (hakemsiz, kendi bildirimi; karşılaştırılamaz):
- [selimc/whisper-large-v3-turbo-turkish](https://huggingface.co/selimc/whisper-large-v3-turbo-turkish): Common Voice 17; değerlendirme WER 18,92 (arama özeti; verinin %25'i ile eğitim). `[Kaynak, hakemsiz]`
- [oguzhangokboru/whisper-large-v3-tr](https://huggingface.co/oguzhangokboru/whisper-large-v3-tr): Common Voice Scripted Speech 25.0 Türkçe, WER 0,0880 (README). `[Kaynak, hakemsiz]`
- [BuzzASR/turkish](https://huggingface.co/BuzzASR/turkish): WER 13,91 (CV25), 7,99 (FLEURS); üretici bildirimi. `[Kaynak, hakemsiz]`

### 1.2 Halüsinasyon

**Barański ve ark., 2025**, [arXiv:2501.11378](https://arxiv.org/abs/2501.11378) (Ö + arama). large-v3 ile 300.000+ konuşmasız kayıt: 121.378 halüsinasyon (%40,3), bunların 11.049'u (%9,1) döngü. Yinelenen 1.270 çıktı tüm halüsinasyonların %67,08'ini oluşturuyor; "Bag of Hallucinations" sonradan temizleme bu yinelemeden yararlanıyor (ikinci aşamada tam metinden düzeltildi). `[Kaynak]`

**Hallucination Space Projection** — Abbasihafshejani, Jadliwala, 2026, [arXiv:2609.04561](https://arxiv.org/abs/2609.04561) (Ö). Eğitimsiz çıkarım zamanı düşük ranklı izdüşüm; konuşmasız kıyaslarda ortalama HR %31,31→%2,44. `[Kaynak]`

**Careless Whisper** — Koenecke ve ark., 2024, [arXiv:2402.08021](https://arxiv.org/abs/2402.08021) (Ö). Transkriptlerin kabaca %1'inde özgün seste olmayan cümleler. Konuşma gerektiren görüşme verisi; kısa komut değil. `[Kaynak]`

### 1.3 VAD

**Window Size Versus Accuracy** — McKinnon ve ark., 2026, [arXiv:2601.17270](https://arxiv.org/abs/2601.17270) (Ö + arama özeti). RMS, WebRTC, Silero. En iyi MCC değerleri sırasıyla 0,11 / 0,41 / 0,72 (arama özetinden); küçük veri (1,1 saat). `[Kaynak]`

**Silero VAD** — [snakers4/silero-vad](https://github.com/snakers4/silero-vad). faster-whisper'da `vad_filter` seçeneğiyle gömülü. `[Kaynak: faster-whisper README]`

### 1.4 Doğal dil → robot komutu

**Precise Robot Command Understanding** — Huo ve ark., 2026, [arXiv:2604.04233](https://arxiv.org/abs/2604.04233) (TM). HuRIC (656 örnek, 16 eylem çerçevesi). Tam eşleşme / JSON benzerliği: dil modeli (ince ayarlı) %36,4 / %72,3; grammar NLU %21,21 / %42,25; **hibrit %48,48 / %88,07**; ince ayarsız API %0. Doğrulama + düzeltme döngüsü. `[Kaynak]`

**Grammar Prompting** — Wang ve ark., NeurIPS 2023, [arXiv:2305.19234](https://arxiv.org/abs/2305.19234) (Ö). BNF ile DSL üretimi; birkaç örnekle sınırlı. `[Kaynak]`

**Seeing, Saying, Solving** — Choe ve ark., 2025, [arXiv:2505.13376](https://arxiv.org/abs/2505.13376) (kayıt açıldı; aşağıdaki sonuç yalnızca arama özetinden, abstract'ta yok): gramerin prompt içinde verilmesi, zorlamalı kısıtlamadan daha yüksek skor (Gemma 3 27B). `[Kaynak, arama özeti]`

**Türkçe NLU** — Şahinuç ve ark., SIU 2020 ([DOI](https://doi.org/10.1109/SIU49456.2020.9302308)): Çoklu BERT, Türkçe ATIS intent %89 / slot %88 F1 (arama özeti). Büyük (TJEECS 2023, [PDF](https://aj.tubitak.gov.tr/elektrik/issues/elk-23-31-5/elk-31-5-6-2303-50.pdf)): Türkçe NLU'da az veri; slot F1'de +7 puan. Zemberek ve [zeyrek](https://pypi.org/project/zeyrek) (alfa) morfoloji araçları. `[Kaynak, Ö]`

### 1.5 Belirsizlik ve açıklama isteme

**KnowNo** — Ren ve ark., CoRL 2023, [arXiv:2307.01928](https://arxiv.org/abs/2307.01928) (Ö + arama). Konformal tahminle LLM planlayıcı için istatistiksel teminatlı "bilmiyorum" seti; yardım ihtiyacını temel yöntemlere göre %10–24 azaltıyor. `[Kaynak]`

**VoicePilot** — Padmanabha ve ark., 2024, [arXiv:2404.04066](https://arxiv.org/abs/2404.04066) (Ö + arama). Yardımcı besleme robotu, 11 yaşlı katılımcı; bazı komut hatalarının Whisper kaynaklı olduğu izlenmiş. `[Kaynak]`

## 2. Eksikler ve kötü olduğu yerler

- **Kısa Türkçe komut ölçümü bulamadım.** Tüm WER'ler genel konuşma (Common Voice, FLEURS); "kırmızı küpü yeşil silindirin sağına koy" tipi sınırlı kelime setinde ölçüm yok. `[Çıkarım]`
- Morfoloji: Yüksek sondan eklemeli yapı ASR'de bilinen zorluk (Polat 2024). `[Kaynak]`
- Karşılaştırılamaz kart değerleri: farklı CV sürümleri, kısıtlı/yanlı alt kümeler, farklı normalizasyon. `[Çıkarım]`
- Sessizlik ve gürültü: Konuşmasız seste %40,3 halüsinasyon (2501.11378). `[Kaynak]`
- Enerji VAD gürültü altında zayıf: en iyi MCC 0,11 (RMS), Silero 0,72 (küçük veri, 2601.17270). `[Kaynak]` Silero düşük hatırlama eğilimli olabilir (ICAIIT 2025; PDF otomatik erişimde açılamadı, **doğrulanamadı**).
- Whisper güven değerleri: `no_speech_prob` ve `avg_logprob` eşikleri (varsayılan 0,6 ve −1,0) güvenilirliği tartışmalı; hakemli kalibrasyon çalışması Whisper kısa komut için **bulamadım**. `[Çıkarım]`
- `initial_prompt` ve hotwords ile alan sözcüğü yönlendirme: Türkçe etkisini ölçen çalışma **bulamadım**. `[Çıkarım]`
- Komut ayrıştırma: Hibrit bile tam eşleşmede %48,48 (İngilizce, 656 örnek); ince ayarsız LLM ham JSON'da başarısız olabilir. `[Kaynak]`
- Türkçe NLU verisi az; ATIS tabanlı çeviri. `[Kaynak]`

## 3. Çözüm girişimleri

| Sorun | Çalışma | Sonuç | Açık |
|---|---|---|---|
| Türkçe WER | LoRA / tam ince ayar | Azalma büyük ama koşula bağlı | Kısa komut ve robot sözcüğü verisi yok |
| Halüsinasyon | VAD + BoH (2501.11378); izdüşüm (2609.04561) | HR büyük ölçüde düşüyor | Türkçe ve komut bağlamı yok |
| VAD | Silero, WebRTC, hysteresis | Silero en iyi, hysteresis WebRTC'ye yarıyor | Kısa komut sınıfı; Türkçe veri |
| Yapılandırılmış çıktı | Hibrit LLM + validator; GBNF | Biçim garantisi; anlam hatasını çözmez | Küçük Türkçe modelde kanıt yok |
| Belirsiz komut | KnowNo, doğrulama döngüsü | Yardım azaltma, teminat | Sesli ASR belirsizliğiyle birleştiren çalışma bulamadım |

Rule-based ile küçük LLM + GBNF'nin **Türkçe, kapalı küme robot komutunda** kıyası **bulamadım**. `[Çıkarım]`

## 4. GitHub taraması

Tarih: 2026-11-09.

| Repo | Ne yapıyor | Canlılık | Sonuç/kanıt | Sorunlar | Tekrar üretim |
|---|---|---|---|---|---|
| [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) | CTranslate2 Whisper | Son commit 2026-11-06; 26.622 yıldız; 20 açık | README hız/bellek tabloları | #587 large-v3'ün v2'den kötü sonuç vermesi; #1179 batched kalite düşüşü; #10 openai/whisper ile fark | Geniş kullanım; WER eşitliği belgelenmemiş |
| [snakers4/silero-vad](https://github.com/snakers4/silero-vad) | VAD | Son commit 2026-10-22; 10.622 yıldız | Üretici karşılaştırma tablosu | #515 V5.1 sonrası algılama sorunu; #682 onnxruntime düşük skor | Yaygın; bağımsız kısıt 2601.17270 |
| HF Türkçe Whisper fine-tune'ları (selimc, oguzhangokboru, BuzzASR) | Türkçe ince ayar | Sürekli yeni kart | Kendi bildirdikleri WER | Karşılaştırma protokolü yok | Bağımsız tekrar bulamadım |

Türkçe robot komutuyla sesli hat yayınlayan çalışan bir repo **bulamadım** (sorgular Arama Günlüğü'nde).

## 5. MahutKol için anlamı

> İkinci aşama. `[Doğrulandı]` = kaynak yeniden açıldı.

**Araştırma notunda düzeltme.** §1.2'de 2501.11378 için yazılan "%67,08 azalma" yanlış aktarımdı. Makalede %67,08, birden çok kez görülen 1.270 çıktının **tüm halüsinasyonlardaki payıdır** `[Doğrulandı]`; BoH'un azaltma oranı değildir. §1.2 düzeltildi. %40,3 ve %9,1 değerleri doğrulandı.

**Ses hattının başarısı WER ile değil, komut doğruluğuyla ölçülmeli.** Kartlardaki %8–19 WER'ler genel konuşma için. Örnek: %16 WER (Whisper-small, CV 11) ve 6 sözcüklü komutta tüm sözcüklerin doğru olma olasılığı, bağımsızlık varsayımıyla 0,84⁶ ≈ %35'tir. Ama ayrıştırıcı yalnızca slot sözcüklerine ve bulanık eşleşmeye bakıyor, alan istemi de var. Yani bu sayı tahmin değil, WER'in neden yanlış ölçü olduğunun gösterimidir. Asıl ölçüt: tüm slotları doğru komut oranı ve yanlış kabul oranı (→ F6). `[Çıkarım]`

**Daha önemli bir risk: gürültüden geçerli komut üretmek.** Parçalar literatürde ayrı ayrı var; birleşimi bizim hatta özgü `[Çıkarım]`:
1. `stt_engine.py` `initial_prompt` olarak **geçerli robot komutlarının kendisini** veriyor.
2. large-v3'te konuşmasız seste %40,3 halüsinasyon `[Doğrulandı]` (bizim model `base`, koşullar farklı).
3. `audio_recorder.py` enerji VAD modu RMS 0,02 eşiğiyle tetikleniyor.
4. Ayrıştırıcı bulanık eşleşmeyle komut tamamlıyor.

Zincir tamamlanırsa gürültüden çalışan bir komut çıkar. `vad_filter=True` bu riski azaltır ama sıfırlamaz. Simülasyonda zararsız, gerçek kolda güvenlik sorunudur. Ölçümü kolay: 200 konuşmasız klipte üretilen geçerli komut sayısı (→ F6).

**Onay akışı ASR güvenini görmüyor.** `transcribe()` segmentlerden yalnızca `start/end/text` döndürüyor; `avg_logprob`, `no_speech_prob`, `compression_ratio` atılıyor. `needs_confirmation` yalnızca bulanık eşleşme skorundan geliyor. Değişiklik birkaç satır (→ F6). Bu sinyallerin kısa Türkçe komutta kalibre olup olmadığı bilinmiyor; önce ölçülmeli.

**LLM tabanlı ayrıştırıcı önerilmiyor.** Komut uzayı 336 elemanlı ve kapalı. 2604.04233'teki hibrit başarı açık uçlu görev için. Kural tabanı burada doğru araç. LLM ancak serbest konuşma ayrı bir hedef olursa düşünülmeli.

**Whisper ince ayarı şimdi gereksiz.** Önce `base/small/medium/large-v3-turbo` karşılaştırılmalı. Varsayılan `base`; literatürdeki Türkçe ölçümler `small` ve üstü. Bellek sıkıntısı görünmüyor (SmolVLA + SAPIEN + masaüstü tepe 1860 MiB, `YAPILANLAR.md` §16); ASR modelleri eklenince ne olacağı ölçülmedi.

**En yakın işler (bu aşamada).** Türkçe sesli beş eksen kol çalışması (MFCC + YSA, Marmara Fen 2018, özet açıldı) ve yalnızca başlığı görülen bir fabrika kobot makalesi. Whisper + LLM + kol için Türkçe çalışma bulamadım. VLAS (2502.13508) sesi doğrudan modele veriyor; Türkçe değil ve bizim hattın alternatifi olarak kapsam dışı.
