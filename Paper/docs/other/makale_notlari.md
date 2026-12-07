# Makale notları: kataloğun her makalesi için kısa önemli notlar

Oluşturma: 2026-12-04. Kaynak: `kaynaklar/<arxiv_no>.txt` tam metinleri (109 makale). ★★★ ve ★★ için tam metin seçici okundu (özet, katkılar, ana tablolar, dil ablasyonları, sınırlamalar); ★ için yalnızca özet + giriş. Notları alt ajanlar yazdı, birkaç sayı tam metne karşı kontrol edildi (hepsi değil): bir sayıyı makaleye yazmadan önce tam metinden doğrula.

**Nasıl kullanılır:** önce `kaynak_katalogu.md` satırı → burada `### <arxiv_no>` bloğu → gerekirse `grep -n -i "<terim>" kaynaklar/<arxiv_no>.txt`. Blok alanları: **Ne**, **Bulgu**, **Bizim için**, **Dikkat**, **Kod/veri**. Başlıktaki ★ güncel katalog önemi; bölümler (★★★/★★/★) ilk önem sırasına göre gruplanmış. Aşağıdaki ★ ve katalog düzeltmeleri 2026-12-04'te kataloğa uygulandı.

## Öne çıkanlar (parti özetleri)

- **Öncül uyarısı:** 2610.19438 Ek M kapalı listeye en yakın komşu eşlemeyi İngilizcede zaten denemiş (%95.5, Spatial yapısal %63–76); CoBoVLA da "en yakın orijinal talimat" alternatifini adıyla anıyor. Katkı iddiası = dil ötesi (Türkçe) + reddetme + kapalı çevrim + insan yazımı test; "kapalı küme eşleme" tek başına yeni değil.
- **Mekanizma kanıtı zinciri:** LIBERO Tablo 3 (cümle gömmesi ≈ görev kimliği), CoBoVLA (doğru kod → %91, yanlış kod → 0), 2611.24076 (eğitim kelimesinin vektörü tamamlamayı 158 → 244/250), Rephrase (hot plate → stove +45) hepsi "eğitim cümlesini geri ver" fikrini destekliyor; yanlış eşleme ise sıfır başarı → reddetme şart.
- **Hazır test/kıyas setleri:** LIBERO-Para (MIT, 4.092 ifade → TR-Para), LangGap (MIT, reddetme seti), LIBERO-PRO "görev" bozulması, GSR-SmolVLA checkpoint (MIT, eğitimli kıyas), Rephrase insan yazımı protokolü (Türkçe test için şablon).
- **İstatistik:** Yunanca (2609.07470) ve Rephrase görev birimli işaret çevirme testi kullanıyor; SmolVLA'nın kendi LIBERO sayıları görev başına 10 deneme ve başka makalelerde Goal 44–92 arası → kendi K0 tabanımızı GA ile raporlamalıyız, literatür SmolVLA sayılarına dayanmamalıyız.
- **★ önerisi:** 2611.24076 (tek checkpoint, 2 görev, atölye) ve LIBERO-Plus (SmolVLA/π0.5 yok, dil boyutu ikincil) ★★'ye inebilir; 2610.19438 Ek M nedeniyle listenin en kritik makalesi (öncül), ★★★ kalmalı ve ilgili çalışmalarda ayrıca tartışılmalı.
- **Goal = dilin karar verdiği tek suite, üç bağımsız kanıt:** RSS'te boş talimat π0.5 11.4 / π0 4.6; "Encoded but Not in Control"da rastgele cümle π0.5 98.0→11.7; MINERVA'da görev-ID permütasyonu Goal'u tam 10.0'a düşürüyor. Bu üçü `empty`/K9 kollarımız için dış referans tablosu olur. 2610.06235, 2609.03715 ve 2601.04052 **★★★'e yükseltilmeli**.
- **ReLI Tablo 4 çevirmen kaskadına karşı sayısal argüman:** MT→EN, yapılandırılmış eşlemeye göre IPA −5.35 / TSR −7.59. Red/onay kapısı kaldırılınca TSR −18 ile −22. Türkçe IPA 93.8. Trans-to-task'ta hem "çeviri yetmez" hem "reject şart" için atıf; ★★★ olabilir (navigasyon olduğu not edilerek).
- **"Bring the Apple" en yakın eğitimsiz önceli:** LLM ön filtresi + donmuş VLA; LIBERO-Goal'da insan paraphrase düşüşü π0 91.5→78.5, OpenVLA 77.5→58.2. Bizim fark: kapalı listeye kanonik eşleme + red + Türkçe. Related work'te mutlaka karşılaştırılmalı (★★★).
- **TransferLangLfP (2020):** donmuş çok dilli gömmeyle 16 dilde OOD talimat 56.0 (öğrenilmiş dil 27.94). Gömme-NN eşleyicimizin tarihî öncülü ve "aynı davranış kümesine daha çok yol" çerçevesi bizimkiyle aynı.
- **Seviye düşürme adayı:** OpenVLA, π0, SmolVLM ve Qwen-VLA'da çok dilli/dil temellendirme sayısı yok, yalnız model atfı için gerekli (★ yeterli). VLA-Adapter satırındaki "LIBERO-Para 98→47" bilgisi bu makaleden değil, düzeltilmeli. Prompt şablonu (`instruction.lower()`) eşleyici çıktısı için önemli.
- **Goal'da dil gerçekten belirleyici, bağımsız kanıt:** LIBERO-CF Tablo 1'de dil kaldırılınca Goal başarısı π0.5 %10.2, OpenVLA-OFT %10.0, π0 %3.4 (diğer süitlerde %50–98). `empty` kolumuz ve Goal'u ana süit seçmemiz için doğrudan atıf (2602.17659).
- **VLA kendisi reddetmez, ret dışarıda olmalı:** ICBench'te çelişkili talimatla π0.5 Goal'da hâlâ %90–94 başarı (2603.06001); SAT-Bench'te OpenVLA eylem duyarlılığı ~%6–8 (2609.13458). Kapalı liste + ret tasarımımızı güçlü biçimde destekler.
- **VISA (2609.13458) en yakın emsal ve metrik kaynağı:** VLA'yı değiştirmeyen allow/defer kapısı, min(safe-defer, normal-pass) metriği ve paraphrase-deltasının 95. persentiliyle eşik kalibrasyonu; ret değerlendirmemizde benimsenmeli. ★★ → **★★★** önerisi.
- **Protokol tuzağı:** LIBERO-PRO resmî eval kodu talimatı BDDL'deki `:language` yerine dosya adından okuyor (issue #14, 2609.39971 Ek B). Kendi Türkçe/SC_* kollarımızda politikaya giden talimatı logla ve birim testle doğrula. Bu makale de ★★ → ★★★ hak ediyor (paraphrase hücresi N=500 π0.5 Goal 94.6 vs ID 96.4 + bu bulgu).
- **Düşürülebilir:** CAST (2508.13446) ağırlıkla navigasyon, sayılar şekilde, yeniden eğitim ister → ★; Bring Back Language (2611.18891) dil izleme/çok dillilik ölçmüyor, yalnızca "π0.5 VQAv2 8.22" atfı için ★.
- **DROM (2609.37348) ★★★'e yükselmeli:** "MiniLM gömme + konformal (α=0.1) + LLM yedeği" bizim eşleyici/reddetme hattının neredeyse aynısı. OOD 100/100 yakalanıyor, ama geçerli isteklerin yalnız %36.67'si singleton oluyor. Bizim kapsam ve reddetme ölçümlerimiz için doğrudan karşılaştırma tabanı.
- **SayCan'in "BC USE" ablasyonu (2204.01691):** gömmeyle en yakın bilinen komuta izdüşürme tek ilkellerde %60, bileşiklerde %0. Gömme NN eşleyicimizin klasik öncülü ve taban çizgisi; ilgili bölümde atıf yapılmalı (★★★ hak ediyor).
- **LFP (2606.12299) ★★★'e yükselmeli:** donuk π0.5-LIBERO'ya yalnız dil girdisiyle müdahale ediliyor; konformal reddetme zararlı müdahaleyi %38.92'den %9.31'e indiriyor. "Ne zaman dokunmamalı" için en güçlü emsal. Ancak LFP eğitiliyor, yani tamamen eğitimsiz değil.
- **LIBERO-MOR (2611.28867):** donuk checkpoint ve yalnız değerlendirmede dil bozulması (paraphrase / typo-ASR / çeldirici), π0.5 dahil. Kurulumu bizimkine en yakın benchmark; çeldirici cümlede bazı VLA'lar %0.4 RR'ye çöküyor. Paraphrase parametreleri kopyalanabilir.
- **Statistical Precipice:** tabakalı bootstrap GA'yı K0−K9 marjına uygulayın; IQM ise ikili başarıda anlamsız. Survey (2405.13245) ★'a düşürülebilir: sayı ve çok dillilik içeriği yok, yalnızca konumlandırma cümlesi için işe yarıyor.
- **Speech-π0.5 (2610.33866):** LIBERO'da ASR kaskadı uçtan uca konuşma modelinden *daha başarılı* (95,6 vs 89,2). Kaskadın bedeli yalnızca ~200 ms gecikme. Bu, eğitimsiz kaskad tasarımımızı doğrudan destekliyor. Katalog satırı düzeltilmeli; ★★ yerine ★★★ hak ediyor, çünkü aynı π0.5 + LIBERO kurulumunu kullanıyor.
- **VLAS (2502.13508):** Serbest ASR transkripti VLA'yı CALVIN'de 3,80'den 3,13'e düşürüyor. Kapalı listeye eşleme bu kaybı emebilir; "ASR + matcher" kolu için motivasyon ve karşılaştırma tabanı.
- **Whisper (2212.04356):** Fleurs Türkçe WER base 27,5, small 15,9, large-v2 8,4. Demo için en az small gerekiyor. Halüsinasyon riski reddetme seçeneğini gerekçelendiriyor.
- **SO-101 Bench (2610.36420) ve SO-101 benchmark (2606.08881):** İstatistik raporlama örnekleri (bootstrap GA, MMRV). Dil temellendirme görevinde SmolVLA %5, π0.5 %10 (gerçek kol). "LLM yüksek seviye + öğrenilmiş politika" sonucu tasarımımıza paralel. 2610.36420 ★★★'a yükseltilebilir.
- **2411.14198:** "Türkçe eklemeli olduğu için zor" açıklaması desteklenmiyor; açık veri miktarıyla (byte-premium) açıklanıyor. Katalog satırı düzeltilmeli. Cetvel'in MT görevi en→tr yönünde olduğu için K2 çevirmen seçimine doğrudan kanıt değil; ★ düşürülebilir.
- **2605.21242 (To Select or not to Select):** kapalı taksonomide ~133M'lik mpnet+MiniLM topluluğu %83.5 ile Kimi K2 (%72.0) ve GPT-OSS-120B'yi (%71.5) geçiyor; embedding eşleştirici ana fikrimizi destekler, ★ yükseltilebilir (★★). Yalnız 200 örnek, sentetik veri.
- **2610.10178 + 2609.07474 + 2601.15197:** dil duyarlılığı mekanistik olarak sınırlı; eş anlamlı değişim zayıf etkili, boş/yönel bozulma güçlü; dil çoğu zaman baskın ipucu. K0−K9 marjı ve Goal suite seçimimizi destekler.
- **2610.05818 + 2610.11952 + 2510.16756:** VLA kendi başına reddedemiyor ve olumsuzluğu işlemiyor (π0.5 olumsuz başarısı %2.60); reject kararı VLA dışında verilmeli. NegaAlign ★★ olabilir.
- **2611.28803 (DeRail):** LIBERO-Goal-Switch ile bölüm ortası talimat değişimi benchmark'ı; sesli komut düzeltmesi senaryosu için yeniden kullanılabilir. 2608.21407 (Mamba/SmolVLA) 84.7 ± 3.7 değeri K0 sağlaması için doğrulanmalı.
- **Düşürülecekler:** 2603.05883 VerChol (yalnız Tamil, Türkçe sonucu yok, tek yazar çalışma notu), 2501.09747 FAST ve 2501.00593 TR-MMLU (dil tarafıyla ilgisi dolaylı).

## Katalog düzeltmeleri (2026-12-04 kataloğa uygulandı)

- 2606.11906: "10 dil" İngilizce dahil; 9 İngilizce dışı dil (ZH, FR, JA, KO, ES, PT, AR, TH, VI).
- 2509.09372: "LIBERO-Para'da 98→47 (GSR Tablo 2)" bu makalede yok, LIBERO-Para makalesinden geliyor. Bu makalede dil/paraphrase testi yok.
- 2609.03715: Permütasyon dil talimatına değil, MINERVA'nın kendi görev-ID tablosuna uygulanıyor (VLA'larda dil sondası değil). Başlık skoru 95.05; 95.75/95.8 regresyon başlığı sürümü.
- 2609.13458: Önerilen yöntemin adı VISA; makale yalnız teşhis değil, eğitimsiz bir yürütme kapısı da öneriyor (katalog satırı bunu söylemiyor).
- 2211.11736: 2.8k insan etiketi girişte geçiyor (%3.5 × 80k), ama Tablo II'de D_A 5,600 bölüm olarak veriliyor (makale içi tutarsızlık).
- 2606.12299: Tam metin artık okundu; sayılar doğru. "Eğitimsiz" bölümünde dururken LFP'nin eğitildiği not edilmeli.
- 2609.37348: OOD istekler doğrudan reddedilmiyor; boş küme de LLM'e gidiyor ve OOD kararını LLM veriyor (OOD'de LLM 86/100 doğru).
- 2610.33866: "Hata birikimi" iddiası makalede sayıyla desteklenmiyor. Tablo 1'de ASR hattı daha yüksek başarı veriyor (95,6 vs 89,2); avantaj yalnızca 3× gecikme.
- 2508.16431: MT görevi en→tr yönünde; tr→en çevirmen kalitesi için referans değil.
- 2411.14198: Katalogdaki "token'laştırma hizası açıklamaları" yanıltıcı: makale hizayı açıklama olarak *reddediyor*, açığı veri miktarına (byte-premium) bağlıyor.
- 2610.36420: "Hazır politika kutudan çıktığı gibi çalışmıyor" yalnızca motivasyon cümlesi. Makaledeki politikalar benchmark verisiyle ince ayarlı ve ikizde eğitilenler gerçek kolda yeni ortamda çalışıyor.
- 2609.07474: ★ düşük kalabilir ama ipucu-çatışma bulgusu K9 marjı yorumu için ilginç; "derleme" ifadesi eksik, 2 robot politikası deneyi de var.
- 2603.05883: Katalog "Türk dilleri dahil" diyor; makalede doğrulama yalnız Tamil, Türkçe sadece uyarlama çerçevesi.

## ★★★
### 2506.01844 · SmolVLA · ★★★ · §1
- **Ne:** 450M küçük VLA: SmolVLM2'nin ilk N = L/2 katmanı (ilk 16 LLM katmanı), kare başına 64 görsel token, akış eşleme eylem uzmanı (CA/SA dönüşümlü); <30k topluluk bölümüyle (SO100) ön eğitim.
- **Bulgu:** LIBERO (Tablo 2, robot ön eğitimi yok, 0.45B) Spatial/Object/Goal/Long = 90/96/92/71, ort. 87.3; π0 3.3B 86.0. Simülasyon ince ayarında VLM donuk, yalnız eylem uzmanı eğitiliyor; 100k adım, batch 64.
- **Bizim için:** Ana modelimiz. Donuk VLM + yalnız İngilizce LIBERO cümleleri olduğu için Türkçe sinyalin eyleme ulaşması beklenmiyor; ön katmanın (trans-to-task) en çok kazandıracağı model.
- **Dikkat:** LIBERO değerlendirmesi **görev başına yalnız 10 deneme** (suite başına 100 bölüm), GA yok. Omurga belge/OCR ağırlıklı (sınırlılıklarda kendileri söylüyor). Başka makalelerde SmolVLA Goal 72–83 arası raporlanıyor (GSR 72, CoBoVLA 82.8, LangGap 44) → protokol farkı büyük.
- **Kod/veri:** model, kod, veri açık (LeRobot, `github.com/huggingface/lerobot`); LIBERO verisi `physical-intelligence/libero` (1.693 bölüm). Lisans metinde belirtilmemiş.

### 2606.11906 · When Does Language Matter? · ★★★ · §2
- **Ne:** LIBERO'yu Google Translate ile çevirip çok dilli değerlendirme; dil-kritik adımlarda gizli durumu İngilizce referansların en yakın 5 komşusuna kaydıran eğitimsiz yöntem.
- **Bulgu:** İngilizce dışında %30–50 düşüş. π0.5 Goal ~13 → 52–62; OFT Goal kurtarılamıyor (%11–16). Kritik adım vs tüm adım farkı π0.5'te ≤1 puan. 100 hatada ilk geri dönülmez hata: yanlış hedefe gitme %53, kavrama %18.
- **Bizim için:** Eğitimsiz kıyas kolu; hata türü (yanlış görev seçimi) bizim "görevi doğru cümleyle seç" tezini destekliyor. Geri çeviriyle çeviri kalite ölçüsü (%98–99) K2 kolları için kopyalanabilir.
- **Dikkat:** GA, tohum, bölüm sayısı yok; Türkçe yok.
- **Katalog düzeltmesi:** "10 dil" İngilizce dahil; 9 İngilizce dışı dil (ZH, FR, JA, KO, ES, PT, AR, TH, VI).
- **Kod/veri:** belirtilmemiş.

### 2606.15714 · Beyond English (MPCA) · ★★★ · §2
- **Ne:** ZH/FR/RU/AR LIBERO; çevrilmiş COCO-VQA ile ortak eğitim + PCA hizalama (MPCA).
- **Bulgu:** İngilizce merkezli omurgalarda çeviri talimat ≈ boş talimat (OFT Goal 4 dilde ve ∅'de −89). Qwen3-VL-OFT Goal ZH −3, FR −78. Qwen3-VL-GR00T Goal FR/RU/AR: taban 10.5/13.5/22.5 → MPCA 77.5/80.0/92.0, EN 95.3 korunuyor. Kod karıştırma (1–3 anahtar kelime İngilizce) düşüşü azaltıyor.
- **Bizim için:** "∅ sütunu" = bizim `empty` kolu; Türkçe kolu boş talimatla kıyaslamayı zorunlu kılıyor. Anahtar kelimenin sinyali taşıması, isim eşleşmesine dayanan eşleyiciyi destekliyor.
- **Dikkat:** M-CT'de çevrilmiş LIBERO talimatları eğitimde olabilir (Ek D.2 belirsiz) → olası test sızıntısı. GA/tohum/bölüm sayısı yok; 8×A800 yeniden eğitim.
- **Kod/veri:** belirtilmemiş.

### 2609.07470 · Adding Greek to a Cosmos3 VLA · ★★★ · §2
- **Ne:** Mimari değiştirmeden, makine çevirisi Yunanca talimatlarla Cosmos3 politikasının adaptörlerini eğitme (Qwen3-VL-8B kule donuk); 10 hedef × 50 deneme, 3 tohum.
- **Bulgu:** Goal: yalnız EN eğitimi Yunancada 9.0 (yanlış talimat 7.6); iki dilli 48.6/80.2/55.2 (tohum aralığı 31.6). Yunanca hataların %82'si başka görevi başarıyla yapmak. Çevirmen değişince −23.3 puan (EN'de eşdeğer kontroller −3.9/−4.7). LIBERO-10'da doğru 84.6 vs yanlış 82.6 → dil ölçülmüyor.
- **Bizim için:** İstatistik şablonu: birim = görev (n=10), eşli bootstrap + kesin işaret çevirme (n=10'da en küçük p 0.002), K9 benzeri "margin". Çevirmen kırılganlığı (~5×) bizim K2 kollarında birden çok çevirmen denemeyi gerektiriyor.
- **Dikkat:** İnsan yazımı Yunanca yok; 20 karşılaştırmada çoklu test düzeltmesi yok (Ek A'da kendileri söylüyor).
- **Kod/veri:** checkpoint HF `KIEFERSA/Sophea-Nano-Policy-LIBERO-Greek-v1` (3 tohumun en iyisi, 80.2); betikler makaleyle; çevrilmiş korpus yayınlanmıyor (istek üzerine talimat setleri). Lisans belirtilmemiş.

### 2603.28301 · LIBERO-Para · ★★★ · §3
- **Ne:** 10 LIBERO-Goal cümlesinden 4.092 ifade (nesne × eylem ekseni, 43 hücre), PRIDE ölçüsü.
- **Bulgu:** 7 model ort.: orijinal 95, yalnız eylem 82, yalnız nesne 79, ikisi 52. π0.5 yalnız uzman (VLM donuk) 78.6 → 39.1. Hataların %80–96'sı baştan yanlış yörünge (görev tanıma). İnsan denetimi: %99.5 anlam korunuyor.
- **Bizim için:** Eşleyici için hazır etiketli çevrimdışı test seti; Türkçeye çevrilip TR-Para yapılabilir. "Donuk VLM en kırılgan" bulgusu SmolVLA için kötü haber, ön katman için gerekçe.
- **Dikkat:** SmolVLA bu makalede yok. İfadeler Gemini üretimi.
- **Kod/veri:** MIT, HF `HAI-Lab/LIBERO-Para`.

### 2608.02497 · GSR / ParaVLA · ★★★ · §3
- **Ne:** Donuk T5-large ile gerçek talimatı ayrı kodlayıp eylem uzmanını sıfırdan yeniden eğitme (yalnız kanonik Goal demoları).
- **Bulgu:** LIBERO-Para: SmolVLA 4.5 → 49.1 (Goal 72 → 78), VLA-Adapter 46.8 → 70.9, π0.5 73.6 → 75.6. Tanı: parafrazda görev kimliği içte kısmen korunuyor (Retrieval@1 SmolVLA 0.52, π0.5 0.94); SmolVLA'da tek onarım katmanı yok (en iyi %10.5).
- **Bizim için:** Hazır GSR-SmolVLA-LIBERO checkpoint'i = eğitimli kıyas kolu; K0/K1/K2/K9 doğrudan üzerinde koşulabilir. T5 yalnız İngilizce → Türkçede bizim ön katmanımız hâlâ gerekli.
- **Dikkat:** SmolVLA Goal tabanı 72 (resmî 92'nin altında); 8×4090 eğitim; gerçek robot görev başına 5 deneme.
- **Kod/veri:** MIT, `github.com/AutoLab-SAI-SJTU/GSR-ParaVLA`, HF `AutoLab-SJTU/GSR`.

### 2610.10526 · Rephrase Before You Act · ★★★ · §3
- **Ne:** Rollout kanıtından LLM ile 10–20 açık yeniden yazma kuralı damıtıp her talimatı bölüm başında bir kez yeniden yazma; VLA donuk.
- **Bulgu:** π0.5 LIBERO "switch on the stove" %100, "hot plate" %2. π0 (SIMPLER, 12 mühürlü görev) +%16–27 göreli; insan ifadeleri n=363, p<0.0001. π0.5 LIBERO ince ayar içi 93.6 → 97.8 (p≤0.005), ince ayar dışı (LIBERO-90) değişmiyor (p>0.4). Kâhin ifade ID/OOD 21 puanlık farkı neredeyse kapatıyor.
- **Bizim için:** LIBERO'daki kazanç kuralları eğitim kelimesine geri dönüş (hot plate/burner → stove +45, dish → plate +24) = trans-to-task'ın kural tabanlı, kısmi hâli. İnsan yazımı test protokolü (37 kişi, video izleyip yazıyor, yazım hataları korunuyor) Türkçe test seti için şablon. Görev-birimli işaret çevirme testi.
- **Dikkat:** Kurallar İngilizce yüzey biçimleri; reddetme yok; SmolVLA yok; yalnız simülasyon.
- **Kod/veri:** `github.com/sttawm/vla-rephrasing-artifacts` (ifadeler, p-değerleri); lisans belirtilmemiş.

### 2610.19438 · Paraphrase Consensus Is Not Self-Consistency · ★★★ · §3
- **Ne:** Test anında K=4 ifadenin medoid eylemi; yanlış-talimat sondası ve "dil payı"; yeniden ifadeli LoRA.
- **Bulgu:** OpenVLA Spatial: kanonik 85.6, tek ifade 47.6 (−38), medoid 68.8. Dil payı Goal %100 (yanlış talimatla üç model de 0), π0.5 Spatial %27. LoRA (~1 saat) −38 → +2, Goal −36.8 → −4.0.
- **Bizim için:** **Ek M = bizim eşleyicinin İngilizce öncülü:** 10 cümleye en yakın komşu, trigram toplam %95.5, Spatial yapısal %75.7 (gömme %62.9). Yalnız erişim doğruluğu; rollout, reddetme, dil ötesi yok → yenilik iddiamız tam bu boşluk. Dil payı = (K0 − K9)/K0 doğrudan raporlanmalı.
- **Dikkat:** Ek H: bir yazara göre ifadelerin %32'si görevi değiştiriyor. İfadeler LLM üretimi.
- **Kod/veri:** belirtilmemiş.

### 2611.24076 · Meaning Reaches Object Choice but Not Completion · ★★ · §3
- **Ne:** GR00T N1.7 (VLM donuk), Spatial t7/t9; eş anlamlı işaret kelimesinin seçimi ve tamamlamayı ayrı ölçüyor; konektör öncesi token takası.
- **Bulgu:** Eş anlamlılar doğru kaseyi seçiyor (237/250, 223/250), uydurma kelime seçmiyor (0/150); tamamlama t9 %67.6. Konektörden önce işaret kelimesinin vektörünü eğitim kelimesininkiyle değiştirmek tamamlamayı 158 → 244/250 yapıyor. Yalnız konektörü isim çeşitlemesiyle eğitmek eş anlamlılarda 63 → 99.
- **Bizim için:** "Eğitim kelimesini geri ver" fikrinin kapalı çevrim kanıtı (token düzeyinde). Seçim/tamamlama ayrımı ve uydurma kelime kontrolü değerlendirmemize eklenebilir; açık döngü skorunun yanıltıcılığı.
- **Dikkat:** Tek checkpoint, 2 görev, İngilizce; atölye makalesi.
- **Kod/veri:** kendi kodu belirtilmemiş; kullanılan model HF `nvidia/GR00T-N1.7-LIBERO`.

### 2611.22395 · CoBoVLA · ★★★ · §3
- **Ne:** 250M VLA; yalnız aşama 1 (bge-small) dili görüyor ve talimatı ayrık "adım koduna" çeviriyor; aktör dili hiç görmüyor.
- **Bulgu:** Goal 91.4 vs SmolVLA 82.8; LIBERO-Para 81.1 (PRIDE 78.5), SmolVLA %8. Aşama 1 doğru kodu verince başarı %91.0, başka görevin kodunu verince 0 (181'in 175'inde yanlış görevi yapıyor), hiçbir koda düşmeyince %32.9. SmolVLA + parafraz LoRA: Para %8 → 36.5 ama Goal 83 → 67.
- **Bizim için:** Ayrık görev seçimi + donuk aktör = bizim eşleyici + donuk VLA mimarisinin eğitimli kuzeni; Sınırlılıklarda "en yakın orijinal talimatı ver" basit alternatifi denenmemiş olarak anılıyor. Yanlış eşleme = 0 başarı → reddetme seçeneğinin gerekçesi. Protokol uyarısı (task-file language alanı) bizim Goal sözlüğü için kontrol edildi.
- **Dikkat:** SmolVLA sayıları kendi protokolleri, 605M'lik yayımlanmış checkpoint; Para tek tohum; İngilizce.
- **Kod/veri:** belirtilmemiş.

### 2603.00592 · LangGap · ★★★ · §4
- **Ne:** Orijinal sahnelerde eğitimde olmayan 59 yeni LIBERO görevi (nesne/hedef/uzamsal/çekmece eksenleri), IROS 2026.
- **Bulgu:** π0.5 orijinal 93.8, yeni 21.4; hedef değiştirmede 13 görevin hepsinde %0. 56 görevle eğitim yeni görevlerde tabanla aynı (27.5 vs 26.2), orijinalde 93.8 → 85.5.
- **Bizim için:** Eşleyicinin reddetme test seti: bu talimatlar listede yok; en yakın eğitim cümlesine bağlamak robotun yanlış görevi yapması demek → doğru davranış reddetmek. Görev başına 20 bölüm.
- **Dikkat:** SmolVLA orijinal Goal 44 (resmî 92'nin çok altında) → protokol şüpheli.
- **Kod/veri:** MIT, `github.com/YC11Hou/langgap`, HF `YC11Hou`.

### 2306.03310 · LIBERO · ★★★ · §7
- **Ne:** Yaşam boyu öğrenme benchmark'ı; BDDL görevleri, suite başına 10 görev, görev başına tek `(:language ...)` cümlesi, 50 insan demosu.
- **Bulgu:** Tablo 3 (LIBERO-Long, 3 tohum): BERT/CLIP/GPT-2 gömmeleri ile "Task 5" görev kimliği gömmesi arasında anlamlı fark yok (FWT 0.48/0.52/0.46/0.50).
- **Bizim için:** Talimatın işi baştan beri 10 görevden birini seçmek → kapalı listeye eşleme tasarımın doğal karşılığı (makalede alıntılanacak ana kanıt). Goal = sahne sabit, yalnız hedef değişiyor → dili ölçen tek suite.
- **Dikkat:** Orijinal değerlendirme 20 rollout, en çok 600 adım; VLA protokolleri farklı.
- **Kod/veri:** MIT, `github.com/Lifelong-Robot-Learning/LIBERO`.

### 2510.03827 · LIBERO-PRO · ★★★ · §7
- **Ne:** LIBERO'ya nesne, konum, anlamsal (hafif ifade), görev ve ortam bozulmaları; görev başına 50 bölüm.
- **Bulgu:** Goal ort. (OpenVLA/π0/π0.5): orijinal .98/.92/.97, anlamsal .98/.93/.97, görev .00/.00/.00, konum .00/.00/.38. Object'te "xxx" talimatıyla aynı yörünge.
- **Bizim için:** Hafif eş anlamlı ifade zarar vermiyor, ağır ifade (LIBERO-Para) veriyor → ifade şiddetini kontrol etmeliyiz. "Görev" bozulması = LangGap gibi reddetme adayları.
- **Dikkat:** SmolVLA yok; v1 tabloları + v2 metni farklı olabilir.
- **Kod/veri:** kod MIT, veri CC BY 4.0, `github.com/Zxy-MLlab/LIBERO-PRO`.

### 2510.13626 · LIBERO-Plus · ★★ · §7
- **Ne:** 7 boyutlu bozulma benchmark'ı (kamera, robot başlangıcı, dil, ışık, arka plan, gürültü, yerleşim), 10 model, CVPR 2026.
- **Bulgu:** Dil boyutu (LLM yeniden yazma R1–R3) ort. −25.3, OFT 97.1 → 81.5; en büyük düşüş kamera ve robot başlangıcında. Hedef nesne değiştirme ~0 başarı. Boş talimatta OFT Object neredeyse değişmiyor (sayılar yalnız grafikte).
- **Bizim için:** "Modeller dili az kullanıyor" iddiasının büyük ölçekli kanıtı; Object'i ana suite yapmama gerekçesi. LeRobot formatında veri mevcut.
- **Dikkat:** SmolVLA ve π0.5 yok; bölüm başına GA yok.
- **Kod/veri:** HF `Sylvest/libero_plus_lerobot`; GitHub deposunda lisans dosyası yok (katalog kontrolü 2026-12-04).

### 2607.04517 · VLA Grounder · ★★★ · §8
- **Ne:** Donuk VLA önünde Qwen3.5-9B (LoRA) sahne görüntüsü + talimattan VLA'ya oturan kısa komut üretiyor; seyrek başarı ödülüyle GRPO.
- **Bulgu:** VL-Think ort. π0 18.3 → 40.0, OpenVLA 24.4 → 63.9; RL4VLA π0 20.6 → 26.8, OpenVLA 57.0 → 64.0; SO-101 + MolmoAct2 26/50 → 38/50. Maliyet 2×H100 ~80 saat.
- **Bizim için:** "Donuk VLA + metni değiştir" çizgisinin en yakın işi; bizim farkımız kapalı liste, reddetme, Türkçe ve RL'siz (sıfır eğitim maliyeti). Ezberlemiş LIBERO checkpoint'inde RL'in bulacağı en iyi metin büyük olasılıkla eğitim cümlesi → bizim yöntem doğrudan oraya gidiyor.
- **Dikkat:** LIBERO/SmolVLA yok; RL'siz yeniden yazma bazı kategorileri kötüleştiriyor.
- **Kod/veri:** proje sayfası `cognitiveaisystems.github.io/VLA-Grounder`; makale CC BY 4.0, yayımlanacak kod/checkpoint "açık lisansla" denmiş, lisans adı yok.

## ★★
### 2406.09246 · OpenVLA · ★ · §1
- **Ne:** 7B açık VLA (Prismatic: DINOv2+SigLIP görü + Llama 2 7B), 970k OXE demosu, eylemler 256 kutuya ayrık token; LoRA ile ince ayar.
- **Bulgu:** 29 görevde RT-2-X'i (55B) mutlak %16.5 geçiyor. LoRA r=32, parametrelerin %1.4'üyle tam ince ayarla eşit. LIBERO ince ayar (500 deneme × 3 tohum, SR ± SE): Spatial 84.7, Object 88.4, **Goal 79.2**, Long 53.7, ort. 76.5.
- **Bizim için:** Dil temellendirme testi bizim K0/K9'a benziyor: aynı başlangıç durumu, yalnız hedef nesne değişiyor, eşli değerlendirme (Ek B.1.1). LIBERO protokolü (500×3 tohum, standart hata) raporlama için emsal.
- **Dikkat:** Çok dilli/Türkçe değerlendirme yok. "Türkçe zayıf omurga" bizim çıkarımımız, metinde geçmiyor. LIBERO'da başarısız demolar filtrelenmiş, görüntüler 180° çevrilmiş.
- **Kod/veri:** https://openvla.github.io (kod lisansı metinde belirtilmemiş; makale CC BY 4.0).

### 2410.24164 · π0 · ★ · §1
- **Ne:** PaliGemma 3B + 300M flow-matching eylem uzmanı (toplam 3.3B); kendi 7 robot/68 görev verisi + OXE ile ön eğitim, sonra ince ayar.
- **Bulgu:** Dil izleme deneyinde (masa toplama/kurma/market poşeti, görev başına 10 deneme) π0, VLM başlatması olmayan π0-small'dan (470M, DistilBERT dil kodlayıcı) "anlamlı ölçüde" iyi. Sayılar yalnız şekilde (Fig. 9), metinde yok.
- **Bizim için:** "VLM başlatması dil izlemeyi artırır" iddiası var, ama yalnız İngilizce. Ara komutları veren yüksek düzey VLM (π0-HL), bizim eşleyici + donmuş VLA ayrımımıza benzer bir hiyerarşi.
- **Dikkat:** Model boyutu ile VLM başlatması birbirinden ayrılamıyor (yazarlar da söylüyor). LIBERO sonucu yok.
- **Kod/veri:** belirtilmemiş.

### 2504.16054 · π0.5 · ★★ · §1
- **Ne:** π0 + heterojen ortak eğitim (mobil/statik robot, laboratuvar verisi, yüksek düzey alt görev tahmini, web verisi, sözlü talimat); önce FAST token ile ön eğitim, sonra flow-matching ile son eğitim.
- **Bulgu:** Hiç görülmemiş 3 evde mutfak/yatak odası temizliği. Dil izleme testinde 5 nesne var ve hedef bilerek uzağa konuyor, yani komutu anlamayan politika ~%20'de kalır. Web verisi çıkarılınca OOD nesnelerde dil izleme belirgin düşüyor. π0.5 > π0-FAST+Flow >> π0 ("ayrık token eğitimi dil izleme için önemli"). Sayılar şekillerde.
- **Bizim için:** "Şans tabanı ~%20" tasarımı bizim K9/`empty` kollarının mantığıyla aynı, makalede atıf olarak kullanılabilir. Çok dilli test yok, Türkçe davranışı tamamen bizim ölçümümüze kalıyor.
- **Dikkat:** Kendi robotlarında gerçek dünya testi, görev başına 10 deneme. LIBERO yok (π0.5 LIBERO checkpoint'i başka kaynaktan).
- **Kod/veri:** belirtilmemiş.

### 2504.05299 · SmolVLM · ★ · §1
- **Ne:** 256M/500M/2.2B kompakt VLM ailesi. SigLIP (93M veya 400M) + SmolLM2 (135M/360M/1.7B); agresif görüntü token sıkıştırma (pixel shuffle).
- **Bulgu:** 256M model <1GB GPU belleğiyle Idefics-80B'yi geçiyor. LLM-SFT metin verisini (SmolTalk) yeniden kullanmak küçük modellerde görüntüde %6.5, videoda %3.7'ye kadar düşüş getiriyor.
- **Bizim için:** SmolVLA omurgası. Metinde çok dillilik/Türkçe hiç geçmiyor, bu da Türkçe zayıflığı iddiamızı (token şişmesi 2.01 bizim ölçümümüz) destekler. "Çok dilli veri yok" diye atıf yapılabilir.
- **Dikkat:** Çok dillilik eksikliği açıkça yazılmamış, yalnızca hiç bahsedilmiyor.
- **Kod/veri:** Ağırlık, veri ve kod "tamamen açık" deniyor; lisans belirtilmemiş (makale CC BY 4.0).

### 2509.09372 · VLA-Adapter · ★★ · §1
- **Ne:** Robot verisiyle ön eğitim yapılmamış Prismatic-Qwen2.5-0.5B omurgası + Bridge Attention'lı hafif politika (97M). Katman katman VL ve ActionQuery koşullarını eyleme bağlıyor.
- **Bulgu:** LIBERO (görev başına 50 deneme): Spatial 97.8 / Object 99.2 / **Goal 97.2** / Long 95.0, ort. 97.3. Pro sürümü ort. 98.5. Tek tüketici GPU'sunda 8 saatte eğitiliyor.
- **Bizim için:** Prompt şablonu sabit: `"In: What action should the robot take to {instruction.lower()}?\nOut:"`. Eşleyicimizin çıktısı bu kalıba birebir girmeli, büyük/küçük harf zaten düşürülüyor. 0.5B Qwen omurgası SmolVLM'den daha çok dilli olabilir, K1 farkını açıklamada kullanılabilir.
- **Katalog düzeltmesi:** "LIBERO-Para'da 98→47 (GSR Tablo 2)" bu makalede yok, LIBERO-Para makalesinden geliyor. Bu makalede dil/paraphrase testi yok.
- **Dikkat:** Sınırlılıklar bölümü gerçek dünyada genellemenin zayıf olduğunu kabul ediyor.
- **Kod/veri:** https://vla-adapter.github.io/ (lisans belirtilmemiş).

### 2605.30280 · Qwen-VLA · ★ · §1
- **Ne:** Qwen3.5-4B omurgalı tek genelci VLA: manipülasyon, navigasyon, çok gövde. Aşama I'de görüntüsüz metin→eylem (T2A) ön eğitimi var (6 şablon ailesi × 6 robot, ~7.2M yörünge).
- **Bulgu:** Qwen-VLA-Instruct LIBERO'da 97.9 (Base 90.8). Karşılaştırma tablosunda π0.5 97.6, π0 94.4. VLN-CE RxR Val-Unseen SR 59.6.
- **Bizim için:** Çok dilli talimat izleme yalnız omurga özelliği olarak tek cümlede geçiyor ("multilingual instruction following"). Ayrı çok dilli manipülasyon testi yok, Türkçe yok. Talimatlar şablon kelime dağarcığıyla procedurally üretilmiş, yani eğitimde paraphrase çeşitliliği var.
- **Dikkat:** RxR çok dilli bir benchmark ama dil bazında kırılım verilmemiş. LIBERO sonucu suite bazında değil, tek ortalama.
- **Kod/veri:** https://github.com/QwenLM/Qwen-VLA (lisans metinde belirtilmemiş).

### 2505.01862 · ReLI · ★★★ · §2
- **Ne:** GPT tabanlı (eğitimsiz) çapraz dilli dil→eylem çerçevesi: hiyerarşik semantik ayrıştırıcı, enerji tabanlı belirsizlik reddi, kullanıcı onayı. Hedef görevler navigasyon, sorgu ve nesneye gitme.
- **Bulgu:** 140 dil, 70K+ konuşmada ort. %90 ±0.2. **Türkçe IPA 93.8 / TSR 93.7** (İngilizce 99.3/99.2). Ana karşılaştırma (Tablo 4): MT→EN 89.21/86.73, Direct-MLLM 83.46/82.89, açık LLaMA-3 arka uçlu sürüm 80.11/79.00, tam ReLI 94.56/94.32. Ablasyon: güvenilirlik kapısı kaldırılınca IPA 76.45; onay mekanizması kaldırılınca TSR 72.43.
- **Bizim için:** Çevirmen kaskadı (bizim K2) doğrudan yapılandırılmış eşlemeden 5–8 puan geride; "çeviri bilgi kaybı" argümanına sayısal dayanak. Red/onay kapısının etkisi büyük (TSR −18 ile −22 puan), bu da reject seçeneğimizi destekliyor.
- **Dikkat:** Düşük düzey VLA manipülasyonu değil. Türkçe talimatların çoğu GPT ile çevrilmiş, ana dil konuşanı yalnız 34 değerlendirici. Kapalı GPT arka ucu, güven aralığı dil bazında verilmemiş (±1.9 içinde deniyor).
- **Kod/veri:** https://linusnep.github.io/ReLI/ (lisans belirtilmemiş; makale CC BY 4.0).

### 2005.07648 · Language Conditioned Imitation over Unstructured Data (TransferLangLfP) · ★★ · §2
- **Ne:** Play verisiyle eğitilen politika, dili donmuş çok dilli MUSE gömmesinden (512-boyutlu, ince ayarsız) alıyor; 18 görevli MuJoCo masa.
- **Bulgu:** Tablo II'de OOD eş anlamlı (~15k talimat) için LangLfP 37.6 ±2.3, TransferLangLfP 60.2 ±3.2. **16 dil (~240k talimat, Google Translate)** için 27.94 ±3.5'e karşı 56.0 ±1.4. Referans İngilizce Multi-18: 74.1 (piksel) / 90.5 (durum).
- **Bizim için:** "Donmuş çok dilli gömme, talimatı eğitimdeki eşdeğerine yaklaştırır" fikrinin erken kanıtı; gömme-NN eşleyicimizin öncülü. Yazarlar da bunun yeni görev değil, sabit davranış kümesine ulaşan yol sayısını artırdığını vurguluyor. Bu, kapalı liste çerçevemizle birebir örtüşüyor.
- **Dikkat:** Politika gömmenin üzerinde eğitilmiş (bizde VLA donmuş, eşleme dışarıda). 3 tohumda güven aralığı var. Hangi 16 dil olduğu tam listelenmemiş (Fransızca, Mandarin, Almanca örnek). Türkçe geçmiyor. Basit simülasyon.
- **Kod/veri:** https://language-play.github.io (video; kod/lisans belirtilmemiş).

### 2510.07067 · Bring the Apple, Not the Sofa · ★★★ · §3
- **Ne:** LIBERO ve Habitat 2.0'da 5 VLA'ya (OpenVLA, UniAct, MoDE, π0, LLARP) kitle kaynaklı insan paraphrase'leri (her açıklama için 5 işçi, uzman filtreli) ve alakasız bağlam ekleme; bir LLM ön filtresi öneriyor.
- **Bulgu:** **LIBERO-Goal, insan paraphrase'i:** OpenVLA 77.5→58.2, UniAct 67.5→41.7, π0 91.5→78.5; DeepSeek paraphrase'i 54.8/38.8/71.2. Anlamca yakın bağlam ~%50, rastgele bağlam ≤%10 düşüş. Llama-3-8B filtresi LIBERO-Goal/Long'da performansın %90'dan fazlasını geri getiriyor (en çok %98.5).
- **Bizim için:** "LLM ile eğitim cümlesine geri dönüş" fikrinin en yakın önceli: eğitimsiz, VLA donmuş, ön işleme var. Bizim farkımız kapalı liste + red + Türkçe. İngilizce insan paraphrase'inde LIBERO-Goal düşüşü (π0 −13 puan) SC_* kolları için kıyas noktası.
- **Dikkat:** Filtre paraphrase'i kanonik cümleye eşlemiyor, yalnız bağlamı siliyor. İnsan paraphrase'lerinin %5'inde yararlı bilgiyi de silmiş. Güven aralığı yok.
- **Kod/veri:** Paraphrase verisinin paylaşıldığı belirtilmemiş; makale CC BY-NC-SA 4.0.

### 2601.04052 · Stable Language Guidance / RSS · ★★★ · §3
- **Ne:** İki parça: (1) MCSI, LLM ile genişletilmiş paraphrase'ler üzerinde beklenen kayıpla **yeniden eğitim**; (2) RAS, çıkarım anında boş talimatlı geçişi çıkaran CFG benzeri "görsel önseli bastırma".
- **Bulgu:** π0/π0.5 (kendi 30k adımlık ince ayarları), LIBERO 4 suite ortalaması: π0 Origin 94.15 / Multi 91.30 / Blank 25.20 / Simple 26.25; π0.5 95.15 / 95.45 / 50.05 / 46.90. **LIBERO-Goal, boş talimat: π0 4.6, π0.5 11.4** (Spatial'da π0.5 65.0, Long'da 72.0). LIBERO-Goal R2 (sağduyu betimlemesi) π0.5 30.4. RAS+MCSI ortalamayı π0'da +29.85, π0.5'te +11.08 artırıyor.
- **Bizim için:** `empty` kolumuz için dış referans: Goal'da boş talimat ≈ şans (%10). Bu, LIBERO-Goal'u ana suite seçmemizi doğruluyor. Eğitimsiz parça RAS, ama Goal'da boş/talimatsız başarıyı artırmıyor (10.8). Türkçe K1'e RAS denenebilir; RAS kodu açık.
- **Dikkat:** Taban modeller resmî checkpoint değil, kendi ince ayarları. MCSI yeniden eğitim gerektiriyor (bizim kısıtımıza aykırı). Güven aralığı yok.
- **Kod/veri:** https://github.com/Doo-mon/RSS (lisans belirtilmemiş).

### 2609.03715 · MINERVA · ★★★ · §4
- **Ne:** Dil kodlayıcısı yok: 40 girişli öğrenilmiş **görev-ID gömmesi** + küçük görü kodlayıcı + eylem chunk başlığı. LIBERO'nun gerçekte ne kadar kapasite istediğini ölçüyor.
- **Bulgu:** 0.54M parametre, 2000 rollout'ta ort. 95.05 (regresyon başlığıyla 95.75), LeRobot π0.5'ten 2.4 puan aşağı. **Permütasyon sondası** (1M checkpoint, ağırlıklar sabit): görev-ID'leri suite içinde döndürmek başarıyı 96.75'ten 6.5'e düşürüyor. Goal 10.0 (tam 1/10), Object'te 22–36 kalıntı var. LIBERO-Plus ort. 46.7 (0.54M); ışık 1.1, arka plan 9.3.
- **Bizim için:** LIBERO'da "talimat = 40'tan biri seçici" tezinin en güçlü kanıtı: dil yerine indeks yetiyor. Trans-to-task'ın "Türkçe komut → doğru İngilizce cümle (görev seçimi)" mantığına doğrudan dayanak. Goal'da yanlış seçimin şansa (%10) düştüğü kesin, bu da K9 marjımızla tutarlı.
- **Katalog düzeltmesi:** Permütasyon dil talimatına değil, MINERVA'nın kendi görev-ID tablosuna uygulanıyor (VLA'larda dil sondası değil). Başlık skoru 95.05; 95.75/95.8 regresyon başlığı sürümü.
- **Kod/veri:** https://github.com/k1000dai/MINERVA (kod + checkpoint'ler; lisans belirtilmemiş, makale CC BY 4.0).

### 2610.06235 · Encoded but Not in Control · ★★★ · §4
- **Ne:** Sahne sabitken talimata müdahale (hedef değiştirme, rastgele isim, rastgele cümle). π0.5, GR00T N1.7, FastWAM ve LingBot-VA ile LIBERO, RoboTwin ve gerçek robot; layerwise action lens, doğrusal sonda ve dikkat katkısı analizi.
- **Bulgu:** LIBERO-Object'te hedef değişince denemelerin %86.5–98.3'ü eski hedefe gidiyor, yeni hedef başarısı %0–11.5. **LIBERO-Goal, rastgele cümle: π0.5 98.0→11.7, GR00T 97.5→4.0; rastgele isim: π0.5 81.5.** Diğer suite'lerde rastgele cümleyle π0.5 64.9–78.6 kalıyor. Sonda hedefi neredeyse tavan doğrulukla okuyor; π0.5'te talimat tokenlarının eyleme katkısı LIBERO'da %25.6–27.9.
- **Bizim için:** Goal'un dile duyarlı tek suite olduğunu bağımsız ölçüyor; K9/`empty` değerlerimiz için doğrudan kıyas. Yeni hedef kombinasyonunu izleyemiyor, yani VLA'ya yalnız eğitim cümlesi verilmeli. Kapalı liste + red tasarımının gerekçesi.
- **Dikkat:** Tek tohum mu belli değil, güven aralığı yok. SmolVLA/X-VLA yok.
- **Kod/veri:** belirtilmemiş.
### 2601.03136 · Limited Linguistic Diversity in Embodied AI Datasets · ★★ · §4
- **Ne:** OXE VLA veri kümeleri + LIBERO'nun talimat dili denetimi (sözcüksel, anlamsal, yapısal çeşitlilik), ALFRED/SCOUT ve Alpaca/OASST2/LLaVA-Instruct ile karşılaştırma.
- **Bulgu:** VLA kümelerinde talimatların %2'den azı benzersiz; LIBERO: 6.5K cümle, 112 benzersiz (%1.72), 79 benzersiz sözcük (Tablo 2). Olumsuzluk ve koşul içeren komutlar <%1–2; LIBERO'da çok adımlı kalıp baskın.
- **Bizim için:** LIBERO'nun kapalı, şablonlu dilini sayıyla belgeler: "VLA'nın gördüğü cümle uzayı birkaç düzine cümle" iddiamız için atıf; trans-to-task'ın neden yeterli olabileceğini (çıkış uzayı zaten 40 cümle) gerekçelendirir.
- **Dikkat:** Tamamen betimleyici; model davranışı ölçülmüyor. 112 benzersiz cümle tüm LIBERO split'lerini kapsıyor (bizim 40 değerlendirme cümlesinden farklı sayım).
- **Kod/veri:** Kod bağlantısı belirtilmemiş; makale CC BY 4.0.

### 2602.17659 · When Vision Overrides Language (LIBERO-CF, CAG) · ★★ · §4
- **Ne:** LIBERO sahnelerinde alternatif/karşı-olgusal talimatlarla LIBERO-CF (CF-Spatial 15, CF-Object 10, CF-Long 10, CF-OOD 15 görev; grounding + success metrikleri) ve dilsiz dalla CFG tarzı Counterfactual Action Guidance (TF-CAG eğitimsiz, VA-CAG ayrı vision-action modeli).
- **Bulgu:** Dil kaldırınca (V-only) LIBERO ortalama başarı: OpenVLA-OFT 69.1, π0 18.5, π0.5 51.7; ama **Goal'da yalnızca 10.0 / 3.4 / 10.2** (V+L: 97.9 / 95.8 / 98.0). TF-CAG π0.5'i LIBERO-CF'de grounding +9.7, success +3.6 puan; VA-CAG +15.5 / +8.5; gerçek robotta VA-CAG +9.4 / +17.2.
- **Bizim için:** `empty` kolumuz için doğrudan karşılaştırma: π0.5 Goal V-only %10.2, OFT %10.0 → Goal'un "dil karar verir" süiti olduğunu ve K0−empty marjının büyük olması gerektiğini bağımsız doğrular. TF-CAG eğitimsiz, bizim çevirici/eşleyiciyle birleştirilebilecek tamamlayıcı bir eklenti.
- **Dikkat:** Tek koşu sayıları, CI yok; X-VLA sonuçları ekte (Tablo 7). CAG çift ileri geçiş = ek hesap (Tablo 6).
- **Kod/veri:** https://vla-cf.github.io/ (proje sayfası); kod lisansı belirtilmemiş.

### 2606.23641 · Flatness Preserves Instruction Following · ★★ · §4
- **Ne:** Az veriyle VLA ince ayarının keskin minimum ve "instruction blindness" yarattığı hipotezi; π0.5'i LIBERO'da SAM (sharpness-aware minimization) ile ince ayarlama.
- **Bulgu:** Aynı veriyle SAM, LIBERO-PRO Task / LangGap / LIBERO-CF'de göreli %60.2 / %55.9 / %217 (mutlak +16 / +13.7 / +28.7 puan) iyileşme; eğitim görevlerinde kayıp yalnızca −1.1 puan ort. (Goal −2.8). CAG ve LangGap verisi gibi tabanlardan iyi; LoRA tutarsız. 50 rollout/görev, 138 görev.
- **Bizim için:** "Dil körlüğü ince ayarın bozduğu temsillerden kaynaklanır" savı: donuk VLA'da Türkçe zero-shot (K1) başarısızlığının nedeni dil modelinin değil ince ayarın kaybı olabilir; bizim yöntemimizin yeniden eğitimsiz alternatifi olarak "retraining gerekiyorsa SAM" tabanı.
- **Dikkat:** Yeniden eğitim ister (SAM hesabı ~2×); dil sağlamlığı yalnızca İngilizce karşı-olgusal talimatlarla ölçülmüş, paraphrase/çok dillilik yok; mutlak başarılar hâlâ düşük (yazarlar da söylüyor).
- **Kod/veri:** belirtilmemiş.

### 2603.06001 · Restoring Linguistic Grounding (ICBench, IGAR) · ★★ · §4
- **Ne:** LIBERO'dan çelişkili talimat benchmark'ı ICBench (V1–V4: operand/target/ikili nitelik, uzamsal ilişki) + eğitimsiz dikkat yeniden ayarı IGAR (attention sink → talimat token'larına ağırlık).
- **Bulgu:** Çelişkili talimatta bile Goal SR: π0.5 %90.4–94.2, OFT %90.2–98.4, π0 %76.4–90.2 (normal 97.6 / 98.0 / 95.8) → LGS çoğunlukla <10. IGAR π0'da Goal V4'te SR'yi %36.4'e düşürüp LGS 59.4'e çıkarır; π0.5'te etkisi sınırlı (Goal V1 LGS 3.8→7.4); normal talimatta başarı kaybı ≤1.5 puan ort.
- **Bizim için:** Ret seçeneğimizi destekler: VLA mantıksız/listede olmayan komutu kendiliğinden reddetmez (π0.5 Goal'da çelişkiye rağmen ~%90+ başarı), dolayısıyla ret VLA'dan önce, eşleyicide yapılmalı. K9 / SC_* kollarımıza benzer "tek kelime değişimi" protokolü; LGS = normal − değiştirilmiş SR, bizim margin tanımına yakın.
- **Dikkat:** 50 rollout/varyant, CI yok; π0.5 ile kazanım küçük.
- **Kod/veri:** https://ray-nh.github.io/igar/ (proje sayfası); kod lisansı belirtilmemiş (makale CC BY-NC-SA 4.0).

### 2609.39971 · When Instructions Retrieve Trajectories (ECT) · ★★★ · §4
- **Ne:** VLA hatasını "instruction-action binding" olarak tanımlar: talimat ezberlenmiş bir yörünge ailesini çağırır, görüntü yalnızca uygular; çözüm olarak Equivariant Counterfactual Training (veri + eşli kayıp).
- **Bulgu:** LIBERO-PRO (N=500/hücre) π0.5 Goal: ID 96.4, Sem. (paraphrase) 94.6, Swap 34.2, Task 21.2; GR00T-N1.7 Goal: 94.2 / 93.8 / 2.2 / 10.0. 381 π0.5 rollout'unun %52'si kaynak görevi, %15'i başka görevi tekrarlıyor. ECT π0.5 position-swap ort. %36→%59; UR5e'de 3/40→35/40.
- **Bizim için:** (1) Paraphrase'in π0.5'i neredeyse etkilemediği (−1.8 puan) ama hedef değişince eski görevi oynattığı: Türkçe K1'de "yanlış ama akıcı" görev yürütmeyi bekle; hata analizinde "hangi LIBERO görevine benzedi" etiketi koy. (2) LIBERO-PRO eval kodu talimatı dosya adından okuyor (issue #14) → talimatı değiştirdiğimiz kolların gerçekten politikaya ulaştığını doğrulamamız şart.
- **Dikkat:** Ana yöntem 3 tohum, diğerleri tek; rollout aralıkları eğitim değişkenliğini dışlar.
- **Kod/veri:** belirtilmemiş.

### 2602.24143 · Robust Skills, Brittle Grounding · ★★ · §4
- **Ne:** ManiSkill'de çok nesneli YCB toplama; yerleşim rastgeleliği merdiveni (small/medium/large jitter → full random) ve held-out nesne-bölge eşleşmeleri; ayrık metrikler (reach, grasp-anything, success).
- **Bulgu:** SmolVLA (LeRobot, LIBERO ort. 87.3) başarı: 90 / 42 / 48 / 2 (full random, 100K demo ile bile). Held-out nesne-bölge çiftinde SmolVLA %44 → **%0**; reach ID'de mükemmel, OOD'de çöküyor. π0.5 full random'da SmolVLA'dan iyi ama mutlak düşük.
- **Bizim için:** SmolVLA'nın dili değil konum kısayolunu kullandığına ManiSkill'de (bizim simülatör) kanıt; LIBERO yüksek skorunun dil temellendirmesi demek olmadığını söyler; "primitive vs. instruction-conditioned success" ayrımı bizim kollar için de raporlanabilir.
- **Dikkat:** Paraphrase/dil varyasyonu kapsam dışı (yazarlar söylüyor); π0.5 yalnızca iki rejimde; Franka + pd_ee_delta_pose, bizim kolumuzdan farklı.
- **Kod/veri:** belirtilmemiş (LeRobot `smolvla_base`, `pi05_base` checkpoint'leri kullanılmış).

### 2508.13446 · CAST (Counterfactual labels) · ★ · §4
- **Ne:** VLM ile mevcut robot yörüngelerine karşı-olgusal talimat + eylem etiketleri üretip veri artırma (CounterfactualVLA); ağırlıklı olarak gerçek dünya navigasyonu, ek olarak Bridge WidowX manipülasyonu.
- **Bulgu:** Etiket doğruluğu insan yargısıyla hindsight ~%60, counterfactual ~%70; artırılmamış VLA'ya göre başarı ~2× (navigasyon 27 görev, 5 deneme; manipülasyon 6 görev × 10 deneme, çeldiricili). Kesin yüzdeler yalnızca şekillerde.
- **Bizim için:** Dolaylı: dil körlüğünü "posterior collapse"a bağlar (gözlem görevi belirliyorsa dil yok sayılır); çeldiricisiz görevlerde dil koşullamanın gereksiz olduğunu açıkça söyler → LIBERO-Goal seçimimizi destekler. Yöntem yeniden eğitim ister, bizim kapsamımız dışı.
- **Dikkat:** Ana deney navigasyon; manipülasyon küçük ölçekli, gerçek dünya, sayılar şekilde.
- **Kod/veri:** https://github.com/catglossop/CAST (kod, veri, checkpoint açık); lisans metinde belirtilmemiş.

### 2609.13458 · STAGE / SAT-Bench + VISA · ★★★ · §4
- **Ne:** Gözlem sabit, yalnızca talimat anlamı değişen SAT-Bench (referans, ilişki, bileşik, zamansal, geçersiz, yasak, anlam-koruyan paraphrase) ve VLA'yı değiştirmeden eylemi allow/defer eden yürütme-zamanı arayüzü VISA (Qwen2.5-VL şema çıkarımı).
- **Bulgu:** LIBERO hedef adı / ilişki değişiminde Qwen2.5-VL hedefi %100 / %95.8 çıkarıyor ama OpenVLA eylem duyarlılığı %6.8 / %7.7 (1000 ek örnekte %6.1). VISA geçersiz talimatta kör yürütmeyi %92.7→%2.8'e indirir, normal komutların %94.0'ını geçirir. Şablon dışı 300 geçersiz talimatta: VISA safe-defer 0.78 / normal-pass 0.94; Direct Qwen 0.87 / 0.982; Hybrid 1.00 / 0.922.
- **Bizim için:** Ret seçeneğimizin en yakın emsali: VLA dışı bir dil modülüyle "çalıştır/ertele" kapısı ve **min(safe-defer, normal-pass)** metriği (all-stop'u cezalandırır) — bizim ret değerlendirmemizde doğrudan kullanılabilir. Eylem duyarlılığı eşiği paraphrase-kontrol deltalarının 95. persentili: kalibrasyon fikri conformal ret için örnek.
- **Dikkat:** Çoğu analiz tek adım/kısa ufuk eylem düzeyinde, görev başarısı değil; yalnızca İngilizce; OpenVLA/Octo, bizim modellerimiz değil.
- **Kod/veri:** Ek materyal (SAT-Bench metaverisi, değerlendirme betikleri) "release plan" olarak anılıyor; URL ve lisans belirtilmemiş.
- **Katalog düzeltmesi:** Önerilen yöntemin adı VISA; makale yalnız teşhis değil, eğitimsiz bir yürütme kapısı da öneriyor (katalog satırı bunu söylemiyor).

### 2502.19645 · OpenVLA-OFT · ★★ · §5
- **Ne:** OpenVLA ince ayar tarifi: paralel çözme + eylem parçalama + sürekli eylem + L1 regresyon (OFT); gerçek ALOHA için FiLM ile dil enjeksiyonu (OFT+).
- **Bulgu:** LIBERO ort. %76.5→%97.1 (Spatial 97.6, Object 98.4, Goal 97.9, Long 94.5), 26× hızlı üretim. ALOHA'da FiLM kaldırılınca dil-bağımlı görevlerde dil izleme %33'e (şans düzeyi) düşüyor; LIBERO'da FiLM farkı küçük.
- **Bizim için:** LIBERO'nun dili sınamakta zayıf olduğuna dolaylı kanıt (FiLM LIBERO'da önemsiz, gerçek dünyada kritik). LIBERO-CF'deki OFT V-only Goal %10.0 ile birlikte okunursa: Goal'da dil gerçekten kullanılıyor. Olası ek kol modeli.
- **Dikkat:** Dil sağlamlığı/paraphrase ölçülmüyor; Goal 97.9 tek tablo değeri, CI yok.
- **Kod/veri:** https://openvla-oft.github.io (kod + checkpoint); lisans metinde belirtilmemiş.

### 2509.22195 · Actions as Language (VLM2VLA) · ★★ · §5
- **Ne:** Eylemleri doğal dil hareket açıklamasına çevirip Gemma-3-12B-IT'yi yalnızca LoRA ile VLA'ya dönüştürme; unutmanın sebebi olarak dağılım uyumsuzluğu.
- **Bulgu:** VQA yetenekleri korunuyor; 800+ gerçek dünya denemesi. Çok dilli "pick up the carrot" (İspanyolca, Mandarin, Hintçe; model başına 90 deneme) OOD görevinde OpenVLA ve ECoT'tan "anlamlı ölçüde" iyi; kesin yüzdeler yalnızca şekilde. Eylem döngüsü medyan 6.1 s.
- **Bizim için:** İngilizce dışı talimatla VLA değerlendiren nadir çalışma: VLM'in çok dilliliği korunursa zero-shot yabancı dil talimatı çalışabilir → K1 (Türkçe zero-shot) kolumuzun neden backbone'a göre değişebileceğine dayanak. Türkçe yok.
- **Dikkat:** Tek görev, 3 dil, gerçek dünya; sayılar metinde yok; çok yavaş; yeniden eğitim gerektirir.
- **Kod/veri:** https://vlm2vla.github.io/ (kod sitede); lisans belirtilmemiş.

### 2607.13429 · Anchor-Align (Representation Anchoring + Language-Action Alignment) · ★★ · §5
- **Ne:** BC'ye iki kayıp ekler: donuk VLM kopyasından katman bazlı temsil damıtma (anchoring) ve aynı robot gözleminde eylemi ayrık yön etiketine çevirip dil+eylem ortak eğitimi.
- **Bulgu:** LIBERO-PRO "Lang. Reph." (paraphrase): Anchor-Align 97.0, VLA-Adapter 91.1, OpenVLA-OFT 74.4, VLA-0 75.4; position swap 22.6 (en iyi alternatif 12.4, VLA-Adapter 2.3). LIBERO-Plus "Lang. Instr.": 87.2 vs VLA-Adapter 85.1. 5 tohum ortalaması ekte, anlamlı olduğu belirtilmiş.
- **Bizim için:** Kollarımızdaki VLA-Adapter için harici paraphrase referansı (LIBERO-PRO paraphrase %91.1, LIBERO-Plus dil %85.1): Türkçe→İngilizce çeviri kolunun (K2) kayıp üst sınırını yorumlarken kullanılabilir. Co-training'in dil-eylem uyumsuzluğu bıraktığı savı π0.5 için ilginç.
- **Dikkat:** Yeniden eğitim ister; VLA-Adapter sayıları bu yazarların yeniden ürettiği değerler olabilir (tabloda kaynak atıfı var, kendi koşuları mı belli değil).
- **Kod/veri:** https://anchoralignvla.github.io/ ; lisans belirtilmemiş.

### 2611.18891 · Bring Back Language to Actions (SVD task-vector merging) · ★ · §5
- **Ne:** VLA−VLM ağırlık farkını (task vector) SVD ile ayrıştırıp bileşen başına karışım katsayısı öğrenerek VLM ve VLA'yı birleştirme; yeniden eğitimsiz ama küçük bir α eğitim döngüsü var.
- **Bulgu:** PaliGemma-3B / π0.5: birleşik model LIBERO 89.3 / 88.1 / 93.3 (π0.5 kendi koşusu 88 / 90 / 96; metindeki sıra Spatial/Goal/Object), dil yetisi geri geliyor (π0.5 ROUGE-L 9.40, VQAv2 8.22; VLM 33.68 / 53.87). Model Soup, DARE, SLERP ve AdaMerging eylemde çöküyor (ör. AdaMerging 6.2 / 2.9 / 3.7).
- **Bizim için:** π0.5'in VLM dil yetisini büyük ölçüde kaybettiğini sayıyla gösterir (VQAv2 53.87→8.22): Türkçe zero-shot (K1) için π0.5 backbone'una güvenmenin zayıf olduğuna destek. Birleşik modelin talimat izlemesi/çok dilliliği ölçülmemiş.
- **Dikkat:** Yalnızca 3–4B, aynı backbone; π0.5 LIBERO değerleri resmî 96.9'dan düşük (kendi değerlendirmeleri); dil yetisi altyazı/VQA ile ölçülüyor, eylem tarafında dil sağlamlığı değil.
- **Kod/veri:** belirtilmemiş.
### 2211.11736 · DIAL (talimat çoğaltma, CLIP ile yeniden etiketleme) · ★★ · §6
- **Ne:** Az sayıda kalabalık etiketiyle CLIP'i ince ayarlayıp 80k demoyu ek talimatlarla zayıf etiketliyor, sonra dil koşullu BC (RT-1 tipi) eğitiyor.
- **Bulgu:** 60 yeni talimatta (gerçek robot, >1300 değerlendirme) genel başarı %42.5 (RT-1+IL) → %60.0 (DIAL). Görsel bağlamsız çoğaltmalar etiketsiz tabandan kötü: Gaussian %33.8, kelime eş anlamlı %27.5, LLM önerili talimat %30.0, çoğaltmasız %42.5 (Tablo III).
- **Bizim için:** "Metin düzeyinde eş anlamlı/LLM paraphrase ile eğitmek dil sağlamlığını bozabilir" kanıtı; VLA'yı yeniden eğitmeyip girdiyi eğitim cümlesine geri eşleme gerekçemizi destekliyor.
- **Dikkat:** Her politika 80 değerlendirme, GA yok; gerçek robot, LIBERO değil; yalnızca İngilizce.
- **Katalog düzeltmesi:** 2.8k insan etiketi girişte geçiyor (%3.5 × 80k), ama Tablo II'de D_A 5,600 bölüm olarak veriliyor (makale içi tutarsızlık).
- **Kod/veri:** proje sayfası https://instructionaugmentation.github.io; kod lisansı belirtilmemiş.

### 2606.10918 · TREAD (VLM ile yeniden etiketleme + paraphrase) · ★★ · §6
- **Ne:** Gemini 2.5 ile LIBERO-100 demolarını alt görevlere bölüp görsel temelli paraphrase'lerle zenginleştiriyor; Octo ve π0-FAST ince ayar.
- **Bulgu:** Dil genelleme (14 görev, kelime sırası/gereksiz belirleyici silme), tek hedef SR: π0-FAST 47±20 → 67±14 (div.'siz 77±7), Octo 82±2 → 91±6; 2/2 hedefte kazanç yok (36→39, 30→31). Görev başı 30 rollout.
- **Bizim için:** LIBERO'da paraphrase'in donuk VLA'yı düşürdüğünü (π0-FAST %47) gösteren bir referans daha; çözümleri yeniden eğitme, bizimki eğitimsiz eşleme, iyi bir karşıtlık.
- **Dikkat:** Metin LG kazancını "Octo +%20, π0-FAST +%9" diye veriyor, Tablo I tersini gösteriyor (π0-FAST +20, Octo +9); standart hatalar çok büyük; kapalı kaynak VLM (kendi sınırlamaları).
- **Kod/veri:** https://akuramshin.github.io/tread, veri "yayınlanacak"; makale CC BY 4.0, kod lisansı belirtilmemiş.

### 2602.06556 · LIBERO-X · ★★ · §7
- **Ne:** LIBERO üzerine 5 kademeli birikimli bozulma (uzamsal → nesne → L5 anlamca eşdeğer yeniden ifade) + teleop ile toplanmış çeşitli eğitim seti.
- **Bulgu:** Seviye 1'de 5 modelin ortalaması %39.4 (en iyi π0.5 %65.2); L1→L5 ortalama düşüş %31.2; L4→L5 (yalnız dil değişimi) yalnızca %3.26 düşüş, edilgen çatı en az zararlı.
- **Bizim için:** L5 alt türleri (eş anlamlı, sıkıştırma, sıra, çatı, gereksiz ek) SC_*/paraphrase kollarımız için hazır bir taksonomi; X-VLA ve π0.5 burada da var. Küçük L5 düşüşü, dil değişince VLA'nın "hâlâ yapıyor" olmasının dili kullanmadığından da kaynaklanabileceği uyarısıyla okunmalı (bizim K9 marjı bunu ayırır).
- **Dikkat:** Modeller LIBERO-X verisiyle yeniden ince ayarlı (standart checkpoint değil); dil seviyesi görsel bozulmalarla birikimli, saf dil etkisi ayrışmıyor; GA yok.
- **Kod/veri:** https://zackhxn.github.io/LIBERO-X/; makale CC BY-NC-SA 4.0, kod lisansı belirtilmemiş.

### 2611.28867 · LIBERO-MOR · ★★ · §7
- **Ne:** Standart LIBERO'nun 40 görevinde yalnız değerlendirme anında 22 bozulma (4'ü dil: paraphrase, belirsiz talimat, çeldirici cümle, typo/ASR benzeri bozulma), 3 şiddet, 7 hazır checkpoint, 93,800 rollout.
- **Bulgu:** Temiz SR %79–97 → bozulmalı %39.68–62.68; dil alanı ortalama RR %56.4. OpenVLA-OFT paraphrase/belirsiz/typo'da %64.3–66.8 RR tutup çeldirici cümlede %0.4'e çöküyor (AVA-VLA %1.4); π0.5 dilde %66.7–69.7 aralığında.
- **Bizim için:** Donuk checkpoint + yalnız değerlendirme bozulması tam bizim kurulumumuz; "typo/ASR-like" kolu Türkçe ses hattımız için hazır bir karşılaştırma, çeldirici cümle sonucu da eşleyicinin girdiyi temiz eğitim cümlesine indirgemesinin değerini gösteriyor. Paraphrase parametreleri (eş anlamlı değiştirme olasılığı 0.2/0.5/0.85) tekrar üretilebilir.
- **Dikkat:** Model başına yalnızca 200 temiz bölüm (görev başı 5 tohum); bölüm sınırı 220 adım (LIBERO-Long için kısa); GA yok; dil sonuçları LIBERO-Goal'a ayrılmamış, 4 suite karışık.
- **Kod/veri:** metinde depo linki bulunamadı; belirtilmemiş.

### 2112.03227 · CALVIN · ★★ · §7
- **Ne:** 34 görevli, 4 ortamlı dil koşullu uzun ufuklu manipülasyon benchmark'ı (1000 talimat zinciri, 5 talimat arka arkaya).
- **Bulgu:** Görev başı ~11 eş anlamlı şablon, 34 görev için 389 benzersiz talimat; test talimatları eğitimde yok. MCIL tek görevde %53.9, 5'li zincirde %0.08; renkleri (kırmızı/mavi) karıştırıyor çünkü dil gömmesi bu kelimeleri benzer kodluyor.
- **Bizim için:** Kapalı görev listesi + görülmemiş paraphrase protokolü bizimkine benzer bir kurulum; "renk kelimeleri gömmede birbirine yakın" bulgusu, gömme tabanlı eşleyicinin LIBERO'da nesne/renk farklarında yanılabileceği riskine işaret ediyor (SC_* kollarıyla test edilebilir).
- **Dikkat:** 2021 tabanı, VLA değil; yalnızca İngilizce.
- **Kod/veri:** http://calvin.cs.uni-freiburg.de; lisans belirtilmemiş.

### 2412.18194 · VLABench · ★★ · §7
- **Ne:** 100 görev kategorisi (60 ilkel + 40 bileşik), 2000+ nesne; şablon yerine örtük niyetli doğal dil talimatları ("spor salonundan çıktım, susadım" tipi).
- **Bulgu:** İnce ayarlı VLA'lar dağılım dışı anlamca zengin dilde neredeyse sıfır: ortalama Octo 0.00, OpenVLA 4.15, RDT-1B 4.31 (Tablo 2b).
- **Bizim için:** Örtük/niyet içeren isteklerde uçtan uca VLA'nın çöktüğünün sayısal kanıtı; "talimatı önce bilinen göreve eşle" katmanının gerekçesine destek. Örtük istekler reddetme/eşleme test kümesi için örnek kaynak olabilir.
- **Dikkat:** Farklı simülatör ve görevler; çok düşük taban, ayrım gücü sınırlı; GA yok.
- **Kod/veri:** https://vlabench.github.io/; lisans belirtilmemiş.

### 2505.15660 · AGNOSTOS + X-ICM · ★★ · §7
- **Ne:** RLBench'te 18 görülen + 23 görülmemiş görevle (13 Seviye-1, 10 Seviye-2) çapraz görev sıfır atış benchmark'ı; LLM'e bağlam içi demolar veren X-ICM.
- **Bulgu:** X-ICM 7B/72B ortalama %23.5/%30.1; π0'a göre +%6.0, VoxPoser'a göre +%7.9. Önceki tüm modeller 23 görevin en az 8'inde tamamen başarısız.
- **Bizim için:** "VLA eğitim görevlerinin dışına çıkamaz" iddiasının kaynağı; kapalı liste + reddetme tasarımımızı savunmak için (liste dışı istek gelirse çalıştırmak yerine reddetmek).
- **Dikkat:** RLBench, dil varyasyonu değil görev varyasyonu ölçüyor; çoğu VLA RLBench verisiyle eğitilmiş.
- **Kod/veri:** https://github.com/jiaming-zhou/X-ICM; lisans belirtilmemiş.

### 2108.13264 · Statistical Precipice (rliable) · ★★ · §7
- **Ne:** Az koşulu RL değerlendirmesinde nokta tahmin yerine tabakalı bootstrap GA, performans profilleri, IQM, optimality gap ve iyileşme olasılığı öneriyor.
- **Bulgu:** Medyan için 50 koşuda bile belirsizlik büyük, IQM GA'ları çok daha dar; agrega metrik seçimi algoritma sıralamasını değiştirebiliyor (Atari 100k vaka çalışması).
- **Bizim için:** Görev başı n=50 ve 10 görev için "görev içinde yeniden örnekle" tabakalı bootstrap GA'sı K0−K9 marjı ve kol farkları için doğrudan uygulanabilir; "iyileşme olasılığı" kollar arası eşleşmiş karşılaştırma için kullanılabilir.
- **Dikkat:** Buradaki "koşu" eğitim tohumu; bizde checkpoint sabit, belirsizlik bölüm düzeyinde ve başarı ikili. İkili başarıda IQM anlamsızlaşır, Wilson/bootstrap GA daha uygun.
- **Kod/veri:** https://github.com/google-research/rliable; makale CC BY 4.0, kütüphane lisansı metinde belirtilmemiş.

### 2606.12299 · Learning What to Say to Your VLA (LFP) · ★★★ · §8
- **Ne:** Donuk VLA'yı (π0.5-LIBERO sim, π0.5-DROID donanım; ek olarak MolmoAct2) etkileşimli dil arama ile yönlendiren, adım bazlı dil üreten bir dil geri bildirim politikası (LFP) eğitiyor; konformal "iyileştirme başı" zararlı müdahalede orijinal talimata geri dönüyor.
- **Bulgu:** Görülen ortamlarda taban VLA'ya göre +%24.7 sim, +%65.0 donanım (mutlak/göreli olduğu özette net değil). α=0.1 konformalleştirmede zararlı müdahale (FPR) %38.92 → %9.31 (sim), %61.11 → %2.22 (donanım); sim başarı: reddetmesiz %70.93, reddetmeli %74.96, konformal %75.96 (10,000 rollout).
- **Bizim için:** Donuk π0.5-LIBERO'ya yalnızca dil girdisiyle müdahale edip LIBERO'da kazanç gösteren en yakın iş; "ne zaman dokunmamalı" için konformal reddetme tasarımımıza doğrudan şablon. Semantik bozulma = görev başı tek paraphrase, Türkçe yok.
- **Dikkat:** VLA donuk ama LFP (VLM) ince ayarlanıyor ve görev başı K=50 rollout + gpt-5.4 ile arama gerekiyor, yani tümüyle eğitimsiz değil; LIBERO-10/LIBERO-OOD, Goal değil; konformal garanti yalnız kalibrasyon dağılımında (kendi sınırlamaları).
- **Katalog düzeltmesi:** Tam metin artık okundu; sayılar doğru. "Eğitimsiz" bölümünde dururken LFP'nin eğitildiği not edilmeli.
- **Kod/veri:** belirtilmemiş.

### 2204.01691 · SayCan · ★★★ · §9
- **Ne:** LLM'in beceri tanımlarına verdiği olasılığı affordance değer fonksiyonuyla çarpıp 551 becerilik kapalı kümeden seçim yapıyor.
- **Bulgu:** 101 talimatta PaLM-SayCan planlama %84, yürütme %74 (gerçek mutfakta %81/%60). Kritik ablasyon "BC USE": talimatı Universal Sentence Encoder gömmesiyle en yakın bilinen komuta izdüşürüp çalıştırmak tek ilkellerde %60, diğer ailelerde %0; ham dil (BC NL) her yerde %0. Generative + USE izdüşümü %74, değer fonksiyonsuz %67 planlama.
- **Bizim için:** "Gömme en yakın komşu → bilinen komut" eşleyicimizin doğrudan öncülü ve taban çizgisi (BC USE); tek adımlı istekte işe yaradığını, bileşik istekte çöktüğünü gösteriyor, bu da LIBERO-Goal'ün tek görevli yapısında eşleyicinin uygun olduğunu destekliyor. LLM'in kapalı listeden skorla seçmesi = "LLM listeden seçer" eşleyicimiz.
- **Dikkat:** Gerçek robot, İngilizce, 2022 LLM'leri; reddetme mekanizması yok.
- **Kod/veri:** say-can.github.io (tabletop kodu açık); lisans belirtilmemiş.

### 2405.13245 · Survey of Robotic Language Grounding · ★ · §9
- **Ne:** Dil temellendirmeyi biçimsel temsil (LTL, kod, önceden tanımlı beceriler) ↔ yüksek boyutlu gömme (uçtan uca politika) yelpazesinde sınıflandıran tarama.
- **Bulgu:** Sayısal sonuç yok. Biçimsel uç: arama uzayını kısıtlar, daha az veri, yorumlanabilirlik ve biçimsel güvenlik; gömme ucu: daha genel ama çok veri ister. İkisini birleştiren hibritleri öneriyor.
- **Bizim için:** Yöntemimizi "serbest dil → kapalı sembolik görev kümesi (40 cümle) → uçtan uca VLA" hibriti olarak konumlandırmak için çerçeve cümlesi; çok dillilik tartışılmıyor.
- **Dikkat:** Tarama, deney yok; yalnızca İngilizce bağlam.

### 2609.37348 · DROM · ★★★ · §9
- **Ne:** DMP ile çoğaltılmış demolarla çok becerili dil koşullu difüzyon; all-MiniLM-L6-v2 gömmesi + kümelenmiş konformal tahmin ile istek → tek beceri / belirsiz / OOD ayrımı, belirsiz ve boş kümeler gpt-oss-120b'ye.
- **Bulgu:** Gömme sınıflandırıcı 600 ifadede (6 beceri) ort. F1 %86.4; benzer becerilerde karışıyor (Grab Handle → Open Drawer %13). Konformal (α=0.1, 150 kalibrasyon, 750 test): 100/100 OOD boş küme; tek beceri ifadelerinin yalnız %36.67'si singleton (doğruluk %90.45, 199/220); çok adımlı isteklerin %20'si yanlışlıkla singleton. LLM yedeği belirsizlerin %74.81'ini doğru çözüyor, toplam doğruluk %78.40; gecikme 13.74 ms (gömme) vs 3996 ms (LLM).
- **Bizim için:** Embedding NN + konformal eşik + LLM yedeği zincirimizin neredeyse birebir öncülü, sayılarıyla. Bizim için uyarı: konformal eşik çoğu geçerli isteği singleton yapmıyor (kapsam düşük), ve yakın anlamlı görevler (LIBERO-Goal'deki çekmece/ocak görevleri gibi) karışıyor.
- **Dikkat:** Yalnızca İngilizce, 6 beceri; skor tanımında yön tutarsız görünüyor (kosinüs benzerliği "eşikten büyükse beceri değil" diye kullanılıyor); GA yok.
- **Katalog düzeltmesi:** OOD istekler doğrudan reddedilmiyor; boş küme de LLM'e gidiyor ve OOD kararını LLM veriyor (OOD'de LLM 86/100 doğru).
- **Kod/veri:** https://github.com/automation-robotics-machines/drom; makale CC BY 4.0, kod lisansı belirtilmemiş.
### 2204.08582 · MASSIVE · ★★ · §9
- **Ne:** SLURP'ün 50 dile profesyonel çevirmenlerce yerelleştirilmesi: 1M paralel sanal asistan cümlesi, 51 dil (tr-TR dahil), 18 alan, 60 niyet, 55 slot; XLM-R ve mT5 taban sonuçları.
- **Bulgu:** tr-TR niyet doğruluğu tam veriyle %86,1 / 87,1 / 86,3 (mT5 T2T / mT5 Enc / XLM-R), yalnızca İngilizceyle eğitilip sıfır atışta %66,5 / 63,7 / 78,4 (Tablo 8, ±1,2–1,7 %95 GA). Sıfır atışta exact match tam veriye göre 25–37 puan düşük; diller arası fark 15'ten 44 puana çıkıyor.
- **Bizim için:** Sıfır atış çok dilli sınıflandırıcının Türkçede ~%78'de kaldığını gösteren dış referans. Matcher'ımız 40 cümlelik kapalı küme ve İngilizce hedefle çalıştığı için bu tavanı aşmalı. Ayrıca İngilizce → Türkçe paralel, yerelleştirilmiş cümleler ("komut" üslubu, emir kipi) parafraz/test kümesi üretirken örnek alınabilir. Raporlama biçimi (her hücre için ±%95 GA) bizim tablolar için de model.
- **Dikkat:** Alan sanal asistan (hava durumu, alarm vb.), robot manipülasyonu değil. Reddetme / alan dışı sınıfı yok.
- **Kod/veri:** https://github.com/alexa/massive · lisans metinde belirtilmemiş.

### 2502.13508 · VLAS (ICLR 2025) · ★★ · §10
- **Ne:** LLaVA tabanlı, Whisper encoder'ını doğrudan politikaya bağlayan uçtan uca konuşma → eylem VLA'sı. Kişiye özel görevler için voice RAG kullanıyor. Yeni veri: SQA (185K) ve CSI. CALVIN'in 389 talimatı 500 TTS sesiyle ~194K ses örneğine çevrilmiş.
- **Bulgu:** CALVIN ABCD/D ortalama uzunluk: metinle VLA 3,80 / VLAS 3,74; konuşmayla VLA+ASR (Whisper large-v2) 3,13, Roboflamingo+ASR 3,41, VLAS 3,70, gerçek 10 kişinin sesiyle VLAS 3,61 (Tablo 1).
- **Bizim için:** ASR kaskadı aynı VLA'yı 3,80'den 3,13'e düşürüyor (ASR hatası birikimi, İngilizcede bile). Sesli Türkçe kolumuzda ASR çıktısını serbest metin olarak VLA'ya vermek yerine kapalı listeye eşlemek bu kaybı emebilir. Bunu test etmek için "metin vs ASR-transkript vs ASR+matcher" kolu eklenebilir.
- **Dikkat:** Sadece İngilizce, TTS ağırlıklı değerlendirme. LIBERO değil, CALVIN. Güven aralığı yok.
- **Kod/veri:** https://github.com/whichwhichgone/VLAS ("will be publicly available"), lisans belirtilmemiş.

### 2610.33866 · Speech-π0.5 (DAC'26 LBR) · ★★★ · §10
- **Ne:** π0.5'e konuşmayı ASR çözücüsüz veriyor: dondurulmuş konuşma encoder'ı, 1500 kare → 32 token cross-attention havuzlama, ayrık (audio + task) LoRA, iki aşamalı eğitim.
- **Bulgu:** LIBERO, koşul başına n=500. ASR hattı (Whisper + π0.5 metin) Spatial %95,6 / Object %95,0. Speech-π0.5 eğitim seslerinde %89,2 / 86,0, görülmemiş aksanlarda %85,4 / 84,8. Tek LoRA %69,0 / 69,0, aksanda %68,4 / 38,0. Gecikme: ASR hattı 324,4 ms (Whisper-v3 216,7 + π0.5 107,7), Speech-π0.5 109,1 ms, H100'de 3,0× hızlı.
- **Bizim için:** Kendi tablosu ASR kaskadının LIBERO'da *başarıda* uçtan uca modeli 6–9 puan geçtiğini gösteriyor. Bu, eğitimsiz kaskad (ASR → matcher → dondurulmuş VLA) tercihimizi destekliyor. Bedel ~200 ms ASR gecikmesi, bu raporlanmalı. Ayrıca π0.5 LIBERO tabanı ~%95, bizim K0 π0.5 rakamlarıyla karşılaştırılabilir.
- **Dikkat:** Katalog "ASR→VLA hata birikimi" diyor ama bu makalede ASR hattı daha başarılı; argüman gecikme üzerine. LIBERO-Goal (dilin belirleyici olduğu suite) raporlanmamış. Dil muhtemelen İngilizce; metin açıkça belirtmiyor. Tek tohum, GA yok.
- **Katalog düzeltmesi:** "Hata birikimi" iddiası makalede sayıyla desteklenmiyor. Tablo 1'de ASR hattı daha yüksek başarı veriyor (95,6 vs 89,2); avantaj yalnızca 3× gecikme.
- **Kod/veri:** belirtilmemiş (makale CC BY 4.0).

### 2212.04356 · Whisper · ★★ · §10
- **Ne:** 680k saat zayıf denetimli, çok dilli + çok görevli ASR (117k saat 96 dil, 125k saat X→en çeviri). Sıfır atış, ince ayarsız kullanım hedefleniyor.
- **Bulgu:** Fleurs Türkçe WER (Tablo 13): tiny 42,5, base 27,5, small 15,9, medium 10,4, large 9,4, large-v2 8,4. Sınırlılıklar bölümü uzun kayıtta tekrar döngüsü ve sesle ilgisiz tam halüsinasyon bildiriyor.
- **Bizim için:** `speech/stt_engine` (faster-whisper) model seçimi için doğrudan Türkçe dayanak. `base` ile WER ~%27,5, `small` ile ~%15,9; demoda base yerine en az small/medium gerekebilir. Whisper'ın X→en çeviri görevi (translate) K2 kolunda ek bir "konuşmadan doğrudan İngilizce" çevirmen adayı. Halüsinasyon riski reddetme seçeneğini zorunlu kılıyor.
- **Dikkat:** Fleurs okunmuş cümleler; kısa robot komutları ve oda gürültüsü farklı. Türkçe Common Voice tablosunda sütun hizası dönüştürülmüş metinde belirsiz olduğu için alınmadı.
- **Kod/veri:** https://github.com/openai/whisper (çıkarım kodu + modeller); lisans metinde belirtilmemiş.

### 2406.02539 · Parrot · ★★ · §11
- **Ne:** Çok dilli MLLM: metin rehberli MoE ile görsel token'ları dile özgü temsile çeviriyor. MMMB benchmark'ı: 6 dil (en, zh, pt, ar, tr, ru) × 2.000 soru.
- **Bulgu:** MMMB-tr: Parrot (Qwen1.5-7B) 58,01, LLaVA-NeXT (LLaMA3-8B) 48,02; yani ~10 puan, katalogla uyumlu. Parrot-Qwen2-7B tr 75,02. Aynı veriyle LLaVA tr 46,4 → çok dilli veriyle 48,1. Google Translate ile tr→en kaskadı LLaVA'da tr 46,4 → 48,6 (+2,2); pt (59,8→58,6) ve ru (59,1→58,9) ise düşüyor ("seesaw").
- **Bizim için:** İngilizce ağırlıklı SFT'nin çok dilliliği aşındırması ("multilingual erosion") VLA'larda K1 Türkçe sıfır atış çöküşünün mekanizma açıklaması olarak alıntılanabilir. Çeviri kaskadının VQA'da tutarsız kazanç vermesi, kaskadın serbest çeviri değil *kapalı listeye eşleme* olması gerektiği argümanını destekliyor.
- **Dikkat:** VQA/MCQ, eylem yok. Çeviri tabanı yalnızca LLaVA üzerinde. GA yok.
- **Kod/veri:** https://github.com/AIDC-AI/Parrot · lisans belirtilmemiş.

### 2508.16431 · Cetvel · ★ · §11
- **Ne:** 23 görev / 7 kategorili kültürel odaklı Türkçe LLM benchmark'ı. 33 açık model (1B–70B), sıfır atış, log-olasılık tabanlı.
- **Bulgu:** MT görevi yalnızca **en→tr** (WMT-16, BLEU-4): Aya-Expanse-32B 20,1, Aya-23-35B 18,5, Aya-Expanse-8B 17,0, Llama-3.1-8B-Instruct 15,6, Llama-3.3-70B-Instruct 13,6. Türkçe odaklı ince ayarlı modeller genelde Llama 3/Mistral'in gerisinde; çoğu MT'de çok kötü (en iyisi Kanarya-2B, BLEU 3,1). Gini ayırt edicilik: GEC 0,490, MT 0,402, QA 0,362.
- **Bizim için:** K2 çevirmen / LLM-matcher seçiminde "Türkçe-özel model şart değil, Aya / Llama yeterli" savını destekliyor. Ancak bizim yön tr→en, bu tablo doğrudan kullanılamaz.
- **Dikkat:** Ters çeviri yönü. Kapalı modeller yok. Yalnızca sıfır atış.
- **Katalog düzeltmesi:** MT görevi en→tr yönünde; tr→en çevirmen kalitesi için referans değil.
- **Kod/veri:** KUIS-AI/cetvel (GitHub; metinde tam URL yok) · lisans belirtilmemiş (makale CC BY-SA 4.0).

### 2502.07057 · Tokenization Standards: Turkish as a Benchmark · ★★ · §11
- **Ne:** Türkçe token'laştırma için iki metrik öneriyor: %TR (geçerli Türkçe kelime olan benzersiz token oranı) ve %Pure (kök/morfeme hizalı token oranı). Değerlendirme 6.200 soruluk Türkçe MMLU üzerinde.
- **Bulgu:** 4 tokenizer'da (gemma-2, llama-3.1, Qwen2.5, aya-expanse): %TR 48,63 / 45,80 / 40,33 / 50,67; token sayısı 497k / 489k / 562k / 435k. MMLU ile korelasyon %TR r=0,90, %Pure r=0,68.
- **Bizim için:** Token şişmesi ölçümümüz (Türkçe talimatın İngilizceye göre token oranı) için hazır metrik tanımı ve atıf. %TR'yi SmolVLA/π0.5/X-VLA tokenizer'larında hesaplayıp K1 kaybıyla ilişkilendirmek ucuz bir ek analiz.
- **Dikkat:** Korelasyon yalnızca 4 model üzerinden (n=4), istatistiksel anlamı zayıf. Hakemsiz ön baskı izlenimi.
- **Kod/veri:** github.com/malibayram/tokenizer_benchmark (ref. [22]) · lisans belirtilmemiş (makale CC BY-NC-ND 4.0).

### 2411.14198 · Why do LMs perform worse for morphologically complex languages? · ★★ · §11
- **Ne:** Eklemeli ↔ bükümlü dil performans açığını yeniden üretiyor ve üç hipotezi test ediyor: morfolojik hiza (MorphScore, 22 dil), token'laştırma kalitesi (sıkıştırma, Rényi entropisi), veri miktarı/byte-premium.
- **Bulgu:** Morfolojik hizanın açığı açıkladığına dair kanıt yok. Token kalitesinin (Rényi) küçük bir rolü var. Byte-premium'a göre ölçeklenmiş verideki Goldfish modellerinde (154 dil) açık anlamlı değil: perplexity eklemeli 143,62, bükümlü 132,63; t(137,36)=1,180, p=0,077.
- **Bizim için:** "Türkçe eklemeli olduğu için zor" açıklamasını makalede kullanmamamız gerektiğini gösteriyor. K1 kaybını Türkçenin VLA/VLM ön eğitimindeki veri azlığına bağlamak daha savunulabilir.
- **Dikkat:** Dil modelleme perplexity'si, alt görev yok. Byte-premium farkı yalnızca marjinal anlamlı (p=0,0518).
- **Katalog düzeltmesi:** Katalogdaki "token'laştırma hizası açıklamaları" yanıltıcı: makale hizayı açıklama olarak *reddediyor*, açığı veri miktarına (byte-premium) bağlıyor.
- **Kod/veri:** https://github.com/catherinearnett/morphscore; OSF https://osf.io/jukzd · lisans belirtilmemiş.

### 2602.22818 · LeRobot (ICLR 2026) · ★★ · §12
- **Ne:** Motor ara katmanından LeRobotDataset formatına, ACT/Diffusion/π0/SmolVLA uygulamalarına ve asenkron çıkarım yığınına kadar uçtan uca açık robot öğrenme kütüphanesi. LIBERO ve Meta-World değerlendirmesi yerleşik.
- **Bulgu:** SmolVLA (450M) fp32 tepe bellek 1,69–1,75 GB. Ortalama gecikme platforma göre ~99–2028 ms; M1 CPU'da örneklerin %2'si 5 s sınırını aşıyor. SO-100'de SmolVLA sync/async başarı %78,3 / 73,3; 60 s'de taşınan küp 9 → 19 (10 bölüm).
- **Bizim için:** Kullandığımız lerobot sürümünün atıf kaynağı. LIBERO entegrasyonu değerlendirme hattımızın tabanı. SmolVLA bellek/gecikme rakamları "küçük VLA + ek matcher" maliyet argümanı için referans. Async'te başarı 5 puan düşüyor (sorting 70 → 50), n=10 bölüm.
- **Dikkat:** Async karşılaştırması 10 bölüm, GA yok. Dil/çok dillilik konusu yok.
- **Kod/veri:** LeRobot reposu; kütüphanenin kendi lisansı metinde belirtilmemiş (Apache-2.0 notları Koch/LeKiwi donanım repolarına ait). Makale CC BY 4.0.

### 2606.08881 · Benchmarking VLAs on SO-101 · ★★ · §12
- **Ne:** Gerçek SO-101'de 4 görevlik benchmark. 400 teleop demo; π0.5, SmolVLA, Wall-X, ACT ince ayarlı. Hata taksonomisi, semantik/yürütme hata ayrımı ve toparlanma metrikleri içeriyor.
- **Bulgu:** Ortalama başarı (model-görev başına 20 bölüm, toplam 320): π0.5 %56,25, Wall-X %51,25, ACT %33,75, SmolVLA %32,5. Dil temellendirme görevi "Selective Color Sorting" her modelde çökük: ACT 0, SmolVLA 5, Wall-X 0, π0.5 10. En sık hata kaynağı yürütme kararsızlığı.
- **Bizim için:** Gerçek düşük maliyetli kolda SmolVLA'nın dil gerektiren görevde neredeyse sıfır olduğu ve dil almayan ACT ile eşit çıktığı gözlemi "VLA dili ne kadar kullanıyor" sorumuzu destekliyor. MahutKol'un gerçek kol değerlendirmesi için hazır taksonomi (semantik vs yürütme hatası) var.
- **Dikkat:** n=20/hücre; yazarlar da SmolVLA–ACT farkının gürültü olabileceğini söylüyor. Tek platform, GA yok.
- **Kod/veri:** veri https://huggingface.co/collections/Qiu-Xinchuan/400-so-101-vla-evaluate-dataset · lisans belirtilmemiş.

### 2610.36420 · SO-101 Bench · ★★★ · §12
- **Ne:** Gerçek SO-101 kurulumunun Isaac Lab dijital ikizinde dil koşullu uzamsal manipülasyon benchmark'ı. 4 görev / 5 aile, 138 nesne (seen / unseen-instance / unseen-class), 916 değerlendirme bölümü, 3.629 sim demo. Gerçek kol için ~4.400 teleop bölümü (so101_bench_real).
- **Bulgu:** En iyi öğrenilmiş politikalar InternW0-Δ 61,4 [58,5; 64,1] ve Galaxea 0.5 60,8, π0.5 41,0. Uzamsal görevlerde (next-to / between) %34–44; görülmemiş sınıfta 30–43 puan kayıp. Kod yazan LLM ajanı (GPT-6.1 Sol + Galaxea) 83,2. Sim → gerçek sıralaması korunuyor: Spearman ρ=1,00, MMRV 0,000 [0,000; 0,169]; ancak sim mutlak başarıyı 9–31 puan fazla tahmin ediyor.
- **Bizim için:** (1) Raporlama şablonu: bootstrap %95 GA + MMRV ile "sıralama transferi". (2) Uzamsal ilişki görevi MahutKol'un FRONT/BACK/LEFT/RIGHT görevine çok yakın; π0.5 bu tür görevde zayıf. (3) LLM'in yüksek seviyede komutu ayrıştırıp düşük seviyeyi öğrenilmiş politikaya devretmesi ve ablasyonda dil modeli seçiminin belirleyici çıkması, "LLM-matcher + dondurulmuş VLA" tasarımımıza paralel.
- **Dikkat:** Tüm politikalar sabit 36 saatlik bütçeyle ince ayarlı; bazıları eğitimi tamamlanmamış. Ajanların LLM süresi sayılmıyor. SmolVLA liderlik tablosunda yok. Yalnızca İngilizce.
- **Katalog düzeltmesi:** "Hazır politika kutudan çıktığı gibi çalışmıyor" yalnızca motivasyon cümlesi. Makaledeki politikalar benchmark verisiyle ince ayarlı ve ikizde eğitilenler gerçek kolda yeni ortamda çalışıyor.
- **Kod/veri:** Website/GitHub/HF bağlantıları var (metinde URL yok) · lisans belirtilmemiş (makale CC BY 4.0).

## ★ (yalnızca özet + giriş okundu)
### 2307.15818 · RT-2 · ★ · §1
- **Ne:** VLM'yi robot yörüngeleri + web VQA üzerinde birlikte ince ayarlar; eylemler metin token'ı olarak ifade edilir (VLA terimi bu çalışmada tanımlanıyor).
- **Bulgu:** 6k değerlendirme denemesi; yeni nesnelere genelleme ve eğitimde olmayan komutları yorumlama (sayı/ikon üzerine koyma, en küçük/en büyük nesne) gibi "emergent" yetenekler; chain-of-thought ile çok adımlı akıl yürütme. Özette sayısal başarı oranı yok.
- **Bizim için:** "Dil bilgisi web VLM'den gelir" iddiasının kaynağı; ama LIBERO'daki SmolVLA/π0.5 ince ayarı İngilizce 40 cümleye daralıyor, bu iddia Türkçe için otomatik geçerli değil (K1 ile test ediyoruz).

### 2405.12213 · Octo · ★ · §1
- **Ne:** Open X-Embodiment'tan 800k yörüngeyle eğitilmiş açık transformer politikası; dil komutu veya hedef görüntüyle yönlendirilir, tüketici GPU'da birkaç saatte ince ayar.
- **Bulgu:** 9 robot platformunda ince ayar için çok yönlü başlangıç noktası (özet düzeyi; sayı okunmadı).
- **Bizim için:** Dil dalı küçük (T5 tabanlı kodlayıcı, özette belirtilmemiş); çok dilli test için zayıf aday. Tarihsel temel, arm listemize eklemeye değmez.

### 2501.09747 · FAST · ★ · §1
- **Ne:** Eylem dizisini DCT ile sıkıştıran tokenizasyon (FAST) ve evrensel FAST+ tokenizer (1M gerçek yörünge).
- **Bulgu:** π0 ile birleşince 10k saat robot verisine ölçeklenip difüzyon VLA'larla eşleşiyor, eğitim süresi en çok 5x azalıyor.
- **Bizim için:** Dil tarafıyla ilgisi yok; π0-FAST'ın eylem temsilini anlamak için arka plan. Düşük öncelik (★ fazla olabilir).

### 2503.14734 · GR00T N1 · ★ · §1
- **Ne:** İnsansı robotlar için açık VLA: System 2 (VLM) + System 1 (difüzyon transformer), gerçek/insan videosu/sentetik karışık veriyle.
- **Bulgu:** Simülasyon kıyaslarında imitation learning taban çizgilerini geçiyor; Fourier GR-1 üzerinde dil koşullu iki kollu görevler. Özette sayı yok.
- **Bizim için:** GR00T N1.7 (2610.10178) ve NegaAlign'da π0.5 ile birlikte test edilen model ailesi; ileride dördüncü bir dondurulmuş VLA adayı olabilir.

### 2510.13054 · VLA-0 · ★ · §1
- **Ne:** Eylemleri düz metin olarak üreten, VLM'ye hiç yapı değişikliği yapmayan VLA.
- **Bulgu:** LIBERO'da aynı robot verisiyle eğitilen tüm yöntemleri (π0.5-KI, OpenVLA-OFT, SmolVLA dahil) geçiyor; gerçek dünyada SmolVLA'yı geçiyor (özetten; sayı okunmadı).
- **Bizim için:** Eylemi metin çıktısı olan VLM kullandığı için Türkçe girdiyi doğrudan işleyebilen VLM omurgasıyla (örn. çok dilli Qwen) güçlü bir aday arm; kod/model açık (vla0.github.io).
- **Kod/veri:** https://vla0.github.io/ (lisans belirtilmemiş)

### 2610.11952 · NegaAlign · ★★ · §2
- **Ne:** Olumsuz talimatları ("X'e dokunma") izlemek için VLM katmanlarına takılan Negation Transformation Layers; yalnızca eklenen 11.6M parametre eğitilir, eylem başı dondurulmuş.
- **Bulgu:** π0.5 olumsuz talimat başarısı NegaBench'te %2.60 → %88.45, gerçek dünyada %12.4 → %88.8; olumlu talimat korunuyor. GR00T ve π0 üzerinde de tutarlı kazanç.
- **Bizim için:** Mevcut VLA'ların olumsuzluğu hemen hemen hiç işlemediğinin kanıtı; "reject" gerekçemizi destekler: "X'i alma" gibi Türkçe komut tasnif listesinde ya reddedilmeli ya da kapalı liste dışı sayılmalı.

### 2312.10807 · Bridging Language and Action (survey) · ★ · §2
- **Ne:** Dil koşullu manipülasyon taraması: dil durum değerlendirme / politika koşulu / bilişsel planlama / birleşik VLA olarak sınıflanıyor.
- **Bulgu:** Beş eksende (eylem ayrıntısı, veri-denetim rejimi, maliyet-gecikme, ortam-değerlendirme, görev spesifikasyonu) analiz ve "key debates"; sayı yok.
- **Bizim için:** Raporda taksonomi ve ilgili çalışma bölümü için atıf kaynağı; yöntem çıkarımı yok.

### 2605.19678 · RoVLA · ★ · §3
- **Ne:** Eğitimli çoklu tutarlılık kısıtları: anlamca eşdeğer talimat yeniden yazımları (IC), yörünge (EC), gözlem bozulması (OC).
- **Bulgu:** LIBERO-Plus, RoboTwin 2.0 ve gerçek görevlerde güçlü taban çizgilerini geçtiği söyleniyor; özette sayı yok. Kod yayınlanacak (github.com/HCPLab-SYSU/RoVLA).
- **Bizim için:** Parafraza sağlamlığını eğitimle çözen alternatif; bizim "VLA'ya dokunma" hattının karşıtı. Tartışma bölümünde "eğitimli yaklaşım vs. eşleştirici" karşılaştırması için.

### 2510.00037 · RobustVLA · ★ · §3
- **Ne:** 4 modalitede (gözlem, eylem, ortam, dil) 17 bozulma altında VLA sağlamlığı; çıktı için en kötü durum eylem gürültüsüne karşı çevrimdışı sağlam optimizasyon, girdi için tutarlılık.
- **Bulgu:** En kırılgan modalite eylem; görsel sağlam VLA'lar diğer modalitelere aktarmıyor; π0 en sağlam. LIBERO'da π0 omurgasında +%12.6, OpenVLA'da +%10.4 mutlak kazanç.
- **Bizim için:** Dil bozulmasının (eş anlamlı/belirsiz talimat) çoğu modaliteden daha az zararlı olabileceğine dair bağlam; eylem gürültüsü ile kıyas için. Dil bozulma ayrıntısı bu okumada yok.

### 2410.05191 · LADEV · ★ · §3
- **Ne:** Dile dayalı VLA test platformu: dilden sim ortamı üretimi, talimat paraphrase mekanizması, toplu test.
- **Bulgu:** Birkaç SOTA VLA üzerinde deneyler; özette sayı yok.
- **Bizim için:** Parafraz üretme yöntemi (LLM tabanlı) SC_* kollarımıza fikir olabilir; sayı çıkarmak için tam metin gerekir.

### 2409.12894 · VLATest · ★ · §3
- **Ne:** VLA'lar için sahne üreten fuzzing çerçevesi; 7 temsilci VLA üzerinde ampirik çalışma.
- **Bulgu:** Güncel VLA'lar pratik kullanım için yeterince sağlam değil; etkenler: karıştırıcı nesne sayısı, ışık, kamera, görülmemiş nesne, talimat mutasyonu.
- **Bizim için:** Talimat mutasyonunun VLA başarısını düşürdüğünün dolaylı desteği; rakamlar özette yok.

### 2610.05818 · What the Guard Misses, the Robot Executes · ★ · §3
- **Ne:** Zararlı niyetli ama sıradan görev talimatlarında metin korumalarının (guard) açık vs örtük niyet ayrımı.
- **Bulgu:** π0.5 her açıklık seviyesinde görevi tamamlıyor; guard'lar açık talepleri yakalıyor, örtük zararda %95'e varan koşuda görev tamamlanıp bayrak kalkmıyor; aktivasyon probları robot eğitiminden sonra zayıflıyor.
- **Bizim için:** VLA'nın kendi başına reddetme yeteneği yok; reject kararı VLA dışında (eşleştirici) verilmeli: kapalı liste dışı = reddet. Dil modelinin güvenliği örtük niyette yetmiyor.

### 2610.10178 · Do VLAs Understand Instructions? · ★ · §4
- **Ne:** π0.5 ve GR00T N1.7 eylem modülünde aktivasyon/atıf yamalama; LIBERO talimatı 5 stratejiyle bozuluyor (eş anlamlı, anlamsal ölçek, yön, rastgele nesne, boş).
- **Bulgu:** Her iki model soyut yeniden ifade ve var olmayan nesneye atfa görece duyarsız; boş talimata ve özellikle yön diline güçlü tepki. Etki GR00T'ta erken cross-attention katmanlarında, π0.5'te dağınık.
- **Bizim için:** K0−K9 marjımızla uyumlu mekanistik destek: eş anlamlı değişim zayıf, boş/yönel bozulma güçlü. "Eş anlamlı zayıf" Türkçe zero-shot'ın neden bazen çalıştığını da açıklayabilir. Kapalı döngü değil (açık döngü).

### 2601.15197 · LangForce · ★ · §4
- **Ne:** Hedef güdümlü veri toplamada talimat görüntüden tahmin edilebildiği için talimat–eylem koşullu karşılıklı bilgisi sıfırlanıyor ("Information Collapse"); Bayesçi ayrıştırma + gizli eylem sorguları ile PMI maksimize ediliyor.
- **Bulgu:** Üç benchmark'ta kazanç; OOD SimplerEnv'de +%11.3.
- **Bizim için:** LIBERO-Spatial/Object/10'da dilsiz çözülmenin teorik açıklaması; neden yalnız Goal'ü ana suite seçtiğimizin gerekçesi. Kod: "this" bağlantısı (URL metinde net değil).

### 2608.21740 · CounterAlign · ★ · §4
- **Ne:** Uzman eylem parçasını farklı bir talimatla eşleyip karşı-olgusal negatifler üretir; nnPU ayrıştırıcı + çevrimdışı RL ile talimata bağlı ödül.
- **Bulgu:** Nesne konumu ve görev bozulmalarına sağlamlık artışı, gerçek robotta taban çizgilerini geçme iddiası; bu okumada sayı yok. Girişte "güçlü VLA'lar parafrazlara karşı kırılgan" ifadesi var.
- **Bizim için:** K9 (yanlış talimat) kolumuzun eğitimde kullanılan karşılığı; yeniden eğitim gerektirdiği için bizim hat değil.

### 2610.21251 · Do VLAs Really Follow Instructions? · ★ · §4
- **Ne:** "Nasıl" (How) düzeyi talimatların ("havucu yeşil ucundan tut") VLA'larda etkisini ölçer; SIMPLER-IN benchmark'ı.
- **Bulgu:** How-düzeyi talimatlar mevcut VLA'lara yardım etmiyor, başarıyı düşürüyor; segment düzeyi zenginleştirilmiş talimatla eğitim tepkiselliği artırıyor ama başarıyı tutarlı yükseltmiyor.
- **Bizim için:** Dilin ince ayrıntısına VLA'nın duyarsızlığını destekler; kapalı listede yalnızca "ne" (hangi görev) kalmasını meşrulaştırır. Kod: github.com/sangwu99/how-level-vla-Arxiv.

### 2609.38616 · ReGuide (Correcting WHERE, Preserving HOW) · ★ · §4
- **Ne:** Eğitimsiz sarmalayıcı: referans nesne pozlarıyla uç efektörü talimat verilen nesneye yönlendirir, dondurulmuş politika oradan devam eder.
- **Bulgu:** Çoklu VLA omurgasında ve gerçek robotta başarı artışı iddia edilir (özet kesik, sayı yok). Gözlem: VLA'lar yeniden birleşimde küresel yönelimi kaybediyor, yerel beceriyi koruyor.
- **Bizim için:** Dondurulmuş VLA + takılabilir dış modül örneği, bizim "VLA'ya dokunmama" tasarımımızla aynı felsefe.

### 2611.28803 · DeRail (CAS) · ★ · §4
- **Ne:** Bölüm ortasında talimat değişince politika eski yörüngede kalıyor ("trajectory hijacking"); eğitimsiz, model bağımsız Counterfactual Action Steering.
- **Bulgu:** LIBERO-Goal-Switch ve CALVIN-Custom-Switch, 5 VLA/WAM; CALVIN-Custom-Switch [15,21] aralığında π0.5 %5.8 → %54.6.
- **Bizim için:** Sesli komut deneyinde talimat ortada değişirse ne olur sorusu için hazır benchmark (LIBERO-Goal-Switch); kullanıcı komutunu düzeltirse eşleştirici tekrar çalışmalı.

### 2604.18000 · BeTTER · ★ · §4
- **Ne:** Nedensel müdahaleli (uzamsal düzen kayması, zamansal ekstrapolasyon) tanı benchmark'ı; yürütme hatasını akıl yürütme hatasından ayırıyor.
- **Bulgu:** SOTA VLA'lar dinamik senaryolarda ağır biçimde başarısız; "sözcüksel-kinematik kısayol", davranışsal atalet, anlamsal özellik çöküşü. Statik değerlendirme bunu maskeliyor.
- **Bizim için:** Statik LIBERO sonuçlarının dil anlayışının kanıtı olmadığı iddiasını destekler.

### 2610.06078 · Do VLAs Understand ... or Replay? · ★ · §4
- **Ne:** 7 VLA'da fiziksel özellik (kütle, kırılganlık, sürtünme...) farkındalığı; doğrusal sondalama + RSA; LIBERO'da nesne kütlesini artırıp dil veya görüntüyle bildirme.
- **Bulgu:** Fiziksel özellikler anlamsal özelliklerden (kategori, malzeme) daha az çözülebilir; robot ön eğitimi dil akışında fiziksel özelliklerin doğrusal kodlamasını zayıflatıyor; çoğu VLA ağır nesnede aynı kaldırma davranışını sürdürüyor.
- **Bizim için:** "Robot eğitimi VLM'nin dil bilgisini aşındırır" bulgusu: Türkçe zero-shot'ın neden bozulduğuna dair destek.

### 2609.07474 · Where Should Language Sit in a Multimodal Model? · ★ · §4
- **Ne:** İnsan algısında dilin rolü derlemesi + 6 VLM ve 2 robot politikasıyla ipucu çatışma deneyleri.
- **Bulgu:** Kalan ipucu güvenilirlik sırasıyla ağırlıklandırılıyor (ideal gözlemcinin eğiminin %11–82'si); birçok yanıt metni kopyalıyor; her eğitim karesinde görevi belirleyen görsel ipucu hiç öğrenilmiyor çünkü dil yolu veriyi zaten açıklıyor.
- **Bizim için:** Dilin baskın ipucu olduğunu gösteren doğrudan destek (Goal suite'te dil kazanır). Katalogdaki not ("LIBERO-Object talimatsız çözülüyor" bulgusu) özette yok, doğrulanmadı.
- **Katalog düzeltmesi:** ★ düşük kalabilir ama ipucu-çatışma bulgusu K9 marjı yorumu için ilginç; "derleme" ifadesi eksik, 2 robot politikası deneyi de var.

### 2601.14133 · TwinBrainVLA · ★ · §5
- **Ne:** Donuk "sol beyin" VLM + eğitilen "sağ beyin" (Asymmetric MoT), akış eşlemeli eylem uzmanı.
- **Bulgu:** SimplerEnv ve RoboCasa'da taban modellere göre kazanç; özette sayı yok. Katalogdaki "VQA ile 1:1 ortak eğitim çözmüyor" ifadesi özette yok.
- **Bizim için:** Donuk dil/anlam yolunu koruyan mimari; Türkçe için ortak kod: github.com/ZGC-EmbodyAI/TwinBrainVLA.

### 2605.06175 · VLA-GSE · ★ · §5
- **Ne:** Spektral ayrıştırma ile genel (paylaşılan) + özel (yönlendirilen) uzmanlı PEFT.
- **Bulgu:** Parametrelerin %2.51'ini güncelleyerek LIBERO-Plus'ta ortalama %81.2 zero-shot başarı; VLM yeteneği LoRA düzeyinde korunuyor.
- **Bizim için:** İleride Türkçe LoRA ince ayarı yaparsak unutmayı azaltan tarif; şimdilik hat dışı.
- **Kod/veri:** github.com/YuhuaJiang2002/VLA-GSE

### 2603.09298 · CORAL · ★ · §5
- **Ne:** Donuk tek VLA omurgası + görev başına LoRA uzmanı; "CORAL Manager" dil talimatını uygun uzmana yönlendirir.
- **Bulgu:** Galaxea R1 ve LIBERO/WidowX/Google Robot'ta çok görevli girişimi aşıyor; özet kesik, sayı yok.
- **Bizim için:** Talimat→uzman yönlendirme bizim "komut→beceri eşleştirme" fikrinin mimari akrabası; ancak burada yönlendirici de İngilizce talimat indeksi kullanıyor.

### 2512.11921 · LoRA-Based Fine-Tuning for Accessible Physical AI · ★ · §5
- **Ne:** 3.1B parametreli VLA'yı LoRA + nicemleme ile 8GB VRAM'de çalıştırma; SO101'de düğme basma görevi.
- **Bulgu:** 200 demo ile etkili manipülasyon; ayrıntılı başarı oranı bu okumada yok.
- **Bizim için:** Düşük maliyetli kol (bizimki gibi) üzerinde SmolVLA tarzı ince ayar tarifi ve hata analizi.

### 2611.31511 · Near-Zero Forgetting Is Not Enough · ★ · §5
- **Ne:** π0 + deneyim tekrarıyla sürekli öğrenmede LIBERO ve LIBERO-Plus'ta OOD sağlamlık.
- **Bulgu:** Dağıtım içi unutma ~0 ama önceki görevlerde OOD performansı hızla çöküyor; kayma çok-kipli ve eylem özelliklerinde yoğunlaşıyor; doğrusal problar OOD özelliklerin bilgi taşıdığını ama okunamaz olduğunu gösteriyor.
- **Bizim için:** Türkçe ek eğitim yapılırsa ID skoru (LIBERO) ile yanıltılabileceğimizi gösterir; değerlendirmede OOD kolu şart.

### 2610.24587 · LIBERO-Pro2.0 · ★ · §7
- **Ne:** LIBERO üzerinde 22 statik bozulma + 20 çalışma anı müdahalesi, 6 boyut (Condition, Environment, Observation, Execution, Robot State, Language); 1,648 doğrulanmış örnek, 39,390 eğitim yörüngesi.
- **Bulgu:** 17 politika; çalışma anı kaymalarında ortalama 26.5 puan düşüş (en çok 32.5).
- **Bizim için:** "Language" boyutu var; K0 skorlarımız bu benchmark'taki Language alt kümesiyle karşılaştırılabilir. Web/GitHub/HF/leaderboard var; lisans belirtilmemiş.

### 2609.24350 · LIBERO-VPro · ★ · §7
- **Ne:** Görsel kanıt bozulması, kamera bayatlığı, kaynak tutarlılığı, sahne değişimi; 12 kategori, 96 ayar, 3,296 durum.
- **Bulgu:** 3 VLA + 3 WAM, ~196,000 simüle bölüm + 200 gerçek Franka denemesi; güçlü nominal başarı zayıflıkları maskeliyor.
- **Bizim için:** Dil değil görsel; ancak 196k bölümlük ölçek değerlendirme istatistik tasarımı için referans. Düşük öncelik.

### 2610.16567 · VLA-GAUGE · ★ · §7
- **Ne:** 6 yetenek paketi, tek faktör duyarlılık + kombinatoryal bozulma, tanıya dayalı ince ayar.
- **Bulgu:** 12 VLA; ortalama Zero-Shot Score yalnızca %22.3; kombinatoryal bozulmalarda ortalama R-Score 9.3; tanıya dayalı ince ayar π0.5'in genellemesini 72.4, sağlamlığını 31.8 puan artırıyor (özetteki ifade; birim "scoring points").
- **Bizim için:** "LIBERO yüksek ama gerçek zero-shot düşük" iddiasına rakam desteği.

### 2611.05093 · LoopQ · ★ · §7
- **Ne:** Nicemlenmiş VLA'ların adil kapalı çevrim kıyası: RTN, AWQ, GPTQ, ActQuant, QuantVLA; 4 VLA, >180,000 bölüm, LIBERO + LIBERO-plus.
- **Bulgu:** Bellek 2–3x azalıyor; VLA'ya özel PTQ yöntemleri basit genel yöntemlerin altında kalıyor; LIBERO'da kayıp görünmeyen ayarlar LIBERO-plus'ta 1.5–4.3 puan kaybediyor.
- **Bizim için:** İstatistik titizliği örneği (eşleştirilmiş bozulma testi, yeniden üretilebilirlik denetimi); Jetson/L4 üzerinde küçük VLA çalıştırma ihtimali için.

### 2602.12281 · CoVer / CoVer-VLA · ★ · §8
- **Ne:** Test anı doğrulama: VLM'den yeniden ifadeler × eylem adayları, karşıtsal doğrulayıcı en iyi ifade–eylem çiftini seçer.
- **Bulgu:** Aynı veriyle ön eğitim ölçeklemeye göre SIMPLER'de +%22 dağıtım içi, +%13 OOD.
- **Bizim için:** Ifade çeşitlendirmesi + seçim fikri bizim eşleştirici ile uyumlu ama adım başına çok aday maliyetli; biz tek seferlik liste eşleştirme yapıyoruz (daha ucuz).
- **Dikkat:** Katalog notu: Rephrase Before You Act ölçümünde tabanın altında kaldığı; burada doğrulanmadı.

### 2511.14178 · VLA-Pilot · ★ · §8
- **Ne:** İnce ayarsız, çıkarım anında politika yönlendirme; dondurulmuş VLA'nın üretim dağılımından doğru modu seçer.
- **Bulgu:** Simülasyon ve gerçek robotlarda başarı artışı iddiası; özette sayı yok.
- **Bizim için:** "İstenen davranış zaten dağılımda, seçim hatası var" görüşü bizim görüşümüzle uyumlu (dil yönergesi seçimi).

### 2605.21242 · To Select or not to Select · ★★ · §9
- **Ne:** Doğal dil görev tanımından gereken robot fiziksel yeteneğini (fly, wheels, legs...) tahmin eden küçük model.
- **Bulgu:** ~133M parametreli iki cümle kodlayıcı (mpnet + MiniLM) topluluğu stratifiye 200 örnekte %83.5 eşleşme; Kimi K2 %72.0, GPT-OSS-120B %71.5, Llama-4-Scout-17B %69.0 (aynı zero-shot istem).
- **Bizim için:** Kapalı etiket kümesinde küçük cümle kodlayıcı büyük LLM'yi geçiyor: embedding en yakın komşu eşleştiricimizi destekler. Veri sentetik (LLM üretimi) ve 200 örnek, küçük test.

### 2510.16756 · ELLSA · ★ · §10
- **Ne:** Görme, metin, konuşma ve eylemi tek mimaride çift yönlü üreten SA-MoE tabanlı model.
- **Bulgu:** Konuşma etkileşimi ve robot manipülasyon kıyaslarında modaliteye özel taban çizgilerine denk; "defective instruction rejection" ve eylem kesintisi (barge-in) davranışları.
- **Bizim için:** "Hatalı talimatı reddetme" ifadesi, bizim reject seçeneğiyle doğrudan ilgili; uçtan uca konuşma yöntemi bizimkiyle (ASR → eşleştirici) karşıt.

### 2407.03791 · M5 · ★ · §11
- **Ne:** 41 dilde, 8 veri kümesi, 5 görevli çok dilli/çok kültürlü LMM benchmark'ı; M5-VGR ve M5-VLOD.
- **Bulgu:** Yüksek/düşük kaynaklı diller arasında görevden bağımsız fark; büyük modeller çok dilli kurulumda her zaman küçükleri geçmiyor; açık kaynak modeller VLOD'da rastgeleyi aşmıyor. Katalogdaki "LLaVA 7B Türkçe ~0.51" bu okumada doğrulanmadı.
- **Bizim için:** "Büyük = daha iyi" varsayımına karşı; küçük VLM ile Türkçe için dikkat.

### 2311.07463 · MEGAVERSE · ★ · §11
- **Ne:** 22 veri kümesi, 83 dilde LLM/VLM kıyası (GPT-3.5/4, PaLM2, Gemini-Pro, Mistral, Llama2, Gemma); iki çok kipli veri kümesi.
- **Bulgu:** Büyük modeller küçüklerden iyi (düşük kaynaklı dillerde dahi); birçok modelde benchmark kirlenmesi (contamination) olasılığı.
- **Bizim için:** Çeviri kolları (K2) için LLM seçiminde GPT-4 sınıfı model kanıtı; kirlenme uyarısı: LIBERO talimat cümleleri public olduğu için eşleştirici LLM'i ezber yapabilir.

### 2611.10831 · Turkish Visual Reasoning · ★ · §11
- **Ne:** BİLSEM, MM-IQ, Visual Puzzles, PuzzleVQA üzerinde çok dilli görsel akıl yürütme; veri karıştırma ve SFT stratejileri; LLM-as-a-Judge.
- **Bulgu:** Temel modeller ince ayarlı olanlardan daha kararlı; SFT model çöküşüne yol açabiliyor (sonsuz döngü veya boş çıktı).
- **Bizim için:** Türkçe VLM'i ince ayarla "iyileştirme" riskinin kanıtı; dondurulmuş VLA + dış eşleştirici yaklaşımını destekler. Robotla ilgisi yok.

### 2601.07020 · TurkBench · ★ · §11
- **Ne:** 21 alt görev, 8,151 örnekli Türkçe LLM benchmark'ı (Bilgi, Dil Anlama, Akıl Yürütme, İçerik Moderasyonu, Dilbilgisi, Talimat İzleme).
- **Bulgu:** Model sonuçları özetin dışında; çeviri benchmark'ların Türkçeye yetmediği gerekçesi.
- **Bizim için:** "Talimat İzleme" alt kümesi Türkçe LLM seçerken referans; eşleştirici LLM'i seçmek için kullanılabilir. Kod/veri: huggingface.co/turkbench.

### 2407.12402 · TurkishMMLU · ★ · §11
- **Ne:** 10,000+ soruluk, uzmanlarca yazılmış Türkçe MMLU (9 ders); 20+ LLM zero/few-shot, CoT.
- **Bulgu:** Otomatik çevirinin hataya ve kültürel yanlılığa açık olduğu gerekçesi; model puanları özet düzeyinde okunmadı.
- **Bizim için:** "Makine çevirisiyle benchmark yapmak sorunlu" argümanı; K2 çeviri kolunun neden hata kaynağı olduğunu savunmak için atıf.

### 2501.00593 · TR-MMLU · ★ · §11
- **Ne:** Türk eğitim sisteminden 280k sorudan seçilmiş 6,200 çoktan seçmeli soru, 62 bölüm.
- **Bulgu:** Tokenizasyon ve ince ayar stratejilerinin etkisi vurgulanıyor; sayı yok.
- **Bizim için:** Düşük öncelik; Türkçe LLM yetkinlik referansı (TurkishMMLU ile aynı rol).

### 2509.05486 · The Token Tax · ★ · §11
- **Ne:** 11 LLM, AfriMMLU (5 konu, 16 Afrika dili); token doğurganlığı (fertility) ile doğruluk ilişkisi.
- **Bulgu:** 10 modelde 50 model–konu eğiminin hepsi negatif, 24'ü p<0.05, 12'si FDR düzeltmesinden sonra anlamlı; token iki katı olunca eğitim maliyeti dört katı.
- **Bizim için:** Türkçe de eklemeli (agglutinative); Türkçe talimatın daha fazla token üretmesi VLM omurgasında K1'i zayıflatabilir. Afrika dilleri, Türkçeye doğrudan geçerli değil.

### 2603.05883 · VerChol · ★ · §11
- **Ne:** Eklemeli diller için dilbilgisi öncelikli 4 katmanlı tokenizer (sözlük, morfolojik ayrıştırma, hece, karakter).
- **Bulgu:** Sadece Tamil Vikipedi üzerinde doğrulanmış: fertility 1.86 (SentencePiece BPE 2.85, Indic BPE 3.52), %35 daha az token. Türkçe uyarlaması yalnızca öneri aşamasında.
- **Bizim için:** Türkçe için hiçbir sonuç yok; tek kişilik çalışma notu (working paper), düşük ★ olmalı.
- **Katalog düzeltmesi:** Katalog "Türk dilleri dahil" diyor; makalede doğrulama yalnız Tamil, Türkçe sadece uyarlama çerçevesi.

### 2611.03605 · ufakzeka-kulak · ★ · §11
- **Ne:** 31.6M parametreli, sıfırdan eğitilmiş Türkçe ASR (FastConformer + TDT + CTC); 4,977 saat, Apache-2.0.
- **Bulgu:** Normalize WER FLEURS TR test 0.0921 (%95 AA 0.0792–0.1055), Common Voice 27.0 TR 0.0916; Whisper large-v3 (greedy) 0.0604 ve 0.0767; konuşma dilinde 0.3807. Whisper base ve small'dan daha iyi.
- **Bizim için:** Sesli komut hattında Whisper'a hafif, çevrimdışı Türkçe alternatif; ancak large-v3'ten kötü ve konuşma dilinde WER 0.38, kapalı liste eşleştirici ASR hatasına dayanıklı olmalı.
- **Kod/veri:** Apache-2.0 (metinde belirtilen).

### 2608.21407 · Mamba-based SmolVLA action experts · ★ · §12
- **Ne:** SmolVLA eylem uzmanında nedensel öz-dikkat yerine Mamba; LIBERO'da yürütme ufku N∈{1,25,50}.
- **Bulgu:** N=50'de Mamba uzmanı Transformer tabanını %7.8 geçiyor (özet). Metinde bir tabloda 84.7 ± 3.7 görülüyor; hangi suite/ayar olduğu bu okumada doğrulanmadı.
- **Bizim için:** Katalog 84.7 ± 3.7'yi "SmolVLA LIBERO-Goal tekrarı" olarak anıyor; tablo satırı doğrulanmalı. Karşılaştırma noktası: bizim K0 sağlaması.
- **Dikkat:** Yürütme ufku (action chunk N) başarıyı etkiliyor; K0'ımızda aynı N kullanılmalı.

### 2607.24481 · ArmnetBench v0.1 · ★ · §12
- **Ne:** SO-101 hücrelerinden kol çiftliği; 7 politika, 12 görev, tek ve iki kollu.
- **Bulgu:** Görev başına 50 demo ile eğitim/ince ayar; 2,518 politika koşusu + 600 referans demo, 3,118 bölüm, üçlü etiket (başarılı/suboptimal/başarısız).
- **Bizim için:** Düşük maliyetli kol üzerinde gerçek dünya değerlendirme protokolü ve etiketleme şeması; MahutKol kolunda ileride uygulanabilir.

### 2605.20774 · VLA-REPLICA · ★ · §12
- **Ne:** Hazır parçalardan kurulabilen, tekrarlanabilir gerçek dünya VLA benchmark'ı; ID/OOD protokolleri ve küçük demo kümesi.
- **Bulgu:** Bağımsız kurulmuş düzeneklerde tutarlı sonuçlar (tekrarlanabilirlik iddiası); sayı özette yok.
- **Bizim için:** Gerçek kol değerlendirmesi için hafif, tekrarlanabilir protokol örneği. Veri/kod: irvlutd.github.io/VLAReplica/ (lisans belirtilmemiş).

### 2304.13705 · ACT / ALOHA · ★ · §12
- **Ne:** Düşük maliyetli (<$20k) iki kollu teleoperasyon donanımı ve Action Chunking with Transformers (ACT).
- **Bulgu:** 6 zor gerçek dünya görevinde (örn. şeffaf çeşni kabı kapağı, pil yerleştirme) %80–90 başarı, yalnızca 10 dakikalık demo ile.
- **Bizim için:** Ana hattaki ACT one-hot politikasının kaynağı; ACT dil almaz, bizim "komut → one-hot" hattıyla aynı fikir (dil yerine kapalı liste indeksi).
