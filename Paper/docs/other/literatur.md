# Literatür: Türkçe / çok dilli / sesli VLA

> §1–4 arama özetlerine dayanıyor. Tam metni okunanlar: en altta "Ayrıntılı okuma notları" (2026-11-18, 3 çok dilli makale) ve "Tam metin okuma notları (2026-12-04)" (6 yeniden ifade / ön katman makalesi). Tüm makalelerin listesi ve özeti: `kaynak_katalogu.md`.

## 1. Çok dilli VLA (en yakın işler)
- **When Does Language Matter? Multilingual Instructions Reveal Step-wise Language Sensitivity in VLA Models** (ACL 2026), arXiv [2606.11906](https://arxiv.org/abs/2606.11906): LIBERO'yu 10 dile çeviriyor, başarı İngilizce dışında %30–50 düşüyor. Çözüm olarak gradyan yönlendirmeli, adım bazlı hizalama öneriyor. **Türkçe var mı kontrol et.**
- **Beyond English: Uncovering the Multilingual Gap in VLA Models**, arXiv [2606.15714](https://arxiv.org/abs/2606.15714): LIBERO + SimplerEnv. Açığın ana nedeni temel VLM'in dil kaynağı. Çok dilli VQA ile birlikte eğitim açığı kapatıyor.
- **Measuring Language Transfer in Robot Policies: Adding Greek to a Cosmos3 VLA**, arXiv [2609.07470](https://arxiv.org/abs/2609.07470): Tek bir dil için "o dilde eğit ve değerlendir" yaklaşımı. Bizim "doğrudan Türkçe eğitim" kolumuzun birebir örneği.
- **Where Should Language Sit in a Multimodal Model?**, arXiv [2609.07474](https://arxiv.org/abs/2609.07474): Uyarı: LIBERO-Object talimatı okumadan da çözülebiliyor (okunamayan talimatla OpenVLA-OFT %97–100). Dil etkisini ölçmek için suite seçimi kritik. **Not (2026-12-04):** bu atıf muhtemelen yanlış makaleye (bkz. `kaynak_katalogu.md`); aynı bulgunun doğrulanmış kaynağı 2610.19438: OFT yanlış talimatla Object'te %96 doğru, Spatial'da %74 doğru kase, Goal'da 0.

## 2. Talimat sağlamlığı (yeniden ifade / paraphrase)
- **LIBERO-Para**, arXiv [2603.28301](https://arxiv.org/abs/2603.28301): Yeniden ifadeyle 22–52 puan düşüş, düşüşün büyük kısmı nesne kelimesi değişiminden. Metrikleri doğrudan kullanılabilir. (Tam metin notu aşağıda; SmolVLA bu makalede yok.)
- **CoBoVLA**, arXiv [2611.22395](https://arxiv.org/abs/2611.22395): SmolVLA ile karşılaştırma yapıyor (biz de SmolVLA kullanıyoruz).
- **Grounded Semantic Re-Binding**, arXiv [2608.02497](https://arxiv.org/abs/2608.02497): Dondurulmuş T5 dil yolu + sıfırdan eylem uzmanı. LIBERO-Para'da SmolVLA 4.5 → 49.1, VLA-Adapter 46.8 → 70.9 (eski "56 → 75" yalnız VLA-Adapter'ın 100 bölümlük tanı kümesi). Tam metin notu aşağıda.
- **LADEV** [2410.05191](https://arxiv.org/abs/2410.05191), **VLATest** [2409.12894](https://arxiv.org/abs/2409.12894), **RobustVLA** [2510.00037](https://arxiv.org/abs/2510.00037): Talimat bozma (mutation) ve test platformları.

## 3. Sesli VLA (ASR'siz ya da ASR'li)
- **VLAS** (ICLR 2025), arXiv [2502.13508](https://arxiv.org/abs/2502.13508): Konuşmayı doğrudan alan, LLaVA tabanlı model. CALVIN'de sentetik konuşmayla eğitilmiş. Temel referans.
- **Speech-π0.5 (Audio-Language-Action)**, arXiv [2610.33866](https://arxiv.org/abs/2610.33866): Ham konuşmadan doğrudan eyleme gidiyor ve ASR→VLA hattında hata birikimini savunuyor.
- **SVA: Speech-enabled VLA**, [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S003132032501578X): Simülasyon.

## 4. Türkçe
Türkçe robot manipülasyon veri kümesi ya da Türkçe VLA bulunamadı. Bu bizim katkı alanımız olabilir: Türkçe LIBERO çevirisi, sesli Türkçe set, kendi 9 nesneli görevimiz.

## Karşılaştırma eksenleri (önerilen deney kolları)
Verilen fikirler:
1. Çok dilli temel modelli VLA'ya Türkçe talimatı doğrudan vermek (sıfır atış)
2. Türkçe → İngilizce çeviri (MT/LLM) + İngilizce VLA
3. Türkçe talimatlarla ince ayar yapılmış VLA

Ek fikirler:
4. **Karışık dilde ince ayar** (TR+EN ortak eğitim), "Beyond English"teki co-training'e benzer
5. **Ses kolları:** (a) Whisper → Türkçe metin → VLA, (b) Whisper → İngilizce çeviri (Whisper'ın translate modu), (c) uçtan uca ses → eylem (VLAS tarzı). ASR hatası ile başarı arasındaki ilişki ölçülür.
6. **Kural tabanlı ayrıştırıcı + slot/one-hot (bizim ACT hattı)**: dili tamamen atlayan bir üst sınır ya da temel çizgi
7. **Dilsiz temel çizgi** (boş/karışık talimat): suite dil gerektiriyor mu? (2609.07474 uyarısı)
8. **Türkçe'ye özgü zorluklar:** ekler ("küpün sağına"), serbest söz dizimi, ASCII'ye katlanmış yazım (ı→i), yeniden ifadeler. LIBERO-Para tarzında Türkçe bozma seti.
9. **Dil kodlayıcı değişimi:** dondurulmuş çok dilli metin kodlayıcı (ör. mT5/LaBSE) ile VLM'in kendi kodlayıcısının karşılaştırılması
10. **Veri ölçeği:** Türkçe demo sayısı ile kapanan açık (veri verimliliği eğrisi)

Benchmark notu: LIBERO-Goal ve LIBERO-Spatial dile daha bağımlı, Object'e güvenme. Kendi `MultiShapeRelationalTask` görevimiz (336 komut, ilişkisel) dil gerektirdiği için ikinci benchmark olarak güçlü.

---

# Ayrıntılı okuma notları: en yakın 3 makale (2026-11-18)

> HTML sürümlerinin ilk ~40 bin karakteri aynen okundu. Daha sonraki kısımlar (ekler, bazı tablolar) model özetinden alındı; (Ö) ile işaretli olanlar doğrulanmadı. **Üç makalenin hiçbirinde Türkçe yok.**

## A. When Does Language Matter? arXiv 2606.11906 (Dong ve ark., Harbin Inst. of Tech.)
- Yayın yeri: arama sonucu ACL 2026 diyor, makale sayfasında belirtilmemiş.
- Diller: EN + ZH, FR, JA, KO, ES, PT, AR, TH, VI. Çeviri Google Translate ile yapılmış, insan kontrolü ve geri çeviriyle doğrulanmış.
- Modeller: OpenVLA-OFT, π0.5. Suite'ler: LIBERO Spatial/Object/Goal/Long.
- Ortalama başarı: OpenVLA-OFT EN 97.1, diğer diller 50.8–65.3. π0.5 EN 96.9, diğer diller 55.4–61.2. **Goal suite'te çöküş var** (OFT ZH 9.8, EN 97.9).
- Yöntem: çıkarım anında ağırlık değiştirmeden çalışıyor. İngilizce rollout'larda metin/görüntü gradyan oranıyla "dil-kritik" adımları (ilk %50) buluyor. Yalnızca bu adımlarda, Türkçe olmayan dilin gizli durumunu en yakın 5 İngilizce referansa doğru kaydırıyor. Sonuç: π0.5 79.8–82.1, OFT 62.6–71.
- (Ö) Çince ince ayar: tam FT 86.8, yalnızca kritik adımlarda FT 85.5, rastgele adımlarda FT 44.9. Veri verimli ince ayar için iyi bir fikir.
- Kod veya veri yayını bulunamadı.
- **Tam metin yeniden okundu (2026-12-04), eklenenler:**
  - Yöntemin çekirdeği aslında gizli durum uzayında en yakın komşu eşleme: her adımda İngilizce referans kümesinden 5 komşu bulunup gizli durum onların ortalamasına çekiliyor (OFT'de α=1.0, yani tamamen değiştiriliyor). Bizim metin düzeyinde kapalı listeye eşlememizin iç temsildeki karşılığı; GR00T'taki "eğitim kelimesinin vektörünü yapıştırma" (2611.24076) ile aynı aile.
  - **Goal'de çözüm yok:** OFT Goal adım bazlı kaydırmayla da %11–16 (İngilizce 97.9); π0.5 Goal ~13 → 52–62. Görevi yalnız talimatın belirlediği sette iç temsil kaydırması görevi geri getiremiyor. Metin düzeyinde doğru eğitim cümlesini seçen bir eşleyici bu durumda K0'ı birebir geri verir.
  - Kritik adım seçimi π0.5'te tüm adıma göre ≤1 puan fark; güven aralığı, tohum, bölüm sayısı yok. "Adım bazlı" iddiası zayıf; asıl kazanç kaydırmanın kendisinden.
  - Hata analizi (100 örnek): ilk geri dönülmez hata %53 hedefe gitme, %18 kavrama → nesne/hedef seçimi (LIBERO-Para ve CoBoVLA ile aynı bulgu).
  - EN-CoT istemi ve ortalama kaydırma (CLAIM, 2025) etkisiz veya zararlı.
  - Çeviri kalitesi: geri çevirinin aynı tahmini verme oranı %98–99; insan kontrolü ayrıntısız.

## B. Beyond English. arXiv 2606.15714 (Chen ve ark., Beijing Jiaotong Univ.)
- Diller: EN, ZH, FR, RU, AR. Çeviri Google Cloud Translation ile yapılmış. LLM ile kod karıştırmalı (code-switched) varyantlar da üretilmiş.
- Modeller: π0.5, OpenVLA-OFT, ABot-M0, Cosmos Policy, ayrıca Qwen2.5/3-VL omurga + OFT/FAST/GR00T/π eylem başlıkları (StarVLA). **SmolVLA yok.**
- Benchmark: LIBERO'nun 4 suite'i + SimplerEnv. Metrik: İngilizceye göre göreli başarı.
- Açık: π0.5 Goal'da −78 ile −88.5 arası, OFT Goal'da −89. Qwen3-VL OFT: ZH −7, diğer dillerde −39 ile −49 arası. Yani **omurga Çinceyi biliyorsa açık küçük**. Kod karıştırmada düşüş daha az. Eylem başlığının seçimi de sonucu etkiliyor.
- Çözüm (MPCA, Ö): LIBERO ile çevrilmiş COCO-VQA (50 bin örnek) birlikte eğitiliyor, üstüne PCA hizalama kaybı ekleniyor. FR 62→90, RU 57→86, AR 59→91, EN değişmiyor.
- Kod veya veri yayını bulunamadı.
- **Tam metin okundu (2026-12-04), eklenenler:**
  - Tablo 1'de **talimatsız (∅) kontrol** var. İngilizce merkezli omurgalarda çeviri talimat neredeyse boş talimat kadar kötü (OFT Goal her dilde ve ∅'de −89). Bizde `libero_eval.py`'de `empty` kolu zaten tanımlı ama `libero_summary.csv`'de sonucu yok (2026-12-04); K1'i boş talimatla karşılaştırmak "Türkçe hiç anlaşılmıyor mu, kısmen mi" sorusunu yanıtlar.
  - Omurga dili biliyorsa açık küçük, ama yalnız o dil için: Qwen3-VL-OFT Goal ZH −3, FR −78. Yani çok dilli omurga tek başına yetmiyor.
  - Aynı omurgada eylem başlığı fark ediyor: GR00T/π stili (difüzyon) > OFT (MLP) > FAST (token).
  - Kod karıştırma: GPT-5.2 ile 1–3 anahtar fiil/isim İngilizce bırakılınca düşüş azalıyor → sinyal anahtar kelimelerde (LIBERO-Para'nın nesne kelimesi bulgusuyla uyumlu).
  - Tablo 5 (Qwen3-VL-GR00T, mutlak Goal FR/RU/AR): taban 10.5/13.5/22.5 → M-FT 23.5/23.0/43.0 → M-CT 81.5/67.0/86.5 → MPCA 77.5/80.0/92.0; EN ortalaması 95.3 kalıyor.
  - **Uyarı:** M-FT ve M-CT arasındaki büyük Goal farkı, ortak eğitimde çevrilmiş LIBERO talimatlarının da kullanıldığını düşündürüyor (Ek D.2 belirsiz). Öyleyse kazanç "test cümlesini eğitimde görmek"ten geliyor; bizim "VLA'ya dokunma" kısıtımızla kıyaslanamaz.
  - Bölüm sayısı, güven aralığı, tohum verilmiyor; SmolVLA ve Türkçe yok.

## C. Adding Greek to a Cosmos3 VLA. arXiv 2609.07470 (Kirouane ve ark., Sophea AI / KIEFER SA)
- Yunanca, LLM ile ve zorunlu bir terim sözlüğüyle yeniden ifade edilerek üretilmiş (DROID + Bridge + LIBERO talimatları). Eğitimde EN/EL 50/50 örneklenmiş, metin kulesi dondurulmuş, 2000 iterasyon.
- Kollar: yalnızca EN, yalnızca EL, iki dilli (ana kol), iki dilli + kule açık, iki dilli + dünya modeli ısınması, iki dilli + görev başına 7 ifade. **Her kolda yanlış-talimat kontrolü var.**
- 10 hedefli LIBERO-Goal, 3 tohum: iki dilli kolda EN ~96, EL 48.6/80.2/55.2 (**tohumlar arası 31.6 puan oynama**), yanlış talimat 4.4. Yalnızca EN kolu EL'de 9.0. Yalnızca EL kolu 20–67.
- **Metrik önerisi:** doğru talimatla başarı − yanlış talimatla başarı ("margin"). Görev düzeyinde bootstrap ve işaret çevirme testi ile.
- Model: https://huggingface.co/KIEFERSA/Sophea-Nano-Policy-LIBERO-Greek-v1 . Veri istek üzerine veriliyor.
- Tokenizer şişmesi: Yunanca ×3.81. Türkçe için de ölçülmeli.
- **Tam metin okundu (2026-12-04), eklenenler:**
  - **İstatistik tasarımı bizim için şablon:** örnekleme birimi görev (10 küme); 500 bölüme binom aralık belirsizliği küçük gösteriyor. Eşli görev düzeyinde bootstrap (20.000) + kesin işaret çevirme testi (n=10'da en küçük p 0.002). Politikalar arası karşılaştırma için 3 tohum ve "her tohum öbür kolun her tohumundan iyi" kuralı (p tabanı 0.100). Bizim eşleyici kolu donuk VLA'yı değiştirmediği için karşılaştırmalar politika içi (aynı checkpoint) → tohum sorunu yok, görev düzeyinde eşli test yeterli.
  - **Çevirmen/ifade kırılganlığı:** başka LLM'in Yunancası −23.3 puan; aynı checkpoint'te İngilizce yeniden yazım −3.9, 7/10 nesne eş anlamlısı −4.7. Görev başına 7 ifade ile eğitim cezayı ~yarıya indiriyor. Bizim için: VLA'yı Türkçe eğitmek yerine eşleyicinin önünde bu kırılganlık yok, ama eşleyicinin kendisi de çevirmen/ifade değişimine karşı test edilmeli (HUM-TR + farklı MT).
  - **Hata türü:** Yunanca başarısızlıkların %82'si başka bir görevi düzgün yapmak; İngilizcede %0. Bölüm sonunda 10 hedef yüklemini puanlamak "hangi görevi yaptı" sorusunu yanıtlıyor; LIBERO-Goal'da bunu biz de loglayabiliriz (yanlış görev = anlama hatası, hiçbiri = motor hata).
  - Yalnız-nesne farklı çift (kase/şarap şişesi "dolabın üstüne") 0.94 vs 0.00 → yine nesne kelimesi.
  - LIBERO-90'da sahne tanıma tabanı ~%22: çok sahneli setlerde K9 tabanı yüksek olur, marj (K0−K9) okunmalı.
  - Eğitim kaybı dil başarısını göstermiyor; kule açmak ve dünya modeli ısınması zararlı. Hiç insan yazımı Yunanca yok (yazarlar ilk iş olarak bunu öneriyor) → HUM-TR farkımız geçerli.

## Bizim tasarım için çıkarımlar
1. **Türkçe literatürde boş:** Üç makale 10'dan fazla dil denemiş ama Türkçe yok. "Türkçe LIBERO" tek başına katkı olur.
2. **LIBERO-Goal ana suite olmalı.** Object ve tek hedefli suite'ler dili ölçmüyor. Yanlış-talimat tabanı her kolda raporlanmalı.
3. **Kollar:** sıfır atış TR, TR→EN çeviri, yalnızca TR ince ayar, TR+EN karışık (Yunanca makalesinde en iyisi), VQA co-training (MPCA), çıkarım anında hizalama (A), kod karıştırmalı TR-EN.
4. **Omurga etkisi:** Türkçeyi iyi bilen bir omurga (ör. Qwen3-VL, Gemma tabanlı) ile SmolVLA/π0.5 karşılaştırılmalı. B'deki Çince sonucu omurganın belirleyici olduğunu gösteriyor.
5. **İstatistik:** en az 3 tohum, Wilson GA (eval_policy.py'de zaten var) + bootstrap.
6. **Görev başına çoklu ifade** ve **insan yazımı Türkçe test seti** gerekli. Üç makalenin hepsi yalnızca makine çevirisi kullanmış; bu ortak bir zayıflık ve bizim farkımız olabilir.
7. Tokenizer şişmesini (TR/EN token oranı) her model için tabloya koymalıyız.

---

# Tam metin okuma notları: 6 yeniden ifade / ön katman makalesi (2026-12-04)

> HTML tam metinleri (ekler dahil) okundu. Ayrıntılı sayılar `kaynak_katalogu.md` içinde; burada yalnız bizim için önemli olanlar. **Hiçbirinde Türkçe yok; hepsi İngilizce yeniden ifade.**

## D. VLA Grounder, arXiv 2607.04517
- Donuk VLA (π0, OpenVLA) önüne görüntü + talimattan kısa "VLA'ya oturan" komut üreten Qwen3.5-9B (LoRA), seyrek başarı ödülüyle GRPO. Komut bölüm başında bir kez.
- VL-Think ort. π0 18 → 40, OpenVLA 24 → 64; RL4VLA daha küçük kazanç. SO-101 + MolmoAct2 (yalnız hedefe uzanma) 26/50 → 38/50.
- Maliyet: 2×H100 ~80 saat, 12.8k–76.8k rollout. RL'siz yeniden yazma (yalnız yönlendirme) bazı kategorileri **kötüleştiriyor**.
- Bize: en yakın "donuk VLA + metni değiştir" işi; serbest metin, reddetme yok, liste yok. Ezberlemiş checkpoint'te RL'in aradığı en iyi cümle eğitim cümlesi.

## E. Rephrase Before You Act, arXiv 2610.10526
- Rollout'lardan Claude ile 10–20 açık kural damıtıp talimatı bölüm başında bir kez yeniden yazıyor. π0 SIMPLER +%16–27 göreli; π0.5 LIBERO ince ayar içi 93.6 → 97.8.
- LIBERO'daki kazanç kuralları ("hot plate → stove", "dish → plate", "onto → on") **eğitim kelimesine geri dönüş**.
- π0.5'te ince ayar içi ifade çiftlerinin %44'ünde ≥18 puan sıçrama, dışında %5 (ezber). Kâhin ifade ID/OOD farkını 21 → 3 puana indiriyor.
- **İnsan yazımı test protokolü:** 37 kişi görev videosunu izleyip "çocuğa, yetişkine, robota nasıl söylerdin" (363 ifade, yazım hataları korunmuş). HUM-TR için örnek.
- Yerel Qwen3.5-9B, Claude kadar iyi uyguluyor.

## F. GSR / ParaVLA, arXiv 2608.02497
- Tanı: yeniden ifadede görev kimliği içte kısmen korunuyor; VLA-Adapter'da son blokta kanonik özellik takası 60 → 96. Görüntüyle birlikte kodlama ve sistematik bir "ifade yönü" kaymaya yol açıyor (32 yön silinince 55 → 90).
- **SmolVLA'da tek onarım noktası yok** (en iyi katman %10.5), görev bilgisi en az korunan model.
- Çözüm yeniden eğitim (8×4090). **Kod ve GSR-SmolVLA-LIBERO checkpoint'i açık** (MIT, HF `AutoLab-SJTU/GSR`, yalnız Goal): bizim K0/K1/K2/K9 kollarını üzerinde koşabiliriz.
- T5-large yalnız İngilizce; Türkçe için çok dilli kodlayıcıyla yeniden eğitim gerekir.

## G. LIBERO-Para, arXiv 2603.28301
- 10 Goal cümlesinden 4.092 ifade, nesne × eylem ekseni, 43 hücre; insan denetimi %99.5 anlam korunuyor. **MIT**, HF `HAI-Lab/LIBERO-Para`.
- 7 model ortalaması: orijinal 95, yalnız eylem 82, yalnız nesne 79, ikisi 52. 4× görev verisi sağlamlığı artırmıyor. VLM'i donuk π0.5 en kötü (78.6 → 39.1).
- Hataların %80–96'sı yanlış görev (DTW ile baştan ayrışan yörünge).
- Bize: eşleyici için hazır etiketli İngilizce test kümesi; Türkçeye çevirmek serbest.

## H. Paraphrase Consensus, arXiv 2610.19438
- Test anında K ifadenin medoid eylemi yardım etmiyor (OpenVLA Spatial: tek ifade −38, medoid −16.8, kanoniksiz medoid −32.4). Sebep: her ifade ayrı yanlılık; ortalama almak yanlılığı silmiyor.
- **Yanlış-talimat sondası = bizim K9.** "Dil payı" = (doğru − yanlış)/doğru: Goal %100, Spatial OFT ~%26, Object %2. İfade maliyeti yalnız dil payı yüksekken.
- Çözüm: yeniden ifadeli LoRA (~1 saat) −38 → +2, Goal −36.8 → −4, tutulmuş ifadelere aktarıyor, dil okumayı bozmuyor.
- **Ek M: kapalı listeye en yakın komşu eşleme (bizim E1) İngilizcede denenmiş:** toplam %95.5 ama Spatial yapısal yeniden yazımda %63–76. Yalnız erişim doğruluğu, rollout ve reddetme yok. Yazarların itirazı: "dağıtımda kapalı küme yok."
- VLA'nın kendi güveni eğitim cümlesini tanımıyor (%37, şans %25).

## I. Meaning Reaches Object Choice but Not Completion, arXiv 2611.24076
- GR00T N1.7 (VLM donuk), Spatial t7/t9 ayna çifti. Eğitimde olmayan eş anlamlı doğru kaseyi seçiyor ama tamamlamıyor (t9 %67.6 vs %100). Uydurma kelime seçmiyor.
- Konektörden önce yalnız işaret kelimesinin vektörünü eğitim kelimesininkiyle değiştirmek tamamlamayı 158 → 244/250 yapıyor (bizim oracle swap'ın kapalı çevrim kanıtı).
- Onarım: 3 görevde isim kelimesini çeşitlendirip yalnız konektörü eğitmek (~4 saat) görülmemiş eş anlamlıları 63 → 99'a çıkarıyor; fiil çeşitlendirme etkisiz.
- Açık döngü skoru kapalı döngü kazancını kaçırıyor. Seçim ve tamamlama ayrı puanlanmalı.

## Bizim tasarım için yeni çıkarımlar (2026-12-04)
1. **Sorun görev tanıma:** hataların çoğu yanlış görev, en büyük sebep nesne kelimesi; bizim tek kelime testimizle (isim değişimi Goal 80 → 10) uyumlu. Doğru görev cümlesini vermek doğrudan hedefi vuruyor.
2. **Kapalı küme eşleme yeni değil (2610.19438 Ek M)**; yenilik dil ötesi + reddetme + güçlü eşleyici + kapalı çevrim + insan yazımı Türkçe. Ayrıntı: `fikir_gorev_eslestirici.md` §3.
3. **SmolVLA en zor ve en uygun durum:** en kırılgan, içeriden onarımı en zor model; ön katmanın en çok kazandıracağı yer.
4. **Kıyas kolları:** GSR-SmolVLA (hazır checkpoint), kuralsız serbest LLM yeniden yazma, yeniden ifadeli LoRA (eğitimli üst kıyas).
5. **Ölçüler:** K9 + dil payı, seçim/tamamlama ayrımı, uydurma kelime kontrolü, eşleştirilmiş test (McNemar / işaret çevirme), kapalı çevrim zorunlu.
6. **İnsan yazımı İngilizce test seti artık var (2610.10526, 363 ifade); insan yazımı Türkçe yok.** Katkı iddiası buna göre yazılmalı.
