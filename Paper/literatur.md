# Literatür: Türkçe / çok dilli / sesli VLA

> Yalnızca arama özetlerine dayanıyor; makalelerin tam metni henüz okunmadı. Sayılar özetlerden alındı.

## 1. Çok dilli VLA (en yakın işler)
- **When Does Language Matter? Multilingual Instructions Reveal Step-wise Language Sensitivity in VLA Models** (ACL 2026), arXiv [2606.11906](https://arxiv.org/abs/2606.11906): LIBERO'yu 10 dile çeviriyor, başarı İngilizce dışında %30–50 düşüyor. Çözüm olarak gradyan yönlendirmeli, adım bazlı hizalama öneriyor. **Türkçe var mı kontrol et.**
- **Beyond English: Uncovering the Multilingual Gap in VLA Models**, arXiv [2606.15714](https://arxiv.org/abs/2606.15714): LIBERO + SimplerEnv. Açığın ana nedeni temel VLM'in dil kaynağı. Çok dilli VQA ile birlikte eğitim açığı kapatıyor.
- **Measuring Language Transfer in Robot Policies: Adding Greek to a Cosmos3 VLA**, arXiv [2609.07470](https://arxiv.org/abs/2609.07470): Tek bir dil için "o dilde eğit ve değerlendir" yaklaşımı. Bizim "doğrudan Türkçe eğitim" kolumuzun birebir örneği.
- **Where Should Language Sit in a Multimodal Model?**, arXiv [2609.07474](https://arxiv.org/abs/2609.07474): Uyarı: LIBERO-Object talimatı okumadan da çözülebiliyor (okunamayan talimatla OpenVLA-OFT %97–100). Dil etkisini ölçmek için suite seçimi kritik.

## 2. Talimat sağlamlığı (yeniden ifade / paraphrase)
- **LIBERO-Para**, arXiv [2603.28301](https://arxiv.org/abs/2603.28301): Yeniden ifadeyle 22–52 puan düşüş, düşüşün büyük kısmı nesne kelimesi değişiminden. Metrikleri doğrudan kullanılabilir.
- **CoBoVLA**, arXiv [2611.22395](https://arxiv.org/abs/2611.22395): SmolVLA ile karşılaştırma yapıyor (biz de SmolVLA kullanıyoruz).
- **Grounded Semantic Re-Binding**, arXiv [2608.02497](https://arxiv.org/abs/2608.02497): Dondurulmuş T5 dil yolu paraphrase başarısını 56 → 75'e çıkarıyor.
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

## B. Beyond English. arXiv 2606.15714 (Chen ve ark., Beijing Jiaotong Univ.)
- Diller: EN, ZH, FR, RU, AR. Çeviri Google Cloud Translation ile yapılmış. LLM ile kod karıştırmalı (code-switched) varyantlar da üretilmiş.
- Modeller: π0.5, OpenVLA-OFT, ABot-M0, Cosmos Policy, ayrıca Qwen2.5/3-VL omurga + OFT/FAST/GR00T/π eylem başlıkları (StarVLA). **SmolVLA yok.**
- Benchmark: LIBERO'nun 4 suite'i + SimplerEnv. Metrik: İngilizceye göre göreli başarı.
- Açık: π0.5 Goal'da −78 ile −88.5 arası, OFT Goal'da −89. Qwen3-VL OFT: ZH −7, diğer dillerde −39 ile −49 arası. Yani **omurga Çinceyi biliyorsa açık küçük**. Kod karıştırmada düşüş daha az. Eylem başlığının seçimi de sonucu etkiliyor.
- Çözüm (MPCA, Ö): LIBERO ile çevrilmiş COCO-VQA (50 bin örnek) birlikte eğitiliyor, üstüne PCA hizalama kaybı ekleniyor. FR 62→90, RU 57→86, AR 59→91, EN değişmiyor.
- Kod veya veri yayını bulunamadı.

## C. Adding Greek to a Cosmos3 VLA. arXiv 2609.07470 (Kirouane ve ark., Sophea AI / KIEFER SA)
- Yunanca, LLM ile ve zorunlu bir terim sözlüğüyle yeniden ifade edilerek üretilmiş (DROID + Bridge + LIBERO talimatları). Eğitimde EN/EL 50/50 örneklenmiş, metin kulesi dondurulmuş, 2000 iterasyon.
- Kollar: yalnızca EN, yalnızca EL, iki dilli (ana kol), iki dilli + kule açık, iki dilli + dünya modeli ısınması, iki dilli + görev başına 7 ifade. **Her kolda yanlış-talimat kontrolü var.**
- 10 hedefli LIBERO-Goal, 3 tohum: iki dilli kolda EN ~96, EL 48.6/80.2/55.2 (**tohumlar arası 31.6 puan oynama**), yanlış talimat 4.4. Yalnızca EN kolu EL'de 9.0. Yalnızca EL kolu 20–67.
- **Metrik önerisi:** doğru talimatla başarı − yanlış talimatla başarı ("margin"). Görev düzeyinde bootstrap ve işaret çevirme testi ile.
- Model: https://huggingface.co/KIEFERSA/Sophea-Nano-Policy-LIBERO-Greek-v1 . Veri istek üzerine veriliyor.
- Tokenizer şişmesi: Yunanca ×3.81. Türkçe için de ölçülmeli.

## Bizim tasarım için çıkarımlar
1. **Türkçe literatürde boş:** Üç makale 10'dan fazla dil denemiş ama Türkçe yok. "Türkçe LIBERO" tek başına katkı olur.
2. **LIBERO-Goal ana suite olmalı.** Object ve tek hedefli suite'ler dili ölçmüyor. Yanlış-talimat tabanı her kolda raporlanmalı.
3. **Kollar:** sıfır atış TR, TR→EN çeviri, yalnızca TR ince ayar, TR+EN karışık (Yunanca makalesinde en iyisi), VQA co-training (MPCA), çıkarım anında hizalama (A), kod karıştırmalı TR-EN.
4. **Omurga etkisi:** Türkçeyi iyi bilen bir omurga (ör. Qwen3-VL, Gemma tabanlı) ile SmolVLA/π0.5 karşılaştırılmalı. B'deki Çince sonucu omurganın belirleyici olduğunu gösteriyor.
5. **İstatistik:** en az 3 tohum, Wilson GA (eval_policy.py'de zaten var) + bootstrap.
6. **Görev başına çoklu ifade** ve **insan yazımı Türkçe test seti** gerekli. Üç makalenin hepsi yalnızca makine çevirisi kullanmış; bu ortak bir zayıflık ve bizim farkımız olabilir.
7. Tokenizer şişmesini (TR/EN token oranı) her model için tabloya koymalıyız.
