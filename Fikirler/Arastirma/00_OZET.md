# Özet

Tarih: 2026-11-09. Ayrıntı: `Firsatlar.md` ve konu dosyalarının 5. bölümleri. Bu aşamada simülasyon, eğitim ve kod değişikliği yapılmadı; aşağıdaki hiçbir beklenti projede ölçülmüş değildir.

## En önemli bulgular

1. **Elimizdeki 0/5 sonucu yorumlanamıyor.** Kısa eğitim, yeni sahne ve yürütme ayarı birbirine karışık. 20 Hz'de `n_action_steps=50` ile politika 160 adımlık bir bölümde yalnızca ~3 kez yeni gözlem alıyor. SmolVLA makalesinde bu ayar ortalama %51,8, 10 adımda %82,8. Ayar değişimi yeniden eğitim gerektirmiyor.
2. **En yakın kanıt bize uyuyor ve iyi haber vermiyor.** ManiSkill + LeRobot + `smolvla_base` ile tam rastgele yerleşimde başarı %2, görülmemiş nesne–bölge eşleşmesinde %0, 10× veriyle kazanç yok ([2602.24143](https://arxiv.org/abs/2602.24143)). Görevimiz daha zor (referans ve yön de var). Salt metin + daha çok veri planı riskli.
3. **Held-out testimiz sanılandan kolay.** 30 komutun hepsinde (nesne, referans) çifti eğitimde de geçiyor. İyi skor kompozisyon kanıtı olmaz. Daha zor kademeler veri üretilmeden ayrılmalı.
4. **Yön tanımları karışık çerçevede.** LEFT/RIGHT kameraya göre, FRONT ise kameradan uzak taraf. Çoğu VLM'in ve muhtemelen kullanıcının beklediğinin tersi olabilir; Türkçe için ölçüm yok.
5. **Mimarinin iki kararı literatürle destekleniyor.** Türkçeyi modele vermemek çok dilli düşüşü atlıyor (İngilizce ~%97 → diğerleri %50–65; Türkçe denenmemiş, yani çıkarım). Scripted veri sınırsız olduğu için MimicGen benzeri yöntemler gereksiz.
6. **Yeni bir güvenlik riski:** komut örnekleri içeren `initial_prompt`, Whisper halüsinasyonu, RMS VAD ve bulanık ayrıştırıcı zinciri, gürültüden geçerli komut üretebilir. Bu bir çıkarım; ölçümü kolay.
7. **LeRobot yükseltmesi bugün gereksiz.** 0.4.4 sonrası düzeltmeler bizim yolumuzda küçük etkili. v0.4.4'te SmolVLA dolgu maskesi yanlış anahtar nedeniyle uygulanmıyor görünüyor; bölümlerimiz `hold` ile bittiği için etki düşük olmalı.

## En iyi 5 fırsat

| # | Madde | Neden | Kredi |
|---|---|---|---|
| 1 | **F1 Kapalı çevrim ezber + yürütme ufku** | Tüm kararları açan, 1 günlük teşhis | 0 |
| 2 | **F2 Değerlendirme v2** | Yuva karışıklığı, faz metrikleri, güven aralığı; her sonucu okunur yapar | 0 |
| 3 | **F3 + F4 Veri donmadan iki karar** | Held-out merdiveni ve yön çerçevesi; sonra düzeltmesi pahalı | 0 |
| 4 | **F5 Hedef temsili merdiveni** | One-hot, sayısal hedef, metin, işaretli ilk kare. Hatanın dil bağlamada mı yürütmede mi olduğunu ayırır; hibrit sistemin yolu | ≈ 6–19 USD |
| 5 | **F6 Türkçe ses hattı ölçümü** | Komut düzeyi doğruluk, yanlış kabul, güven eşiği; literatürde karşılığı bulunamadı | 0 |

Sonrası: F7 gürültülü scripted veri, F8 bütçe ölçümü. Tam liste `Firsatlar.md`.

**Sıralama gerekçesi:** En ucuz ve en çok karar açan işler önce; yalnızca veri üretilmeden önce yapılabilenler öne alındı; kredi harcayan tek büyük iş (F5) ancak teşhis tamamlanınca anlamlı. Tek kişinin bir aylık bütçesi planı karşılıyor (≈ 19 USD + yedek).

**Bölüm beklentisine göre:** "Çalışan güçlü sistem yeterli" ise F1–F6 tamamen yeterli. "Özgün katkı bekleniyor" ise en güçlü aday F3 + F5'in birlikte yürütülmesidir: düşük DOF kolda ilişkisel yerleştirme, kademeli held-out, kusursuz bağlama üst sınırı. Yöntem parçaları tek tek yeni değil, en yakın işler Point-VLA, VP-VLA, 2602.24143 ve UV'yi metin olarak deneyip başarısız olan bir MBZUAI tezi. "Özgünlük adayı" etiketi yalnızca "şu sorgularla bulamadım" düzeyindedir, yayın garantisi değildir.

## Kapsam sınırları

- **İnce kanıtlı başlıklar:** C (Türkçe VLA ölçümü bulunamadı; tüm Türkçe yargılar başka dillerden çıkarım), F (PhysX temas doğruluğu, 5-DOF kıyasları yok), I (çoğu yalnızca özet ve büyük VLA'lar). Bu başlıklara dayanan öneriler düşük sırada veya "önce ölç" biçiminde.
- **Bu aşamada yeniden açılanlar:** 2602.24143, SmolVLA, CAG, LangGap, COMFORT, Point-VLA, VP-VLA, CAST, 2606.11906, 2606.15714, 2606.08881, 2602.23408, 2501.11378, DART, LeRobot v0.4.4 kaynak kodu, lerobot#4614, #5082, #3916, PR #4019. Düzeltme: Whisper çalışmasındaki %67,08 azalma değil, yinelenen çıktıların payıymış.
- **Doğrulanamayan:** AllmAN, TrCLIP, bazı DLS ve VAD kaynakları kullanılmadı. GitHub API sınırı yüzünden #3433, #3434, #4292 yalnızca arama özetinden veya başlıktan görüldü; #4292 etkisi bu nedenle kısmen doğrulandı.
- **Varsayımlar:** Maliyetler tek kişi ve ölçülen 1,2 çarpanıyla; emek süreleri tahmin; ezber checkpoint'lerinin `~/vla_runs` altında durduğu varsayıldı, bu oturumdan görülemedi. Gerçek donanım yok; sim-to-real değerlendirilmedi.

## Sizden beklenen kararlar

1. Hibrit sistem (Türkçe → kurallar → hedef) kabul edilebilir bir tez iddiası mı, yoksa "VLA dili anladı" mı gösterilmeli?
2. Bölümün özgün katkı beklentisi nedir?
3. FRONT/BACK: anket sonucuna göre eşleme değişsin mi?
4. Ekip kaç kişi, kredi paylaşılacak mı?
5. 150–300 teleop bölümü hedefi F13 sonucuna kadar bekletilebilir mi?
