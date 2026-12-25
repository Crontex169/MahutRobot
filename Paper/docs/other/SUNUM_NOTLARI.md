# Danışman sunumu: notlar (2026-11-27)

Akış: 1) Üç makale → 2) Planımız ne kadar doğru → 3) Riskler → 4) Yapılanlar → 5) Hocaya sorular

---

## 1. Makaleler (her biri ~1 dk)

### Beyond English (arXiv 2606.15714, Beijing Jiaotong)
- **Soru:** VLA'lar robot verisiyle eğitilince çok dilli anlamayı koruyor mu?
- **Kurulum:** EN + ZH, FR, RU, AR (Google Translate). LIBERO 4 suite + SimplerEnv.
  Modeller: π0.5, OpenVLA-OFT, Cosmos, Qwen2.5/3-VL üstünde 4 eylem başlığı (OFT, FAST, GR00T, π).
- **Bulgular:**
  - İngilizce ağırlıklı omurgalar çöküyor: π0.5 Goal'da EN 94 → ZH 16, FR 9.5 (talimatsız taban ~9).
  - **Açık en çok LIBERO-Goal'da**: sahneler benzer, görevi yalnızca dil seçiyor.
  - **Omurga dili biliyorsa açık kapanıyor**: Qwen3-VL OFT Goal'da ZH 96 (EN 99). Ama FR/RU/AR'de yine çöküyor.
  - İki hata türü: (1) talimatı anlamıyor, (2) anlıyor ama yanlış hareket yapıyor.
  - FAST başlığı en zayıf; GR00T/π başlıkları ortalamada daha iyi.
- **Çözüm (MPCA):** Çevrilmiş 50 bin COCO-VQA ile birlikte eğitim + PCA hizalama kaybı.
  FR 62→90, RU 57→86, AR 59→91, EN bozulmuyor.
  **Ama kazancın neredeyse tamamı VQA'dan**: yalnız VQA ile birlikte eğitim zaten FR 87.4. PCA ~+2 puan.
- **Zayıf yanları:** Tohum/bölüm sayısı yok, hata çubuğu yok, çeviri kontrolü yok, Türkçe yok, SmolVLA yok, ses yok.
  Tablo 6'da OpenVLA-OFT satırı ABot-M0 ile birebir aynı (kopyalama hatası).

### When Does Language Matter? (ACL 2026, Harbin)
- **Soru:** İngilizce dışı talimatta düşüş ne kadar, dil görevin **hangi adımında** önemli?
- **Kurulum:** EN + 9 dil (Türkçe yok), OpenVLA-OFT ve π0.5, LIBERO.
- **Düşüş:** EN ~%97 → diğer diller ortalama %51–65. Goal'da 80–90 puan düşüş.
- **Yöntem (eğitimsiz):** Gradyan oranıyla "dil-kritik" adımları buluyor; yalnızca o adımlarda iç temsili İngilizce örneklere doğru kaydırıyor.
  π0.5 57→81, OpenVLA-OFT 58→68.
- **Dikkat:** OFT'ta Goal neredeyse hiç düzelmiyor (+0–5 puan). Ayarların bir kısmı verilmemiş, tablolarda hesap hataları var, yanlış talimat kontrolü yok.

### Adding Greek to a Cosmos3 VLA (arXiv 2609.07470, ön baskı)
- **Soru:** Yeni bir dil eklenince model talimatı **gerçekten okuyor mu**, hangi eğitim tarifi işe yarıyor?
- **Kurulum:** Yalnızca Yunanca, LIBERO-Goal, 3 tohum, her kolda **yanlış talimat kontrolü**.

| Eğitim | Yunanca | İngilizce |
|---|---|---|
| Yalnız İngilizce | 9 | 98 |
| Yalnız Yunanca | 37 | 10 |
| **İki dilli, dil kulesi donuk** | **61** (48/80/55) | 96 |
| İki dilli, kule açık | 20 | 82 |
| İki dilli + görev başına 7 ifade | 67 | 93 |

- **En önemli bulgular:**
  - Tohumlar arası 31 puan oynama → tek koşuyla sonuç söylenmez.
  - Test cümlelerini başka bir çevirmen yazınca Yunanca **23 puan düşüyor** (aynı çevirmen skoru şişiriyor). 7 ifadeyle eğitimde düşüş 12.
  - 90 görevli testte dilden gelen gerçek pay yalnız ~7 puan (doğru − yanlış talimat).
  - "Margin" metriği buradan: doğru talimatla başarı − yanlış talimatla başarı.

**Üçünün ortak boşluğu (bizim katkımız):** Hiçbirinde Türkçe yok, insan yazımı test seti yok, ses yok. Hepsi yalnız makine çevirisi.

---

## 2. Planımız ve literatüre uygunluğu

**Plan özeti:** LIBERO-Goal'da Türkçe talimat. Ucuzdan pahalıya kollar:
K0 İngilizce taban · K1 Türkçe sıfır atış · K2 TR→EN çeviri · K3 yalnız TR ince ayar · K4 TR+EN karışık · K5 K4 + çoklu ifade ·
K6 Türkçe VQA ile birlikte eğitim · K7 çıkarım anında hizalama · K8 kritik adımlarda ince ayar · K9 yanlış talimat kontrolü · K10 ACT + kural tabanlı ayrıştırıcı.
Ses: S1 Whisper→TR metin→VLA, S2 Whisper çeviri→EN, S3 VoiceCommander→ACT.

**Literatürün doğruladığı kararlar:**
- ✅ **LIBERO-Goal ana suite.** Üç makale de açığın en büyük olduğu yer diyor. Object dili ölçmüyor.
- ✅ **Yanlış talimat kontrolü (K9) ve margin.** Yunanca makalesinin ana dersi.
- ✅ **İnsan yazımı test seti (HUM-TR).** Çevirmen şişirmesi 23 puan → literatürün en zayıf noktasına doğrudan cevap.
- ✅ **Karışık TR+EN (K4) ve çoklu ifade (K5).** Yunanca'da en iyi tarifler bunlar.
- ✅ **Omurga karşılaştırması.** Beyond English: omurga dili biliyorsa açık kapanıyor. Bizim ön test de bunu destekliyor.
- ✅ **Kademeli bütçe** (sonuç gelmeden sonraki aşamaya geçmeme).

**Literatüre göre güncellenmesi gerekenler:**
- K6: önce **düz VQA birlikte eğitimi**, PCA isteğe bağlı (kazanç VQA'dan).
- K7: Goal'da büyük kazanç beklemeyelim.
- K8: kanıtı zayıf (tek model, tek dil) → düşük öncelik.
- Metrik: hem puan farkı (TR−EN) hem oran ((TR−EN)/EN) verilecek; makaleler "relative" diye puan farkı kullanıyor.

---

## 3. Olası sorunlar (hocayla tartışılacak asıl kısım)

1. **SmolVLA ince ayarı varsayılan olarak dili eğitmiyor.**
   LeRobot ayarı `train_expert_only=True`: görme + dil modeli donuk, yalnızca eylem uzmanı ("el") eğitiliyor.
   → "Türkçe ince ayar" aslında Türkçe anlamayı değiştirmiyor. Karar gerekiyor:
   - A: yalnız eylem uzmanı (şu anki, taban)
   - B: dil modeli LoRA + eylem uzmanı (en olası en iyi sonuç)
   - C: yalnız dil modeli (teşhis kolu)
2. **Donuk dil modeli SmolVLA'da yetmeyebilir.** Yunanca'da donuk kule işe yaradı ama o kule çok dilli Qwen3-VL-8B idi.
   İngilizce ağırlıklı küçük kule hiç Yunanca öğrenemedi. SmolVLM2'nin Türkçesi zayıf (token şişmesi 2.01, VQA açığı 24 puan).
3. **Ezberleme riski.** LIBERO-Goal'da 10 görev = 10 cümle. Dil modeli eğitilirse Türkçeyi değil 10 cümleyi ezberler.
   Önlem: LoRA + çoklu ifade + VQA + HUM-TR ile test.
4. **Unutma.** Dil modelini eğitmek genel yeteneği bozabilir → her koldan önce/sonra Türkçe/İngilizce VQA testi ekleyeceğiz.
5. **İstatistik.** İlk gözlem n=10, çok küçük. Hedef: 10 görev × ≥10 bölüm × 3 tohum. Bu da maliyeti artırıyor.
6. **Kapsam çok geniş.** 11 kol × 3–4 model × 3 tohum + ses + kendi kolumuz → bütçeye sığmaz.
   **Önerim (çekirdek):** SmolVLA + π0.5; K0, K1, K2, K4, K5, K9 + HUM-TR + S1/S2. Gerisi zaman/bütçe kalırsa.
7. **Model altyapısı.**
   - π0.5: LeRobot'ta var ama 8 GB yerel karta sığmayabilir → Modal. Robot durumu metne yazılıyor, "dili dondur" ayrımı temiz değil.
     Ön testteki PaliGemma "mix" sürümüydü; π0.5'in kullandığı "pt" sürümünün Türkçesi daha zayıf olabilir.
   - OpenVLA-OFT: LeRobot'ta yok, 7B, pahalı, Llama-2 Türkçesi zayıf → düşük öncelik.
   - Qwen3-VL tabanlı (StarVLA): en iyi çok dilli taban ama ek altyapı gerekiyor.
   - LoRA için `peft` kurulu değil; LoRA'nın varsayılan hedefleri dil modelini kapsamıyor (elle verilmeli).
8. **Kendi kolumuz (MahutKol).** Panda için eğitilmiş model bizim kolda doğrudan çalışmaz (7 eklem vs 5+kıskaç, farklı eylem uzayı).
   Taşıma deneyi mümkün: Türkçe öğrenmiş dil modeli donuk + bizim kol için yeni eylem uzmanı.
   Risk: LIBERO kelimeleri (kase, ocak) ile bizimkiler (küp, silindir, sağına) farklı. Bu zaten ilginç bir soru: "Türkçe beceri robotlar arası taşınıyor mu?"

---

## 4. Şu ana kadar yapılanlar

**Makale (Paper/)**
- Literatür: 3 yakın makale + Beyond English'in atıf yaptığı 5 makale (GR00T N1, UniVLA, MEM, WorldVLA, LangForce) + LIBERO-Para vb. okundu.
- **Aşama 0, omurga ön testi** (50 soru, yerel):

| Omurga | Token şişmesi TR/EN | VQA EN | VQA TR |
|---|---|---|---|
| SmolVLM2 (SmolVLA) | 2.01 | 0.56 | 0.32 |
| Qwen3-VL-2B | 1.51 | 0.58 | 0.50 |
| PaliGemma-mix (π0.5) | 1.21 | 0.68 | 0.62 |

- LIBERO kuruldu (ayrı venv), Türkçe talimatla değerlendirme betikleri yazıldı.
- Türkçe talimat dosyaları: elle çeviri, TR→EN, yanlış talimat.
- **Aşama 1 ilk gözlem** (hazır `smolvla_libero`, 5 görev × 2 bölüm):
  K0 İngilizce **%80** · K1 Türkçe **%0** · K2 zayıf çeviri **%0** · K9 yanlış talimat **%0**.
  → Türkçe talimat model için yanlış talimatla aynı. Literatürdeki 30–50 puanlık düşüşten bile kötü.
- HUM-TR için talimat yazım kılavuzu hazır (5–6 arkadaş, önce Goal'ın 10 görevi).
- Türkçe VQA test seti (10 sahne) ve VQA üretim betiği hazır.

**Ana proje (Main_project/)**
- Yeni kol simülasyona entegre edildi (URDF, 6 boyutlu eylem). Scripted politika 59/60 başarılı.
- Uçtan uca hat hazır: teleop kayıt → LeRobot veri → doğrulama → Modal'da eğitim → kapalı çevrim değerlendirme → kişiler arası eğitim devri.
- Türkçe ses hattı hazır: mikrofon → faster-whisper → kural tabanlı Türkçe ayrıştırıcı → komut.
- Testler geçiyor (son tam koşu 227/227).

**Henüz yapılmayanlar**
- Hiçbir ince ayar koşusu yok (ne LIBERO'da ne yeni kolda), Modal'a iş gönderilmedi.
- K2 iyi çevirmenle tekrarlanmadı; 10 görevin tamamı koşulmadı.
- HUM-TR toplanmadı; gerçek mikrofonla ses testi yapılmadı; gerçek kol kalibrasyonu yok.

**Sıradaki adım:** 10 görev × 5 bölüm ile K0/K1/K2-iyi/K9 → Aşama 2: SmolVLA K4, 1 tohum (~20 $, Modal).

---

## 5. Hocaya sorulacaklar
1. Dil modeli eğitilsin mi (B kolu, LoRA) yoksa "dil modeli donuk" diye mi raporlayalım?
2. Kapsamı çekirdeğe daraltmak uygun mu? Hangi kollar şart?
3. İkinci model π0.5 olsun mu? Üçüncü (Qwen tabanlı) gerekli mi?
4. Bütçe: Modal kredisi ne kadar?
5. Yayın yeri: ACL/EMNLP (dil) mi, ICRA/CoRL (robot) mu?
6. HUM-TR: kaç yazar, görev başına kaç cümle yeterli?
