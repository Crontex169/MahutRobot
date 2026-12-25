# Fikir: Türkçe komutu checkpoint'in bilinen görev cümlesine oturtmak (VLA yeniden eğitilmez)

Durum: **taslak, karar verilmedi**. İlk sürüm 2026-11-30; 2026-12-03'te iki yeni makaleye göre sadeleştirildi (§3, §4); 2026-12-04'te tam metinleri okunan yakın işlerle §3, §5, §6, §7, §9 güncellendi. Açık sorular en altta.

**Tek cümle:** VLA'nın kendisini değil, önüne giden metni düzelt: Türkçe (veya herhangi bir ifadeyle) gelen komutu, checkpoint'in eğitildiği kapalı görev listesindeki **birebir İngilizce cümleye** eşle; eşleyemiyorsan "anlamadım" de.

## 1. Senaryo
- Büyük bir lab bir VLA yayınlıyor. Başka biri onu kendi ortamında (LIBERO, kendi kolu) İngilizce cümlelerle ince ayarlıyor.
- Bir kullanıcı bu checkpoint'i **kendi dilinde** (Türkçe) kullanmak istiyor. Yeniden eğitecek verisi, hesap gücü, belki eğitim tarifi yok.
- Amaç: checkpoint'e dokunmadan, takıp çıkarılabilen **kolay bir dil katmanı**.

## 2. Neden (kanıt)
- **Checkpoint cümleyi ezberliyor, anlamıyor.** Bizim tek kelime testi, kapalı çevrim, görev başına 2 bölüm, K0 ile aynı başlangıçlar (`structral_change_test/results/sim/`):

  | Değişim | Goal (K0 %80) | Spatial (K0 %90) |
  |---|---|---|
  | İsim (stove→cooktop, rack→shelf, ramekin→cup) | **%10** (7 kayıp / 0 kazanç, p≈0.02) | **%30** (6/0, p≈0.03) |
  | the→a | %20 (7/1, p≈0.07) | %90 |
  | "please" ekleme | %30 | %60 |
  | Fiil (put→place, pick→lift) | %70 | %30 (6/0, p≈0.03) |

  Her kolda o kategorinin en yıkıcı kelimesi seçildi; en kötü durum, ortalama değil.
- **Dışarıdan doğrulandı (İngilizce yeniden ifade, LIBERO-Goal → LIBERO-Para, 2608.02497 Tablo 2):** SmolVLA 72,0 → **4,5**; VLA-Adapter 98,2 → 46,8; X-VLA 97,8 → 62,1; π0.5 97,6 → 71,4. Dil modeli donuk olanlar (SmolVLA, VLA-Adapter, "yalnız uzman" π0.5) en çok düşenler.
- **Kendi 4 model ölçümümüz (2026-12-03, `../Fikirler/Raporlar/06_vla_karsilastirma.md`):** doğrudan Türkçe (K1) dört modelde de K9 (yanlış talimat) düzeyinde, π0.5 dahil. İyi çevirmenle X-VLA/π0.5 K0'a yaklaşıyor, ama yalnız çevirmen nesne ismini koruduğunda; isim değişince (stove → oven, plate → table) π0.5 de 0/2.
- **Rephrase (2610.10526) Bölüm 1'deki çöküş (π0.5 "hot plate" %2) neden bizde görünmüyor:** orada 426 tek-kelime çiftinden **en kötüleri aranıp** raporlanıyor (çoklu karşılaştırma düzeltmesi yok); aynı makalede doğal yeniden ifadelerle π0.5 ince ayar içi görevlerde %93,6, bizim iyi çevirmenlerle π0.5 ~%88. Bozan şey isim değişimi (stove → hot plate, plate → dish); iyi çevirmenler isimleri çoğunlukla koruyor. Bizim 5 Goal görevinde en hassas görev ("turn on the stove") yok. Yani "çeviri yeterince iyi" sonucu şansa bağlı; eşleyici bu şansı ortadan kaldırıyor.
- **Sebep:** `smolvla_libero` config'inde `train_expert_only=True`: dil modeli donuk, eylem uzmanı 40 sabit cümleyle eğitilmiş, yeniden ifade yok.
- **K2 (TR→EN çeviri) bu yüzden çöküyor:** doğru ama birebir olmayan çeviri ("place the bowl on top of the stove") yanlış anahtar sayılıyor.
- **Checkpoint'ler kapalı küme:** LIBERO, CALVIN, RLBench, RoboCasa, SimplerEnv sabit görev listesiyle eğitilip aynı listeyle test ediliyor; Hub'daki kullanıcı ince ayarları daha da kapalı (1–birkaç görev, görev başına tek cümle). Evrensel Türkçe VLA bugün gerçekçi değil, çünkü VLA'lar İngilizcede bile evrensel değil.
- **Görev listesi çoğu zaman elde:** LeRobot veri kümeleri eğitim cümlelerini `meta/tasks` içinde saklıyor.
- **Hatalar görev tanıma hatası (LIBERO-Para 2603.28301, tam metin):** yeniden ifadede başarısızlıkların %80–96'sı baştan farklı yörünge (yanlış görev), yürütme hatası değil. En büyük düşüş nesne kelimesinden (eş anlamlı nesne −20 ile −51 puan); eylem ve nesne birlikte değişince düşüş toplamdan büyük (52 vs 95). VLM'i donuk π0.5 (SmolVLA'nın tarifi) en kötüsü: Goal 78.6 → 39.1. Doğru görev kimliğini vermek doğrudan bu hatayı hedefliyor.
- **Kelimenin vektörünü eğitim kelimesininkiyle değiştirmek başarıyı geri getiriyor (2611.24076, GR00T N1.7, Spatial):** eş anlamlı doğru kaseyi seçiyor ama tamamlamıyor (t9 %67.6 vs %100); konektörden önce yalnız o kelimenin token vektörüne eğitim kelimesininkini yapıştırmak tamamlamayı 158 → 244/250, ramekin eş anlamlılarında 29 → 251/251 yapıyor. **Eşleyici bunun kara kutu hâli:** model içine girmeden, metin düzeyinde eğitim cümlesini veriyor.
- **SmolVLA en kırılgan ve tek onarım noktası yok (GSR 2608.02497):** yeniden ifadede görev bilgisi eylemde en az onda korunuyor (Retrieval@1 0.52; π0.5 0.94); katman katman takasta en iyi tek katman %10.5. İçeriden onarım (Tasarım B, oracle swap) SmolVLA'da zor; metin düzeyinde eşleme bu sorunu atlıyor.

## 3. Yakın işler ve bizim farkımız (2026-12-04, tam metinler okundu)

**Önemli düzeltme:** kapalı listeye eşleme ilk kez bizim fikrimiz değil. Paraphrase Consensus (2610.19438) Ek M'de İngilizce ifadeleri 10 eğitim cümlesinin en yakınına eşlemeyi denemiş. Yenilik iddiası "eşleme" değil, aşağıdaki tablonun son sütunundaki **birleşim** olmalı.

| | Paraphrase Consensus Ek M (2610.19438) | VLA Grounder (2607.04517) | Rephrase Before You Act (2610.10526) | GSR / ParaVLA (2608.02497) | **Bu fikir** |
|---|---|---|---|---|---|
| Ne yapıyor | İfadeyi 10 eğitim cümlesinin en yakınına eşliyor (karakter trigram / cümle gömmesi) | VLM (Qwen3.5-9B + LoRA) görüntü + talimattan kısa "VLA'ya oturan" komut üretiyor, GRPO ile | LLM, rollout'lardan çıkarılmış 10–20 kuralla talimatı bir kez yeniden yazıyor | Donuk T5 ile dil yolunu değiştirip eylem uzmanını **sıfırdan yeniden eğitiyor** | Türkçe komutu kapalı listedeki **birebir** cümleye oturtuyor |
| VLA eğitimi | yok | yok (ama 2×H100 ~80 saat RL, 12.8k–76.8k rollout) | yok (kural için rollout gerekli) | var (SmolVLA: 8×4090, 25k adım) | yok, rollout da yok |
| Kapalı görev listesi | **kullanıyor** | kullanmıyor (serbest metin) | kullanmıyor | kullanmıyor | **temel girdi** |
| Eşleyici | yalnız trigram ve gömme NN | — | — | — | E1 gömme, **E2 listeden seçen LLM**, **E3 çeviri basamağı**, gerekirse eğitilmiş puanlayıcı |
| Reddetme | yok | yok (%1.1 yeniden yazım görevi değiştiriyor) | yok | yok | var ("anlamadım") |
| Kapalı çevrim ölçümü | **yok** (yalnız erişim doğruluğu) | var | var | var | var (§6) |
| Dil | İngilizce | İngilizce | İngilizce | İngilizce (T5 yalnız İngilizce) | Türkçe (dilden bağımsız) |
| İnsan yazımı test | yok | yok | var (363 İngilizce ifade) | yok | HUM-TR (planlı) |
| Sonuç | Erişim toplam %95.5; **Spatial yapısal %63–76**, tutulmuş %60 (gömme); Object/Goal/Long %93–100 | π0 VL-Think 18 → 40; SO-101 + MolmoAct2 26/50 → 38/50 | π0 +%16–27 göreli; π0.5 LIBERO ince ayar içi 93.6 → 97.8 | SmolVLA Goal 72 → 78, Para 4.5 → 49.1 | ölçülmedi |

**Aynı makalenin asıl önerisi (güçlü eğitimli kıyas):** yeniden ifadeli talimatlarla LoRA (r32, 2k adım, ~1 saat). OpenVLA Spatial ifade maliyeti −38 → +2, Goal −36.8 → −4, eşleşmiş kontrol düzelmiyor, tutulmuş ifadelere aktarıyor. Yazarların eşlemeye itirazı: **"dağıtımda kapalı küme yok."**

**Neden bizimki hâlâ savunulabilir:**
- **İtiraza cevap:** ince ayarlı bir checkpoint zaten kapalı kümedir (`meta/tasks`, LIBERO suite listesi, bizim 336 komut). Onların LoRA çözümü eğitim verisi, GPU ve her checkpoint için yeniden eğitim istiyor; başka bir **dil** için o dilde yeniden ifade verisi de gerekiyor. Bizimki yalnız listeyi istiyor.
- **Ek M yalnız en basit eşleyiciyi denemiş ve zor kümede zayıf:** Spatial yapısal yeniden yazımlarda %63–76. Türkçe (sözdizimi ve kelime sırası daha farklı) daha zor olacak; E2/E3 ve gerekirse eğitilmiş puanlayıcı için yer bu.
- Serbest yeniden yazma (Rephrase, VLA Grounder) hâlâ "yakın ama birebir değil" cümle üretebilir; bizim testimizde "the→a" bile Goal'ı %80'den %20'ye düşürdü. Listeye oturtmak bu riski sıfırlar: çıkan cümle **her zaman** eğitim cümlesidir. Ezberlemiş bir checkpoint'te VLA Grounder'ın RL ile aradığı en iyi cümle zaten eğitim cümlesi; biz onu RL'siz buluyoruz.
- GSR her checkpoint için eğitim istiyor ve SmolVLA'da yeniden ifadede yine %49'da kalıyor. Eşleme doğruluğu ~%65'in üstündeyse **doğruluk × K0** GSR'yi SmolVLA'da geçer.
- Beklenen başarı basit: **başarı ≈ eşleme doğruluğu × K0**. Eşleme doğruluğu simülasyonsuz, ücretsiz ölçülür; ama Ek M'nin eksiği yüzünden **kapalı çevrimde de doğrulanmalı**. Yanlış eşleme başka görevin eğitim cümlesidir, yani K9 koşulu (Goal'da başarı tam 0).
- **Yenilik cümlesi (öneri):** kapalı küme eşlemenin dil ötesi, reddetmeli, LLM/çeviri basamaklı ve kapalı çevrimde ölçülmüş hâli + insan yazımı Türkçe değerlendirme + Rephrase/GSR/paraphrase-LoRA'ya karşı doğrudan kıyas.

## 4. Hat (sadeleştirilmiş)
0. **Kapalı görev kümesini çıkar:** LeRobot `meta/tasks`, LIBERO suite listesi, bizim 336 komut.
1. **Eşleyici (önce eğitimsiz):** Türkçe komut → listedeki her cümleye puan → en yüksek.
   - **E1, doğrudan:** çok dilli gömme (LaBSE / multilingual-e5) ile Türkçe ↔ İngilizce liste, en yakın komşu. Çeviri yok.
   - **E2, listeden seçen LLM:** "Bu Türkçe komut şu N cümleden hangisi? Hiçbiri değilse NONE" (Rephrase'in kapalı küme hâli). Yerel küçük model (Qwen3 sınıfı), internet yok. Rephrase Before You Act'te yerel Qwen3.5-9B uygulayıcı Claude kadar iyi çalıştı (insan yazımı ifadelerde +%25 vs +%22).
   - **E3, çeviri basamağı (kullanıcı kararı, 2026-11-30):** en zayıf çevirmenden başla, çeviriyi E1 ile puanla, eşik aşılmazsa sıradaki daha iyi çevirmen; en iyisinde de aşılmazsa "anlamadım". Ölçülmüş kalite sırası (chrF, 40 cümle): Qwen3-VL-2B 56 < TranslateGemma 62 < NLLB 72 ≈ Google 73 < TranslateGemma+sözlük 79.
2. **Reddetme:** puan eşiğin altındaysa VLA çalıştırılmaz. Gerçek kolda emin olmadan yanlış görevi yapmak en kötü sonuç.
3. Seçilen cümle VLA'ya verilir. VLA değişmez, unutma yok.
4. **Eğitilmiş puanlayıcı yalnız gerekirse:** E1–E3 zor kümelerde belirgin hata yaparsa. O zaman kullanıcının iki aşamalı tasarımı geçerli:
   - **Aşama A (genel):** farklı ortamların listeleri, çeşitli ifadeler, zor negatifler.
   - **Aşama B (ortama özel):** o ortamın listesinde bilerek ezberlemiş model; zor negatifler o listeden ("kase ocakta" ↔ "kase tabakta").

## 5. İlk test (çevrimdışı, 0 $)
- **Soru:** eğitimsiz eşleyiciler yeterli mi, yoksa eğitilmiş model gerekiyor mu?
- **Kümeler (kolaydan zora):** LIBERO-Goal 10 cümle → 40 LIBERO görevi birlikte → **336 MultiShape komutu** (yalnız renk/şekil/ilişkiyle ayrışıyor) → HUM-TR (insan yazımı, toplanınca).
- **Hazır İngilizce kıyas kümeleri:** LIBERO-Para (4.092 etiketli ifade, 43 tür hücresi, MIT, HF `HAI-Lab/LIBERO-Para`) ve Paraphrase Consensus ifade setleri (MIT). Önce Ek M'nin trigram/gömme sayılarını yeniden üret, sonra E1–E3'ü aynı kümede kıyasla. LIBERO-Para'nın makine çevirisi Türkçe hâli de serbest (MIT).
- **En zor yer Spatial:** görevler yalnız gönderme ifadesiyle ayrışıyor (Ek M: gömme NN yapısal yeniden yazımda %63).
- **Girdiler:** elimizdeki Türkçe çeviriler (`data/real/<suite>_tr.json`), LLM ile üretilmiş çok ifadeli Türkçe, devrik/günlük/ASCII yazım bozmaları.
- **Ölçü:** top-1 doğruluk, reddetme oranı, reddedilmeyenlerde doğruluk, basamak başına maliyet/gecikme (E3).
- **Devam koşulu:** E1–E3 kolay kümelerde ~%100 ama 336 komut / HUM-TR'de belirgin hata yapıyorsa → eğitilmiş puanlayıcıya yer var (araştırma katkısı). Her yerde ~%100 ise araç olarak yayımlanır, katkı "basit eşleme çeviriyi ve ince ayarı yener" ölçümü olur.

## 6. Kapalı çevrim (devam kararı çıkarsa)
- LIBERO goal + spatial, SmolVLA ve aday modeller (X-VLA, π0.5, VLA-Adapter; bkz. `vla_aday_secimi.md`): K0, K1, en iyi K2, **eşleyici**. Beklenen: eşleyici ≈ doğruluk × K0 ve K2'nin üstünde.
- Model farkı ilginç nokta: π0.5 (dil modeli eğitilmiş, en az ezberleyen) için eşleyicinin kazancı küçük, SmolVLA/VLA-Adapter (donuk) için büyük olmalı.
- **Ek kollar (kıyas):** (a) **GSR-SmolVLA** (HF `AutoLab-SJTU/GSR`, yalnız Goal) üzerinde K0/K1/K2/K9: "çeviri + sağlam VLA" kıyası, yerel GPU, 0 $; (b) kuralsız serbest LLM yeniden yazma (Türkçe → İngilizce, listesiz): listenin katkısını ayırır; (c) yeniden ifadeli (Türkçe) LoRA: eğitimli kıyas, maliyeti önce hesaplanmalı (SmolVLA'da VLM donuk, kurulum farklı).
- **Seçim ve tamamlamayı ayrı puanla (2611.24076):** kavrayıcı doğru nesneye 10 cm yaklaştı mı (seçim) ve LIBERO başarısı (tamamlama). Türkçe hatası yanlış görev mi (eşleyici sorunu) yoksa doğru görev ama bitmedi mi (VLA sorunu) ayrılır. **Uydurma kelime kontrolü:** nesne yuvasına anlamsız kelime koy; doğru seçimin anlamdan geldiğini gösterir.
- **Dil payı** raporla: (K0 − K9) / K0 (Paraphrase Consensus'taki ölçü, bizim margin'in normalize hâli). Spatial'da düşük olabilir (OFT'de %26), Goal'da %100.

## 7. Riskler
- **Konumlandırma (kullanıcının görüşü):** amaç yeni görevlere genelleme değil; görevler zaten belirli ve kapalı. Amaç bu bilinen görevleri **her ifadede ve her dilde** doğru bulmak.
- **"Görev erişimi / niyet sınıflandırma" olarak görülecek** (SayCan türü beceri puanlama eski). **Kapalı küme eşleme İngilizcede denenmiş** (2610.19438 Ek M, yalnız erişim doğruluğu). Yenilik: dilden ve modelden bağımsız, yeniden eğitimsiz, reddetmeli, kapalı çevrimde ölçülmüş katman + insan yazımı Türkçe değerlendirme + Rephrase/GSR/paraphrase-LoRA'ya karşı doğrudan kıyas.
- **Hakem itirazı hazır:** "dağıtımda kapalı küme yok" (2610.19438). Cevap §3'te; makalede açıkça yazılmalı.
- **VLA'nın kendi güveni doğru cümleyi tanımıyor** (2610.19438: eğitim cümlesi aday listedeyken bile güven onu %37 seçiyor). Eşleyicinin güveni VLA'dan değil eşleyiciden gelmeli.
- **Problem fazla kolay çıkabilir** (§5'in amacı bunu erken görmek).
- **Listede olmayanı yapamaz:** eğitilmemiş yeni birleşim çalışmaz. VLA'nın da sınırı, ama açıkça yazılmalı.
- Görev listesi her zaman temiz değil (`meta/tasks` boş ya da "task desc" gibi yer tutucu).
- Doğrulanmamış: π0.5'in kendi robotlarında yeni evlere genelleme iddiası ve LIBERO-90 → LIBERO-10 aktarım sayıları.

## 8. Bırakılan / sonraya kalan fikirler
1. Temsil hizalama TR → EN (yalnız paralel metin).
2. İngilizce öğretmen → Türkçe öğrenci, VLM üzerinde LoRA, eylem eşleme kaybı.
3. Önce şablon ezberini kırmak: yeniden ifadeli İngilizceyle ince ayar. **GSR bunu zaten yapıyor** (İngilizce); Türkçe hâli ancak eşleyici yetmezse.
4. Kademeli kod karıştırma müfredatı.
5. Türkçe ek ayırma (eşleyicinin ön işlemi olarak kullanılabilir).
6. Tasarım B (ayrı Türkçe kodlayıcı → yumuşak token). Çevrimdışı test dilin yalnız dil token'larından girdiğini gösterdi; GSR'nin SmolVLA enjeksiyonu (dil yuvalarına T5 dikkat) buna yakın. GR00T'ta tek kelimenin vektörünü konektörden önce değiştirmek yetiyor (2611.24076), ama SmolVLA'da ayrı konektör yok ve GSR tek kontrol noktası bulamadı; SmolVLA'da zor, GR00T'ta daha umutlu. Ucuz onarım tarifi: 3 görevde isim kelimesini çeşitlendirip yalnız konektörü eğitmek (~4 GPU saati) görülmemiş eş anlamlıları 63 → 99'a çıkarıyor.
7. Sahne görüntüsünü eşleyiciye vermek (kapsam dışı, şimdilik).

## 9. Açık sorular
Cevaplananlar: eşleyici türü (puanlayıcı), reddetme (evet), çeviri basamağı (evet, E3 olarak), görüntü (hayır).

Kalanlar:
1. Güven eşiği nasıl seçilir (doğrulama setinde hedef hata oranı mı)? Aday: konformal kalibrasyon, "Learning What to Say to Your VLA" (2606.12299) zararlı müdahaleyi konformal iyileştirme başıyla engelliyor (tam metni okunmadı).
2. E3'te hangi 4 çevirmen ve sıra? Google API (internet, ücret) basamakta olsun mu?
3. E1 (doğrudan Türkçe) yeterliyse çeviri basamağı gerekli mi?
4. Ana test kümesi: 40 LIBERO görevi, 336 MultiShape komutu, HUM-TR?
5. Bu fikir ana katkı mı, yoksa Türkçe VLA kıyasında güçlü bir kol mu?
6. Kullanıcının eklemek istedikleri.
