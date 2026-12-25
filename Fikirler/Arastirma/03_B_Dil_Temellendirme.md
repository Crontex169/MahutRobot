# B. Dil temellendirme ve uzamsal ilişkiler

> 1–4. başlıklar araştırma aşamasının, 5. başlık ("MahutKol için anlamı") fikir yürütme aşamasının ürünüdür.
> Etiketler: `[Kaynak]` makale/repo söylüyor · `[Sonraki çalışma]` başka bir çalışma ölçmüş/eleştirmiş · `[Çıkarım]` bu notu yazanın yorumu.
> Erişim: **TM** = tam metin okundu, **Ö** = yalnızca özet/arXiv kaydı. Topluluk ölçümleri (GitHub issue) hakemden geçmemiştir, öyle işaretlendi.

## 1. Temel kaynaklar

### 1.1 "Model komutu gerçekten anlıyor mu?" tanı çalışmaları (2025–2026)

**Robust Skills, Brittle Grounding** — Emukpere, Deffayet, Renders, 2026, [arXiv:2602.24143](https://arxiv.org/abs/2602.24143) (TM)
- Ne yapıyor: Çok nesneli ayırt etmeli toplama görevinde "görev merdiveni" (küçük/orta/büyük jitter → tam rastgele) ve held-out nesne–bölge eşleşmeleri. **ManiSkill tabanlı ortam, LeRobot'taki SmolVLA ve π0.5 kodları**; veri, ayrıcalıklı durumla eğitilmiş PPO ajanlarından kaydedilmiş (%85–98 başarı). `[Kaynak]`
- Metrikler: Success (talimatlı başarı), Grasp-any (herhangi bir nesneyi kavradı mı), Reach (doğru nesneye yaklaştı mı). `[Kaynak]`
- Ölçüm (Tablo 2, %): `[Kaynak]`

| Model | Rejim | Success | Grasp-any | Reach |
|---|---|---|---|---|
| SmolVLA | Küçük jitter | 90 | 98 | 100 |
| SmolVLA | Orta jitter | 37 | 48 | 93 |
| SmolVLA | Büyük jitter | 41 | 50 | 100 |
| SmolVLA | Tam rastgele | 2 | 12 | 4 |
| π0.5 | Büyük jitter | 10 | 11 | 60 |
| π0.5 | Tam rastgele | 6 | 15 | 16 |

- Kompozisyon (Tablo 3, SmolVLA, küçük jitter; her nesne 5 bölgenin 3'ünde görülmüş): görülen eşleşmeler Success 44 / Grasp-any 57 / Reach 100; **held-out eşleşmeler Success 0 / Grasp-any 31 / Reach 2**. `[Kaynak]`
- Veri artışı (Tablo 4): orta jitter 0,5k→1k bölüm: 37→42; büyük jitter 1k→5k: 41→48; **tam rastgele 10k→100k: 2→1**. `[Kaynak]`
- Nesne sayısı (Tablo 5, tam rastgele, 10.000 bölüm): 1 nesne Success 15 / Reach 38; 2 nesne 2/4; 5 nesne 2/4. `[Kaynak]`
- Sınırlar: Yalnızca toplama, tek primitif; tek seed bilgisi görünmüyor; SmolVLA tüm rejimlerde değerlendirilmiş, π0.5 hesap kısıtı nedeniyle iki rejimde. Eğitim verisi RL ajanlarından (insan değil). `[Kaynak]`

**When Vision Overrides Language (LIBERO-CF, CAG)** — Fang ve ark., 2026, [arXiv:2602.17659](https://arxiv.org/abs/2602.17659) (TM)
- Aynı LIBERO sahnesine alternatif ama uygulanabilir talimat atayan karşı-olgusal kıyas. "Grounding" = talimattaki hedef nesneye temas. `[Kaynak]`
- Sonuç: π0.5 karşı-olgusal görevlerde %30,8 grounding / %13,2 başarı; aynı karşı-olgusal talimatta eğitimdeki göreve sapma ölçütünde %65,6 / %60,9. OpenVLA-OFT %4,7 / %0,4 (sapma %83,6 / %78,6). `[Kaynak]`
- Düzeltme CAG: dil koşullu dal ile dilsiz dalın farkını büyüten sınıflandırıcısız rehberliğe benzer ikili çıkarım; ek demo ve mimari değişiklik gerektirmez. π0.5'te eğitimsiz varyant +%9,7 grounding, +%3,6 başarı (mutlak değerler 30,8→40,5); ayrı VA modülüyle +%15,5 / +%8,5 (grounding 46,3; başarı 21,7). Gerçek dünyada VA-CAG +%9,4 grounding, +%17,2 başarı. `[Kaynak]`
- Aşırı rehberlik manipülasyon doğruluğunu düşürüyor. `[Kaynak]`
- Sınır: Gerçek dünya sahnelerinden birinde π0.5 "az görülen hedeflerde" (Sol/Sağ gibi) %20–30 grounding gösteriyor; düzeltme mutlak olarak hâlâ düşük seviyede kalıyor (tam tersi: bazı sahnelerde %100 bildirilmiş). `[Kaynak]`

**LangGap** — Hou, Zhao, 2026, [arXiv:2603.00592](https://arxiv.org/abs/2603.00592) (TM)
- Sahne sabit, talimat anlamı değişiyor: Change Object, Change Target, Spatial Description, Drawer Action. π0.5 üzerinde. Görev başına 20 bölüm. `[Kaynak]`
- Değişimde başarı: Change Target %0, Spatial Description %11, Change Object %29,3, Drawer Action %31,7 (özgün görevler >%95). `[Kaynak]`
- Hedefli scripted demolarla (görev başına ~150, ~2.400 bölüm) tek görev %3,75→%90 (yazarlar "ezber, gerçek anlama değil" diyor); 6 görevli %28; **45 görevli karışımda aynı görevler %4'e düşüyor**. 6 görevde Spatial Description %60, Change Target %10–40, Change Object %10–20. `[Kaynak]`
- Sınır: Ana bulgu π0.5 ile sınırlı; yayın hakem durumu kaydımda yok.

**LIBERO-PRO** — Zhou ve ark., 2025, [arXiv:2510.03827](https://arxiv.org/abs/2510.03827) (TM)
- Nesne, başlangıç durumu, talimat ve ortam pertürbasyonları; standart LIBERO'da >%90 alan modellerin birleşik genelleştirilmiş kurulumda %0,0'a düştüğünü, bozuk talimatlarda çıktının değişmediğini iddia ediyor. `[Kaynak]`
- **Uyarı:** Repo issue'larına göre bu iddianın talimat boyutu tartışmalı; aşağıda §2.6.

**LIBERO-Para** — Kim ve ark., 2026, [arXiv:2603.28301](https://arxiv.org/abs/2603.28301) (TM; repo EMNLP 2026 Main/Oral diyor)
- Yedi VLA yapılandırması (0,6B–7,5B); yeniden ifade altında **22–52 yüzde puan** düşüş; nesne adı eşanlamlıları ana sürücü; başarısızlıkların **%80–96'sı planlama düzeyinde yörünge sapması**. `[Kaynak]`
- Üstteki iki model LIBERO-Goal'de %98,8 / %98,2; düşüşleri 22,8 / 51,9 puan. `[Kaynak]`
- PRIDE metriği: yeniden ifade zorluğunu anahtar kelime + yapı bileşenleriyle ağırlıklandırır. `[Kaynak]`
- Fine-tune veri miktarı sınırlı olduğunda talimat biçimine aşırı uyum yazarların öne sürdüğü neden. `[Kaynak]`

**Unmasking the Illusion of Embodied Reasoning (BeTTER)** — Xu ve ark., 2026, [arXiv:2604.18000](https://arxiv.org/abs/2604.18000) (TM)
- Uzamsal ilişki ve renk özniteliklerinin yeniden birleştirildiği teşhis görevi. GR00T-N1.6'nın uzamsal talimatta iyi, anlamsal olanlarda neredeyse tamamen başarısız olduğu; "red" sözcüğünün görsel doğrulama olmadan bir hareket primitifine bağlandığı ("lexical-kinematic shortcut") bildiriliyor. Mimari darboğaz olarak kapasite sıkıştırma ve miyop alt örnekleme gösteriliyor. `[Kaynak]`

**Bring the Apple, Not the Sofa** — Pugacheva ve ark., 2025, [arXiv:2510.07067](https://arxiv.org/abs/2510.07067) (TM)
- İnsan yeniden ifadeleri ~%20 düşüş; anlamsal olarak benzer alakasız bağlam ~%50 düşüş; rastgele bağlam %10 içinde. LLM tabanlı süzgeç özgün başarının %98,5'ine kadar geri kazandırıyor. `[Kaynak]`

### 1.2 Görülmemiş kombinasyonlara genelleme

**AC-VLA** — Peng ve ark., 2026, [arXiv:2607.15714](https://arxiv.org/abs/2607.15714) (TM)
- İki başarısızlık türü: yörünge aşırı uyumu, bilek görüntüsüne kısayol. LLM ile talimat ayrıştırma + propriosepsiyonla hizalanmış alt görev denetimi; **gripper kapalıyken bilek görüntüsünü maskeleme**. π0.5 üzerinde LIBERO-OOD'da ~%28 mutlak iyileşme. `[Kaynak]`
- Aynı çalışmanın ablasyonu: bilek kamerası kaldırılınca başarı neredeyse sıfıra iniyor; yani bilek görüntüsü vazgeçilmez ama OOD'da kısayol oluşturuyor. `[Kaynak]`
- Gerçek robot (Tablo 4, tam metinden): π0.5 ID %93,7 / OOD %35,0; AC-VLA OOD %82,5 (+47,5 puan). `[Kaynak]` Hakem durumu: arXiv ön baskı.

**ACT-VLA** — Peng, Lu, Peng, 2026, [arXiv:2607.00351](https://arxiv.org/abs/2607.00351) (TM)
- Modelin gizil görev temsilinden sentetik kompozisyon demoları üreten çevrimdışı artırma; LIBERO-Spatial-OOD ve LIBERO-Goal-OOD. Temel modelin gizil ayrışması zayıfsa üretim kalitesi düşüyor. `[Kaynak]`

**CAST** — Glossop ve ark., 2025, [arXiv:2508.13446](https://arxiv.org/abs/2508.13446) (TM)
- Var olan veri kümesine VLM ile **karşı-olgusal etiket** üretimi; yeni veri toplamadan talimat izleme. Navigasyonda başarı iki katı; manipülasyonda (Bridge, 6 görev × 10 deneme) distractor yokken iki model benzer, distractor varken iki kat. `[Kaynak]`
- Yazarların gözlemi: sahnenin görüntüden çıkarılabildiği durumda dil gereksizleşiyor; ayırt edici olan aynı gözlemde farklı görevler. `[Kaynak]`

**VLABench** — Zhang ve ark., 2024, [arXiv:2412.18194](https://arxiv.org/abs/2412.18194) (TM kısmen, başlıklar)
- 100 görev kategorisi, 2000+ nesne, doğal dil, uzamsal ilişki dahil yetkinlik değerlendirmesi; önceden eğitilmiş VLA'lar zorlanıyor. `[Kaynak]`

**AGNOSTOS** — Zhou ve ark., 2025, [arXiv:2505.15660](https://arxiv.org/abs/2505.15660) (Ö)
- 23 görülmemiş RLBench görevi; mevcut VLA'lar sıfır atışta zayıf. `[Kaynak]`

### 1.3 VLM'lerin uzamsal zayıflığı ve referans çerçevesi

**What's "up" with VLMs?** — Kamath, Hessel, Chang, EMNLP 2023, [arXiv:2310.19785](https://arxiv.org/abs/2310.19785) (Ö)
- 18 model; VQAv2'de insana yakın BLIP uzamsal kıyasta %56 (insan %99). LAION-2B'de güvenilir uzamsal veri az; ön ek ağırlıklandırma veya ince ayar yetmiyor. `[Kaynak]`

**Does CLIP Bind Concepts?** — Lewis ve ark., 2022, [arXiv:2212.10537](https://arxiv.org/abs/2212.10537) (Ö)
- CLIP tek nesnede kavram birleştiriyor, ama "küp kürenin arkasında / küre küpün arkasında" gibi bağlama gerektiğinde başarı sert düşüyor. `[Kaynak]` SigLIP için doğrudan eşdeğer ölçüm bulamadım (sorgular Arama Günlüğü'nde).

**COMFORT** — Zhang ve ark., 2024, [arXiv:2410.17385](https://arxiv.org/abs/2410.17385) (TM)
- 9 VLM, 109 dil, 170 bölge; `sol/sağ/ön/arka` referans çerçevesi belirsizliği. Modeller tutarsız, çoklu çerçeveye uyum sağlayamıyor, İngilizce uzlaşımı diğer dillere baskın. `[Kaynak]`

**Spatial-MM** — Shiri ve ark., 2024, [arXiv:2411.06048](https://arxiv.org/abs/2411.06048) (Ö)
- Kutu ve sahne grafiği eklemek uzamsal akıl yürütmeyi belirgin artırıyor; insan perspektifinden sorular kamera perspektifinden zor; zincirleme düşünme çok adımlı uzamsal sorularda yardımcı değil. `[Kaynak]`

**ViewSpatial-Bench** — Li ve ark., 2025, [arXiv:2505.21500](https://arxiv.org/abs/2505.21500) (Ö)
- VLM'ler kamera perspektifinde makul, başka varlığın perspektifinde zayıf; çok perspektifli ince ayar +%46,24. `[Kaynak]`

**SpatialVLM** — Chen ve ark., 2024, [arXiv:2401.12168](https://arxiv.org/abs/2401.12168) (Ö)
- 10M görüntüde 2 milyara kadar 3B uzamsal VQA örneği üretebilen hat; zayıflığın nedeni olarak eğitim verisinde 3B bilgi eksikliği. `[Kaynak]`

**RoboSpatial** — Song ve ark., CVPR 2025, [arXiv:2411.16537](https://arxiv.org/abs/2411.16537) (Ö)
- 1M görüntü, 3M ilişki; ego-, dünya-, nesne-merkezli çerçeveler. `[Kaynak]`

### 1.4 Dil + uzamsal hassasiyet mimarileri

**CLIPort** — Shridhar, Manuelli, Fox, CoRL 2021, [arXiv:2109.12098](https://arxiv.org/abs/2109.12098) (Ö)
- CLIP "ne" + Transporter "nerede" iki akış; 10 sim + 9 gerçek görev; poz/segmentasyon gerektirmeden. Bir eylem primitifi seviyesinde (al-koy) çalışır. `[Kaynak]`

**PerAct** — Shridhar ve ark., CoRL 2022, [arXiv:2209.05451](https://arxiv.org/abs/2209.05451) (Ö)
- RGB-D voksel gözlem + "sonraki en iyi voksel" eylemi; 18 RLBench görevi (249 varyasyon) birkaç demoyla. `[Kaynak]` RGB-D ve anahtar kare eylem varsayar.

**SpatialVLA** — Qu ve ark., RSS 2025, [arXiv:2501.15830](https://arxiv.org/abs/2501.15830) (TM)
- Ego3D konum kodlama + uyarlanabilir eylem ızgaraları; 1,1M bölümle ön eğitim (64 A100 × 10 gün). Yaklaşık 20 Hz, RTX 4090'da 8,5 GB. `[Kaynak]`

**OBEYED-VLA** — Vo ve ark., 2025, [arXiv:2512.22519](https://arxiv.org/abs/2512.22519) (Ö)
- Algıyı eylemden ayırır: VLM ile görevle ilgili nesne bölgesi seçimi + geometri vurgusu → önceden eğitilmiş VLA. Gerçek UR10e'de distractor, hedef yok, arka plan ve karmaşada sağlamlık. Tek nesneli demolarla ince ayar. `[Kaynak]`

**SlotVLA / LIBERO+** — Hanyu ve ark., 2025, [arXiv:2511.06754](https://arxiv.org/abs/2511.06754) (Ö + TM başlıkları)
- Nesne ve nesne-ilişki slotları; görsel token sayısını sert düşürüyor, genellemeyi "rekabetçi" tutuyor. `[Kaynak]`

**MolmoAct** — Lee ve ark., 2025, [arXiv:2508.07917](https://arxiv.org/abs/2508.07917) (Ö)
- Derinlik-farkında algı tokenları + düzenlenebilir görüntü-üzeri yörünge izi + eylem. SimplerEnv %70,5 sıfır atış, LIBERO ort. %86,6. `[Kaynak]`

## 2. Eksikler ve kötü olduğu yerler

### 2.1 Beceri kazanımı ile talimat izleme ayrışıyor
Düşük jitter'da SmolVLA Reach %100, Success %90; yerleşim kısayolu kalkınca Success %2 (2602.24143). `[Sonraki çalışma]` Aynı desen π0.5'te de (2602.17659, 2603.00592). Yani toplu başarı oranı "komutu anladı" kanıtı değildir. `[Çıkarım]`

### 2.2 Görülen parçaların görülmemiş birleşimi
Her nesne ve her bölge eğitimde görülmüşken yeni nesne–bölge eşleşmesi SmolVLA'da Success %0, Reach %2 (2602.24143 Tablo 3). `[Sonraki çalışma]` Bu ölçüm bir "nesne × konum" holdout'udur, "nesne × ilişki × referans" holdout'u değildir; doğrudan aynı yapıda ölçüm bulamadım (bkz. Arama Günlüğü). `[Çıkarım]`

### 2.3 Hedef/referans değişikliği en zayıf boyut
LangGap'te Change Target %0, Spatial Description %11. `[Sonraki çalışma]` Az demolu ek eğitimde bile Spatial Description (%60) hedef ve nesne değişiminden iyi, ama büyük karışımda %4'e seyreliyor (dilüsyon). `[Kaynak]`

### 2.4 Yeniden ifade ve yüzeysel eşleme
LIBERO-Para: 22–52 puan düşüş, nesne eşanlamlıları ana etken. `[Sonraki çalışma]` Topluluk ölçümü: `smolvla_libero` LIBERO-Object'te eğitim cümlesi 40/40, dört yeniden ifade 50/160, dört görülmemiş yeniden ifade 46/160 ([lerobot#4548 yorumu](https://github.com/huggingface/lerobot/issues/4548#issuecomment-6252242297)); `[Sonraki çalışma, hakemsiz]`. RoboCasa kontrol noktası: doğal dil 0/41, görev adı 4/9 (aynı issue gövdesi). `[Sonraki çalışma, hakemsiz]`

### 2.5 VLM omurgasında uzamsal ve bağlama zayıflığı
Sol/sağ ve bağlama sorunları VLM düzeyinde belgeli (What's Up, CLIP Bind, COMFORT). `[Kaynak]` SmolVLA yazarları omurganın "ağırlıklı olarak belge okuma ve OCR görevlerinde önceden eğitilmiş" olduğunu ve robotik için en uygun olup olmadığının belirsizliğini kendileri yazıyor (2506.01844 §5.1). `[Kaynak]` Referans çerçevesi belirsizliği (ör. "önünde" kimin önü?) ayrı bir hata kaynağıdır (COMFORT, Spatial-MM, ViewSpatial). `[Kaynak]` Bir VLM'in soru-cevap uzamsal zayıflığının VLA eyleminde birebir karşılığı olduğu kanıtlanmış değil; arada ince ayar ve eylem başlığı var. `[Çıkarım]`

### 2.6 Değerlendirme hatalarının kendisi yanıltıcı
- LIBERO-PRO'da talimat pertürbasyonu dosya gövdesine yazılıyor ama politika talimatı dosya adından alıyor; bir kullanıcı 16.000 bölümle `_lan` boyutunun fiilen uygulanmadığını ölçmüş (π0.5 fark −2,4 / −0,3 / +0,5 puan) ([LIBERO-PRO#27](https://github.com/Zxy-MLlab/LIBERO-PRO/issues/27)). `[Sonraki çalışma, hakemsiz]` Bu, "bozuk talimatta çıktı değişmiyor" iddiasının gücünü zayıflatıyor. `[Çıkarım]`
- `#15`, `#20`, `#25`, `#31` tekrarlanamayan sonuçlar bildiriyor; `#38` bir görevde sol/sağ etiketlerinin karıştığını yazıyor. `[Sonraki çalışma, hakemsiz]`

### 2.7 Görsel kısayol ve dataset dağılımı
CAST: sahne görevi belirliyorsa dil göz ardı edilir; distractor eklenince fark açılır. `[Kaynak]` Aynı sahnede çok görev (LangGap ilkesi) dilin tek ayırıcı sinyal olmasını zorlar. `[Kaynak]`

## 3. Çözüm girişimleri

| Yaklaşım | Çalışma | Sonuç | Hâlâ açık |
|---|---|---|---|
| Çıkarımda dil rehberliği | CAG (2602.17659) | π0.5'te grounding 30,8→46,3; başarı 13,2→21,7 | Mutlak değer düşük; aşırı rehberlik doğruluğu bozuyor; ikinci dal maliyeti |
| Karşı-olgusal etiket | CAST (2508.13446) | Distractor'lı manipülasyonda 2 kat | Gerçek manipülasyon testi 6 görev × 10 deneme |
| Hedefli aynı-sahne veri | LangGap (2603.00592) | Tek görev %90 (ezber), 6 görev %28, 45 görev %4 | Semantik çeşitlilik artınca kapasite yetmiyor |
| Alt görev + bilek maskeleme | AC-VLA (2607.15714) | LIBERO-OOD ~+%28 mutlak | Ön baskı; π0.5 üzerinde |
| Sentetik kompozisyon | ACT-VLA (2607.00351) | Başarı artışı (yalnızca sim) | Gizil ayrışmaya bağımlı |
| Yeniden ifade artırması | [lerobot#4548 yorumu](https://github.com/huggingface/lerobot/issues/4548#issuecomment-6252242297) | Öğretilen 31→80, görülmemiş 29→78; 1 demo/nesne, 3000 adım | Tek seed; ince ayarda dışarıda kalan nesneler 87→60–72 |
| LLM ile talimat kanonikleştirme | Bring the Apple (2510.07067) | %98,5'e kadar geri kazanım | Süzgeç hata yaparsa |
| Nesne merkezli algı önişleme | OBEYED-VLA, SlotVLA | Distractor, hedef yokluğunda sağlamlık | Ek VLM gecikmesi/karmaşıklığı |
| Üç boyutlu temsil | SpatialVLA, PerAct | Uzamsal görevlerde iyileşme | Yüksek ön eğitim ya da RGB-D |
| Uzamsal VLM eğitimi | SpatialVLM, RoboSpatial | VQA'da artış, robotta göreli | VLA eylem başarısına aktarımı sınırlı ölçülmüş |

FiLM / çapraz dikkat karşılaştırması: Doğrudan üçlü kıyas bulamadım. RoboAgent ([arXiv:2309.01918](https://arxiv.org/abs/2309.01918)) ablasyonunda FiLM kaldırılıp birleştirme yapılınca ortalama performansta ~%5–10 düşüş rapor ediliyor (arama özetinden; tam metin açılmadı — Kaynakça'da işaretli). SmolVLA Tablo 6'da aralıklı çapraz + öz dikkatin en iyi sonucu verdiği yazılıyor. `[Kaynak]`

Yapılandırılmış komut ile serbest dil: Doğrudan bir "one-hot/slot vs doğal dil" robot politikası kıyası bulamadım. Sorgular Arama Günlüğü'nde. En yakın işler LLM kanonikleştirme (2510.07067) ve yeniden ifade kıyaslarıdır.

Hâlâ açık sorular `[Çıkarım]`: (a) nesne × ilişki × referans düzeyinde VLA holdout ölçümleri bulunamadı; (b) sol/sağ–ön/arka karşıtlıklarının eylem başarısına ayrı raporu sınırlı; (c) düşük DOF'lu kolda dil temellendirme verisi bulunamadı.

## 4. GitHub taraması

Tarih: 2026-11-09. Yıldızlar başarı kanıtı değildir; yalnızca canlılık bağlamıdır.

| Repo | Ne yapıyor | Canlılık | Sonuç/kanıt | Kendi söyledikleri / sorunlar | Tekrar üretim |
|---|---|---|---|---|---|
| [cau-hai-lab/LIBERO-Para](https://github.com/cau-hai-lab/LIBERO-Para) | Yeniden ifade kıyası | Son commit 2026-09-25; 52 yıldız | Makale tabloları; README CALVIN'de de üç bulgunun tekrarlandığını not ediyor | Açık issue yok (2 kapalı) | Bağımsız tekrar bulamadım |
| [Zxy-MLlab/LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) | Pertürbasyonlu LIBERO | Son commit 2026-03-23, push 2026-07-17; 357 yıldız, 30 açık | Makale tablosu | #27 talimat pertürbasyonu ulaşmıyor; #14 task pertürbasyon hatası; #15, #20, #31 tekrar sorunları; #38 sol/sağ karışık | **Kısmen başarısız**: birden çok kullanıcı metrikleri tutturamıyor, yazar yanıtı sınırlı (issue yorumları) |
| [SpatialVLA/SpatialVLA](https://github.com/SpatialVLA/SpatialVLA) | RSS 2025 kodu | Son commit 2025-06-23; 737 yıldız, 37 açık | Makale + HF ağırlıkları | #68 "reproduced result mismatches", #72 WidowX tekrarı, #62 LIBERO kodu eksik | Sorunlu, açık issue'lar var |
| [cliport/cliport](https://github.com/cliport/cliport) | CoRL 2021 | Son commit 2023-05-22; 548 yıldız | Makale + model | #20 kurulum sürüm hatası; #14 görülen/görülmemiş renk bölümünde örtüşme soruluyor | Eski; bakımsız görünüyor |
| [peract/peract](https://github.com/peract/peract) | CoRL 2022 | Son commit 2024-05-09; 497 yıldız | Makale | CoppeliaSim/kurulum sorunları; #24 batch>1 boyut hatası | Bakımı azalmış |

Bulamadıklarım: LangGap ve CAG için çalışır bir resmi kod repo'su arama sonuçlarında çıkmadı; makale içinde bağlantı olabilir, açmadım.

## 5. MahutKol için anlamı

> İkinci aşama. `[Doğrulandı]` = kaynak bu aşamada yeniden açılıp sayı veya ifade karşılaştırıldı. `F` ile başlayan numaralar `Firsatlar.md` maddeleridir.

**Bizde ölçülen ne var?** Dil izleme açısından hiçbir şey. Kapalı çevrimde yalnızca çok kısa eğitilmiş checkpoint'ler 5–7 bölüm koşuldu, hepsi 0/5 (`YAPILANLAR.md` §16). 0/5 için Wilson %95 üst sınırı %43'tür; bu sonuç dil anlama hakkında bilgi vermez. Bu bölümdeki her şey beklenti ve test tasarımıdır.

**En yakın kanıt bize neredeyse birebir uyuyor.** 2602.24143 ManiSkill, LeRobot, `smolvla_base` ve varsayılan ayarlarla (yani `train_expert_only`), iki kamerayla, 20 Hz'de çalışıyor `[Doğrulandı: Ek A–B]`. Farklar: Panda, `pd_ee_delta_pose`, 5 YCB nesnesi, tek primitif, RL verisi. Sahne üretimimize en yakın rejim "tam rastgele"dir; orada SmolVLA'nın başarısı %2. Bizim görevimiz daha zor: nesneye ek olarak referans ve yön de çözülmeli. Dürüst başlangıç beklentisi: **salt metinle SmolVLA'nın dil izlemesi büyük olasılıkla düşük çıkar ve yalnızca veri artırmak bunu çözmez** (orada 10k→100k bölüm: 2→1). `[Çıkarım]`

Bu beklentiyi yumuşatabilecek noktalar `[Çıkarım]`:
- Nesnelerimiz YCB değil; renk ve şekil olarak ayrık 9 sınıf.
- Eklem uzayı ile delta EE farkının yönü bilinmiyor.

Yumuşatmayan nokta: 2602.24143 yürütme ufkunu 1/4/8/16 taramış, en iyisi chunk 32 + ufuk 8 `[Doğrulandı]`. Yani %2 sonucu kötü ufuk ayarından kaynaklanmıyor; aksine bizim 50/50 ayarımız onların taradığı aralığın dışında (→ F1).

**Görevimiz bu literatürün eleştirdiği hatayı yapısal olarak yapmıyor.** LIBERO-CF, LangGap ve CAST'in ortak eleştirisi "sahne görevi belirliyor". Bizde sahne 9 nesneden rastgele 4'ü, komut 306 eğitim komutundan biri; görüntüden komut çıkarılamaz. `eval_policy.py` içindeki aynı-sahne testi de LangGap ilkesini zaten uyguluyor. Eksik olan test fikri değil, ölçüm ayrıntısı:
- `moved_correct_object` yalnızca nesneyi ölçüyor. Referans ve yön ayrı ölçülmüyor; "doğru nesneyi yanlış yöne koydu" sınıfı raporda kayboluyor (→ F2).
- Reach ve Grasp-any karşılıkları yok (→ F2).

**Held-out kümemiz yayımlanmış testlerden daha kolay.** `heldout_commands.json` üzerinde hesapladım: 30 komutun 30'unda (manipüle, referans) çifti eğitimde başka yönlerle en az 2 kez geçiyor; (nesne, yön) çiftleri de korunmuş. Yani sınanan yalnızca üçlü düzeyinde yenilik. 2602.24143'ün Success %0 verdiği test ise çift düzeyinde yeniliktir. Bizim testte iyi skor, kompozisyon yeteneği kanıtı olmaz. Daha zor kademeler veri üretilmeden önce ayrılmalı (→ F3).

**Yön tanımlarımız iki farklı referans çerçevesini karıştırıyor.** Kod (`compute_relational_target_position`) ve `docs/VLA_GOREV_TANIMLARI.md`: LEFT/RIGHT kamera görüntüsüne göre (+y = görüntünün sağı), FRONT ise "robota doğru" (−x), yani kameradan **uzak** taraf. COMFORT, çoğu VLM'in İngilizce benzeri yansıtılmış göreli çerçeveyi tercih ettiğini söylüyor `[Doğrulandı]`; bu çerçevede "X'in önü" gözlemciye yakın taraftır, yani bizim BACK'imiz. Politika etiketi veriden öğrenebileceği için bu kesin bir hata değildir. Ama (a) donmuş VLM'in önceliğiyle çelişebilir, (b) Türkçe "önüne" diyen kullanıcı ters sonuç alabilir. Türkçede tercih edilen çerçeve için net kaynak bulamadım; Atak & Uzun 2019 yalnızca hem iç hem göreli çerçevenin kullanıldığını bildiriyor (arama özeti). Ölçülmeli (→ F4).

**Çözüm önerileri bizde nasıl okunmalı?**

| Çalışma | Bizim için yorum |
|---|---|
| CAG (2602.17659) | Eğitimsiz varyant bedava denenebilir, ama π0.5'te başarı yalnızca +3,6 puan `[Doğrulandı]`. Temel başarı olmadan anlamsız (→ F10). |
| LangGap dilüsyonu | Bizde eğitim komutu 306 tane; "6 görevde %28" bile hedef ölçeğimizin çok altında. Tüm uzayı tek seferde öğretme varsayımı riskli. |
| AC-VLA bilek maskesi | π0.5 üzerinde ön baskı. Bilek görüntüsü kısayolunun bizde olup olmadığı ölçülmedi; ilk tura alınmadı. |
| Point-VLA, VP-VLA | "Hedefi resimde göster" fikrinin en yakın işleri (→ F5). Point-VLA işaretli ilk kareyi her gözleme ek olarak veriyor, VP-VLA kaplamanın gürültü sayılmaması için ek kayıp kullanıyor `[Doğrulandı]`. |
| 2606.23641 (SAM) | Yeni bulundu: aynı veriyle ince ayarda SAM, LIBERO-CF'de +%28,7 `[Doğrulandı; yalnızca π0.5]`. Adım başına hesabı artırdığı için bütçe açısından sonraya kalıyor. |
| Bring the Apple, LIBERO-Para | Ses yolunda modele her zaman kanonik şablon gidiyor; yeniden ifade kırılganlığı **ses hattında geçerli değil**. Yalnızca serbest metin istenirse önem kazanır (→ F9). |

**Araştırmanın boşluğu.** "Nesne × ilişki × referans" holdout'unda VLA ölçümünü bu aşamada da aradım, bulamadım. En yakınları 2602.24143, navigasyonda gSCAN ve VQA tarafında MultihopSpatial (arama özeti). F3'ün katkı değeri buna dayanıyor; bu "yok" demek değildir.
