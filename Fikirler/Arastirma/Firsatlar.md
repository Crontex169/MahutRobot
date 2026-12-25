# Geliştirme fırsatları (sıralı)

Tarih: 2026-11-09. Bu dosya önerdir; bu aşamada hiçbir simülasyon, eğitim veya kod değişikliği yapılmadı.

Etiketler: `[Kaynak]` · `[Sonraki çalışma]` · `[Çıkarım]`. Bilgi kaynakları konu dosyalarının 1–4. bölümlerinde; burada yalnızca karar için gereken bağlantılar var. Emek ve süre değerleri benim tahminimdir. Modal maliyetleri proje ölçümlerinden hesaplandı: gerçek maliyet ≈ 1,2 × `usd_per_1000_steps` + `sabit_usd`. Yani 20.000 adım SmolVLA ≈ 4,88 USD; 20.000 adım ACT ≈ 1,25 USD; 50.000 adım ACT ≈ 3,05 USD.

Kullanılabilir kredi: kişi başı ayda 25 USD (30 − 5 güvenlik). Ekip büyüklüğü belgelerde yazmıyor; hesaplar **tek kişi** içindir.

## Sıralama mantığı

Puanlar 1–5, `[Çıkarım]`. "Sıra etkisi" bir maddenin sonraki kararları açıp açmadığını gösterir; sıralamayı en çok bu belirledi, çünkü şu an tek kapalı çevrim bilgimiz yorumlanamayan 0/5'tir.

| # | Madde | Fayda | Uygulanabilirlik | Risk (düşük iyi) | Kredi | Sıra etkisi |
|---|---|---|---|---|---|---|
| F1 | Kapalı çevrim ezber + yürütme ufku taraması | 5 | 5 | 1 | 0 | Her şeyi açar |
| F2 | Değerlendirme v2 | 5 | 5 | 1 | 0 | Her sonucu okunur yapar |
| F3 | Held-out merdiveni | 4 | 5 | 1 | 0 | **Veri üretiminden önce** |
| F4 | FRONT/BACK çerçeve kararı | 3 | 5 | 1 | 0 | **Veri üretiminden önce** |
| F5 | Hedef temsili merdiveni | 5 | 4 | 2 | ~6–19 USD | Ana mimari kararı |
| F6 | Türkçe ses hattı ölçümü ve güven | 4 | 4 | 1 | 0 | Bağımsız |
| F7 | Gürültülü scripted veri | 3 | 4 | 2 | ~3 USD | F1'e bağlı |
| F8 | Bütçe mikro-ölçümü, ölçekleme eğrisi | 3 | 5 | 1 | ~0,3–9 USD | Eğitim planını kurar |
| F9 | Şablon sadeleştirme; doğrudan Türkçe testi | 2 | 4 | 1 | 0–10 USD | F5 sonrası |
| F10 | Eğitimsiz CAG | 2 | 3 | 2 | 0 | Temel başarıdan sonra |
| F11 | Karşı-olgusal eşli veri | 2 | 4 | 2 | ~3 USD | F2 sonrası |
| F12 | 7→6 boyut hizası | 2 | 3 | 3 | ~5 USD | Düşük kanıt |
| F13 | Teleop karışımı ve kırpma | 2 | 3 | 2 | ~3 USD | Gerçek kol öncesi |
| F14 | Delta eylem (ACT) | 2 | 2 | 3 | ~3 USD | En son |

**Karar kapıları:**
- F1 başarısızsa (ezber sahnelerinde bile çalışmıyorsa) yeni veri veya model değil, hat hatası aranır.
- F5'te sayısal hedefli ACT iyi, one-hot ve SmolVLA kötüyse sorun **dil bağlama**dır. Hibrit mimariye geçilir.
- F5'te sayısal hedefli ACT de kötüyse sorun **yürütme ve veri**dir. F7 ve F8'e geçilir; dil çalışması ertelenir.

**Bölüm beklentisine göre yol:**

| Durum | İzlenecek |
|---|---|
| "Çalışan güçlü sistem yeterli" | F1 → F2 → F3/F4 → F5 (dağıtılabilir hibrit) → F6 → demo. F7/F8 gerektikçe. |
| "Özgün katkı bekleniyor" | Aynı temel + F3 ve F5'in tam protokolü çalışmanın ana gövdesi olur; F9'un Türkçe ölçümü küçük ek veri noktasıdır. |

---

## F1. Kapalı çevrim ezber ve yürütme ufku taraması

| Alan | İçerik |
|---|---|
| Sorun ve kanıt | 0/5 sonucu kısa eğitimden, yeni sahneden veya 2,5 sn körlemesine yürütmeden gelebilir; ayırt edilemiyor. Scripted bölümde politika yalnızca ~3,2 kez gözlem alıyor (160/50) `[Çıkarım, proje verisi]`. SmolVLA Tablo 13'te 50 adım ort. %51,82; 10 adım 82,8; 1 adım 80,3 `[Kaynak, doğrulandı]`. [lerobot#4614](https://github.com/huggingface/lerobot/issues/4614): 50→10 adımda libero_spatial 80/150→115/150 `[Sonraki çalışma, hakemsiz, doğrulandı]`. [2602.24143](https://arxiv.org/abs/2602.24143) en iyi ayarı chunk 32 + ufuk 8 `[Kaynak, doğrulandı]`. |
| Var olan çalışmalar | Ufuk taramaları yaygın. Bizim için fark: eğitim sahnesinin aynısında kapalı çevrim. Yayınlarda bu ayrı bir "önce bunu geç" testi olarak bulamadım. |
| Yapılacak iş | `scripts/eval_policy.py`: `--n-action-steps`, `--temporal-ensemble-coeff` (ACT) bayrakları (yüklemeden önce `cfg` üzerinde; v0.4.4 kuyruğu yapılandırmadan okuyor, yeniden eğitim yok) ve `mahut_episodes.jsonl`'dan `(seed, komut)` okuyup aynı sahneyi kuran `--replay-sidecar`. `scripts/open_loop_check.py`: `--horizon 50`. |
| En küçük deney | `act_ezber_01` ve `smolvla_ezber_01` ile eğitimdeki 10 bölüm, `n_action_steps` ∈ {5, 10, 25, 50}; ACT için ek olarak temporal ensembling. **Başarı ölçütü:** en iyi ufukta ≥7/10. <3/10 ise hat hatası aranır (ör. eylem hizası, tutucu ölçeği). n=10 yalnızca kaba teşhis içindir. |
| Maliyet | 1 gün. Modal 0. 8 GB'a sığıyor (ölçülen tepe 1860 MiB). SmolVLA'da `n_action_steps=1` bölüm başına dakikalar sürer; ilk taramaya alınmadı. |
| Risk | Tutmazsa öğrenilen şey yine değerlidir. Projeye zararı yok. Ezber eğitimleri 2000–3000 adımlık; yetersiz kalabilir, o zaman ezber koşusu 20 USD'nin çok altında uzatılır (ACT 10.000 adım ≈ 0,65 USD). |
| Katkı türü | Mühendislik iyileştirmesi |

Varsayım: checkpoint'ler kullanıcının Linux ortamındaki `~/vla_runs` altında; bu oturumdan görülemedi.

## F2. Değerlendirme v2: yuva karışıklığı, faz metrikleri, güven aralıkları

| Alan | İçerik |
|---|---|
| Sorun ve kanıt | Toplu başarı komutu anladığını göstermez (2602.24143, 2602.17659, 2603.00592). `eval_policy.py` referans ve yön hatalarını ayırmıyor, güven aralığı vermiyor. Az denemede belirsizlik büyük (bkz. G §5). |
| Var olan çalışmalar | Success/Grasp-any/Reach (2602.24143), grounding rate (2602.17659), semantik/yürütme ayrımı ([2606.08881](https://arxiv.org/abs/2606.08881)). Fark: bizde tanımlar 5 yuvalı ilişkisel komuta uyarlanır; yuva başına karışıklık matrisi için hazır tanım bulamadım. |
| Yapılacak iş | `run()` içinde adım adım izleme: doğru nesneye yaklaşma, herhangi/doğru nesneyi tutma, kaldırma, doğru bölgeye taşıma, bırakma. Bölüm sonunda en iyi açıklayan (nesne, referans, yön) üçlüsü → yön (5×5), renk, şekil, referans karışıklık matrisleri. Wilson GA + aynı tohumlu koşular için McNemar, Holm. Ek kontroller: scripted `plan_error` oranı, şablon token sayısı, iki komutla aynı gözlemde çıktı farkı. Dosya: yalnızca `scripts/eval_policy.py` ve testi. |
| En küçük deney | Duman: `--policy scripted` (oracle) tüm metriklerde ~%100 olmalı; komutu kasten karıştıran sahte politika beklenen karışıklık matrisini üretmeli. **Başarı ölçütü:** bu iki kontrol geçer. |
| Maliyet | 2–3 gün. Modal 0. Değerlendirme yerelde. |
| Risk | Çok düşük. Tek risk: metrik tanımları görev yapısına aşırı uyar; bu yüzden üçlü çıkarım kuralı birim testle sabitlenmeli. |
| Katkı türü | Mühendislik iyileştirmesi (F3 ile birlikte karşılaştırmalı çalışmanın ölçüm altyapısı) |

## F3. Held-out merdiveni (veri üretiminden önce)

| Alan | İçerik |
|---|---|
| Sorun ve kanıt | Mevcut 30 komutun tamamında (manipüle, referans) çifti eğitimde geçiyor (hesap: 30/30, en az 2 kez). 2602.24143'ün Success %0 verdiği test çift düzeyinde yeniliktir `[Kaynak, doğrulandı]`. Yani mevcut held-out kompozisyonu hafif sınıyor. |
| Var olan çalışmalar | 2602.24143 (nesne × bölge, tek primitif). gSCAN (navigasyon). MultihopSpatial (VQA). Fark: robot politikasında nesne × ilişki × referans düzeyi. Şu sorgularla aradım, bulamadım: "spatial relation placement held-out VLA", "object relation reference compositional robot policy" (`Arama_Gunlugu.md`). Bulamamak yok demek değildir. |
| Yapılacak iş | Mevcut dosyaya dokunmadan `configs/commands/heldout_ladder_v1.json`. Kademeler: **H1** mevcut 30 üçlü; **H2** tamamen çıkarılan (manipüle, referans) çiftleri (ör. 9 çift ≈ 40 komut); **H3** bir nesnenin manipüle rolünde hiç görülmemesi (referans olarak görülür; ≈ 38–40 komut). Toplam ~100/336 çıkar, eğitimde ~236 kalır. Etkilenen: `commands/queue.py`, `generate_scripted_demos.py`, `validate_dataset.py`, `eval_policy.py`. |
| En küçük deney | Kuyruk simülasyonu: 2000 komutta her (nesne, yön) ve (referans, yön) hücresi dolu mu, sızıntı var mı? **Başarı ölçütü:** kapsama raporu boş hücre vermez, `validate_dataset.py` sızıntı bulmaz. Asıl sonuç F5'te ölçülür. |
| Maliyet | 1 gün. Modal 0. Yeniden üretilen veri yalnızca yerel süre. |
| Risk | Eğitim kapsamı %30 azalır. Tutmazsa H2/H3 eğitimde serbest bırakılır; veri eklemeli olduğu için kayıp olmaz. **Zaman kritik:** 250 duman bölümü dışında veri henüz yok, sonradan ayırmak üretilen veriyi atmak demek. |
| Katkı türü | **Özgünlük adayı (dar)**, F5 ile birlikte. Yalnızca "bulamadım" düzeyinde; yayın garantisi değil. |

## F4. FRONT/BACK referans çerçevesi kararı

| Alan | İçerik |
|---|---|
| Sorun ve kanıt | LEFT/RIGHT kameradan görülen yanlar, FRONT ise kameradan uzak taraf (`VLA_GOREV_TANIMLARI.md`, `compute_relational_target_position`). Çoğu VLM yansıtılmış göreli çerçeveyi tercih ediyor; "X'in önü" = gözlemci tarafı (COMFORT `[Kaynak, doğrulandı]`). Politika bu eşlemeyi veriden öğrenebilir, bu yüzden kesin hata değildir. Türkçe tercihi için doğrudan kaynak bulamadım. |
| Var olan çalışmalar | COMFORT, Spatial-MM, ViewSpatial (VLM düzeyinde). Atak & Uzun 2019 (Türkçe FoR kullanımı; arama özeti). VLA'da etkisini ölçen çalışma bulamadım. |
| Yapılacak iş | (a) 10–15 Türkçe konuşana front görüntüsü gösterip "önüne/arkasına" nereyi anladıklarını soran kısa anket. (b) Sonuca göre geometri değişmeden `RELATION_PHRASES` ve `command_parser.py` eşlemesi veya `_REL_OFFSET_SIGN` düzeltilir. Dosyalar anketten sonra belli olur. |
| En küçük deney | Anket, yarım gün. **Karar kuralı:** katılımcıların ≥%70'i kamera tarafını "ön" diyorsa eşleme değişir. |
| Maliyet | Yarım gün + değişiklik. Modal 0. |
| Risk | Düşük. Talimat metni `command.slots`'tan türetilebilir; yani sonradan da düzeltilir ama eğitimden önce çözmek bir eğitim bedeli kurtarır. |
| Katkı türü | Mühendislik iyileştirmesi |

## F5. Hedef temsili merdiveni: dil bağlama ile yürütmeyi ayırmak

Ana öneri. Ayrıştırıcı komutu kesin biliyor; soru bu bilginin politikaya hangi biçimde verileceği.

| Alan | İçerik |
|---|---|
| Sorun ve kanıt | SmolVLA tam rastgelede %2, held-out çiftte %0; 10× veri kazanç vermiyor (2602.24143 `[doğrulandı]`). Renk seçimli görevde tüm politikalar %0–10 ([2606.08881](https://arxiv.org/abs/2606.08881) `[doğrulandı]`). Bizde ACT one-hot ve SmolVLA hazır ama hatanın hangi halkadan geldiğini ölçen koşul yok. |
| Var olan çalışmalar | [Point-VLA](https://arxiv.org/abs/2512.18933): işaretli ilk kare her gözleme eklenir, altı görevde %92,5; π0.5 omurgası, görev başına 20.000 adım ve batch 512 ile ince ayar `[Kaynak, doğrulandı]`, yani bizim bütçemizin çok üstünde. [VP-VLA](https://arxiv.org/abs/2603.22003): planlayıcı + kaplama, +%5 ve +%8,3. OBEYED-VLA: algı ayrıştırma. **MBZUAI tezi (2026):** UV'yi metin olarak SmolVLA'ya verdi, 9.500 demoyla hiçbir koşulda görevi tamamlayamadı `[Kaynak, özet okundu]`. **Bu tezin sonucu önemli uyarıdır** ve sayısal/görsel kanalı metne tercih etme gerekçemizdir. Farkımız: hedef bir VLM veya insan kutusundan değil, Türkçe → kural tabanı → geometriden geliyor; "kusursuz bağlama" üst sınırı açıkça ölçülüyor; kademeli held-out ile birlikte. |
| Yapılacak iş | Koşullar. **C0** ACT + 17B one-hot (hazır). **C1** ACT + sayısal hedef (`pick_xy, place_xy, üst_üste_bayrağı`, `environment_state`; `reset(seed)` ile sidecar'dan çıkarılır): kusursuz bağlama üst sınırı. **C2** C1 + 5/10 mm gürültü veya basit HSV dedektörü: dağıtılabilir sürüm. **C3** SmolVLA metin (hazır). **C4** SmolVLA + `camera3` = hedefleri işaretlenmiş ilk kare; boş kamera yuvası kullanılır, mimari değişmez. Dosyalar: `make_act_dataset.py` benzeri türetici, `commands/onehot.py` yanına yeni kodlayıcı, `eval_policy.py`, `configs/training/*.yaml`. |
| En küçük deney | 2000 scripted bölüm, C0 ve C1, 20.000 adım ACT (toplam ≈ 2,5 USD), F1'in en iyi ufkuyla. H1 üzerinde 90 bölüm, McNemar. **Başarı ölçütü ve yorum:** C1 ≥ C0 + 20 puan ve p<0,05 ise sorun dil bağlamadır, hibride geçilir. C1 < %30 ise sorun yürütme/veridir, F7/F8'e geçilir. |
| Maliyet | Tam protokol ≈ 5–7 gün emek; ACT 3 koşul × 50.000 adım ≈ 9,2 USD; SmolVLA 2 koşul × 20.000 adım ≈ 9,8 USD. Toplam ≈ 19 USD, tek kişinin bir aylık bütçesine sığar. 8 GB: ACT rahat; SmolVLA'da 3. kamera zaten işleniyor, ek bellek beklenmez (ölçülmeli). |
| Risk | Tutmazsa yine de "hata hangi halkada" cevabı elde edilir. Bir risk savunma tarafında: hibrit sistemde "VLA dili anladı" denemez, çünkü ayrıştırıcı anlamıştır; tez iddiası buna göre yazılmalı. Gerçek kolda masa düzlemi kalibrasyonu gerekir. |
| Katkı türü | Karşılaştırmalı çalışma; F3 ile birlikte **özgünlük adayı (dar)**: düşük DOF kol, ilişkisel yerleştirme, kademeli held-out ve kusursuz bağlama üst sınırı. Yöntem bileşenleri tek tek yeni değildir. |

## F6. Türkçe ses hattını komut düzeyinde ölçmek ve güvenli hale getirmek

| Alan | İçerik |
|---|---|
| Sorun ve kanıt | Kısa Türkçe komutta hiç ölçüm yok. Halüsinasyon + komut içeren `initial_prompt` + RMS VAD + bulanık ayrıştırıcı zinciri gürültüden geçerli komut üretebilir `[Çıkarım]`; large-v3'te konuşmasız seste %40,3 halüsinasyon `[Kaynak, doğrulandı]`. `stt_engine.py` `avg_logprob`, `no_speech_prob` değerlerini atıyor. |
| Var olan çalışmalar | KnowNo (planlayıcı belirsizliği), 2604.04233 (İngilizce hibrit), MFCC+YSA Türkçe kol (2018). Türkçe Whisper + kapalı küme robot komutu için çalışma bulamadım. |
| Yapılacak iş | (1) `stt_engine.py` segment güvenlerini döndürür. (2) `voice_commander.py` eşiklerle reddeder veya onaya yollar. (3) `audio_recorder.record_vad` Silero (veya en azından VAD modu varsayılan olmaz). (4) İsteğe bağlı: transkripti 336 komutun Türkçe kanonik cümleleriyle karşılaştıran cümle düzeyi eşleşme ve ilk iki aday arası fark. (5) `scripts/` altında ölçüm betiği. |
| En küçük deney | 40 komut × 3 konuşmacı × 2 ortam (sessiz/gürültülü) + 200 konuşmasız klip; modeller `base`, `small`, `medium`, `large-v3-turbo`. **Başarı ölçütü:** tüm yuvaları doğru komut ≥%95 (onayla birlikte), yanlış kabul ≤%1, konuşmasız klipte geçerli komut ≤%1, gecikme <1,5 sn. Eşikler başlangıç önerisidir. |
| Maliyet | 3–4 gün + konuşmacılar. Modal 0. 8 GB: büyük modellerin SmolVLA ile birlikte sığması ölçülecek. Ses verisi yerelde kalmalı. |
| Risk | Düşük; ayrı hat. Kalibrasyon tutmazsa onay sıklığı artar, kullanım yavaşlar. |
| Katkı türü | Mühendislik iyileştirmesi; ölçüm kısmı küçük bir karşılaştırmalı katkı |

## F7. Gürültülü scripted veri (DART benzeri)

| Alan | İçerik |
|---|---|
| Sorun ve kanıt | Scripted plan açık çevrimdir, her bölüm tek ideal yörünge. [DART](https://arxiv.org/abs/1703.09327): gürültülü süpervizörle HSR'de BC'ye göre %62 iyileşme `[Kaynak]`. [2507.09061](https://arxiv.org/abs/2507.09061): chunking ve keşifsel veri bileşik hatayı farklı rejimlerde önler `[Kaynak, özet]`. |
| Var olan çalışmalar | DART, RESample. Fark: bizde süpervizör bir plan; mutlak hedef etiketi nominal yörüngeye çektiği için yeniden plan gerekmiyor `[Çıkarım]`. Flow/ACT üzerinde ölçüm bulamadım. |
| Yapılacak iş | `generate_scripted_demos.py` + `recording/session.py::run_episode`: kaydedilen eylem `plan[i]`, yürütülen `plan[i]+ε`. Yalnızca `approach`, `lift`, `transport` fazlarında, OU gürültü σ ≈ 0,01–0,03 rad; kavrama ve bırakma temiz. Yalnızca başarılı bölümler tutulur. |
| En küçük deney | ACT, aynı 2000 sahne: temiz ve gürültülü, 50.000 adım, 150 bölüm, McNemar. **Başarı ölçütü:** ≥10 puan, p<0,05. |
| Maliyet | 1–2 gün; gürültülü koşu ≈ 3,05 USD (temel F5'ten gelir). |
| Risk | Kavrama kırılırsa veri kalitesi düşer; σ küçük tutulur. Zararsız: ayrı veri kümesi. |
| Katkı türü | Mühendislik iyileştirmesi |

## F8. Bütçe mikro-ölçümü ve ölçekleme eğrisi

| Alan | İçerik |
|---|---|
| Sorun ve kanıt | Batch 16; SmolVLA belgeleri 64, 2602.24143 64–128. Aylık bütçe 1,66M örnek; 2602.24143 eğitimi 3,84M. ACT aynı veriyle 9,5 adım/sn işlediği için SmolVLA'nın 1,9'u GPU kaynaklı `[Çıkarım]`. Veri artışı garantili değil (2602.24143). |
| Var olan çalışmalar | Data Scaling Laws, 2602.24143 Tablo 4. Modal özelinde kaynak yok. |
| Yapılacak iş | `cloud/mahut_cloud.py train` ile SmolVLA batch 16/32/64, her biri ~100 adım; `updt_s` ve `data_s` karşılaştırılır. ACT'de 250/1000/4000 bölüm eğrisi. Kod değişikliği gerekmez. |
| En küçük deney | Üç mikro koşu ≈ 0,3 USD. **Başarı ölçütü:** örnek başına en ucuz batch bulunur. Eğri: 4000 bölümde 1000'e göre ≥10 puan yoksa daha fazla veri üretilmez. |
| Maliyet | Yarım gün; 0,3 USD + eğri için ≈ 9 USD. |
| Risk | Yok. Modal bellek dışı hatası küçük kayıp. |
| Katkı türü | Mühendislik iyileştirmesi |

## F9. Şablon sadeleştirme ve doğrudan Türkçe testi

| Alan | İçerik |
|---|---|
| Sorun ve kanıt | Üretim varsayılanı `task` metnini 5–10 şablondan seçiyor; ses yolunda ise modele her zaman kanonik cümle gidiyor. Yani paraphrase, kullanılmayan bir çeşitlilik için dil uzayını büyütüyor `[Çıkarım]`. Çok dilli düşüş: İngilizce ~%97 → diğerleri %50–65 ([2606.11906](https://arxiv.org/abs/2606.11906)); Türkçe yok. |
| Var olan çalışmalar | 2606.11906, 2606.15714. Türkçe VLA ölçümü bulamadım. Fark: küçük model, ayrıştırıcılı hatla karşılaştırma. |
| Yapılacak iş | (a) `task` metni `command.slots`'tan yeniden türetilen veri (yeniden simülasyon yok). (b) `eval_policy.py --instruction-lang tr` ve Türkçe şablon. |
| En küçük deney | (b) yalnızca F1/F5 sonrası SmolVLA İngilizce izliyorsa: aynı tohumlarla EN vs TR, 90 bölüm, McNemar. **Başarı ölçütü:** fark sayıyla raporlanır; beklenti düşüş yönünde ama Türkçe için ölçülmemiş. (a) için SmolVLA A/B, ≥10 puan. |
| Maliyet | (b) 1 gün, 0 USD. (a) ≈ 10 USD. |
| Risk | Zararsız. Model zaten dil izlemiyorsa (b) anlamsız sonuç verir; bu yüzden geciktirildi. |
| Katkı türü | Karşılaştırmalı çalışma (küçük); C başlığında kanıt ince olduğu için dikkatle yazılmalı |

## F10. Eğitimsiz Counterfactual Action Guidance

| Alan | İçerik |
|---|---|
| Sorun ve kanıt | π0.5'te grounding 30,8→40,5, başarı +3,6 puan; aşırı rehberlik doğruluğu bozuyor ([2602.17659](https://arxiv.org/abs/2602.17659) `[doğrulandı]`). SmolVLA'da test edilmemiş. |
| Var olan çalışmalar | CAG; [2606.23641](https://arxiv.org/abs/2606.23641) (SAM ve SAM+CFG). Fark: SmolVLA ve ilişkisel görev. |
| Yapılacak iş | SmolVLA `sample_actions` için dilsiz dal sarmalayıcı; `--cag-scale`. Paketi değiştirmeden `eval_policy.py` içinde. |
| En küçük deney | ω ∈ {0, 0,5, 1, 2}; aynı-sahne testi 40 bölüm × ω. **Başarı ölçütü:** doğru nesne oranı ≥+10 puan ve başarı düşmüyor. |
| Maliyet | 2–3 gün; 0 USD; çıkarım süresi yaklaşık 2×. |
| Risk | Etki küçük olabilir. LeRobot iç yapılarına dokunur, ama yalnızca çıkarımda. |
| Katkı türü | Karşılaştırmalı çalışma (tekrar + uyarlama) |

## F11. Karşı-olgusal eşli scripted veri

| Alan | İçerik |
|---|---|
| Sorun ve kanıt | CAST: yüksek entropili etiket dil izlemeyi artırıyor; LangGap: aynı sahnede çoklu görev. Bizde sahneden komut çıkarılamadığı için beklenen kazanç küçük `[Çıkarım]`. |
| Var olan çalışmalar | LangGap aynı-sahne scripted veriyi zaten kullanıyor; bu nedenle özgünlük iddiası yok. Fark: bütçe eşit bağımsız/eşli A/B. |
| Yapılacak iş | `generate_scripted_demos.py --pairs K`: aynı `object_poses` ile K komut. |
| En küçük deney | ACT, aynı kare bütçesi: bağımsız ve K=3; H2'de karşılaştırma. **Başarı ölçütü:** ≥10 puan, p<0,05. |
| Maliyet | 1 gün; ≈ 3 USD (temel F5'ten). |
| Risk | Sahne çeşitliliği 3× azalır; görsel genelleme düşebilir. |
| Katkı türü | Karşılaştırmalı çalışma |

## F12. 7→6 boyut hizası

| Alan | İçerik |
|---|---|
| Sorun ve kanıt | Ön eğitim 6B (5 eklem + tutucu); bizde iki parmak ayrı. Ön eğitimin katkısı SmolVLA'da 51,7→78,3 ama aynı robotta. Bizim için etki bilinmiyor. Kanıt zayıf. |
| Var olan çalışmalar | 2606.00253 (11-DOF ince ayar). 5-DOF için doğrudan ölçüm bulamadım. |
| Yapılacak iş | Tek parmak boyutlu türev veri; `eval_policy.py` eylemi 7'ye genişletir. |
| En küçük deney | SmolVLA, 20.000 adım, 7B ve 6B; H1, 90 bölüm. **Başarı ölçütü:** ≥10 puan. |
| Maliyet | 1 gün; ≈ 4,9 USD ek. |
| Risk | Şema değişir, ayrı veri kümesi gerekir; asıl veriye zarar yok. |
| Katkı türü | Mühendislik iyileştirmesi |

## F13. Teleop karışımı ve hareketsiz kare kırpma

| Alan | İçerik |
|---|---|
| Sorun ve kanıt | Karışım için doğrudan çalışma bulunamadı; teleop 2,4× uzun; kare payı bölüm payının yaklaşık iki katı. Simde değeri görünmeyebilir. |
| Var olan çalışmalar | Co-training (sim-gerçek), 2507.06219 hız karıştırıcı. Fark: insan + scripted, aynı alan. |
| Yapılacak iş | Türev veride hareketsiz kare kırpma; `WeightedRandomSampler` benzeri kaynak ağırlığı. |
| En küçük deney | 50 teleop + 2000 scripted ve yalnız scripted; ACT, 150 bölüm. **Başarı ölçütü:** ≥5 puan fark veya yok denecek fark; yoksa teleop kampanyası gerçek kola ertelenir. |
| Maliyet | 2 gün + 50 bölüm toplama (~1–2 saat); ≈ 3 USD. |
| Risk | Karışım kötüleştirebilir; ayrı koşu olduğu için zararsız. |
| Katkı türü | Karşılaştırmalı çalışma |

## F14. Delta eylem temsili (yalnız ACT)

| Alan | İçerik |
|---|---|
| Sorun ve kanıt | [2602.23408](https://arxiv.org/abs/2602.23408): tek donanımda chunk-wise delta en sağlam `[Kaynak]`. Çift kol ve gerçek donanım; F başlığı ince. |
| Var olan çalışmalar | Aynı çalışma, UMI. Düşük DOF ve az veri için bulamadım. |
| Yapılacak iş | Veri yükleyicide chunk başına göreli eylem; `eval_policy.py` geri dönüşümü. |
| En küçük deney | ACT mutlak ve delta, 50.000 adım, 150 bölüm. **Başarı ölçütü:** ≥10 puan. |
| Maliyet | 2–3 gün; ≈ 3 USD. |
| Risk | LeRobot 0.4.4'te hazır olmayabilir; SmolVLA ön eğitimiyle uyumsuz, bu yüzden yalnız ACT. |
| Katkı türü | Karşılaştırmalı çalışma |

---

## Önerilmeyenler veya ertelenenler

| Fikir | Karar | Neden |
|---|---|---|
| Modeli değiştirmek (Evo-1, VLA-Adapter, π0.5) | Şimdi değil | Büyük modeller de dil testlerinde düşüyor; önce ölçüm. |
| LeRobot yükseltmesi | Şimdi değil | Sürüm notlarındaki düzeltmeler bizim yolumuzda küçük etkili (H §5). |
| Daha fazla scripted veri, hemen binlerce | F8'e bağlı | 10× veri garantisi yok; bütçe sınırı. |
| MimicGen ailesi | Hayır | Sınırsız scripted veri zaten var. |
| RTC, ONNX, quantization | Gerçek kola kadar ertele | Sim senkron; ONNX kapalı çevrimi bozabiliyor. |
| LLM ayrıştırıcı, Whisper ince ayarı | Şimdi değil | Kapalı komut kümesi; önce F6 ölçümü. |
| Doğrudan Türkçe eğitim | Hayır | Kullanıcıya görünen fayda yok; maliyet yüksek. Türkçe kanıtı da yok. |
| Başarısızlık algılama, güvenlik katmanı, sim-to-real | Donanımla | Kanıt ince; önce başarılı politika ve donanım gerekir. |
| IK/fizik değişikliği | Hayır | Ölçülmüş sorun yok; F başlığında kaynak zayıf. |

## İlk ay için örnek kredi planı (tek kişi, 25 USD)

| Aşama | İş | USD |
|---|---|---|
| Hafta 1 | F1, F2, F3, F4 (yerel) | 0 |
| Hafta 2 | F8 mikro; F5 C0 + C1 (50.000 adım) | 0,3 + 6,1 |
| Hafta 3 | F5 C3 SmolVLA (20.000 adım); F7 gürültülü | 4,9 + 3,1 |
| Hafta 4 | Sonuca göre C4 veya C2 | ≤ 4,9 |
| Yedek | Kesinti, tekrar | ≈ 5,7 |
| **Toplam** | | **≈ 19,3 + yedek** |
