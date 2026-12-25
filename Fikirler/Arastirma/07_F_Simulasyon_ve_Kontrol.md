# F. Simülasyon ve kontrol

> 1–4. başlıklar araştırma aşamasının, 5. başlık ("MahutKol için anlamı") fikir yürütme aşamasının ürünüdür.
> Etiketler: `[Kaynak]` · `[Sonraki çalışma]` · `[Çıkarım]`. Erişim: **TM** tam metin, **Ö** özet.

## 1. Temel kaynaklar

**ManiSkill3** — Tao ve ark., RSS 2025, [arXiv:2410.00425](https://arxiv.org/abs/2410.00425) (TM). GPU paralel sim + render; 30.000+ FPS'e kadar; RGB tabanlı sıfır atış sim2real gösterimi (statik kameralar, yeşil perde). `[Kaynak]`
- Yazarların kendi sınırları (§V): sim2real "çözülmüş değil"; ödül mühendisliği gerekli; gösterim statik kamerayla sınırlı, **monte kamera için** yeni görüş render'ı gelecek iş; yeşil perdeyi kaldırma gelecek iş; tüm ortamlar GPU paralel değil. `[Kaynak]`

**SAPIEN** — Xiang ve ark., CVPR 2020, [arXiv:2003.08515](https://arxiv.org/abs/2003.08515) (Ö). Parça tabanlı etkileşimli simülasyon ortamı. `[Kaynak]`

**Demystifying Action Space Design** — Feng ve ark., 2026, [arXiv:2602.23408](https://arxiv.org/abs/2602.23408) (TM). 13.000+ gerçek deneme, 500+ model. Bulgular: `[Kaynak]`
- Delta temsiller iyi uygulandığında mutlaktan tutarlı üstün.
- Chunk ufku eylem soyutlamasına bağlı ayarlanmalı.
- Tek donanımda yeterli veriyle "eklem uzayı + chunk-wise delta" en sağlam.
- Çapraz embodiment/transfer için görev uzayı (EE) üstün.
- Sınır: çift kol platformu; birinci adım olduklarını yazıyor.

**Joint vs EE** (ek kaynaklar): Redundancy-aware action spaces ([arXiv:2406.04144](https://arxiv.org/abs/2406.04144)); empedans kontrol transferi ([arXiv:1906.08880](https://arxiv.org/abs/1906.08880)); her ikisi arama özeti. `[Kaynak, Ö]`

**SO-101 VLA kıyası** ([arXiv:2606.08881](https://arxiv.org/abs/2606.08881), TM). Düşük maliyetli kolda yürütme kararsızlığı baskın hata kaynağı; aktüasyon hatası, kararsız kavrama, sürüklenme (ayrıntı G). `[Kaynak]`

**Squint** — ([arXiv:2602.21203](https://arxiv.org/abs/2602.21203), arama özeti). SO-101, ManiSkill3'te sekiz görev, ağır domain randomization, gerçeğe aktarım. `[Kaynak, Ö]`

**ManiSkill Sim2Real belgeleri** ([docs](https://maniskill.readthedocs.io/en/latest/user_guide/tutorials/sim2real/index.html)): SO-100 için görsel RL küp alma eğitimi; Koch için kamera, ışık, robot pozu, küp boyutu/renk/sürtünme randomizasyonu; yeşil perde. `[Kaynak]`

**DLS ve 5-DOF kısıtlar:**
- Natale ve ark. (DLS karşılaştırması, 2017, [kayıt](https://iris.unicampania.it/handle/11591/385541); otomatik erişimde 403, **doğrulanamadı**, yalnızca arama özeti): sönüm tekillikten uzakta devreye girerse büyük izleme hatası; hiçbir algoritma 7-DOF'ta hız sınırlarıyla tatmin edici değil.
- York PhD tezi 2025 ([PDF](https://etheses.whiterose.ac.uk/id/eprint/39164/7/revised_Yang_thesis.pdf)): dinamik ağırlıklı DLS + QP; arama özeti. `[Kaynak, Ö]`
- Shimizu (5-DOF, *Robotica*, [PDF](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/AEE2D3A794A953859C807EF690366826/S0263574714000538a.pdf/analytical_inverse_kinematics_for_5dof_humanoid_manipulator_under_arbitrarily_specified_unconstrained_orientation_of_endeffector.pdf)): yüzey normali etrafında dönüşü serbest bırakma; genel 5-DOF için standart çözüm geçersiz. (Yalnızca arama özeti) `[Kaynak, Ö]`
- [mink](https://github.com/kevinzakka/mink), [pink](https://github.com/stephane-caron/pink): QP tabanlı diferansiyel IK; DLS ile MahutKol benzeri kolda karşılaştırma **bulamadım**. `[Çıkarım]`

## 2. Eksikler ve kötü olduğu yerler

- **Temas ve kavrama doğruluğu:** PhysX'e özgü, kavrama sürtünme doğruluğunu MuJoCo/Drake ile karşılaştıran güncel yayın **bulamadım**. Sim doğruluğu tahminlerinden çok motor tepkisi önemli olabilir iddiası bir blogda, doğrulanamadı. `[Çıkarım]` ManiSkill issue'ları: [#1328](https://github.com/mani-skill/ManiSkill/issues/1328) gerçekçi olmayan mesh iç içe geçmesi (Panda gripper–tabak); [#477](https://github.com/mani-skill/ManiSkill/issues/477) özel robotta kontrolcü ayarı; [#1081](https://github.com/mani-skill/ManiSkill/issues/1081) qpos eklem limitini aşabiliyor; [#770](https://github.com/mani-skill/ManiSkill/issues/770) nesne kaldırılamaması; [#1070](https://github.com/mani-skill/ManiSkill/issues/1070) temas kuvveti API'si bellek. `[Sonraki çalışma, hakemsiz; yalnız başlıklar]`
- **Render gerçekliği:** Yeşil perde, statik kamera sınırı. `[Kaynak]`
- **Mutlak eklem eylemi:** Delta temsillere göre tek donanımda dezavantaj (2602.23408) `[Kaynak]`; fakat bu sonuç çift kol, gerçek robot, sınırlı. `[Çıkarım]`
- **5-DOF:** İstenen eğim her zaman çözülmeyebilir; yörünge planlama ile birleşim (yerelde erişilemez plan oranları proje günlüğünde). Literatürde 5-DOF + düşey eğik kavrama + öğrenilmiş politikayı inceleyen çalışma **bulamadım**. `[Çıkarım]`
- **Düşük maliyetli donanım:** Backlash, kalibrasyon, servo gecikmesi; SO-101 için NVIDIA kalibrasyon notu (belge), HF forum (hakemsiz); STS3215 sistem tanımlama için sağlam yayın **bulamadım**. `[Çıkarım]`

## 3. Çözüm girişimleri

| Sorun | Çalışma | Sonuç | Açık |
|---|---|---|---|
| Görsel sim2real | ManiSkill DR, yeşil perde, Squint | SO-100/101'de küp alma sıfır atış örneği | Monte kamera, dil koşullu VLA ile değil |
| Eylem temsili | Action space study | Delta ve chunk ayarı | Düşük DOF ve az veriyle doğrulama yok |
| IK | QP tabanlı mink/pink; ağırlıklı DLS | Limit/görev önceliği | Bu kol için ölçüm yok |
| Temas | PhysX parametreleri, CoACD | Görev bağlı | Standart kıyas yok |

## 4. GitHub taraması

| Repo | Ne yapıyor | Canlılık | Sonuç/kanıt | Bilinen sorunlar | Tekrar üretim |
|---|---|---|---|---|---|
| [mani-skill/ManiSkill](https://github.com/mani-skill/ManiSkill) (haosulab'dan taşındı) | Simülatör | Son commit 2026-08-02; 3.501 yıldız, 167 açık | Makale, baselines, leaderboards | Bkz. §2 (mesh, kontrol, temas belleği) | Geniş kullanım |
| [StoneT2000/lerobot-sim2real](https://github.com/StoneT2000/lerobot-sim2real) | ManiSkill → SO-100 RGB RL sim2real | Son commit 2026-06-15 | Video + öğretici; README'de sonuç tablosu yok. Üçüncü taraf blog %91,6 iddiası doğrulanamadı | README: "sistem tanımlama araçları... iyileştirilebilir", eski lerobot commit'ine sabit; yazar Squint'i öneriyor | Eğitim dokümanı var; bağımsız sonuç bulamadım |
| [kevinzakka/mink](https://github.com/kevinzakka/mink) / [stephane-caron/pink](https://github.com/stephane-caron/pink) | QP diferansiyel IK | 2026-11-02 / 2026-09-13 | Kütüphane; görev başarısı değil | README/issue incelemesi API sınırı nedeniyle yapılmadı | — |
| [haosulab/SAPIEN](https://github.com/haosulab/SAPIEN) | Renderer/fizik | Son commit 2026-10-08 | ManiSkill tabanı | Detay incelenmedi | — |

**Sınırlı kalan:** PhysX temas doğruluğu ve SO-100 donanım modellemesi yüzeysel; yüksek kaliteli kaynak bulunamadı. mink/pink/SAPIEN issue'ları GitHub API sınırı nedeniyle okunmadı.

## 5. MahutKol için anlamı

> İkinci aşama. **Bu başlıkta kanıt ince.** PhysX temas doğruluğu, 5-DOF düşük bütçeli kol ve DLS/QP kıyasları için kaynak bulunamadı. Aşağıdaki öneriler bu yüzden tedbirli ve çoğunlukla "ölçmeden değiştirme" biçimindedir.

**IK ve fizik değişikliği önerilmiyor.** Scripted başarı %92,9; 19 başarısızlığın 14'ü IK erişilemez, bu bölümler zaten kaydedilmiyor. mink veya pink'e geçişi destekleyen bir ölçüm yok. `[Çıkarım]`

**Veride seçim yanlılığı olabilir.** IK erişilemez sahneler atıldığından eğitim dağılımı ile `eval_policy.py`'nin sahne dağılımı ayrışabilir: değerlendirme, scripted planın çözemediği sahneleri de üretir ve politika bunlarda eğitilmemiştir. Doğrulama: değerlendirme sahnelerinde scripted planın `plan_error` oranı raporlansın (F2 içinde, sıfır maliyet).

**Mutlak eylem ile delta.** 2602.23408'in delta üstünlüğü 13.000+ gerçek deneme ile ama çift kol ve gerçek donanım üzerinde; düşük DOF ve az veri için yönü bilinmiyor. SmolVLA ön eğitimi mutlak eklem üzerinde olduğu için delta'ya geçmek ön eğitimin değerini azaltabilir. Yalnızca ACT üzerinde, başka sorunlar çözüldükten sonra denenmeli (→ F14).

**5-DOF yapısının öğrenme tarafına etkisi.** Bilek yaw serbestliği yok; kavrama açısı tabana göre radyal konumla bağlı. Ortam spawn yaw'ını buna göre hizalıyor (±15°). Bu, görevi kolaylaştıran bir tasarım kararı ve gerçek donanımda aynı dağılım sağlanmayacak. Tezde sınırlama olarak yazılmalı. `[Çıkarım]`

**Sim-to-real şimdilik yalnızca notlarla sınırlı.** ManiSkill yazarlarının kendi notuna göre monte (bilek) kamera için görsel aktarım gelecek iş `[Kaynak]`, bizim politika ise bilek kamerasına bağımlı. Gerçek kola geçişte en riskli halka bu olacak. Donanım gelince ilk bakılacak konu; bugün iş üretmez. `[Çıkarım]`

**Kamera geometrisi.** Görev tanımı geçici kamera değerleri içeriyor. F5'in sayısal hedef kanalı gerçek kolda masa düzlemi kalibrasyonu gerektirir.
