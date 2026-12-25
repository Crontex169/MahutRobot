# G. Değerlendirme yöntemi

> 1–4. başlıklar araştırma aşamasının, 5. başlık ("MahutKol için anlamı") fikir yürütme aşamasının ürünüdür.
> Etiketler: `[Kaynak]` · `[Sonraki çalışma]` · `[Çıkarım]`. Erişim: **TM** tam metin, **Ö** özet.

## 1. Temel kaynaklar

### 1.1 Kıyaslar

| Kıyas | Kaynak | Ne ölçüyor | Tipik protokol | Sınır |
|---|---|---|---|---|
| LIBERO | [arXiv:2306.03310](https://arxiv.org/abs/2306.03310) (Ö) | 130 görev, ömür boyu | SmolVLA: görev başına 10 deneme; VLA kağıtlarında 50 rollout yaygın (arama özeti) | Sahne başına bir görev eğilimi (LangGap, CF) |
| CALVIN | [arXiv:2112.03227](https://arxiv.org/abs/2112.03227) (Ö) | Uzun ufuk dil koşullu | Zincirlenmiş görevler (1–5), ~1000 rollout (arama özeti) | Az sahne |
| RLBench | [arXiv:1909.12271](https://arxiv.org/abs/1909.12271) (Ö) | 100 görev, 6DOF | Görev + varyasyon | CoppeliaSim bakım |
| ARNOLD | [arXiv:2304.04321](https://arxiv.org/abs/2304.04321) (Ö) | 8 görev, sürekli durum, şablonlu dil | 10k demo (arama özeti) | Az görev |
| VLABench | [arXiv:2412.18194](https://arxiv.org/abs/2412.18194) (TM kısmen) | 100 kategori; dil, uzamsal, fizik | Rubrik | Ağır |
| LIBERO-CF, LangGap, LIBERO-Para, LIBERO-PRO | bkz. B | Dil izlemeyi zorlayan testler | Aynı sahne, farklı talimat | LIBERO'ya bağlı; PRO'da hata iddiaları |

### 1.2 Karşı-olgusal ve ayrık metrikler

- **Grounding rate** (2602.17659): talimattaki hedefe temas. `[Kaynak]`
- **Success / Grasp-any / Reach** (2602.24143): Beceri ve talimat izlemeyi ayıran üç metrik. `[Kaynak]`
- **Görev merdiveni ve held-out eşleşmeler** aynı çalışma. `[Kaynak]`
- **PRIDE** (2603.28301): Yeniden ifade zorluğuna göre ağırlıklı başarı. `[Kaynak]`
- **Aynı sahne, farklı talimat** LangGap ilkesi: dili tek ayırıcı kılar; rastgele dil 1/K sınırı. `[Kaynak]`
- **Eklem grubu başına hata** (2606.00253): toplam MSE yanıltır. `[Kaynak]`

### 1.3 İstatistik

**Vincent ve ark., 2024**, [arXiv:2405.05439](https://arxiv.org/abs/2405.05439) (TM). 20–40 deneme tipik olduğunu; ikili başarı için Clopper-Pearson'dan sıkı bağlar ve minimum rollout planı; kod [TRI-ML/binomial_cis](https://github.com/TRI-ML/binomial_cis). `[Kaynak]`

**SureSim** — Badithela ve ark., 2025, [arXiv:2510.04354](https://arxiv.org/abs/2510.04354) (Ö). Tahmin destekli çıkarımla sim + az gerçek dünya denemesi. `[Kaynak]`

**rliable / Statistical Precipice** — Agarwal ve ark., NeurIPS 2021, [arXiv:2108.13264](https://arxiv.org/abs/2108.13264) (Ö). Az koşu için IQM, bootstrap; RL için yazılmış. `[Kaynak]`

Eşleştirilmiş test: [lerobot#4614](https://github.com/huggingface/lerobot/issues/4614) aynı seed ile McNemar kullanır. `[Sonraki çalışma, hakemsiz]` 2606.00253 Mann-Whitney kullanır. `[Kaynak]`

Kaç deneme gerekli? Wilson örneği (practitioner rehberi, [claru.ai](https://claru.ai/guides/how-to-evaluate-policy-performance); arama özeti): 40/50 → %80, Wilson %95 GA yaklaşık 67–89. `[Sonraki çalışma, hakemsiz]` Bu, 5 deneme ile yapılan bir ölçümün belirsizlik aralığının çok geniş olacağını gösterir: 0/5 için Wilson %95 üst sınırı yaklaşık %43'tür (formülden hesap: n=5, p̂=0, z=1,96 → z²/(n+z²) = 3,84/8,84 ≈ 0,434). `[Çıkarım, standart formül]`

### 1.4 Başarısızlık sınıflandırması

**SO-101 VLA kıyası** — Yu, Qiu, 2026, [arXiv:2606.08881](https://arxiv.org/abs/2606.08881) (TM). Görev başına 100 teleop demo, model-görev başına 20 deneme; π0.5, SmolVLA, Wall-X, ACT. Ortalama başarı (%): ACT 33,75, SmolVLA 32,5, Wall-X 51,25, π0.5 56,25; Color Sorting (dil ve renk seçimi gerektiren görev) tüm modellerde 0–10, Pen Transfer 70–95. Hata taksonomisi; semantik vs yürütme ayrıştırması; yürütme kararsızlığı baskın; toparlanma oranı metriği. `[Kaynak]`

**Metamorphic Testing of VLAs** — Valle ve ark., 2026, [arXiv:2602.22579](https://arxiv.org/abs/2602.22579) (Ö + arama). Metamorfik kurallarla test; 7.899 hata tespiti; insan taksonomisi. `[Kaynak]`

**Unsupervised Failure Taxonomies** — Gupta ve ark., 2025, [arXiv:2506.06570](https://arxiv.org/abs/2506.06570) (Ö). VLM ile açıklama + kümeleme. `[Kaynak]`

**Benchmarking VLAs (ALOHA)** — Zhang, Qi, Zheng, 2025, [arXiv:2511.11298](https://arxiv.org/abs/2511.11298) (Ö + TM kısım). ID, uzamsal OOD, örnek+uzamsal OOD; zaman-başarı. `[Kaynak]`

**ARMOR** — Qi ve ark., ICLR 2026, [arXiv:2602.12405](https://arxiv.org/abs/2602.12405) (Ö). Tespit ve açık uçlu gerekçe. `[Kaynak]`

## 2. Eksikler ve kötü olduğu yerler

- 10 deneme/görev yaygın; tek toplam başarı ve seed farkları küçük. Eklenti ayarları da puan değiştiriyor (n_action_steps ~20 puan; mujoco sürümü). `[Sonraki çalışma, hakemsiz]`
- Benchmark sahnesi başına tek görev dil anlamayı gizliyor (2603.00592, 2602.17659). `[Sonraki çalışma]`
- Karşı-olgusal benchmark'ın kendisi hatalı olabilir: LIBERO-PRO issue'ları. `[Sonraki çalışma, hakemsiz]`
- Toplam MSE ve açık çevrim metrikleri kapalı çevrimi öngörmeyebilir (2606.00253, #2259). `[Sonraki çalışma]`
- Çeviri kalitesinin ayrı ölçümü: 2606.11906 geri çeviri tutarlılığı tablosu (Tablo 7) veriyor. `[Kaynak]`
- Dil duyarlılığı için birleşik bir "aynı sahne, farklı talimat" metrik standardı **bulamadım**; yayınlar kendi tanımını kullanıyor. `[Çıkarım]`

## 3. Çözüm girişimleri

| Sorun | Çalışma | Sonuç | Açık |
|---|---|---|---|
| Dil izleme ayrımı | Grounding, Reach, Grasp-any | Ayrıştırma | Tanımlar görev bağlı |
| Az deneme belirsizliği | Vincent 2024, Wilson, McNemar | Sıkı bağlar | Çoklu karşılaştırma kuralları az |
| Zorluk ağırlığı | PRIDE | Yeniden ifade ölçümü | Sadece paraphrase |
| Başarısızlık sınıfı | SO-101, taksonomi kümelemesi | Semantik/yürütme ayrımı | Elle etiket gerekir |
| Sim + gerçek ölçüm | SureSim | Dar aralıklar | Gerçek gerekir |

## 4. GitHub taraması

| Repo | Ne yapıyor | Durum |
|---|---|---|
| [cau-hai-lab/LIBERO-Para](https://github.com/cau-hai-lab/LIBERO-Para) | Bkz. B; aktif | Kod ve CALVIN notu |
| [Zxy-MLlab/LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) | Bkz. B; doğrulama sorunları açık | Tekrar sorunlu |
| [TRI-ML/binomial_cis](https://github.com/TRI-ML/binomial_cis) | İkili başarı için sınırlar; (Vincent 2024 kodu) | README ötesi incelenmedi (API limiti) |
| [huggingface/lerobot lider tablosu](https://huggingface.co/spaces/HuggingFaceVLA/libero-vla-leaderboard) | LIBERO sonuç toplama | Issue'larda tekrar tartışması |

**Sınırlı kalan:** ARNOLD, RLBench, CALVIN yalnızca özet + ikincil protokol bilgisi.

## 5. MahutKol için anlamı

> İkinci aşama. Görev tanımındaki sorunun cevabı: `eval_policy.py` yapı olarak birçok yayından iyi, ama sonucu okumak için gereken ayrıntı eksik.

**Bizde iyi olan:** aynı-sahne testi (`object_poses`), held-out ayrımı, deterministik tohumlar, eğitim komutlarından dengeli örneklem, `policy_stats`.

**Eksikler (hepsi `scripts/eval_policy.py`, kredi gerektirmez; → F2):**

| Eksik | Dayanak | Eklenecek |
|---|---|---|
| Güven aralığı yok; `rate()` yalnızca oran yazıyor | Vincent 2024 | Wilson veya Clopper-Pearson, özet JSON'a |
| Eşli test yok | #4614'te McNemar | Aynı tohumlu koşular arası McNemar; çoklu kıyasta Holm |
| Faz kırılımı yok | 2602.24143 Reach / Grasp-any | Doğru nesneye yaklaştı, herhangi birini tuttu, doğruyu tuttu, kaldırdı, doğru bölgeye taşıdı, bıraktı |
| Yuva başına karışıklık yok | Hazır tanım bulamadım (kendi tasarım) | Sonda gerçekleşen (nesne, referans, yön) üçlüsü; yön, renk ve şekil karışıklık matrisleri |
| Semantik ile yürütme ayrılmıyor | 2606.08881 | "Doğru hedefe gitti ama koyamadı" ile "yanlış hedefe gitti" ayrımı |
| Açık çevrim 10 adım, eklem ortalaması | 2606.00253 | `--horizon 50`, faz ve eklem grubuna göre |

**Kaç deneme?** %50 civarı başarıda Wilson %95 yarı genişliği: n=30 → ±16,8; n=90 → ±10,1; n=150 → ±7,9; n=300 → ±5,6 puan (hesap). Varsayılan 30 held-out bölümü kaba karar verir; yön başına 6 bölüm yorumlanamaz (3/6 için %19–81). Öneri: held-out × 3 tohum = 90 bölüm, kritik karşılaştırmalar 150. Eşli McNemar daha az denemeyle fark yakalar.

**Maliyet engel değil.** Değerlendirme yerelde. 10 adımda bir çıkarımla bölüm başına üst sınır kabaca 30 sn (60 çıkarım × 370 ms + simülasyon), 300 bölüm ≲ 2,5 saat. Bu benim hesabım, ölçülmedi. Modal'da SAPIEN denenmedi; gereği de yok.

**LIBERO-PRO dersi bizde de geçerli.** Karşı-olgusal testin kendisi hatalı olabilir. Basit doğrulama: iki komutla aynı gözlemde politika çıktısının farklılaştığını gösteren bir birim test (F2 içinde).

**Tek başına başarı oranı tez savunmasına yetmez.** Sonuç tablosu en az şu üçlüyü içermeli: eğitim komutu, held-out kademeleri, aynı-sahne dil duyarlılığı; hepsi güven aralığıyla.
