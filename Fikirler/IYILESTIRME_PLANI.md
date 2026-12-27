# MahutKol İyileştirme Planı

Tarih: 2026-11-13. Dayanak: kod incelemesi (bu oturum) ve `Fikirler/Arastirma/Firsatlar.md` (F1–F14).
Bu belge plandır; içindeki hiçbir başarı beklentisi henüz ölçülmedi.

## 1. Alınan kararlar

| Konu | Karar |
|---|---|
| Nihai hedef | Önce çalışan güçlü demo, ardından aynı altyapıyla özgün katkı |
| Gerçek kol | Simülasyon önce; kamera, eylem ve randomization kararları gerçek kola göre verilir |
| Dil | ACT (yapısal hedef) ve SmolVLA (dil) yan yana kıyaslanır |
| Bütçe | 4 kişi (~100 USD/ay), ama ekip kredisi ancak ilk kapı geçilince açılır |
| Yön çerçevesi | FRONT/BACK olduğu gibi kalır (FRONT = referansın robota bakan tarafı) |
| Held-out | Kademeli merdiven: H1 (mevcut 30) + H2 (görülmemiş çift) + H3 (görülmemiş manipüle nesne) |
| İlk kapı | Ezber testi + tek kişilik küçük genelleme koşusu |
| Veri | Scripted ağırlıklı; teleop gerçek kol öncesi küçük karışım |
| Ses | Hat olduğu gibi kalır; ayrıntılı ses karşılaştırması ayrı, sonraki proje |
| Temizlik | İlk kapıdan sonra 2–3 günlük ayrı aşama |
| Süre | 2 ay: tamamen düzgün çalışan simülasyon. Sonraki 3–4 ay: fiziksel kol |

## 2. Yol haritası (simülasyon, 8 hafta)

| Faz | Hafta | İş | Kredi | Çıkış kapısı |
|---|---|---|---|---|
| 0 | 1 | Değerlendirme teşhisi | 0 | K1a: ezber sahnelerinde ≥ 7/10 |
| 1 | 1–2 | Veri v1 (şema ve üretim düzeltmeleri) | 0 | Doğrulama raporu temiz, kapsama dolu |
| 2 | 2–3 | Küçük genelleme koşusu (tek kişi) | ≤ 3 USD | K1b: yeni sahnede ≥ %30 |
| 3 | 3–6 | Kıyaslı eğitim (4 kişi) | ≤ 60 USD | En iyi politika eğitim komutlarında ≥ %80 |
| 4 | 6–7 | Temizlik + basit uçtan uca demo | 0 | Testler geçer, belgeler güncel |
| 5 | 7–8 | Gerçek kola hazırlık (sim tarafı) + yedek süre | ≤ 15 USD | Randomize ortamda başarı düşüşü ölçüldü |

%30 ve %80 eşikleri benim önerimdir; istersen değiştir.

## 3. Fazlar

### Faz 0 – Değerlendirme teşhisi (kredi 0)

Amaç: mevcut 0/5 sonucunun hat hatası mı, kısa eğitim mi, yürütme ayarı mı olduğunu ayırmak.

- `scripts/eval_policy.py`:
  - `--n-action-steps` ve ACT için `--temporal-ensemble-coeff` (yüklemeden önce `cfg` üzerinde; yeniden eğitim gerekmez).
  - `--replay-sidecar <kök> --episodes 0-9`: `mahut_episodes.jsonl`'daki seed + komutla eğitim sahnesini birebir kurar.
  - Faz metrikleri: doğru nesneye yaklaştı, kavradı, kaldırdı, doğru bölgeye taşıdı, bıraktı. Hata sınıflandırması `generate_scripted_demos.classify_failure` ile aynı mantık. **Yapıldı (2026-12-27):** `mahut-eval`, `envs/episode_progress.py`.
  - Başarısız bölümlerin `front` videosunu kaydetme (`--save-video failures`). **Yapıldı (2026-12-27).**
  - Wilson güven aralığı.
- `scripts/open_loop_check.py`: `--horizon 50`.
- Deney: `act_ezber_01` ve `smolvla_ezber_01`, eğitimdeki 10 bölüm, `n_action_steps` ∈ {5, 10, 25, 50}; ACT'te ayrıca temporal ensembling.
- Kontrol: `--policy scripted` tüm faz metriklerinde ~%100 vermeli.

**K1a:** en iyi ayarda ≥ 7/10. 3–6/10 ise ezber koşusu uzatılır (ACT 10.000 adım ≈ 0,65 USD). < 3/10 ise yeni veri/model değil hat hatası aranır: eylem–gözlem hizası, parmak ölçeği, normalizasyon istatistikleri, kamera eşlemesi.

### Faz 1 – Veri v1 (büyük üretimden önce, kredi 0)

Sonradan değiştirmesi pahalı olanlar önce:

1. **Held-out merdiveni:** `configs/commands/heldout_ladder_v1.json` (mevcut dosyaya dokunmadan). Etkilenen: `commands/queue.py`, `generate_scripted_demos.py`, `validate_dataset.py`, `eval_policy.py`.
2. **Bölüm sonu:** kayıt başarı anında kesiliyor; geri çekilme ve bekleme veriye girmiyor. Başarıdan sonra plan bitene kadar (ya da sabit N adım) kayda devam edilir; başarı adımı sidecar'a yazılır. **Yapıldı (2026-12-27):** bölüm kıskaç uzaklaşıp 1 s bekleyince biter.
3. **Scripted çeşitlilik:** eğim sırası sabit (250 bölümün 230'u 50°) yerine çözülebilenler arasından rastgele; hız ve ön-kavrama ofsetinde küçük rastgelelik; bir kısmında kasıtlı sapma + düzeltme (F7). **Eğim ve tempo yapıldı (2026-12-27);** ön-kavrama ofseti ve kasıtlı sapma yapılmadı.
4. **Erişilemeyen sahneler:** yerleşim örneklemesinde IK ön kontrolü ya da çalışma alanının daraltılması; böylece veri ve değerlendirme aynı sahne dağılımını görür.
5. **Eylem boyutu (açık karar, bkz. §5):** iki parmak → tek kıskaç değeri (6 boyut).
6. **Tohum ayrımı:** kayıt ve değerlendirme tohum aralıkları çakışmayacak şekilde sabitlenir. **Yapıldı (2026-12-27):** `EVAL_SEED_BASE`.

Sonra üretim: yeni kök `~/vla_data/mahut_v1` (eski veriye dokunulmaz), 800–1000 scripted bölüm (~2 saat), `validate_dataset.py` + ACT türevi.

### Faz 2 – Küçük genelleme koşusu (tek kişi, ≤ 3 USD)

- ACT one-hot, `mahut_v1`, ~20.000 adım (≈ 1,25 USD). `configs/training/act_v1.yaml` (duman config'leri ayrı kalır).
- Aynı veriyle ACT + sayısal hedef (hedef xy(z) `observation.environment_state`'e eklenir, ≈ 1,25 USD): hata dil/komut bağlamada mı yürütmede mi ayrılır.
- Eğitim: görüntü artırma açık (`dataset.image_transforms`), son %5 bölüm doğrulamaya ayrılır.
- Değerlendirme: 45 eğitim komutu bölümü, yeni sahneler, Faz 0'ın en iyi yürütme ufku.

**K1b:** yeni sahnede ≥ %30. Geçerse ekip kredisi açılır. Geçmezse faz metriklerine göre: kavrama zayıfsa veri/çeşitlilik (Faz 1.3), yanlış nesne/yön ise hedef temsili, hiçbiri değilse eğitim süresi.

### Faz 3 – Kıyaslı eğitim (4 kişi, ≤ 60 USD)

- Veri: `mahut_v1` 2000+ bölüme büyütülür; `sabit_v2.tar` ile dağıtılır.
- Hatlar (`cloud/devir.py` ile kişiler arası devir):

| Hat | Politika | Komut girdisi | Tahmini adım / maliyet |
|---|---|---|---|
| A | ACT | 17 boyutlu one-hot | 50.000 / ≈ 3 USD |
| B | ACT | one-hot + sayısal hedef | 50.000 / ≈ 3 USD |
| C | SmolVLA | İngilizce talimat | 20.000–40.000 / ≈ 5–10 USD |

- Önce veri ölçekleme eğrisi (250 / 1000 / 2000 bölüm, hat A) ile ne kadar verinin yettiği görülür (F8).
- Rapor: eğitim komutları, H1/H2/H3, dil duyarlılığı, faz metrikleri, güven aralıkları; aynı tohumlarla.
- SmolVLA devir hattı henüz gerçek koşuyla doğrulanmadı; ilk tur kısa tutulur.

**Kapı:** en iyi politika eğitim komutlarında ≥ %80. Bu "çalışan demo"dur; H1–H3 sonuçları özgün katkı tarafının verisidir.

### Faz 4 – Temizlik ve uçtan uca demo (2–3 gün + 1 gün)

- Teleop kodunun tek yerde toplanması (`Teleoperasyonlar/`, `teleop/`, `utils/teleop_ps4.py`).
- Kullanılmayan `configs/robot/mahut_kol.yaml`, `configs/task/pick_place.yaml`: ya koda bağlanır ya kaldırılır.
- `README.md`, `PROJE_REHBERI.md` §5–6, `docs/` güncellemesi; `YAPILANLAR.md` kaydı.
- `requirements.txt` iki ortamı (sim, lerobot venv) doğru yansıtır; sabit sürüm listesi tek yerde.
- Basit CI (ruff + sim gerektirmeyen testler), graphify yenileme.
- `scripts/run_demo.py`: Türkçe metin/ses → mevcut ses hattı → politika → simülasyon. Ses hattında değişiklik yok.

### Faz 5 – Gerçek kola hazırlık, sim tarafı (≤ 15 USD)

- Gerçek kamera konum/FOV değerleri `CAMERA_*` sabitlerine; bilek kamerası montajı kesinleşir.
- Domain randomization: ışık, kamera pozu (± birkaç cm/derece), nesne rengi tonu ve boyutu, sürtünme.
- Servo gerçekçiliği: komut gecikmesi, küçük eklem gürültüsü, Feetech pozisyon çözünürlüğü.
- Randomize veriyle en iyi hattın yeniden eğitimi ve sağlamlık ölçümü (nominal vs randomize başarı).
- Kalan süre yedek.

## 4. Sonrası (ay 3–6, ana hatlar)

- ESP32-S3 sürücüsü ve LeRobot robot arayüzü; eklem kalibrasyonu (sim qpos ↔ servo adımı).
- Güvenlik: eklem/hız sınırları, masa koruması, acil durdurma.
- Gerçek kolda küçük teleop veri kümesi; sim + gerçek birlikte eğitim.
- Gerçekte değerlendirme protokolü (aynı komut kümeleri, daha az deneme).
- Ayrı proje: Türkçe ses sistemi karşılaştırması (komut düzeyi doğruluk, yanlış kabul, güven eşiği).

## 5. Açık kararlar

1. **Eylem 7 → 6 boyut:** gerçek kıskaç tek servo ve `smolvla_base` 6 boyutlu. Önerim Faz 1'de 6 boyuta geçmek; bedeli yazıcı, teleop kaynakları, değerlendirme ve testlerde değişiklik. Veri v1 üretilmeden karar verilmeli.
2. **K1b ve Faz 3 eşikleri** (%30, %80) uygun mu?
3. **Faz 3'te kişi–hat eşleşmesi** ve kredi paylaşımı.

## 6. Riskler

- En yakın yayın (arXiv 2602.24143) benzer kurulumda SmolVLA ile çok düşük genelleme bildiriyor; bu yüzden hat B (sayısal hedef) demo için güvence, hat C araştırma sorusudur.
- Held-out merdiveni eğitim kapsamını ~%30 azaltır; gerekirse H3 eğitime geri açılır (veri eklemeli).
- 6 boyuta geçiş mevcut 253 bölümü ve checkpoint'leri geçersiz kılar (hepsi duman düzeyinde, kayıp küçük).
