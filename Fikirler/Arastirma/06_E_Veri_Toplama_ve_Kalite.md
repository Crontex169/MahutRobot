# E. Veri toplama ve veri kalitesi

> 1–4. başlıklar araştırma aşamasının, 5. başlık ("MahutKol için anlamı") fikir yürütme aşamasının ürünüdür.
> Etiketler: `[Kaynak]` · `[Sonraki çalışma]` · `[Çıkarım]`. Erişim: **TM** tam metin, **Ö** özet.

## 1. Temel kaynaklar

### 1.1 Teleoperasyon

**RoboTurk** — Mandlekar ve ark., CoRL 2018, [arXiv:1811.02790](https://arxiv.org/abs/1811.02790) (Ö). iPhone ile 6-DOF tele-kontrol, kitle kaynaklı. `[Kaynak]`

**COBALT** — Agarwal ve ark., 2026, [arXiv:2605.19138](https://arxiv.org/abs/2605.19138) (TM başlıkları). Bulut tabanlı akıllı telefon teleop; 12 katılımcılı karşılaştırma (telefon, VR başlık, 3B fare, klavye). Telefonun klavye ve 3B fareden düşük jitter/süre; VR'a yakın sonuç verdiği bildiriliyor (detaylar arama özetinden). Jitter ve sunucu döngü jitter'ı tanımlı metrikler. `[Kaynak]`

**Episode-level quality** — Narayanan ve ark., 2026, [arXiv:2605.26349](https://arxiv.org/abs/2605.26349) (TM başlıkları). Görevi başaran ama verimsiz hareket, tekrar eden düzeltme, eklem limiti yakınında çalışma içeren bölümler için bölüm düzeyli kalite değerlendirmesi ve operatöre geri bildirim. `[Kaynak]`

**UMI** — Chi ve ark., RSS 2024, [arXiv:2402.10329](https://arxiv.org/abs/2402.10329) (Ö). Elde taşınan tutucu; gecikme eşleme ve göreli yörünge eylem temsili. `[Kaynak]`

**GELLO** — Wu ve ark., 2023, [arXiv:2309.13037](https://arxiv.org/abs/2309.13037) (Ö). Kolun kinematik kopyası; düşük maliyetli ve sezgisel teleop. `[Kaynak]`

### 1.2 Veri üretimi

**MimicGen** — Mandlekar ve ark., CoRL 2023, [arXiv:2310.17596](https://arxiv.org/abs/2310.17596) (Ö). ~200 insan demosundan 18 görevde 50k+ demo; üretilen verinin insan demosu eklemeye göre "uygun" olduğu savı. `[Kaynak]`

**SkillMimicGen** — Garrett ve ark., CoRL 2024, [arXiv:2410.18907](https://arxiv.org/abs/2410.18907) (Ö). Beceri segmentasyonu + hareket planlama geçişleri. `[Kaynak]`

**DexMimicGen** — Jiang ve ark., 2024, [arXiv:2410.24185](https://arxiv.org/abs/2410.24185) (Ö). 60 insan demosundan 21k demo; daha büyük veri kümeleri politika başarısını yükseltiyor. `[Kaynak]`

**DemoGen** — Xue ve ark., RSS 2025, [arXiv:2502.16932](https://arxiv.org/abs/2502.16932) (Ö). Tek insan demosundan uzamsal artırma. `[Kaynak]`

**ACT-VLA, AC-VLA, CAST, LangGap**: bkz. B; dil/kompozisyon odaklı veri artırma.

**RESample** — Xue ve ark., 2025, [arXiv:2510.17640](https://arxiv.org/abs/2510.17640) (Ö). Başarılı demoların sağlamadığı düzeltici denetim için keşif örneklemesi. `[Kaynak]`

### 1.3 Karma veri / ortak eğitim

**Sim-and-Real Co-Training** — Maddukuri ve ark., 2025, [arXiv:2503.24361](https://arxiv.org/abs/2503.24361) (Ö). Karma eğitim reçetesi; karışım oranı α. `[Kaynak]`

**Mechanistic Analysis of Co-Training** — Lei ve ark., ICML 2026, [arXiv:2604.13645](https://arxiv.org/abs/2604.13645) (Ö + arama özeti). "Yapısal temsil hizalaması" birincil, "önem yeniden ağırlıklandırma" ikincil. Doğal oran w_n = N/(N+M) alt sınır önerisi; bu kılavuz yeterince doğrulanmamış. `[Kaynak]`

**Empirical Analysis of Sim-and-Real Cotraining** — [site](https://sim-and-real-cotraining.github.io) (arama özeti). 2–7 kat iyileşme, karışım oranına duyarlı. `[Kaynak, Ö]`

İnsan + scripted karışımı için doğrudan çalışma **bulamadım**: "sim-gerçek" kıyasları karışımın alana-özgü olduğunu gösteriyor. `[Çıkarım]` LangGap'te 6 görev → 45 görev karıştırınca hedefli görev başarısı 28→4 düşüyor (dilüsyon örneği). `[Kaynak]`

### 1.4 Ölçek ve çeşitlilik

**Data Scaling Laws** — Lin ve ark., ICLR 2025, [arXiv:2410.18647](https://arxiv.org/abs/2410.18647) (TM). Yeni ortam/nesneye genelleme, eğitim ortam/nesne sayısıyla yaklaşık güç yasası; çeşitliliği artırmak ortam başına demo sayısını artırmaktan çok daha etkili ("diversity is all you need"). Tek görevli, UMI. `[Kaynak]`

**Is Diversity All You Need?** — Shi ve ark., 2025, [arXiv:2507.06219](https://arxiv.org/abs/2507.06219) (Ö). Görev çeşitliliği görev başına demodan önemli; uzman çeşitliliği (hız vb.) karıştırıcı; GO-1-Pro debiasing. `[Kaynak]`

**What Matters in Offline Demos** — Mandlekar ve ark., CoRL 2021, [arXiv:2108.03298](https://arxiv.org/abs/2108.03298) (Ö). Veri kalitesi, karışık kalite, tarih/RNN üzerine klasik karşılaştırma. `[Kaynak]`

**CUPID** — Agia ve ark., 2025, [arXiv:2506.19121](https://arxiv.org/abs/2506.19121) (Ö). Etki fonksiyonuyla demoları sıralama, yararsız demoları eleme. `[Kaynak]`

**Robust Skills** (bkz. B): SmolVLA'da orta/büyük jitter'da 0,5k→1k→5k veri küçük kazanç; tam rastgelede 10k→100k kazanç yok. `[Sonraki çalışma]`

**SmolVLA yazarları** real dünyada görev başına 50 demo. `[Kaynak]` **LoRA 2512.11921**: 20 → 200 bölüm %18 → %76 (tek düğme görevi). `[Kaynak]`

### 1.5 Hız ve bölüm uzunluğu farkı

Doğrudan "karışık hızlı demo veya boşta kare filtresi" çalışması **bulamadım** (sorgular Arama Günlüğü'nde). İlgili:

- **RACE** (ICLR 2026, [mlanthology](https://mlanthology.org/iclr/2026/kim2026iclr-time/)): Politika demo hızını taklit eder; ulaşılan durumları taklit ederek >2x sim hız (arama özeti). `[Kaynak, Ö]`
- **SpeedAug** ([arXiv:2512.00062](https://arxiv.org/abs/2512.00062)), **AutoSpeed** ([arXiv:2607.01051](https://arxiv.org/abs/2607.01051)): hız artırma ve aşamaya göre hızlandırma. (arama özeti) `[Kaynak, Ö]`
- Uzman hız çeşitliliği karıştırıcı (2507.06219). `[Kaynak]`

### 1.6 Görsel artırma / domain randomization

- **A Study on Enhancing the Generalization** — Wang, 2025, [arXiv:2511.09932](https://arxiv.org/abs/2511.09932) (Ö): sahne düzeni faktörlerinde sim-gerçek aktarımı. `[Kaynak]`
- **ReShoot**, RoboEngine, GreenAug (arama özeti, [arXiv:2609.19661](https://arxiv.org/abs/2609.19661)): üretken görsel randomizasyon. `[Kaynak, Ö]`
- Sıradan renk/kırpma artırmasının VLA üzerinde doğrudan kıyası **bulamadım**. `[Çıkarım]`
- LeRobot 0.7.0 sürüm notu: yedi görüntü dönüşümü (`GaussianNoise`, `MotionBlur`, `GaussianPatchBrightness`, `RandomShadow`, `CoarseDropout`, `GammaCorrection`, `PlanckianJitter`) önceden uint8 karelerde etkisiz (no-op) çalışıyordu. `[Kaynak: lerobot sürüm notu]`

## 2. Eksikler ve kötü olduğu yerler

- Telefon teleoperasyonunun demoların **öğrenme başarısına** etkisini GELLO/UMI ile karşılaştıran çalışma **bulamadım**; COBALT arayüz başarımı üzerine. `[Çıkarım]`
- WebXR/ARCore tabanlı akıllı telefon teleoperasyonu ve öğrenilen politika başarısı: doğrudan çalışma **bulamadım** (sorgu Arama Günlüğü'nde).
- Başarılı ama kalitesiz demolar (yavaş, tekrar düzeltmeli) sorunu; kalite metrikleri öneriliyor (2605.26349). `[Kaynak]`
- Karışımda oran hassas ve tek doğru oran yok (co-training). `[Kaynak]`
- Veri artınca her senaryoda iyileşme yok: tam rastgele yerleşimde 10× veri kazanç vermiyor (2602.24143). `[Sonraki çalışma]`
- Sıralı örnek ağırlıklarının çok görevli VLA'da etkisi: doğrudan kanıt bulamadım. `[Çıkarım]`
- `n_action_steps`/chunk boyu ile demo uzunluğu etkileşimi: doğrudan çalışma bulamadım. `[Çıkarım]`

## 3. Çözüm girişimleri

| Sorun | Çalışma | Sonuç | Açık |
|---|---|---|---|
| Az insan demosu | MimicGen ailesi, DemoGen | Az demodan çok demo | Manipüle edilen nesne merkezli alt görev ve simde segment bilgisi gerekir |
| Demo kalitesi | CUPID; bölüm kalite skoru | Veri eleme | Kapalı çevrim değerlendirme veya etiket gerekir |
| Karışım | Co-training analizi, oran araması | 2–7× (sim-gerçek) | İnsan+scripted için bulamadım |
| Çeşitlilik | Data scaling, Diversity | Güç yasası | Görev sayısı/dil çeşitliliği etkisi az ölçülmüş |
| Dil çeşitliliği | CAST, yeniden ifade artırması | Bkz. B | Karma veride dilüsyon |
| Düzeltici veri | RESample | Başarı artışı | Yalnızca kurulum dahilinde |
| Görsel sağlamlık | ReShoot, GreenAug vb. | Genelleme iyileşmesi | LeRobot uint8 no-op sürüm hatası 0.7.0'a kadar |

## 4. GitHub taraması

| Repo | Ne yapıyor | Canlılık | Sonuç/kanıt | Bilinen sorunlar | Tekrar üretim |
|---|---|---|---|---|---|
| [NVlabs/mimicgen](https://github.com/NVlabs/mimicgen) | Veri üretimi | Son commit 2026-10-21; 669 yıldız, 11 açık | Makale + veri | robosuite sürüm uyumsuzlukları (#37 v1.5), hız (#44) | Kapsamlı veri seti; bağımsız kullanım yaygın |
| [real-stanford/universal_manipulation_interface](https://github.com/real-stanford/universal_manipulation_interface) | UMI | Son commit 2026-05-26; 1.636 yıldız, 70 açık | Makale, gerçek görevler | SLAM hataları (#51, #66, #73), başka robota dağıtım (#21), tekrar sorusu (#24) | Kısmi; kurulum zorluğu raporlanıyor |
| [wuphilipp/gello_software](https://github.com/wuphilipp/gello_software) | GELLO | Son commit 2026-11-09; 562 yıldız, 29 açık | Donanım + yazılım | Simülasyon gripper değerleri (#4), bağlantı (#18) | Topluluk yaygın kurmuş |

Telefon WebXR teleop reposu: ManiSkill veya kol uyarlaması için hazır, sonuçları yayımlanmış proje **bulamadım**. Yerel `Side_project/` kaynağı ayrı ve kapsam dışı.

**Sınırlı kalan:** RoboTurk/GELLO/UMI tam metin karşılaştırması yapılmadı; bu bölümde çoğu özet düzeyinde.

## 5. MahutKol için anlamı

> İkinci aşama. `[Doğrulandı]` = kaynak yeniden açıldı.

**MimicGen ailesi bize katkı sağlamaz.** Bu yöntemlerin çözdüğü sorun az insan demosundan çok demo üretmektir; planlı scripted hattımız bedelsiz ve sınırsız veri üretiyor (~8 sn/bölüm, yerel). Darboğaz veri değil, onu işleyecek eğitim kredisi. `[Çıkarım]`

**Bütçe "binlerce demo" hedefini sınırlıyor.** 2000 scripted bölüm ≈ 320.000 kare; batch 16'da bir tam geçiş = 20.000 adım ≈ 4,9 USD (SmolVLA, 1,2 çarpanıyla). Bir kişinin aylık 25 USD'si ≈ 104.000 adım ≈ 5 geçiş. 2602.24143'ün eğitimi 30.000 adım × batch 128 = 3,84M örnek `[Doğrulandı]`; bizim bir aylık bütçemiz 1,66M örnek. Batch büyütmenin maliyeti değiştirip değiştirmediği ölçülmeli (→ F8).

**Scripted veri tek başına "toparlanma" öğretmiyor.** `scripted_policy.py` planı `reset`'te kurup açık çevrim oynatıyor; her bölüm tek bir ideal yörünge. Açık çevrimde iyi, kapalı çevrimde kötü sonucun klasik açıklaması bu dağılım kaymasıdır (DART `[Doğrulandı: özet]`; 2507.09061 kuramsal çerçeve `[özet]`). Bizde çözüm ucuz: mutlak `pd_joint_pos` etiketi zaten nominal yörüngeye çekici olduğundan, **yürütülen eyleme gürültü ekleyip plandaki eylemi etiket olarak kaydetmek** düzeltici örnek üretir (→ F7). DART tarzı gürültünün ACT veya flow matching politikalarında ölçümünü bulamadım.

**Teleop karışımı için karar verecek kanıt yok.**
- İnsan + scripted karışımı için doğrudan çalışma bulunamadı; sim-gerçek çalışmaları başka bir alan farkını ölçüyor.
- Teleopun oranı örnekleme biçimine bağlı: 300 teleop + 2000 scripted için bölüm payı %13, kare payı %26 (2,4× uzunluk nedeniyle).
- Değerlendirme ortamı, scripted verinin geldiği simülasyon. Bu yüzden insan verisinin değeri simde **görünmeyebilir**; asıl değeri gerçek donanım geldiğinde ortaya çıkar. `[Çıkarım]`
- Sonuç: 150–300 teleop bölümü toplamak bugün ilk iş olmamalı; 30–50 bölümlük küçük deneme yeterli (→ F13).

**Bölüm uzunluğu farkı.** Teleopta boşta geçen kareler için kanıt yok. 50 adımlık eylem parçası teleop bölümünün %13'ü, scripted bölümün %31'i kadar. Kolay ön adım: hareketsiz kareleri kırpıp süre dağılımına bakmak.

**Görsel artırma ertelenebilir.** Kamera tanımı geçici, sim-to-real yok; önce dil ve yürütme sorunu çözülmeli. 0.7.0 no-op bulgusu yeni dönüşümler için; bizim yapılandırmamızda artırma etkin değil.
