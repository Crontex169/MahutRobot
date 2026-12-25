# 09 Kol mekanik/dinamik kapasitesi ve bilek kamerası (XIAO ESP32S3 Sense)

Tarih: 2026-12-07. Kol: yeni kol v2 (1,139 kg, L130). Betik: `Main_project/scripts/arm_capacity.py` (statik; `--dyn N` dinamik).

## Varsayımlar
- **FT5330M (satıcı verisi, resmi veri sayfası bulunamadı):** stall 35 kg·cm = **3,43 Nm** (7,4 V), 28,8 kg·cm = 2,82 Nm (6 V); sürekli (rated) **11,8 kg·cm = 1,16 Nm**; hız 0,192 s/60° = **5,5 rad/s** (7,4 V), 4,4 rad/s (6 V).
- **XIAO ESP32S3 Sense:** kart ~5 g, 21 × 17,5 × 15 mm (kamera kartı dahil). Anten, kablo ve yuva ile gerçekçi toplam **10–25 g**. 50 ve 100 g de denendi.
- **Kamera konumu:** simdeki bilek kamerasıyla aynı, TCP'ye göre 2 cm geride, 4,5 cm yukarıda.
- **Link kütleleri MJCF'ten geliyor; servolar dahil.** numpy yerçekimi torku SAPIEN ile birebir aynı çıktı (fark 0,00 mNm).

## 1. Statik: pozu tutmak için gereken tork

En kötü poz, |τ| Nm (j1 omuz, j2 dirsek, j3 bilek pitch). Görev pozları eğim 0–50°, r 0,06–0,40 m.

| Yük | Görev j1 | j2 | j3 | Tüm eklem uzayı j1 | j2 | j3 |
|---|---|---|---|---|---|---|
| yalnız kol | 1,20 | 0,72 | 0,23 | 1,45 | 0,78 | 0,28 |
| + nesne 35 g | 1,33 | 0,83 | 0,29 | 1,61 | 0,90 | 0,36 |
| + nesne + kamera 10 g | 1,37 | 0,86 | 0,31 | 1,66 | 0,93 | 0,38 |
| + nesne + kamera 25 g | 1,43 | 0,90 | 0,33 | 1,73 | 0,98 | 0,41 |
| + nesne + kamera 50 g | 1,53 | 0,98 | 0,38 | 1,84 | 1,06 | 0,46 |
| + nesne + kamera 100 g | 1,73 | 1,14 | 0,47 | 2,07 | 1,22 | 0,56 |

**Kameranın her 10 g'ı en çok j1 +0,04, j2 +0,03, j3 +0,02 Nm ekliyor.**

Omuz torku uzaklığa ve eğime göre (kol + nesne + kamera 25 g, Nm):

| r (m) | 0° | 10° | 20° | 30° | 40° | 50° |
|---|---|---|---|---|---|---|
| 0,10 | 0,47 | 0,32 | 0,19 | 0,07 | 0,03 | – |
| 0,18 | 0,91 | 0,78 | 0,63 | 0,50 | 0,38 | 0,28 |
| 0,22 | 1,13 | 0,98 | 0,87 | 0,72 | 0,60 | 0,50 |
| 0,26 | – | 1,24 | 1,07 | 0,96 | 0,83 | 0,73 |
| 0,30 | – | – | 1,32 | 1,22 | 1,07 | 0,96 |
| 0,38 | – | – | – | – | – | 1,43 |

**Eğim arttıkça omuz yükü düşüyor**, çünkü bilek tabana yaklaşıyor. Uzak noktalarda eğik kavrama hem erişim hem tork için iyi.

TCP'de taşınabilecek en büyük kütle (kamera 25 g takılıyken, en kötü pozda):

| Tork sınırı | Görev pozları | Kol yatay uzanmış |
|---|---|---|
| sürekli 1,16 Nm | **yok**: kol kendini bile bu sınırın altında tutamıyor | yok |
| stall'ın yarısı, 1,72 Nm (pratik sınır) | 108 g | 33 g |
| stall 6 V, 2,82 Nm | 395 g | 269 g |
| stall 7,4 V, 3,43 Nm | 553 g | 400 g |

## 2. Dinamik: 20 scripted bölüm, 100 Hz fizik, sim tork sınırı 3,4 Nm

**ManiSkill varsayılan olarak kol linklerinde yerçekimini kapatıyor (`balance_passive_force`).** Bugünkü simülasyonda servolar kolun ağırlığını taşımıyor. Testte yerçekimi açıldı.

| | Başarı | j1 RMS τ | j2 RMS τ | j1 doyma (zamanın %'si) | j2 tepe hız |
|---|---|---|---|---|---|
| yerçekimi kapalı (sim bugün) | 20/20 | 0,50 | 0,72 | 0,0 | 6,6 rad/s |
| yerçekimi açık, kamera 0 g | 18/20 | **1,41** | 0,96 | 5,7 | 6,4 |
| yerçekimi açık, kamera 25 g | 18/20 | **1,44** | 1,15 | 6,1 | 6,3 |
| yerçekimi açık, kamera 100 g | 18/20 | **1,85** | 1,34 | 10,4 | 6,4 |

- **25 g kamera dinamikte fark yaratmıyor.** j1 RMS'si 0,03 Nm artıyor, başarı aynı. Başarıyı düşüren yerçekimi (20 → 18). Hangi bölümlerin neden başarısız olduğu ayrıca incelenmedi.
- **Omuzun ortalama torku (RMS 1,41 Nm) sürekli sınırın (1,16 Nm) üstünde.** Uzun çalışmada servo ısınır, sürekli kayıt veya eval oturumunda tork düşebilir.
- **Tüm eklemler kısa anlarda 3,4 Nm sınırına çarpıyor, j2'nin en büyük izleme hatası 18°'ye çıkıyor.** Bu yerçekimi kapalıyken de oluyor. Nedeni, scripted yörüngenin bazı anlarda çok hızlı olması: j2 6,4–6,6 rad/s'ye çıkıyor, servo ise en çok 5,5 rad/s (6 V'ta 4,4). **Sim servo hız sınırını modellemiyor**, gerçek kol bu anlarda geride kalır.

## Sonuç
1. **XIAO ESP32S3 Sense'i kaldırabilir.** 10–25 g toplam, statik torku en çok ~0,1 Nm artırıyor; dinamik test ölçülebilir bir fark göstermedi. Kamerayı bilek eksenine yakın ve kabloyu gergin olmadan bağlamak yeterli. 50 g'a kadar da sorun yok.
2. **Asıl zayıf nokta omuz (j1), kamera olmadan da.** Kol uzakta yatayken omuz statikte 1,2–1,45 Nm istiyor, bu sürekli sınırın üstünde. Önceki raporun (08) önerdiği uzatmalar bu yükü daha da artırır; üst kolu +4 cm uzatmak omzu kabaca %20–30 artırır (tahmin, ölçülmedi).
3. **Önerilenler (kolaydan zora):**
   - Servoları 7,4 V'ta besle (tork %22, hız %25 artar).
   - Uzak noktaları eğik al (30–50°): omuz torku %20–40 düşer.
   - Omuza yay ya da karşı ağırlıkla yerçekimi dengelemesi ekle (en etkilisi; ideal dengelemede omuz RMS'si yerçekimsiz simdeki gibi ~0,5 Nm olur).
   - Omuzda daha güçlü servo kullan (40–60 kg·cm sınıfı) ya da çift servo.
   - Scripted hızını ve eklem hızını ≤ 4 rad/s'de sınırla.
4. **Sim gerçeğe göre iyimser:** kol ağırlığı yok, servo hız sınırı yok. Gerçek kolda kayıt öncesi yerçekimini açmak (`balance_passive_force=False`) ve hız sınırı eklemek gerekir. Bu, scripted başarıyı ve veriyi değiştirir; ayrı karar.

## Kısıtlar
- Tork değerleri satıcı verisi; gerçek servoda stall ve sürekli tork ile ısınma ölçülmedi.
- Sürücü torku PD yasasından hesaplandı (100 Hz örnekleme), gerçek servonun iç döngüsü farklı.
- Kamera nokta kütle; kablonun çekme kuvveti hesaba katılmadı.

## Uygulanan (2026-12-07, kullanıcı onayı)
Sim gerçekçi yapıldı: kol yerçekimi açık, servo hız sınırı 4,4 rad/s, tork sınırı 2,82 Nm (6 V, temkinli), sönüm 20 → 5 (PhysX hayalet hız sorunu, bkz. `Main_project/YAPILANLAR.md`), scripted plan eklem adımı sınırlı. G6 57/60 = %95,0 (6 V); kullanıcı 7,4 V besleme olduğunu söyledi, 3,43 Nm / 5,45 rad/s ile G6 56/60 = %93,3 (hatalar yalnız prizma). pytest 210 geçti. Yukarıdaki dinamik tablo eski ayarlarla (D=20, 3,4 Nm, hız sınırsız) ölçüldü; `python scripts/arm_capacity.py --dyn 20` yeni ayarlarla yeniden koşulmadı.

## Omuz yay dengelemesi (ön tasarım, 2026-12-07)
Sıfır boylu yay (Anglepoise lambası ilkesi): yay gövdede eksenin üstündeki A noktası ile üst koldaki B noktası arasında; tork = k·a·b·sin(açı). Kolun ağırlık torku da sinüsle değiştiği için tek yay çoğunu dengeler.
- Görev pozlarına (eğim 0–50°, r 0,06–0,40, nesne + 25 g kamera) en iyi uyum: **k·a·b = 1,05 Nm**; yayın torksuz olduğu yön, üst kolun **58° geriye** yattığı konum (j1 = +58°). Omuzda kalan yük **en çok 1,43 → 0,40 Nm, RMS 0,70 → 0,18 Nm**.
- Örnek ölçü: a = 4 cm, b = 8 cm → **k ≈ 3,3 N/cm**; en uzun boyda yay kuvveti ~39 N.
- Kalan 0,4 Nm, önkol ve bileğin duruşu (j2, j3) yüzünden: tek yay yalnız omuz açısını görür.
- Uygulama notları: sıfır boy için yay gövdesi bir makaranın arkasına alınır, A'dan B'ye yalnız ip/çelik tel gider. 39 N'luk kuvvet omuz eksenine yanal yük bindirir: servo mili değil, ayrı bir rulman taşımalı. Servo enerjisizken yay kolu geriye çeker, kol yavaşça kalkar.
- Simde denendi (2026-12-10); sonuç ve önerilen eksik dengeli ayar aşağıda, "Omuz yayı doğrulaması".

## Yay senaryolarında taşıma kapasitesi (7,4 V, kamera 25 g takılı)
Uçta taşınabilecek nesne kütlesi, statik. Görev pozları: eğim 0–50°, r 0,06–0,40. Parantez içi: bugünkü alan (r ≤ 0,26, eğim ≤ 30°).

| Senaryo | Omuz / dirsek tutma yükü (35 g nesneyle) | Sürekli 1,16 Nm | Pratik 1,72 Nm | Stall 3,43 Nm |
|---|---|---|---|---|
| Bugün (yay yok) | 1,43 / 0,90 Nm | 0 g (7 g) | 108 g (216 g) | 553 g (862 g) |
| + omuz yayı | 0,40 / 0,90 Nm | 121 g (201 g) | 308 g (437 g) | 821 g (1167 g) |
| + omuz + dirsek yayı (basit) | 0,40 / 0,39 Nm | 232 g (373 g) | 376 g (582 g) | 821 g (1228 g) |
| + omuz + dirsek yayı (paralelkenar) | 0,40 / 0,18 Nm | 232 g (373 g) | 376 g (582 g) | 821 g (1228 g) |

- Yaylar 35 g nesne + 25 g kamera için ayarlandı. Ağır nesne için ayar değiştirilirse kapasite daha da artar.
- İki yayla sınırı artık omuzun nesne yükü belirliyor; dirsek yayının türü kapasiteyi değiştirmiyor.
- Dirsek yayı (basit): yay üst kol ile önkol arasında, k·a·b = 0,82 Nm. Paralelkenar: yay gövdeye bağlı bir kayış/çubukla önkolun mutlak açısını görür, k·a·b = 0,73 Nm.
- Tahmindeki diğer sınırlar: kıskaç (servo 0,1146 Nm → parmakta ~3–7 N; sürtünme 0,5 ile ~300–700 g, doğrulanmadı), 3D baskı parçalar ve servo milinin yanal yükü (ölçülmedi). Hareket sırasındaki ivme için ek pay gerekir.


## Omuz yayı doğrulaması (2026-12-10)
Hesap baştan, üç yoldan yapıldı. Betikler depoda değil (geçici): statik kontrol, tek yönlü yay optimizasyonu, makaralı ip geometrisi, ManiSkill'de j1'e her fizik adımında yay torku (`set_qf`) ekleyen scripted bölümler.

**Prensip:** Sıfır boylu yay dengesi yeni değil. Anglepoise lambası, TU Delft "Delft Arm" (yaylarla tam denge, düşük güçlü motor), Disney'in ip-makaralı kolu (Whitney & Hodgins), ağır endüstriyel robotlarda 2. eksen (omuz) dengeleyicileri (KUKA patenti: "özellikle ikinci eksen için helezon yay"). Hobi kollarında az görülmesinin nedeni ilkenin değil, servonun genelde koldan güçlü seçilmesi ve fazladan parça/ayar istemesi. Karşı ağırlık alternatifi bizde uymuyor: 1 Nm için 10 cm kolda ~1 kg, j0'ın yükü ve kolun ataleti artar.

**Bulunan sorun: tam denge dişli boşluğunu açıyor.** Yaysız kolda görev pozlarının %93'ünde omuz servosu kolu hep aynı yönde (öne düşmeye karşı) tutuyor; dişli boşluğu kapalı. Tam dengede (k·a·b = 1,05 Nm, 58°) pozların %73'ünde yük yön değiştiriyor ve %31'inde 0,1 Nm'nin altında: gerçek serviste kol dişli boşluğu kadar boşta oynar. Sim boşluğu modellemiyor.

**Önerilen ayar: bilerek eksik dengeli yay.** Servo yükü her görev pozunda pozitif kalacak şekilde optimize edildi:

| Ayar | k·a·b | Yayın torksuz olduğu yön | Omuz yükü (görev pozları, 0/35 g) | Pratik yük (1,72 Nm) |
|---|---|---|---|---|
| Yay yok | – | – | −0,24…+1,43 Nm | 108 g |
| Tam denge | 1,05 Nm | 58° geri | −0,40…+0,39 Nm | 308 g |
| **Eksik denge (öneri)** | **0,81 Nm** | **32° geri** | **+0,05…+0,65 Nm** | **308 g** |
| Eksik denge, 0,10 Nm pay | 0,79 Nm | 27° geri | +0,10…+0,69 Nm | 300 g |

Pratik yükü artık dirsek sınırlıyor, bu yüzden eksik dengeleme yük kaybettirmiyor. (Bu tablodaki ölçüler ideal sıfır boylu yay içindir; gerçek ip yolu ve son ölçüler aşağıda, "İp yolu düzeltmesi".)

**Gerçek parça etkileri:**
- **Yayın başlangıç gerginliği (Fi):** Fi ≤ 11 N ise ip Fi/k kadar kısa bağlanarak tam telafi edilir (kuvvet her pozda k·|AP|); gereken uzama 107 mm − Fi/k. Fi = 10 N ile en çok ~67 mm.
- **Tüm eklem uzayı (4660 poz, j1–j3 ±90°, parmaklar masanın üstünde):** yay en kötü durumu hiçbir yerde kötüleştirmiyor, omuz en çok 1,56 → 1,38 Nm. Yayın yükü artırdığı pozlar kolun geriye yattığı, görev dışı pozlar.

**Fizik simülasyonu (ManiSkill, kol yerçekimi açık, kamera 25 g, 90 scripted bölüm, 2 distractor):**

| | Başarı | j1 RMS | j1 %95 | j1 tepe | j1 takip hatası %95 | j2 RMS |
|---|---|---|---|---|---|---|
| Yay yok | 89/90 | 0,95 Nm | 1,76 Nm | 3,43 (doyuyor) | 0,48° | 0,55 Nm |
| Tam denge | 85/90 | 0,64 Nm | 1,22 Nm | 2,60 | 0,35° | 0,43 Nm |
| Eksik denge | 85/90 | 0,77 Nm | 1,40 Nm | 3,43 | 0,39° | 0,47 Nm |

- Başarı farkı anlamlı değil (Fisher p ≈ 0,2). Yaylı koşularda başarısız olan seed'ler (6, 10, 12, 14, 23) tek tek yeniden koşunca 15'ten 14'ü başarılı; sim koşudan koşuya değişiyor. Önceki G6 (yaysız, 7,4 V) 56/60'tı.
- Sabit pozda tutma: yay simde uygulanıyor (qf = yay torku), servo yükündeki düşüş yay torkunun ~%80–90'ı. Mutlak tutma torku PhysX'in hayalet hızı yüzünden ±0,3–0,5 Nm güvenilir değil; karşılaştırma görece.
- Dinamikte düşüş statikten küçük (RMS −%20…−33, statik en kötü −%55…−%70), çünkü hareket sırasında ivme torku yayla azalmaz.

**Sonuç:** Yay omuz yükünü azaltıyor, görevi bozmuyor ve hiçbir pozda kötüleştirmiyor. Gerçekte yapılması gereken: eksik dengeli ayar (dişli boşluğu), PLA yerine PETG/alüminyum direk (sürekli yükte sünme), Fi ≤ 10 N'lık yay ve montaj sonrası güçsüz kolla "her pozda yavaşça öne iner" kontrolü. Simin göremediği: dişli boşluğu, gerçek yayın tolerans ve yorulması, makara sürtünmesi, baskı parçanın esnemesi.

### İp yolu düzeltmesi ve son tasarım (2026-12-10, yapım kılavuzu)
Kılavuz çizilirken ilk makara modelinde fiziksel bir hata bulundu: ip A'dan makaranın **önüne** gelip yukarı yaya çıkıyordu. Gergin ip o yolu izlemez; A önde-altta, yay tam makaranın üstündeyse A'dan yaya düz çizgi makaranın önünden geçer, ip makaraya hiç değmez. Doğrusu: ip makaranın **altından ve arkasından** sarılır, arka teğetten dik yukarı çıkar; yay makaranın arka kenarının üstüne asılır. Kol ~77°'den fazla geriye yatınca ip makaradan ayrılıp A'dan yay kancasına düz gider (hesapta bu da modellendi). Yukarıdaki "makara 6 mm" sapma değeri ve ilk ölçüler bu yanlış modeldendi; hepsi doğru modelle baştan hesaplandı.

Son tasarım (makara V623, kanal yarıçapı 5 mm; ip düzlemi tabla merkezinden 50 mm, üst kol plakasının 18 mm dışı):

- **Makara merkezi:** omuz ekseninin 34 mm arkası, 83 mm üstü (tabla üst yüzünden 99 mm). Daha geride (41/89 mm) en büyük yük yalnızca 0,01 Nm düşüyor; kompakt yer seçildi.
- **Yay ve A deliği:** k 0,20–0,42 N/mm arası her yay kullanılabilir; her k için en iyi A yüksekliği a (44…32 mm) ve ip kalibrasyonu tabloda. Örnek k = 0,29 N/mm: a = 40 mm, ip kuvveti 9,4…21,5 N.
- **Omuz yükü (görev pozları, kamera 25 g, nesne 0/35 g):** yaysız −0,24…+1,43 Nm → yaylı **+0,10…+0,68 Nm** (hep pozitif, dişli boşluğu kapalı).
- **Tüm eklem uzayı (4660 poz):** en çok 1,56 → 1,00 Nm.
- **Hatalar:** makara ±2 mm, a ±1 mm, k ±%5, ip ±3 mm birlikte en kötü yönde: alt sınır −0,02 Nm. Kol kütlesi %10 hafifse +0,03 Nm. Gergi 10 mm ≈ 0,1 Nm değiştiriyor; bu yüzden montajdan sonra ayar ve yük yönü testi şart (en az paylı test pozları [0, 23, −17, −60], [0, −30, −77, −57], [0, −13, −53, −60], omuzda ~+0,2 Nm).
- **Çarpışma kontrolü (STL üzerinde, son geometri):** görev pozlarında kol yeni parçalara en az 5,3 mm uzak. Dar noktalar: j1 = 47° geride omuz pimi başı ile braket 1,3 mm; kol ~74° öne yatınca A pimi tablaya 0,8 mm. Görev dışında, omuz 40–70° geriye yatıp dirsek yukarı katlanınca (ör. [0, 60, −60, −45]) kol direğe, yaya ya da yay askısına çarpıyor; teleopta bu bölgeden kaçınılmalı.
- **Sim sonuçları:** yay torku eğrisi doğru modelde de aynı aralıkta (+0,10…+0,68 eski +0,10…+0,69); yukarıdaki sim tablosu niteliksel olarak geçerli.

Yapım kılavuzu (3B adımlar, yay ölçüm hesaplayıcısı, ölçülü parça çizimleri): https://claude.ai/artifact/B4mEnui5humNevfoJiiTKq
