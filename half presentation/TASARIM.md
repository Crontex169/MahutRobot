# Türkçe VLA: siyah ve beyaz küp

Durum (2026-12-25): planlanan eğitimler ve testler bitti. Son modeller 160 yeni bölümde %32 başarılı (doğrudan Türkçe 52/160, çeviri yedeği 52/160). Doğru küpü seçiyor, ama tutma ve yerine koyma canlı gösteriye yetecek kadar güvenilir değil. Hepsi simülasyon; gerçek kolda denenmedi.

## Kaldığımız yer (2026-12-25)

Çalışan iş yok. `en_uzun` Colab makinesi değiştiği için 2.500. adımda kesildi; `en_uzun2` oradan 10.000 adım sürdü (toplam 15.000 + 2.500 + 10.000 = 27.500, öğrenme hızı takvimi iki kez yeniden başladı).

**Neden başarısız? (2026-12-25, yerelde; `tr_uzun_d`, 32 bölüm, 11 başarı; örnek: `iskalama.gif`)**

1. **Kavrama isabeti yetmiyor.** Kıskacın ilk kapandığı an ile küp arasındaki yatay mesafe:

   | Mesafe | Bölüm | Tuttu | Başardı |
   |---|---|---|---|
   | < 1 cm | 16 | 14 | 11 |
   | 1-2 cm | 7 | 4 | 0 |
   | > 2 cm | 9 | 0 | 0 |

   Model küpün yerini biliyor (r = 0,94-0,96, eksen başına medyan hata 0,5-0,7 cm), ama kıskaç payı yaklaşık 1 cm. Otomatik politikaya eklenen sabit eklem hatası da aynısını gösteriyor: 0,5° → 16/16, 1° → 14/16, 2° → 6/16, 3° → 6/16.
2. **Iskalayınca takılıyor.** 21 başarısızlığın 16'sında boş kıskaç kapalı kalıyor, kol yeniden denemiyor. Gösterimlerin hepsi kusursuz; model düzeltmeyi hiç görmedi.
3. **Kalan 5 başarısızlık:** küp tutuldu ama hedefe konmadı (çoğu 3-5 cm sapma; sınır 2,5 cm).

**Denenen çare, yeniden eğitimsiz:** kıskaç boş kapanınca (açı > 1,5 rad; küp varken en çok ~0,55) aç, başa dön, yeniden dene. Aynı 32 bölümde 11 → 15 başarı, kaybedilen yok; ama süre 300'den 600 adıma çıktı (300 adımda 12). 17 bölüm yeniden denedi, 4'ü başardı; küp itildikçe zorlaşıyor.

**Neden olmayanlar:** ışık, masa tonu ve ön kamera kaymasının kavramayla ilişkisi yok (160 bölüm, |r| ≤ 0,11). Referans küpü taşırken kol çoğunlukla kapatmıyor. Gösterimlerin yarısındaki (66/137) 8-12° duruş sıçramaları başarıyla ilişkili çıkmadı, yine de temizlenmeli.

**Yeni gösterimler v2 (hazır, henüz eğitilmedi):** `~/vla_data/iki_kup_v2` (yalnızca bu bilgisayarda), 1.600 bölüm, 274.203 kare, görev başına 200. Paket: `~/vla_data/iki_kup_v2.tar` (sha256 `1275aed930ed11ce…`; içinde `veri_v2/` ve `betik/iki_kup.py`). 1.694 denemenin 94'ü atıldı.

- Ön kamera 55° yerine 30° ve çalışma alanına dönük: küp ~94 yerine ~350 piksel. Asıl nedenin bu olduğu kanıtlanmadı. Gerçek kamera da aynı görüntüyü vermeli (yerleşim ya da kırpma).
- Yol dürtmesi 0,015 yerine 0,045 rad: uç, küpe yaklaşırken en çok ~3 cm sapıyor, kapanırken 0,1-0,2 cm. Etiket hep temiz hedef.
- Bölümlerin dörtte biri (400) boş kapanmış kıskaçla başlar: açar, yükselir, yeniden dener. Iskalama kısmı kaydedilmez.
- Duruş sıçraması yok: etikette en büyük adım 5,0° (v1'de ~12°).
- Denetlendi: görev dengesi, cümle eşleşmesi, tekrar/test tohumu ve test ifadesi sızıntısı yok, NaN yok, 64 rastgele kare çözüldü.
- **Dikkat:** `iki_kup.py` artık yeni kamerayı kullanır. Eski modeller (`en_*`, `tr_*`) `IKI_KUP_KAMERA=eski` ile test edilmeli.

**Drive'da `MyDrive/MahutKol/iki_kup/`** (23 Aralık'a kadarki dosyalar sha256 ile doğrulandı; `en_uzun2` ve `tr_uzun_d` için yalnızca dosya boyutu)

| Yol | İçerik |
|---|---|
| `veri_v1.tar` | 800 bölüm, 130.344 kare (görev başına 100) |
| `en_donuk/son/` | çeviri yedeği, 15.000 adım |
| `tr_hizali/`, `tr_hizali_d/` | doğrudan Türkçe; `_d` devrik cümleleri de bilir |
| `en_uzun2/son/` | uzun eğitilen çeviri yedeği (`en_uzun/son/` ara kaydı, 2.500. adım) |
| `tr_uzun_d/` | son doğrudan Türkçe model (`en_uzun2` + `hizala.py --devrik`); yerelde bu klasörde de var |
| `tr_donuk/son/` | yalnızca eylem kısmı Türkçe eğitilen model (komutu dinlemiyor) |
| `sonuclar/` | test sonuçları, eğitim kayıtları, teşhis çıktıları |
| `betikler/` | yalnızca Colab'da olan betikler (`teshis.py`, `hangi.py`, `veri_bak.py`, `*.sh`) |

`colab_paket.zip` eskidir. Yeni Colab oturumunda kurulum `betikler/setup.sh` ile yapılır; ardından bu klasördeki güncel `iki_kup.py`, `egitim.py`, `degerlendir.py`, `hizala.py` ve Drive'daki `betikler/` dosyaları kopyalanmalı.

**Kapalı çevrim sonuçları** (yeni sahneler, rastgele ışık/masa/kamera; aralık %95 Wilson)

| Model | Komut | Başarı | Eğitim / test ifadesi |
|---|---|---|---|
| `en_donuk` (çeviri yedeği, 15.000 adım) | NLLB İngilizcesi | **29/80 = %36** (27-47) | 14/40 / 15/40 |
| Yalnızca eylem kısmı, 3.000 adım | Türkçe | 0/80 | 0/40 / 0/40 |
| Bütün model, 3.000 adım | Türkçe | 1/80 | 1/40 / 0/40 |
| `tr_hizali_d` (doğrudan Türkçe, devrik cümlelerle) | Türkçe | **31/80 = %39** (29-50) | 16/40 / 15/40 |
| `tr_hizali` (devrik cümlesiz) | Türkçe | 20/80 = %25 (17-35) | 14/40 / 6/40 |
| `tr_donuk` (yalnızca eylem kısmı) | Türkçe | test edilmedi | |
| `en_uzun2` (çeviri yedeği, uzun eğitim) | NLLB İngilizcesi | **52/160 = %32** (26-40) | 26/80 / 26/80 |
| `tr_uzun_d` (doğrudan Türkçe, uzun eğitim) | Türkçe | **52/160 = %32** (26-40) | 26/80 / 26/80 |
| Otomatik politika (üst sınır) | yok | 80/80 | |

**Uzun eğitim işe yaradı mı?** 160'lık testin ilk 80 bölümü eski testle aynı sahneler:

| | Başarı | Kavradı | Oynayan küp doğru |
|---|---|---|---|
| `tr_hizali_d`, ilk 80 | 31 | 49 | 59/62 |
| `tr_uzun_d`, aynı 80 | 36 | 63 | 68/69 |
| `tr_uzun_d`, sonraki 80 | 16 | 50 | 55/58 |

Kavrama arttı, ama başarıdaki +5 (16 kazanılan, 11 kaybedilen bölüm) şanstan ayırt edilemez. İlk 80 sahne belli ki daha kolay: eski %36-39 iyimserdi, %32 daha güvenilir. Eski modeller sonraki 80 sahnede denenmedi. `tr_uzun_d` başarısızlıkları: isabetsiz/bitmemiş 40, küp oynamadı 33, yanlış yön 31, yanlış küp 4.

**Komut takası** (aynı sahnede 8 komutun hepsi, yalnızca cümle değişir; `--takas`): `tr_uzun_d` 5 sahnede **7/80 = %9** (4-17); `tr_hizali_d` 2 sahnede 2/32; otomatik politika 5 sahnede 80/80. `tr_uzun_d` 55 bölümde hiçbir küpü oynatmadı, oynattığı 25 bölümde küp hep doğruydu. Yani renk ayrımı var, ama bu yerleşimde kol çoğu kez küpü ıskalıyor. Çalışma alanı 12 cm derin olduğundan küpler hep x = 0,16'da ve en az 12,6 cm aralıklı.


- `en_donuk` 51 başarısızlığının 32'sinde küpü hiç kavrayamadı; yalnızca 2 bölümde yanlış küp oynadı. Sorun dil değil, isabet.
- Ayar denemesi (ayrı 48 bölüm): 5 / 15 / 30 eylemde bir yeniden tahmin → 6 / 9 / 5 başarı. 15 kaldı. Aynı model burada %19 aldı; %36 tek başına kesin sayılmamalı.

**Neden hizalama?** Komutta renkler değişince tahmin edilen taban eklemi açısı ne kadar değişiyor (yeni sahneler):

| Model | Fark |
|---|---|
| `en_donuk` (İngilizce) | 9,5° |
| `tr_donuk` (en_donuk'tan başladı, 7.500 adımda) | 0,9° |
| `tr_hizali_d` | 10,0° |

Donuk dil kodlayıcısı Türkçe cümleyi doğru göreve şans düzeyinde eşliyordu (17/136, 3/24). `hizala.py` yalnızca dil kodlayıcısını, Türkçe cümle İngilizcesiyle aynı çıktıyı verecek şekilde eğitir; eylem kısmı aynı kalır. Çalışırken çevirmen gerekmez.

| Hizalama | Eğitim cümleleri | Test cümleleri |
|---|---|---|
| `tr_hizali` | 136/136 | 16/24 |
| `tr_hizali_d` (`--devrik`) | 184/184 | 24/24 |

16/24'teki 8 hatanın hepsi ifade 8 (devrik: "beyaz küpün soluna siyah küpü koy"); özgün eğitim cümlelerinin hepsinde taşınan küp önce söyleniyor. Bu açık test cümlelerinden fark edildi, sonra görev başına 6 başka devrik cümle eklendi. Bu yüzden `tr_hizali_d`'nin 24/24'ü ifade 8 için "görülmemiş yapı" değil, yalnızca "görülmemiş cümle" sayılır.

**Bilinen hata (ana paket, değiştirilmedi):** `Main_project/src/mahut_kol/evaluation.py:92-93` eylemi 7 boyutlu sayıyor, kol 6 boyutlu; `mahut-eval` eğitilmiş modelde bu yüzden çöker. `degerlendir.py` bunu kendi içinde aşıyor.

## Görev

Masada iki küp var: siyah ve beyaz. Kol, Türkçe komuta göre birini alıp diğerinin istenen yanına koyar.

- 2 küp seçimi × 4 yön (sol, sağ, ön, arka) = **8 komut**
- Örnek: "siyah küpü beyaz küpün soluna koy"
- Başka nesne yok. Üstüne koyma yok (yön değil; istenirse 2 komut eklenir).

## Yönler: robotun gözünden

Karar (2026-12-22): bütün yönler, tabanda durup masaya (+x) bakan robota göredir.

| Komut | Hedef (referans küpe göre) | Ana sahnedeki karşılığı |
|---|---|---|
| ön | robota yakın taraf, x − 6 cm | FRONT (aynı) |
| arka | robottan uzak taraf, x + 6 cm | BACK (aynı) |
| sol | robotun solu, y + 6 cm | **RIGHT** (ters) |
| sağ | robotun sağı, y − 6 cm | **LEFT** (ters) |

Ana sahnenin sol/sağı karşıdaki operatöre göredir. Ana kod değişmez; bu klasördeki betik sahneye komut verirken LEFT ↔ RIGHT çevirir. `gorevler.json` cümleleri ve `task` adları robotun gözündendir, değişmez.

Robotun karşısında oturan izleyici dört yönü de ters görür; sunumda söylenmeli.

## Model

X-VLA (LeRobot 0.4.4 içinde var). İki sürüm, aynı gösterimlerle:

1. **Yedek, önce yapılacak:** X-VLA İngilizce cümlelerle eğitilir. Çalışırken Türkçe komut → NLLB-200 1.3B → İngilizce → X-VLA.
2. **Asıl hedef:** X-VLA doğrudan Türkçe komut alır, çeviri yok. Yalnızca eylem kısmını eğitmek yetmedi; dil kodlayıcısı `hizala.py` ile Türkçeye hizalanıyor.

- **Donuk:** görme ve dil kodlayıcıları (`freeze_vision_encoder=true`, `freeze_language_encoder=true`; varsayılan ikisi de `false`, açıkça verilmeli).
- **Eğitilen:** eylem katmanı (policy transformer) ve soft prompt'lar. Kodlayıcılar arasındaki küçük projeksiyonlar bu bayraklarla donmaz.
- Kolun 6 boyutlu eylemi için `action_mode=auto` (çalışıyor).

Çevirmen NLLB: `Paper/docs/other/result_tables.md` B8'de dört modelin toplamında robot başarısı en yüksek (%71; Google 66, Qwen 36). Yalnız X-VLA'da, n = 50 (B4): Google 88/92, NLLB 100/68; Google çevrimiçi olduğu için seçilmedi.

## Cümleler

`gorevler.json`: 8 görev × 20 ifade = 160 İngilizce + 160 Türkçe cümle, ayrıca Türkçenin NLLB ile İngilizceye dönüşü (`tr2en_nllb`).

- NLLB en→tr "cube" için "kübe" yazdı ve bazı ifadeleri tekrarladı; ilk 6 ifadenin Türkçesi elle düzeltildi, 14 ek ifade iki dilde elle yazıldı. Hepsi NLLB ile İngilizceye çevrilip kontrol edildi.
- **Ayrım (`split`):** görev başına 17 ifade eğitim (136), 3 ifade test (24): 8 = ters söz dizimi, 10 = soru kipi, 19 = bilinen kelimelerin yeni birleşimi. Test cümleleri ve onların `tr2en_nllb` karşılıkları eğitime girmez.
- Yedek modelin eğitiminde `en` ile birlikte `tr2en_nllb` cümleleri de kullanılmalı: çalışırken model bunları görecek.

## Ne iddia edebiliriz

- Edebiliriz: "Simülasyonda model, oynattığı küpü 127 bölümün 123'ünde Türkçe komuta göre doğru seçiyor; görevi %32 tamamlıyor."
- Edemeyiz: "Robot 8 Türkçe komutu güvenilir uyguluyor."
- Edemeyiz: "Model Türkçe öğrendi." Dil kodlayıcısı yalnızca bu 8 komutun cümlelerine hizalandı.
- Asıl risk 2. sürümde: X-VLA doğrudan Türkçeyi testlerde okumadı (B4, B5). O testler İngilizce eğitilmiş modelleydi.

## Depodan kullanılacaklar

| İş | Var olan |
|---|---|
| Sahne, yön hedefi, başarı ölçütü | `MultiShapeRelationalTask` (`num_distractors=0`) |
| Otomatik gösterim | `MultiShapeScriptedPolicy` |
| Kayıt | `VLADatasetWriter`, `run_episode` |
| Eğitim | `cloud/mahut_cloud.py` (X-VLA için yeni ayar dosyası ve `train_entry.py`'de `--policy.path` desteği gerekir) |

Yeni gerekenler: siyah/beyaz renkler, küçük kayıt ve değerlendirme betikleri. Bunlar bu klasörde kalır; ana hattın 336 komutu değişmez.

## Adımlar

1. **Yapıldı:** `iki_kup.py kontrol`: 8 görev oynatıldı, son konumlar robotun gözünden doğru (5,8-6,2 cm), iki küp de seçiliyor (`kontrol.png`). Ön kamerada küpler küçük (yaklaşık 8-10 piksel).
2. **Yapıldı:** `iki_kup.py kayit` ile 800 bölüm (komut başına 100, 800 denemede 800 başarı), rastgele ışık/masa/küp tonu/kamera ile.
3. **Yapıldı, isabet düşük:** yedek X-VLA (İngilizce) ve Türkçe hizalama.
4. **Yapıldı:** iki son model 160'ar bölüm, `tr_uzun_d` ayrıca 80 komut takası bölümü. Sonuçlar yukarıda.

## Maliyet

Colab A100 40 GB'de ölçüldü: yalnızca eylem kısmı, batch 24: 0,31 s/adım, yaklaşık 15 GB (15.000 adım kayıtlarla birlikte yaklaşık 85 dk). Bütün model batch 24'te belleğe sığmıyor, 16'da 0,43 s/adım. 80 bölümlük test 4 süreçle yaklaşık 7 dk. L4'te 1,14 s/adım, 80 bölüm yaklaşık 10 dk. Harcanan işlem birimi ölçülmedi; başlangıç bakiyesi 198,57, `en_uzun2` öncesi 135 idi.

## Açık

- **Robot kol:** eklenen `fusion_mesh (1)/arm_mujoco.xml`, mesh'ler ve kıskaç `Main_project/Yeni_model/` ile birebir aynı; üretilen URDF de aynı. Gerçek kolun bu sürüm olduğu doğrulanmalı.
- **Kıskaç montajı:** simülasyonda kıskaç, CAD'e göre roll servosunda 90° döndürülmüş (`mjcf_to_urdf.py`, `GRIPPER_ROLL_DEG`). Gerçek kolda da böyle olmalı.
- **Gerçeğe geçiş:** servo sıfırı/yönü kalibre edilmeli, kameralar simülasyondaki yerlere konmalı. Işık, masa, renk ve küçük kamera çeşitlemesi veride var. Gerçek koldan az sayıda gösterim de gerekebilir.
- Sunum tarihi.
