# 05 Yeni kol entegrasyonu: rapor

Tarih: 2026-11-18. Dal: `feat/yeni-kol` (main'den, push/merge yok). `feat/eval-teshis` main'e birleşmemişti, birleştirilmedi (kullanıcı: sorun yok); `feat/heldout-merdiveni` dalı yok. Bu yüzden yeni kol dalında Faz 0 eval düzeltmeleri yok.

## Kapılar

| # | Kapı | Ölçüm | Sonuç |
|---|---|---|---|
| G1 | URDF yüklenir, kütle/atalet, çarpışma, kendi kendine çarpışma | 9 link, 5,368 kg; tüm hareketli link'lerde çarpışma şekli ve pozitif atalet; dinlenme ve sıfır pozda bitişik olmayan link çarpışması yok (dedektör rastgele 200 pozun 113'ünde çarpışma buldu, yani çalışıyor) | GEÇTİ |
| G2 | Eklem takibi, kavrama | +0.3 rad adımda 5 eklem de %90'a 0,15 s, aşım %0, 1 sn hata 0,00°; küp, silindir ve prizma tutulup 6 cm kaldırıldı (Δz 59,8 / 59,8 / 59,3 mm) | GEÇTİ |
| G3 | FK ≤ 1 mm, IK çalışma alanında | 500 rastgele pozda FK–SAPIEN TCP en çok 0,0002 mm (dönme 9e-7); IK ızgarası: aday dikdörtgen 105/105 hücre (`docs/workspace_map.txt`) | GEÇTİ |
| G4 | Çalışma alanı, sabitler, spawn erişimi ≥ %98 | x 0.10–0.22, y −0.14..0.14; 300 spawn sahnesinde scripted plan kuruldu: 299/300 = **%99,7** | GEÇTİ |
| G5 | Kameralar | Çalışma alanının 8 köşesi ve TCP front görüntüsünde; front kolu tümüyle görüyor; kavrama anında manipüle nesne bilek görüntüsünün %26,7'si. Görüntü: `docs/yeni_kol/kameralar.png`, `docs/yeni_kol/kameralar_genel.png` | GEÇTİ |
| G6 | Scripted 60 bölüm, 2 distractor: çalışabilen ≥ %95, toplam ≥ %90 | **59/60 = %98,3** (çalışabilen 59/60; eski kol %91). Kıskaç kararından önce %80'di (aşağıda) | GEÇTİ |
| G7 | Kayıt şeması + teleop | Yazıcı boyutu robottan (`ACTION_DIM`, `STATE_NAMES`, `robot_state`); ActionSource, telefon, PS4/klavye 6 boyutlu; telefon uçtan uca sahte mesaj testi geçiyor. **Elle cihaz denemesi yapılmadı**, kullanıcıdan isteniyor | GEÇTİ (telefon): 2026-11-20 telefonla 2 başarılı bölüm kaydedildi (küp → prizmanın sağı 13,7 s; prizma → silindirin solu 19,2 s), `~/vla_data/mahut_yenikol_deneme`, doğrulayıcı temiz; IK hatası 0, masa reddi 0. Kayan debriyaj düzeltmesinden sonra. PS4/klavye elle denenmedi |
| G8 | Duman verisi | `~/vla_data/mahut_yenikol_smoke`: 20/20 scripted bölüm, `validate_dataset.py --video-check all` temiz, held-out sızıntısı yok | GEÇTİ |
| G9 | Eğitim/eval uyumu | `make_act_dataset` → state 6, action 6, one-hot 17 (`~/vla_data/mahut_yenikol_smoke_act`); `eval_policy --policy scripted`: eğitim 20/20, held-out 10/10, dil 12/12; SmolVLA yapılandırmasında sabit state boyutu yok (lerobot 32'ye dolguyla tamamlar). Eğitimle doğrulanmadı | GEÇTİ (eğitim çalıştırılmadı) |

`pytest tests/` (lerobot venv): 227 geçti. Sistem Python'unda `test_make_act_dataset` `pyarrow` olmadığı için toplanamıyor (önceden de böyleydi).

## Eylem boyutu kararı
**6 = 5 kol eklemi (rad) + kıskaç servo açısı (rad, 0 = açık, π = kapalı)** (kullanıcı onayı). Robot qpos 7 (iki parmak, metre). `robot_state()` qpos'u 6'ya çevirir; kıskaç değeri parmak konumundan geri hesaplanır, çünkü temas anında gerçek servo da durur. Eski veri kümesi (7 boyut) şema korumasıyla reddedilir.

## Scripted hata tablosu (G6, 60 bölüm, seed 0–59)

| Durum | Sayı |
|---|---|
| Başarı | 59 |
| placement_miss (seed 10: mavi silindir → kırmızı küp TOP, xy 2 mm) | 1 (aynı seed tek başına tekrar koşulunca başarılı; sahne geçmişine bağlı) |
| Plan kurulamadı | 0 |

Şekil × yön: küp 16/16, prizma 26/26, silindir 17/18.

Karardan önce (CAD kıskacı, 38 mm): toplam 48/60 (%80), küp 5/16, hepsi "placement_miss". Kök neden: eğik kavramada roll telafisi parmak eksenini yataydan ~13° saptırıyor, ±15° dönük küp ~42 mm oluyor ve 38 mm'ye girerken parmaklar kapanmadan sıkışıyor (13 N temas, parmak 0 mm).

## Açık sorunlar
- **Gerçek kalibrasyon:** servo sıfırı = MJCF sıfırı varsayıldı; eklem yönleri gerçek kolda doğrulanmadı.
- **Kütle/atalet:** değerler Fusion'dan geliyor (toplam 5,37 kg), gerçek ölçümle karşılaştırılmadı.
- **Yerçekimi altında kalıcı hata:** önceki dinlenme duruşunda `joint1`/`joint3`'te ~0,85° görüldü (kazanç 400, tork 3,4 Nm). Şimdiki duruşta 0,00°. Servo ölü bandıyla aynı mertebede.
- **Parmak kütle merkezi:** 46 mm sapmasında parmak gövdesi 4 mm kaydırıldı, 10 g'lık parmağın kütle merkezi kaydırılmadı (ihmal edilebilir).
- **Eski teleop betikleri:** güncellendi (görev ortamı + 6 boyutlu eylem); pencereli PS4 betiği elle denenmedi.
- **Eski kol verisi yerelde silindi** (kullanıcı onayı, 2026-11-18): `~/vla_data/{mahut_multishape, mahut_smoke_v1, mahut_smoke_v1_act}`, `~/vla_runs/{act_ezber_01, smolvla_ezber_01}`. Varsayılan kök `~/vla_data/mahut_multishape` artık boş, ilk yeni kol kaydında yeni şemayla oluşur. Modal Volume'larındaki eski kopyalar duruyor (kullanıcı: yalnız yerel).
- `Yeni_model/` git'te izlenmiyor. URDF'i yeniden üretmek için bu klasör gerekiyor.

## Veri v1 üretimine hazır mı
**Simülasyon tarafı hazır:** scripted %98, spawn %99,7, şema/doğrulayıcı/ACT türevi/scripted eval çalışıyor. Başlamadan önce:
1. Bir teleop cihazıyla (telefon ya da PS4/klavye) kısa bir elle deneme (G7).
2. Aşağıdaki iki donanım sapmasının gerçek kolda uygulanacağının onayı. Uygulanmazsa sim ile gerçek ayrışır.

## ⚠️ Önemli notlar (CAD'den bilinçli sapmalar, kullanıcı kararı)
1. **Kıskaç bilek roll servosuna 90° döndürülmüş monte edildi.** CAD'de `j5 = 0`'da parmaklar kol düzleminde açılıyordu. Yatay kavrama için servo limitine (±90°) gitmek gerekiyordu, yaw düzeltme payı tek taraflı kalıyordu ve bilek kamerası bazı kavramalarda kıskacın altına geçiyordu. Simülasyonda `joint4 = 0`'da parmaklar yatay, ±90° simetrik pay var ve kamera hep üstte. **Gerçek montaj da böyle yapılmalı.** (`scripts/mjcf_to_urdf.py` `GRIPPER_ROLL_DEG`)
2. **Kıskaç açıklığı 38 mm'den 46 mm'ye çıkarıldı** (parmak ofseti 22 → 26 mm, strok 18 → 22 mm; kapalıyken iç açıklık yine 2 mm). Kıskaç tasarımı netleşirken **en az ~45 mm açıklık** hedeflenmeli; 38 mm'de eğik kavramada döndürülmüş 35 mm küp sığmıyor. (`scripts/mjcf_to_urdf.py` `FINGER_OFFSET`, `FINGER_TRAVEL`; `robots/mahut_robot.py` `FINGER_TRAVEL`)
