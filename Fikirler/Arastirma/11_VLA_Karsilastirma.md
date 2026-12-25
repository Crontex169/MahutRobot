# VLA karşılaştırma tablosu

> 2026-12-03. **Yeni arama yapılmadı.** Bütün sayılar `02_A`, `03_B`, `04_C`, `08_G`, `09_H` ve `Paper/docs/other/literatur.md` notlarından toplandı; ayrıntı ve bağlantılar oralarda. Etiketler aynı: `[Kaynak]` makalenin kendi ölçümü, `[Sonraki çalışma]` başka bir çalışmanın ölçümü, `hakemsiz` issue/kart/blog. "—" = notlarda yok.

## 0. Sayıları okumadan önce

- **LIBERO ortalamaları birbiriyle aynı ölçek değil.** Ölçen değiştikçe sayı değişiyor: π0 SmolVLA tablosunda 86,0, Evo-1 tablosunda 94,2; SmolVLA kendi makalesinde 87,3, Evo-1 tablosunda 88,8.
- SmolVLA'nın simülasyon skorları **her adımda yeni gözlemle** alınmış. Bizim ayarımıza (50 adım körlemesine yürütme) yakın olan Tablo 13: ort. %51,8. `[Kaynak]`
- LIBERO-Object talimat okunmadan çözülebiliyor (okunamayan talimatla OpenVLA-OFT %97–100). Ortalama skor dil yeteneği göstermez; Goal/Spatial'a bakılmalı. `[Sonraki çalışma]`
- Yazarın kendi modelini öne çıkardığı tablolar (SmolVLA, Evo-1) bağımsız kıyas sayılmamalı.

## 1. Modeller

| Model | Boyut | Yapı | Robot ön eğitimi | LIBERO ort. (%) | Bellek / hız | LeRobot |
|---|---|---|---|---|---|---|
| **ACT** | küçük | CVAE + Transformer, eylem chunk'ı; **dil almaz** | yok | — | sorun yok; eğitimde 9,5 adım/sn | var (projede, one-hot ile) |
| Diffusion Policy | — | diffusion eylem başı; dil için tasarlanmamış | yok | 72,4 `[Sonraki çalışma: SmolVLA T2]` | — | var |
| **SmolVLA** | 0,45B | SmolVLM-2 (SigLIP + SmolLM2) + flow matching uzmanı | 23k bölüm, **yalnız SO-100** | 87,3 `[Kaynak]`; 88,8 `[Evo-1 T.]` | 8 GB'a sığar; RTX 5070'te 74 ms (vla.cpp); eğitimde 1,9 adım/sn | var (projede) |
| Evo-1 | 0,77B | InternVL3-1B | yok | 94,8 `[Kaynak]` | 2,3 GB, 16,4 Hz | — |
| VLA-Adapter | 0,5B omurga | Bridge Attention | yok | Goal 98,2 | — | — |
| NanoVLA | — | geç füzyon + önbellek | — | — | — | — |
| Octo | — | — | 800k yörünge (OXE) | 75,1 `[SmolVLA T2]` | — | — |
| OpenVLA | 7B | — | 970k demo | 76,5 `[SmolVLA T2]` | 15 GB+, 7–11 Hz; 8 GB'a sığmaz | — |
| OpenVLA-OFT | — | OpenVLA ince ayar tarifi | OpenVLA'nınki | EN 97,1 `[2606.11906]` | — | — |
| π0 | 3,3B | PaliGemma + flow matching | var | 86,0 `[SmolVLA T2]`; 94,2 `[Evo-1 T.]` | 15 GB+; yerelde 8 GB'a sığmıyor (`YAPILANLAR.md` §16) | var |
| π0.5 | π0 omurgası | + ortak eğitim, anlamsal alt görev | var | 97,5 `[2602.24143 T1, LeRobot değerleri]` | yerelde sığmıyor | var |
| GR00T N1 / N1.6 | — | çift sistem, insansı odaklı | karma veri | — | — | — |
| RDT-1B | 1,2B | diffusion transformer, çift kol | — | — | — | — |

## 2. Az veri ve gerçek robot

| Kıyas | Sonuç (%) | Kaynak |
|---|---|---|
| SO-100, görev başına 50 demo | SmolVLA çoklu görev 78,3; π0 61,7; ACT (her göreve ayrı model) 48,3 | 2506.01844 T3 `[Kaynak, yazarın modeli]` |
| SO-101 | SmolVLA ID 90 / OOD 50; ACT 70 / 40 | 2506.01844 T4 |
| SmolVLA ön eğitim etkisi | ön eğitimsiz çoklu görev 51,7 → ön eğitimli 78,3 | 2506.01844 T5 |
| **SO-101, bağımsız kıyas** (100 demo/görev, 20 deneme) | π0.5 56,25; Wall-X 51,25; ACT 33,75; SmolVLA 32,5. Renk seçimli görev hepsinde 0–10 | 2606.08881 `[Kaynak]` |
| Gerçek dünya (Evo-1 yazarları) | Evo-1 78; OpenVLA-OFT 55; SmolVLA 50 | 2511.04555 |
| HSR 11-DOF, 60 deneme | π0.5 4,0/4; SmolVLA yalnız uzman 3,75/4; HSR-SmolVLA 3,5/4 | 2606.00253 |
| LIBERO-Object, az demo | ACT 17,9; SmolVLA 78 | Pipe1213 kartları `hakemsiz` |
| Eğitim maliyeti | ACT 1000 adımı SmolVLA'nın ~¼'ü | 02_A §5 `[Çıkarım]` |

## 3. Dil ve talimat sağlamlığı

| Test | Sonuç | Kaynak |
|---|---|---|
| ManiSkill görev merdiveni, Success (%) | SmolVLA küçük jitter 90 → tam rastgele **2**; π0.5 büyük jitter 10, tam rastgele 6 | 2602.24143 |
| Held-out nesne–bölge eşleşmesi | SmolVLA Success 0, Reach 2 | 2602.24143 T3 |
| Karşı-olgusal talimat (LIBERO-CF) | π0.5 başarı 13,2 / grounding 30,8; OpenVLA-OFT 0,4 / 4,7. İkisi de eğitimdeki göreve sapıyor | 2602.17659 |
| Talimat anlamı değişimi | π0.5: Change Target 0, Spatial 11, Change Object 29,3 (özgün >95) | 2603.00592 (LangGap) |
| Yeniden ifade | 22–52 puan düşüş; VLA-Adapter −51,9 | 2603.28301 (LIBERO-Para) |
| `smolvla_libero` yeniden ifade | eğitim cümlesi 40/40; yeniden ifade 50/160 | lerobot#4548 `hakemsiz` |
| GR00T-N1.6 | uzamsal talimatta iyi, anlamsal talimatta neredeyse tamamen başarısız | 2604.18000 |

## 4. Çok dilli (Türkçe hiçbirinde yok)

| Model | EN | Diğer diller | Not | Kaynak |
|---|---|---|---|---|
| OpenVLA-OFT | 97,1 | 50,8–65,3 | Goal'da ZH 9,8 | 2606.11906 |
| π0.5 | 96,9 | 55,4–61,2 | Goal'da göreli −78 … −88,5 | 2606.11906, 2606.15714 |
| Qwen3-VL + OFT başı | — | ZH −7; diğerleri −39 … −49 (göreli) | omurga dili biliyorsa açık küçük | 2606.15714 |
| Cosmos3 (Yunanca eklenmiş) | ~96 | EL 48,6–80,2 (3 tohum) | iki dilli eğitim en iyi kol | 2609.07470 |
| SmolVLA | — | — | **iki çok dilli çalışmada da test edilmemiş** | 04_C |

## 5. MahutKol için okuma `[Çıkarım]`

- **Tablonun en güvenilir satırı 2606.08881** (bağımsız, düşük maliyetli kol, insan teleopu). Orada ACT ≈ SmolVLA, π0.5 belirgin önde; dil/renk seçimi gerektiren görevde hepsi çöküyor. Bizim görevimiz tam o türden.
- **Model değiştirmek şu an sorunu çözmez** (02_A §5 ile aynı). LIBERO'da 95+ alan modeller de dil testlerinde (§3) tek haneye düşüyor. Önce F1 (yürütme ufku) ve held-out ölçümü.
- **Değiştirilecekse adaylar:** π0.5 (bağımsız kıyasta en iyi; ama yerelde çıkarım yok, Modal maliyeti yüksek, bütçe kısıtı geçerli) ve Evo-1 (8 GB'a sığan tek güçlü aday; dil sağlamlığı ölçülmemiş, LeRobot'ta yok).
- **Paper için boşluk:** SmolVLA ve Türkçe çok dilli VLA çalışmalarında hiç yok. Omurganın dili bilmesi açığı belirliyor (Qwen3-VL ZH −7), bu yüzden Türkçe kolunda SmolVLA'ya karşı Qwen/Gemma tabanlı bir omurga kıyası anlamlı.
