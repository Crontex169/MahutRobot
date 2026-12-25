# C. İngilizce dışı dil desteği ve Türkçe

> 1–4. başlıklar araştırma aşamasının, 5. başlık ("MahutKol için anlamı") fikir yürütme aşamasının ürünüdür.
> Etiketler: `[Kaynak]` · `[Sonraki çalışma]` · `[Çıkarım]`. Erişim: **TM** tam metin, **Ö** özet.

## 1. Temel kaynaklar

**When Does Language Matter?** — Dong, Han, Niu, Zhu, Che, ACL 2026 Main (long.2066), [arXiv:2606.11906](https://arxiv.org/abs/2606.11906) (TM)
- LIBERO talimatlarını on dile çevirir: İngilizce, Çince, Fransızca, Japonca, Korece, İspanyolca, Portekizce, Arapça, Tayca, Vietnamca. **Türkçe yok.** Modeller OpenVLA-OFT ve π0.5. `[Kaynak]`
- Tablo 2 ortalamaları (başarı %): OpenVLA-OFT İngilizce 97,1; diğer diller 50,8–65,3. π0.5 İngilizce 96,9; diğer diller 55,4–61,2. `[Kaynak]`
- Etki adımlar arasında eşit dağılmıyor: bazı adımlar dile çok duyarlı ve hataların çoğunu oluşturuyor. `[Kaynak]`
- Adım düzeyli gösterim hizalaması OpenVLA-OFT'de 62,6–70,9'a çıkarıyor; ortalama hizalama daha zayıf. `[Kaynak]`
- Sınır: Yalnız LIBERO; SmolVLA değerlendirilmemiş.

**Beyond English** — H. Chen ve ark., 2026, [arXiv:2606.15714](https://arxiv.org/abs/2606.15714) (TM)
- LIBERO ve SimplerEnv çevirileri; π0.5, OpenVLA-OFT, Cosmos Policy, ABot-M0, Qwen-VL tabanlı aileler. `[Kaynak]`
- Bulgular: (1) Temeldeki VLM çok dilli olsa da boşluk var; Çince gibi VLM ön eğitiminde bulunan dillerde görece iyi. (2) Görsel girdisi neredeyse aynı olan LIBERO-Goal'de boşluk en büyük. (3) İngilizce anahtar sözcük içeren kod karışımı boşluğu azaltıyor. (4) GR00T ve π tarzı eylem başları FAST tarzından daha sağlam. `[Kaynak]`
- Yöntem MPCA: çok dilli temsilleri ana bileşen uzayında hizalayan ince ayar. Çok dilli VQA + robotik birlikte eğitim sıralı ince ayardan iyi. `[Kaynak]`
- İki hata modu: talimatı yanlış anlama; anlayıp yanlış yürütme. `[Kaynak]`

**AllmAN** — TU Darmstadt, Almanca VLA, teknik rapor (arama sonucundaki [bağlantı](https://www.ias.informatik.tu-darmstadt.de/uploads/Team/MaximilianTölle/AllmAN_A_German_Vision_Language_Action_Model.pdf) 2026-11-09'da 404 döndü; **doğrulanamadı**, yalnızca arama özetinden)
- Eğitim verisi makine çevirisiyle Almancaya; Almanca talimatları DeepL ile İngilizceye çevirmenin performansı %64'e geri getirdiği bildiriliyor. `[Kaynak, doğrulanamadı]`

**COMFORT** — Zhang ve ark., 2024, [arXiv:2410.17385](https://arxiv.org/abs/2410.17385) (TM). 109 dil; çok dilli referans çerçevesinde İngilizce uzlaşımı diğer dillere baskın. `[Kaynak]` Tablo 10 (dil başına ortalama kosinüs bölge hatası, küçük daha iyi uyum): İngilizce Intrinsic 50,9 / Egocentric Ref 35,8 / Rot 57,3 / Tran 53,7; Türkçe Intrinsic 55,3 / Egocentric Ref 33,6 / Rot 56,3 / Tran 50,8. Bu VLM kıyasında Türkçe İngilizceye yakın bir desen gösteriyor; ama bu politika başarısı değildir ve Türkçe talimatın VLA'da nasıl davranacağını söylemez. `[Kaynak + Çıkarım]`

**TRCaptionNet / TRCaptionNet++** — Yıldız, Memiş ve ark., TJEECS, [vol 31/6](https://journals.tubitak.gov.tr/elektrik/vol31/iss6/11/), [vol 33/5](https://journals.tubitak.gov.tr/elektrik/vol33/iss5/10/) (yalnızca kayıt sayfası). Türkçe görüntü altyazılama; TasvirEt ve Türkçe MS COCO. Robotik değil. `[Kaynak, kayıt]`

**TrCLIP** (Türkçe metin kodlayıcıyı CLIP uzayına eşleme): arama özetinde 2,5M çift ve sıfır atış değerleri görüldü, ancak birincil kaydını açamadım; **doğrulanamadı**, sayılar burada kullanılmadı.

**SmolVLM2 model kartı** — [HF](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct): dil etiketi yalnızca `en`; veri kümeleri The Cauldron, Docmatix vb. `[Kaynak]` `lerobot/smolvla_base` da `en`. `[Kaynak]`

**Whisper Türkçe:** bkz. D §1.1.

## 2. Eksikler ve kötü olduğu yerler

- Çeviri edilmiş talimatlarda %30–50 düşüş (OpenVLA-OFT ve π0.5, LIBERO). `[Sonraki çalışma]`
- Görsel girdi aynı, talimat ayırt ediciyse boşluk büyür (LIBERO-Goal). `[Sonraki çalışma]` Bu, aynı sahnede birden fazla komutun geçerli olduğu görevlerde dil zayıflığının daha çok açığa çıkacağını düşündürür. `[Çıkarım]`
- Çok dilli VLM kullanmak boşluğu kapatmıyor: temel eğitimdeki İngilizce ağırlıklı eylem hizalaması sorun. `[Sonraki çalışma]`
- Türkçe için: Türkçe talimatla VLA ölçümü **bulamadım**. Sorgular (Arama Günlüğü): "Turkish vision-language-action", "Turkish robot instruction following VLM", "agglutinative language VLA", "multilingual CLIP SigLIP Turkish". İki ana çok dilli VLA çalışmasının (2606.11906, 2606.15714) tam metinlerinde "Turkish" geçmiyor. COMFORT'ta Türkçe satırı var ama VLA değil VLM referans çerçevesi ölçümü. `[Çıkarım]`
- Sondan eklemeli yapı VLM tokenizasyonuna etkisi: Doğrudan VLA ölçümü bulamadım. Hipotez olarak eklerin alt token sayısını artırabileceği düşünülebilir, ama bu **kanıtlı değil**. `[Çıkarım]`

## 3. Çözüm girişimleri

| Yaklaşım | Çalışma | Sonuç | Açık |
|---|---|---|---|
| Çeviri katmanı | AllmAN (geri çeviri %64; doğrulanamadı) | Dil anlama sorununa işaret | Çeviri hatasını ayrı ölçen çalışma bulamadım |
| Çıkarımda temsil hizalama | 2606.11906 adım düzeyli | Baseline'dan birkaç puan-on puan iyi, İngilizceye dönmüyor | Hâlâ %60'lar |
| Çok dilli eğitim / MPCA | 2606.15714 | Boşluk azalıyor | Ek veri veya etiket gerekir; dil çeşitliliği |
| Anahtar sözcük kodu karışımı | 2606.15714 Finding 3 | Düşüş daha küçük | Karışık dille kullanıcı deneyimi |
| Kural tabanlı ayrıştırma ile İngilizce kanonik şablon | Bulamadım (aynı yapıdaki hat için karşılaştırmalı ölçüm yok) | — | Bu desende ayrıştırıcı hatası ayrı ölçülmeli |

"Ham dil politikaya verilsin mi, ara çeviri/ayrıştırıcıdan geçsin mi?" sorusunu aynı koşullarda kıyaslayan bir yayın **bulamadım**. `[Çıkarım]`

## 4. GitHub taraması

Sınırlı sonuç: 2606.11906 ve 2606.15714 için resmi kod reposu aramamda çıkmadı; makalede bağlantı olup olmadığını ayrıca denetlemedim. Türkçe VLA reposu bulamadım.

| Repo / kaynak | Ne | Durum |
|---|---|---|
| [HF: mozilla CV Türkçe ve Türkçe Whisper fine-tune'ları](https://huggingface.co/selimc/whisper-large-v3-turbo-turkish) | ASR tarafı, D'de | Kart bildirimi |
| TrCLIP, TRCaptionNet ve Türkçe CLIP çevreleri | VLM tarafı; robotik değil | Tam kod bakılmadı |

**Yüzeysel kaldı:** Bu konuda Türkçeye özgü doğrudan çalışma bulunmadığı için GitHub taraması sınırlıdır.

## 5. MahutKol için anlamı

> İkinci aşama. **Bu başlıkta kanıt ince.** Türkçe için doğrudan VLA ölçümü bu aşamadaki aramalarda da çıkmadı (sorgular `Arama_Gunlugu.md`). Aşağıdaki Türkçe yargılar başka dillerden yapılan çıkarımlardır.

**Mevcut mimari, bu literatürün bulduğu riski baştan atlıyor.** Türkçe modele hiç ulaşmıyor (`commands/schema.py`). 2606.11906 ve 2606.15714'teki düşüşler İngilizce eğitilip başka dilde sorulan modeller için. Kural tabanlı ayrıştırıcı + İngilizce şablon deseni bu düşüşü ödemiyor; onun yerine ayrıştırıcı ve ASR hatasını ödüyor. Bu bedel ölçülebilir ve kapalı kümede düşük olması beklenir (→ F6). `[Çıkarım]`

**Bu nedenle "doğrudan Türkçe eğitim" önerilmiyor.** `smolvla_base` ve SmolVLM2 `en` etiketli; 2606.15714'e göre dil boşluğu temel VLM'in eğitim diline bağlı; MPCA tarzı hizalama ek eğitim ister; kullanıcıya görünen faydası yok. `[Çıkarım; gerekçeler başka dillerden]`

**Bu kanıtların sınırı.** SmolVLA iki çok dilli çalışmada da test edilmedi. Hiçbiri Türkçe veya sondan eklemeli bir dil içermiyor. COMFORT'taki Türkçe satırı VLM referans çerçevesi ölçüsüdür, politika başarısı değil. AllmAN ve TrCLIP doğrulanamadı, burada kullanılmadı.

**Küçük ama değerli bir boşluk var.** Eğitilmiş bir modele Türkçe talimatı doğrudan vermek kredi harcamaz ve "ayrıştırıcı katmanı gerçekten kazanç sağlıyor mu?" sorusunu sayıyla cevaplar (→ F9). Ön koşul: modelin İngilizce talimatı izlediği gösterilmiş olmalı; aksi halde fark ölçülemez.

**Yön çerçevesi sorunu Türkçe tarafına da taşınıyor.** `command_parser.py` "önüne" sözcüğünü FRONT'a eşliyor, FRONT ise kameradan uzak taraf. Kullanıcının beklentisi ölçülmeli (→ F4).
