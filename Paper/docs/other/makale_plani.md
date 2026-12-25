# Makale planı (tek makale, 2026-12-07)

Durum: kullanıcıyla kararlaştırıldı. Danışman hem Türkçe LIBERO sonucu hem gerçek kol istiyor, bu yüzden iki ayrı makale yerine **tek makale, tek hikâye**. Ayrıntılı eski plan: `yapilacaklar.md`; eşleyici fikri: `fikir_gorev_eslestirici.md`; sonuçlar: `result_tables.md`.

## Tek cümle
> VLA'lar Türkçe anlamıyor. Nedenini LIBERO'da gösteriyoruz, düzeltme yollarını karşılaştırıyoruz ve en iyisini gerçek kolda doğruluyoruz.

İki yarıyı birbirine bağlayan şey: **aynı yöntemler hem LIBERO'da hem gerçek kolda** test edilir. Gerçek kol ayrı bir proje değil, LIBERO sıralamasının gerçek dünyada tutup tutmadığının cevabıdır.

## Modeller (karar 2026-12-07)
**VLA-Adapter, X-VLA, π0.5.** SmolVLA ana kollardan çıkarıldı (en kırılgan; ayrı konektörü yok, GSR tek onarım noktası bulamadı). Elimizdeki SmolVLA sonuçları (`result_tables.md` B1–B3, B13) yalnız teşhis bölümünde destek olarak kalabilir.

Pratik not: VLA-Adapter (3,3 GiB) ve X-VLA (5,5 GiB) yerelde çalışıyor; π0.5 8 GB'a sığmıyor, her koşusu Modal'da (8 kol × 2 suite ≈ 1,3 $), önce maliyet söylenir.

## Bölümler

### 1. Teşhis (LIBERO, büyük ölçüde bitti)
- Doğrudan Türkçe 4 modelde de başarısız (K1 ≈ K9), tek kelime değişimi modelleri bozuyor, çeviri yalnız nesne adları korunursa çalışıyor (`result_tables.md` B1–B8).
- Ezberleme literatürle desteklenir, yeniden test edilmez: LIBERO-PRO (2510.03827), LIBERO-Plus (2510.13626), LIBERO-Para (2603.28301), LangGap (2603.00592).

### 2. Düzeltmelerin karşılaştırılması (LIBERO + Türkçe LIBERO-Para, ucuz)
Kollar:
- en iyi çeviri (K2);
- **eşleyici** (M1 çok dilli gömme en yakın komşu, M2 listeden seçen yerel LLM, reddetme);
- Türkçe bilen omurga;
- küçük Türkçe ince ayar (TR+EN karışık), tek eğitim kolu. Plandaki tahmin ~20 $; koşmadan önce maliyet yeniden hesaplanır.

Test kümeleri: LIBERO Goal/Spatial, LIBERO-Para'nın Türkçe çevirisi, LIBERO-Plus dil bozulmaları, gerekirse LangGap/LIBERO-PRO görev testi (eşleyicinin reddetmesi için). Küçük bir insan yazımı Türkçe test seti (HUM-TR). Ana sonuçlarda n = 50 (n = 10 hakemden geçmez).

### 3. Gerçek kol, temel prizma görevi
- Seçilen modellerden biri (VLA-Adapter veya X-VLA; karar açık) **önceden eğitilmiş tabandan** (LIBERO checkpoint'inden değil) kendi prizma verimizle eğitilir; önce simülasyon, sonra gerçek kol.
- Hiç ön eğitimsiz eğitim yapılmaz: model yalnız kendi cümlelerimizi ezberler, Türkçe hakkında bir şey göstermez.
- LIBERO'daki karşılaştırmanın aynısı: İngilizce, doğrudan Türkçe, çeviri, eşleyici, Türkçe eğitilmiş sürüm.
- Birkaç komut × 10–20 deneme gerçek kol bölümü için yeterli.
- **Komutlar serbest Türkçe olmalı**, şablon değil; yoksa kural tabanlı ayrıştırıcı (`speech/command_parser`) her şeyi yener.

## Eşleyicinin rolü: ana katkı değil, güçlü ucuz taban (2026-12-07)
`fikir_gorev_eslestirici.md` §9 açık soru 5'in cevabı.

**Daha önce yapıldı (fikir yeni değil):**

| Makale | Ne yaptı | Eksiği |
|---|---|---|
| Paraphrase Consensus Ek M (2610.19438) | İngilizce ifadeyi 10 eğitim cümlesinin en yakınına eşledi | Robot koşusu yok; yalnız İngilizce; Spatial'da %63–76 |
| Rephrase Before You Act (2610.10526) | LLM, robot koşularından çıkarılan kurallarla talimatı yeniden yazıyor | Serbest yeniden yazma, listeye bağlı değil; İngilizce; kurallar için koşu gerekiyor |
| VLA Grounder (2607.04517) | RL ile eğitilmiş VLM talimatı yeniden yazıyor | ~80 GPU saati eğitim; İngilizce |
| GSR (2608.02497) | Dil yolunu değiştirip yeniden eğitiyor | Her model için eğitim; İngilizce |

Hakem bunu "görev erişimi / niyet sınıflandırma" olarak görecek; 2610.19438 ayrıca "dağıtımda kapalı liste yok" itirazını zaten yapıyor.

**Bizdeki yeni olan:** Türkçe girdi → İngilizce liste (dördü de İngilizce → İngilizce); listeden seçen LLM (M2); reddetme ("anlamadım", dördünde de yok); kapalı çevrimde robotla ölçüm; insan yazımı Türkçe test. Gerçek ama bilinen parçaların birleşimi.

**Değerlendirme:**
- Mühendislik olarak iyi: ucuz, eğitimsiz, LIBERO'da büyük ihtimalle güçlü, çeviriyi geçmesi beklenir (modeller birebir cümle istiyor, eşleyici hep birebir cümle veriyor).
- Ana katkı olarak zayıf: Türkçe VLA yapmıyor, Türkçeyi modelden saklıyor; yalnız listedeki görevleri yapabilir; fazla kolay (~%100) çıkabilir.

**Makaledeki rolü:** Türkçe eğitilmiş modelin geçmesi gereken çıta. Hikâye: çeviri bazen çalışır → eşleyici bilinen görevlerde eğitimsiz çalışır → yalnız Türkçe eğitilmiş model listede olmayanı (yeni birleşimler, LangGap görevleri, gerçek kol komutları) yapabilir. Eşleyicinin reddetmesi sınırını gösterir.

**Adım 1'in içeriği (0 $, robotsuz, ~1–2 gün yerel iş):**
1. LIBERO-Para'yı Türkçeye çevir (görev başına çok ifade).
2. M1 ve M2'yi çalıştır, doğru cümleyi seçme oranını ölç; zor kısım Spatial.
3. LangGap'in yeni görevlerini ver, eşleyicinin reddettiğini kontrol et.
4. Doğruluk ~%100 ise eşleyici basit taban olur, devam edilir; bir yerde (Spatial, insan yazımı Türkçe) belirgin başarısızsa raporlanacak ilginç bir sonuç var.

## Bu makaleye girmeyenler
- **Karmaşık görev:** ileriki iş ya da ikinci makale (aylar sürer, makale buna muhtaç değil).
- **Ön eğitimsiz eğitim:** yukarıdaki nedenle.

## Neden kabul edilebilir
- **Yeni:** ilk Türkçe VLA değerlendirmesi, Türkçe dışı bir dilde düzeltme yollarının ilk karşılaştırması, insan yazımı Türkçe test.
- **Kıyaslanabilir:** LIBERO ve LIBERO-Para sayıları literatürle karşılaştırılabilir.
- **Gerçek:** gerçek kol sonucu robotik yayın yeri için önemli; danışmanın istediği iki parça da var.
- **Bütçeye sığar:** LIBERO kısmı ince ayar (~20 $) dışında ~0–5 $; gerçek kol kısmı mevcut prizma hattını kullanır.

## Riskler
- Gerçek kol kısmı en yavaş: yeni kolla veri, 25 mm nesneler. Veri toplama LIBERO işiyle **paralel** başlamalı, sonra değil.
- Prizma komutları şablonlu kalırsa ayrıştırıcı kıyası makaleyi zayıflatır.

## Sıra
1. **Adım 1: dört düzeltme kolu, LIBERO'da, üç modelle (VLA-Adapter, X-VLA, π0.5).** Kullanıcı "başla" deyince başlanır.

   | Kol | Eğitim | Kaynak / not |
   |---|---|---|
   | Çeviri (en iyi çevirmen) | yok | mevcut K2 kolları (`result_tables.md` B2, B4, B8) |
   | Eşleyici (M1 gömme, M2 listeden seçen LLM, reddetme) | yok | önce çevrimdışı doğruluk testi, yukarıda "Adım 1'in içeriği" |
   | 2606.11906 tarzı kaydırma | yok | ara katman gizli durumu İngilizce referansların en yakın komşularına kaydırılır (ACL 2026; Türkçe denenmemiş) |
   | **Bizim eğitilmiş Türkçe adaptör** | küçük, ucuz | VLA donuk; küçük bir katman Türkçeyi bilinen İngilizce görev cümlelerinin uzayına eşler; yalnız TR–EN cümle çiftleriyle eğitilir (`fikir_gorev_eslestirici.md` §8 madde 6, "Tasarım B") |

   Test: LIBERO Goal/Spatial + Türkçe LIBERO-Para; ana sonuçlarda n = 50. π0.5 koşuları Modal'da, önce maliyet.
2. LIBERO'da küçük Türkçe ince ayar (TR+EN karışık) ve omurga kolu.
3. Paralel: yeni kolla prizma verisi toplama.
4. Sonda gerçek kol koşuları.
