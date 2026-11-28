# Türkçe robot talimatı yazım kılavuzu

Bu çalışmaya yardım ettiğin için teşekkürler! Yaklaşık **1–1,5 saat** sürer.

## Ne yapıyoruz?
Bir robot kolu Türkçe komutlarla çalıştırmayı deniyoruz. Robotun kendi başına öğrenmediği, **gerçek insanların yazdığı** Türkçe komutlara ihtiyacımız var. Senin yazdıkların yalnızca **test** için kullanılacak, robot bunları eğitimde hiç görmeyecek.

## Sana gelecekler
- `gorevler/` klasörü: her görev için **bir başlangıç görüntüsü** ve **bir video**. Videoda robot görevi baştan sona yapıyor.
- `cevap_<adın>.csv`: dolduracağın tablo.

## Ne yapacaksın?
Her görev için:
1. Önce görüntüye, sonra videoya bak. Robotun ne yaptığını anla.
2. Yanındaki birine **aynı işi yaptırmak için ne söylerdin?** Onu yaz.
3. Her göreve **2 farklı komut** yaz:
   - **Komut 1:** Doğal, günlük hâlinle.
   - **Komut 2:** Aynı anlamda ama farklı kelimelerle ya da farklı bir cümle yapısıyla.

## Kurallar
- ✅ Türkçe karakterleri (ç, ğ, ı, ö, ş, ü) normal kullan. Telefonda nasıl yazıyorsan öyle yaz, sorun yok.
- ✅ Kısa olsun: bir ya da iki cümle.
- ✅ Nesneyi gördüğün gibi adlandır ("kase", "çanak", "kap" hepsi olur).
- ✅ Devrik cümle, günlük dil, "şunu şuraya koy" gibi doğal ifadeler serbest. Doğal olan her şey iyi.
- ❌ İngilizce bir talimatı çevirme, internetten ya da bir yapay zekâdan yardım alma. Senin kendi cümlen lazım.
- ❌ Diğer yazarlarla konuşup cümleleri birbirine benzetme.
- ❌ Robotun nasıl hareket edeceğini tarif etme ("kolu 30 derece çevir" gibi). Yalnızca **ne yapılacağını** söyle.
- ❌ Videoda olmayan bir şey ekleme.

## Örnek
Videoda robot bir kaseyi alıp ocağın üstüne koyuyor:

| gorev_id | komut_1 | komut_2 |
|---|---|---|
| ornek | Kaseyi ocağın üstüne koy | Şu kaseyi alıp ocağa bırakır mısın |

Kötü örnekler:
- "Put the bowl on the stove": İngilizce.
- "Kase": eksik, ne yapılacağı belli değil.
- "Kolunu uzat, kaseyi tut, sola dön…": hareket tarif ediyor.

## Tablo biçimi
`cevap_<adın>.csv` dosyasında şu sütunlar var: `gorev_id, komut_1, komut_2, not`

- `not` isteğe bağlı. Görev belirsizse ya da videoyu anlamadıysan buraya yaz.
- Görevi anlamadıysan komut sütunlarını boş bırak, uydurma.

## Sesli kısım (isteğe bağlı, ayrıca haber vereceğiz)
Yazdığın komutları sesli de okuman istenebilir:
- Telefonla, sessiz bir odada, normal konuşma hızında, her komut ayrı bir dosya olsun.
- Dosya adı: `<gorev_id>_<1|2>.wav` (ya da .m4a).

## Gizlilik
- Adın yalnızca dosyaları karıştırmamak için kullanılır. Makalede yazarlar "Yazar 1, Yazar 2" diye anılır.
- Ses kayıtları yalnızca bu araştırmada kullanılır. Kaydın yayınlanan bir veri kümesine girmesini istemiyorsan `not` sütununda belirt.

Sorun olursa bize yaz. Teşekkürler! 🙏
