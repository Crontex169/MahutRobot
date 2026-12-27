# MahutKol: Şimdiye Kadar Neler Yaptık? (Kısa Özet)

*18 Aralık 2026 itibarıyla. Ayrıntı, sayı ve dosya yolları için: `BULGULAR_RAPORU.md`.*

## Proje ne?

Kendi tasarladığımız bir robot kolumuz var: beş eklemli bir kol ve ucunda nesne tutan bir kıskaç. Amacımız bu kola **Türkçe komutla** iş yaptırmak. Örneğin "kırmızı küpü yeşil silindirin sağına koy" dediğimizde kol küpü alıp doğru yere bıraksın.

Bunun için kolu bir yapay zekâ modeli yönetiyor. Bu tür modellere **VLA** (görme-dil-eylem modeli) deniyor. Model kameradan sahneyi görüyor, talimatı okuyor ve kolun nasıl hareket edeceğine karar veriyor. Modeli önce bilgisayardaki simülasyonda eğitip deniyoruz, sonra gerçek kola taşıyacağız.

Projenin yanında bir de makale çalışması yürüyor. Sorusu şu: **Bu modeller Türkçe anlıyor mu? Anlamıyorsa en kolay nasıl düzeltilir?**

## Neler yapıldı?

### 1. Robot kolunun simülasyonu

Kolun bilgisayar modelini çıkardık ve bir fizik simülasyonuna yerleştirdik. Kolun tasarımı birkaç kez değişti, şu an üçüncü sürümdeyiz. Simülasyonu gerçeğe yaklaştırdık: motorların gerçek gücü ve hızı, kolun kendi ağırlığı da hesaba katılıyor. Kolun nereye uzanabildiğini, ne kadar yük taşıyabildiğini ve omza bir yay eklemenin yükü ne kadar azalttığını da ölçtük.

### 2. Görev

Masada küp, silindir ve üçgen prizmadan oluşan, kırmızı, yeşil ve mavi renklerde 9 nesne var. Kol bir nesneyi alıp başka bir nesnenin önüne, arkasına, sağına, soluna ya da üstüne koyuyor. Toplam 336 farklı komut mümkün. Sahneyi biri tepede, biri kolun ucunda iki kamera görüyor.

### 3. Veri toplama

Modelin öğrenmesi için örnek hareketler gerekiyor. Bunları iki yolla topluyoruz:
- **İnsan kolu uzaktan yönetiyor (teleoperasyon):** telefonla (telefonu havada hareket ettirerek) ya da oyun kumandasıyla.
- **Bilgisayar kendisi yapıyor:** kolun hareketini matematiksel olarak hesaplayan otomatik bir program. Bu program görevleri yaklaşık %93 oranında başarıyla yapıyor.

Toplanan veri, robot yapay zekâsında yaygın kullanılan bir formatta kaydediliyor.

### 4. Türkçe sesli komut

Mikrofondan gelen Türkçe konuşmayı yazıya çeviren ve içinden "hangi nesne, nereye" bilgisini çıkaran bir sistem yazdık. Türkçedeki ekleri de anlıyor ("küpü", "silindirin sağına" gibi). Sistem tamamen bilgisayarın içinde çalışıyor, internet gerektirmiyor.

### 5. Eğitim altyapısı

Modelleri bulutta, kiralık güçlü bilgisayarlarda (Modal, Colab) eğitecek sistemi kurduk. Arkadaşlar sırayla, her biri kendi ücretsiz kredisiyle eğitimi kaldığı yerden devam ettirebiliyor. Bütün bu altyapıyı kısa deneme eğitimleriyle test ettik. Ancak **asıl eğitim henüz yapılmadı**.

### 6. Makale: Modeller Türkçe anlıyor mu?

Bu soruyu robot araştırmalarında yaygın kullanılan hazır bir test ortamında (LIBERO) denedik. Hazır, İngilizceyle eğitilmiş dört farklı modele aynı görevleri Türkçe talimatla verdik.

**Bulduklarımız:**
- **Doğrudan Türkçe hiç işe yaramıyor.** İngilizcede neredeyse her görevi yapan modeller, Türkçe talimatla neredeyse hiçbirini yapamıyor. Modele Türkçe talimat vermek, **yanlış görevin** talimatını vermekle aynı sonucu veriyor; yani model Türkçeyi hiç okuyamıyor.
- **Türkçeyi İngilizceye çevirmek kısmen işe yarıyor.** Çeviri, nesne adlarını modelin eğitimde gördüğü kelimelerle verirse işe yarıyor. Örneğin "bowl" (kase) yerine "case" ya da "stove" (ocak) yerine "oven" dediğinde model şaşırıyor. Yani modeller dili gerçekten anlamıyor, eğitimde gördükleri cümleleri **ezberlemişler**.
- **Bizim çözümümüz, "eşleyici", en iyi sonucu verdi.** Türkçe komutu, modelin zaten bildiği İngilizce cümlelerden en uygun olanına eşleyen küçük bir ön katman yaptık. Modelin kendisine hiç dokunmadan, aynı Türkçe cümlelerle başarı %2'den %81'e çıktı. Henüz çözülmeyen kısım şu: eşleyici, bilmediği bir komut gelince "anlamadım" demeyi tam olarak beceremiyor.

Bu iş için konuyla ilgili 100'den fazla makale tarandı. Hiçbirinde Türkçe yok; bu alanda ilk çalışma biz olabiliriz.

### 7. Gerçek kola bağlantı

Kolu süren kartı (ESP32) programladık. Tek bir motorla bilgisayar ile kol arasındaki bağlantıyı uçtan uca çalıştırdık: komut gönderme, motorun açısını okuma ve ayar yapma çalıştı. Diğer motorların bağlanması bekliyor.

### 8. Kullanıcı deneyi (yan proje)

Ayrı bir çalışmada, açık kaynak bir robot kolunu simülasyonda üç farklı yolla yönettirdik: oyun kumandası, telefon ve el hareketini gören web kamerası. 8 kişi katıldı; her biri her yöntemle küp taşıma görevini yaptı, sonra anket doldurdu.
- **Telefon** en kullanışlı bulundu ve nesneyi en az düşüren yöntem oldu.
- **Kumanda** en hassas yerleştirmeyi yaptı ama nesneyi en çok düşürdü.
- **Kamera** en yorucu ve en zor yöntem oldu.

Bu deneyden sonra telefonla kontrol, ana projeye de taşındı.

## Henüz yapılmayanlar

- Yeni kolla büyük veri toplanması ve modelin asıl eğitimi.
- Gerçek kolun tamamen kurulması: bütün motorlar, ayar ve gerçek nesneler.
- Gerçek insanların yazdığı Türkçe komutlardan bir test seti. Bunun için arkadaşlardan yardım isteyeceğiz; yazım kılavuzu hazır.
- Eşleyicinin "anlamadım" diyebilmesi ve diğer modellerde de denenmesi.
- Türkçe sesli komutun gerçek mikrofonla düzenli test edilmesi.

## Sırada ne var?

1. Makale tarafında düzeltme yöntemlerini (çeviri, eşleyici, küçük bir Türkçe eğitim) üç modelde karşılaştırmak.
2. Aynı anda yeni kolla simülasyonda veri toplamaya başlamak.
3. En iyi yöntemi sonunda gerçek kolda denemek.

---

*Bütçe notu: Bulut eğitimi için ayda yaklaşık 30 dolarlık ücretsiz kredi kullanıyoruz. Şimdiye kadar yalnızca 2 dolar civarı harcandı; deneylerin çoğu kendi bilgisayarımızda ücretsiz yapıldı.*
