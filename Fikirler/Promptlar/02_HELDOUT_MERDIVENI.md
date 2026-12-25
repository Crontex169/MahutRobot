Görev: MahutKol held-out merdiveni (H1/H2/H3) ve kayıt/değerlendirme tohum ayrımı.

## Bağlam (önce oku)
- `CLAUDE.md`, `YAPILANLAR.md` (komut katmanı bölümü), `src/mahut_kol/commands/`, `configs/commands/heldout_commands.json`.
- Plan: `/home/deniz/Ortak/MahutKol/Fikirler/IYILESTIRME_PLANI.md` §1 (Held-out kararı) ve §3 Faz 1 madde 1 ve 6; `/home/deniz/Ortak/MahutKol/Fikirler/Arastirma/00_OZET.md` madde 3 ve `Fikirler/Arastirma/Firsatlar.md` F3. `Fikirler/` git'te izlenmiyor; worktree'de bu mutlak yollardan oku.
- Sorun: mevcut 30 held-out komutunun hepsinde (manipüle nesne, referans) çifti eğitimde de geçiyor; iyi skor kompozisyonel genelleme kanıtı olmaz.
- Not: yakında yeni kol modeli gelecek; bu iş robottan bağımsız (yalnız komut uzayı). Veri üretme.

## Yapılacaklar
1. `configs/commands/heldout_ladder_v1.json` (mevcut `heldout_commands.json`'a **dokunma**):
   - H1: mevcut 30 komut.
   - H2: eğitimde hiç görülmeyen (manipüle nesne, referans) çiftleri; bu çiftlerin tüm yönleri eğitimden çıkar.
   - H3: eğitimde hiç manipüle edilmeyen nesne(ler) (referans olarak görülebilir).
   - Seçim deterministik (sabit tohum) ve dosyada gerekçesiyle birlikte. Kurallar: her nesne, renk, şekil ve yön eğitimde manipüle nesne ya da referans olarak yeterince temsil edilmeli; geçerli komut kuralları (`envs/multi_shape_task.py`: prizma referans + TOP geçersiz, 336 geçerli) korunur. Eğitim kapsamının ne kadar düştüğünü raporla (plan ~%30 tahmin ediyor; çok fazlaysa H3'ü küçült ve söyle).
2. `commands/`: merdiveni yükleyen fonksiyon (ör. `load_heldout_ladder` → seviye → komut anahtarları); `BalancedCommandQueue` tüm seviyeleri eğitimden dışlayabilsin. Eski `load_heldout` davranışı ve mevcut kuyruk durum dosyaları bozulmasın (geriye uyum).
3. `scripts/generate_scripted_demos.py` ve `scripts/record_vla_demos.py`: `--heldout-ladder <yol>` ile merdiveni dışla (varsayılan: mevcut davranış). Yalnız komut seçimi kısmına dokun, scripted politika/robot koduna dokunma.
4. `scripts/validate_dataset.py`: sızıntı raporu seviye seviye (H1/H2/H3 ayrı).
5. Tohum ayrımı: kayıt ve değerlendirme tohum aralıklarını tek yerde sabitle (ör. `commands/` içinde sabitler; kayıt `[0, 1e6)`, değerlendirme `[1e6, 2e6)` gibi) ve kayıt betiklerinde kullan; çakışma varsa uyar.

**Dokunma:** `scripts/eval_policy.py`, `scripts/open_loop_check.py` (paralel sohbet orada çalışıyor). Eval tarafı entegrasyonu ayrı iş; sen yalnız eval'in çağıracağı fonksiyonu ve tohum sabitlerini hazırla, nasıl bağlanacağını raporda yaz.

## Kurallar
- Dal: `feat/heldout-merdiveni` (main'den). Conventional commits. `pytest tests/` geçmeli; merdiven için testler: seviyeler ayrık, eğitim kümesiyle kesişim yok, her nesne/yön temsil ediliyor, deterministik, eski held-out yolu aynı sonucu veriyor.
- `~/vla_data` altındaki hiçbir şeyi değiştirme. `Side_project/`'e dokunma. Push/merge yok.

## Teslim
`/home/deniz/Ortak/MahutKol/Fikirler/Raporlar/02_heldout_merdiveni.md`: seviye başına komut sayısı, eğitim komut sayısı (336'dan kaçı kaldı), kapsama tablosu, seçim gerekçesi, eval entegrasyonu için yapılacaklar. `YAPILANLAR.md`'ye bölüm ekle (dalda).
