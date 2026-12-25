# Paper/: önce buraya bak

Türkçe talimatla LIBERO deneyleri (`Paper/`). Aşağıdaki yollar `Paper/`e görelidir. Kurulum ve çalıştırma: `Paper/README.md`. **Bir soruna, deneye veya araştırmaya başlamadan önce bu sayfadaki sıraya göre bak:** cevap ya da eski bir sonuç büyük ihtimalle zaten bir yerde yazılı.

## Bakma sırası

1. **Bu sayfa**: hangi soru hangi dosyada; "çözülmüş sorunlar" listesi aşağıda.
2. **Özetler**: `docs/other/kaynak_katalogu.md` (109 makale, ★ önem, 1–2 cümle) → `docs/other/makale_notlari.md` (her makale için kısa önemli notlar).
3. **Tam metin** (yalnızca ayrıntı gerekirse): `docs/other/kaynaklar/<arxiv_no>.txt`, git dışı, yalnızca bu makinede.
   ```bash
   grep -il "libero-pro\|xxx" docs/other/kaynaklar/*.txt      # hangi makalede geçiyor
   grep -n -i "blank instruction" docs/other/kaynaklar/2510.13626.txt
   ```
4. Hiçbirinde yoksa araştır, sonra sonucu ilgili dosyaya ekle (makale → katalog + notlar, sorun → aşağıdaki liste).

## Hangi soru nerede

| Soru | Dosya |
|---|---|
| Hangi makale var, ne diyor? | `docs/other/kaynak_katalogu.md`, `docs/other/makale_notlari.md` |
| Okunan makalelerden çıkan ayrıntılı dersler | `docs/other/literatur.md` (§A–F) |
| Ana fikir (Türkçe komut → bilinen görev cümlesi, VLA yeniden eğitilmez) | `docs/other/fikir_gorev_eslestirici.md` |
| **Makale planı (tek makale: LIBERO + gerçek kol, 2026-12-07)** | `docs/other/makale_plani.md` |
| Plan, kararlar, açık sorular, bütçe sırası | `docs/other/yapilacaklar.md` |
| Aşama 1 kurulumu, kollar (K0, K1, K2_*, K9, SC_*, empty) | `docs/other/ASAMA1.md` |
| Hangi VLA'lar neden seçildi | `docs/other/vla_aday_secimi.md`, `../Fikirler/Raporlar/06_vla_karsilastirma.md` |
| Danışman sunumu | `docs/other/SUNUM_NOTLARI.md` |
| Talimat yazanlara kılavuz | `docs/real/TALIMAT_YAZIM_KILAVUZU.md` |
| **Bütün sonuç tabloları tek dosyada** (literatür + bizim, kısa açıklamalı) | `docs/other/result_tables.md` |
| **Sonuçlar (başarı oranları)** | `results/real/libero_summary.csv`; çeviri karşılaştırması `results/real/translation/summary.csv` |
| **Eşleyici çevrimdışı testi** (LaBSE / e5 / Qwen, doğruluk + reddetme) | `result_tables.md` B14; ham `results/real/matcher_offline/summary.csv`; kod `scripts/real/matcher.py` |
| **Türkçe LIBERO-Para kapalı çevrim** (PARA_EN/TR/TR2EN/MATCH) | `result_tables.md` B15; ham `results/real/libero_para/`; kod `scripts/real/para_{tr,sample,arms}.py`, `para_runs.sh` |
| Değerlendirme kodu | `scripts/real/libero_eval.py` (kollar, talimat eşlemesi), `scripts/real/modal_libero.py` (Modal), `scripts/real/summarize_results.py` |
| Talimat verisi | `data/real/libero_<suite>_{tr,tr2en,en_wrong,tr_wrong}.json`, çevirmen çıktıları `data/real/tr2en/`, Türkçe LIBERO-Para `data/real/libero_goal_para_tr.json` + örneklem `data/real/para/`, LangGap Türkçesi `data/real/langgap_ext_tr.json` |
| arXiv HTML → metin | `scripts/other/arxiv_html_to_text.py` |

## Çözülmüş sorunlar / bilinen tuzaklar

- **Talimat anahtarı:** `libero_eval.py` görev dosyası adını (`task_description`) anahtar olarak kullanıyor. Bazı LIBERO çatalları BDDL'deki yeniden yazılmış `(:language ...)` alanını okuyor ve SmolVLA'yı düşürüyor (CoBoVLA uyarısı); bizde sorun yok (2026-12-04 doğrulandı).
- **`empty` kolu** `libero_eval.py`'de tanımlı ama hiç koşulmadı; `libero_summary.csv`'de sonucu yok.
- **arXiv API "Rate exceeded"** verebiliyor: başlık/tarih/özet doğrulamak için `https://arxiv.org/abs/<id>` sayfasındaki `citation_title`, `citation_date`, `citation_abstract` meta etiketlerini kullan.
- **Tam metin:** `https://arxiv.org/html/<id>` + `scripts/other/arxiv_html_to_text.py`; HTML yoksa PDF + `pdftotext -layout`.
- **LIBERO-PRO (2510.03827) v2** sonuçları yalnızca şekil olarak veriyor; tablolar için v1 (`kaynaklar/2510.03827v1.txt`).
- **LangGap'teki SmolVLA özgün süit sayıları (17/44/50/41) şüpheli**; SmolVLA Goal referansı için 2608.21407 (84.7 ± 3.7) veya kendi K0'ımız.
- **Yerel LeRobot video okuma:** torchcodec FFmpeg'i bulamıyor, `video_backend="pyav"` kullan.
- **Modal:** her işten önce maliyeti söyle; aylık bütçe 30 USD.
- **Koşunun gerçekten doğru talimatı kullandığını doğrulamak:** yerel log'da `[instruction] '<en>' -> '<verilen>'` satırları, Modal'da `results/real/libero_modal/<etiket>/*.json` içindeki `instruction` alanı; JSON eşlemesiyle karşılaştır. 2026-12-03'te 48 koşu denetlendi (`../Fikirler/Raporlar/06_vla_karsilastirma.md` §8). `eval_info.json` talimatı kaydetmiyor.
- **X-VLA** (`lerobot/xvla-libero`) `--env.control_mode=absolute` ister (`run_arms.sh`'a `EXTRA=...`); yoksa eylemler delta sayılır.
- **π0.5** 8 GB'a sığmıyor (bf16 ağırlık 6,96 GiB), NF4 sürümü HF'de yok; Modal'da `PAPER_POLICY=lerobot/pi05_libero_finetuned_v044 ... --group --extra=--policy.compile_model=false` (tam 8 kol × 2 suite ≈ 1,3 $). Kapılı PaliGemma tokenizer'ı yerel önbellekten imaja kopyalanıyor.
- **VLA-Adapter** LeRobot'ta yok: ayrı venv `~/.venvs/vla_adapter`, sarmalayıcı `scripts/real/vla_adapter_eval.py`; spatial en çok adım 220 (repo), 280'e çıkarmak sonucu değiştirmedi.
- **Disk:** HF önbelleği `/home/deniz/Ortak/hf_cache`'te, `~/.cache/huggingface` oraya sembolik bağ (2026-12-03).
- **n = 50 sonuçları** `results/real/libero_n50/`, 280 adım kontrolü `results/real/libero_s280/`.
- `results/real/libero_modal/oracle_v1_INVALID/` adından da anlaşılacağı gibi geçersiz koşu; kullanma.
- **Türkçe LIBERO-Para çevirmeni:** NLLB en→tr "bowl"u jar/tray, "stove"u oven yaptı; bu yüzden `para_tr.py` TranslateGemma + sözlük kullanıyor.
- **LIBERO-Para koşuları yarıda kalırsa:** `para_runs.sh` kaldığı yerden sürer (X-VLA görev başına, VLA-Adapter bölüm başına kaydeder). 2026-12-18 itibarıyla X-VLA PARA_TR2EN görev 6 yarım, 7–9 koşulmadı (`result_tables.md` B15).
- **Tüm depo için tek özet:** `../BULGULAR_RAPORU.md` (kök dizin).
