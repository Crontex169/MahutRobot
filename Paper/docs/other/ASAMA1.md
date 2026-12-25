# Aşama 1: eğitimsiz kollar (0 $, yerel)

**Soru:** Hazır bir LIBERO checkpoint'i (İngilizceyle eğitilmiş), talimat Türkçe verilince ne yapıyor?

## Kurulum (bir kez)
Ana `~/.venvs/lerobot` ortamına dokunmamak için LIBERO, `Paper/.venv_libero` içine kuruldu. Bu venv, lerobot paketlerini bir `.pth` dosyası üzerinden görüyor. Kurmak için `Paper/` içinden:
```bash
BASE=$(~/.venvs/lerobot/bin/python -c "import sys;print(sys.base_prefix)")
$BASE/bin/python3 -m venv --system-site-packages .venv_libero
echo "$HOME/.venvs/lerobot/lib/python3.10/site-packages" > .venv_libero/lib/python3.10/site-packages/zz_lerobot.pth
.venv_libero/bin/pip install "hf-libero>=0.1.3,<0.2.0"
mkdir -p .libero && echo n | LIBERO_CONFIG_PATH=$PWD/.libero .venv_libero/bin/python -c "import libero.libero"
```

## Çalıştırma
```bash
~/.venvs/lerobot/bin/python scripts/real/translate_tr2en.py             # K2 çevirisi + K9en dosyası (bir kez)
bash scripts/real/run_arms.sh 2 HuggingFaceVLA/smolvla_libero K0 K1 K2 K9 empty   # görev başına 2 bölüm, kollar paralel
python3 scripts/real/summarize_results.py                                  # tablo + results/real/libero_summary.csv
```
Tek kol çalıştırmak için:
```bash
LIBERO_CONFIG_PATH=$PWD/.libero MUJOCO_GL=egl .venv_libero/bin/python scripts/real/libero_eval.py --arm K1 --n 10
```

Notlar:
- `--eval.use_async_envs=true` EGL hatası veriyor. Her süreç ~3.5 GB GPU kullanıyor, bu yüzden 8 GB kartta kollar **sırayla** çalışmalı (`PARALLEL=1`, varsayılan). Paralel denemeler bellek hatasıyla düştü.
- Varsayılan görev alt kümesi: `TASKS=[1,4,6,8,9]` (kase/ocak, kase/dolap, krem peynir, kase/tabak, şarap/raf). 10 görevin hepsi için `TASKS=""`.
- Bir bölüm yaklaşık 70 saniye sürüyor (RTX 4060).

## Kollar
| Kol | Talimat | Dosya |
|---|---|---|
| K0 | Orijinal İngilizce | – |
| K1 | Türkçe (elle çeviri) | `data/real/libero_goal_tr.json` |
| K2 | TR → EN, yerel Qwen3-VL-2B ile çevrilmiş ("zayıf çevirmen") | `data/real/libero_goal_tr2en.json` |
| K9 | Yanlış görevin Türkçesi (taban) | `data/real/libero_goal_tr_wrong.json` |
| K9en | Yanlış görevin İngilizcesi | `data/real/libero_goal_en_wrong.json` |
| empty | Boş talimat | – |

**Margin** = başarı(K1) − başarı(K9). Yanlış talimatla da yapılabiliyorsa, başarı dilden değil sahneden geliyordur.

## Sonuçlar
Sonuçlar aşağıda, `summarize_results.py` çıktısı olarak.

### İlk gözlem (2026-11-21, SmolVLA `HuggingFaceVLA/smolvla_libero`, LIBERO-Goal, 5 görev × 2 bölüm, tohum 1000)
| Kol | Başarı | %95 Wilson GA | Görev (id:başarı) |
|---|---|---|---|
| K0 İngilizce | **80%** | 49–94% | 1:2/2 4:1/2 6:1/2 8:2/2 9:2/2 |
| K1 Türkçe (sıfır atış) | **0%** | 0–28% | hepsi 0/2 |
| K2 TR→EN, zayıf çevirmen (Qwen3-VL-2B) | **0%** | 0–28% | hepsi 0/2 |
| K9 yanlış talimat (Türkçe) | 0% | 0–28% | hepsi 0/2 |

K9 = 0 olması, bu görevlerin sahneden tahmin edilemediğini gösteriyor; bu suite dili gerçekten ölçüyor. K0'ın 80'i dilden geliyor (margin ≈ 80 puan). Türkçe talimat, modelin gözünde yanlış talimatla aynı.

Yorum:
- Türkçe talimat verildiğinde SmolVLA tamamen çöküyor (80 → 0). Literatürde başka diller için 30–50 puanlık düşüş bildirilmişti; SmolVLA'nın zayıf omurgası Türkçede daha da kötü. Bu, omurga ön testiyle de tutarlı: SmolVLM2'de token şişmesi 2.01, VQA açığı 24 puan.
- Kötü çeviri (kase→"case", ocak→"oven", tabak→"table") de sıfır veriyor. Yani çeviri yolu ancak **iyi bir çevirmenle** işe yarar. Bir sonraki adımda K2 güçlü bir çevirmenle (insan ya da büyük model) tekrarlanmalı.
- n=10 küçük; güven aralıkları geniş. Ama 8/10'a karşı 0/10 farkı aralıklar çakışmadan anlamlı.

### Sıradaki adımlar (ucuzdan pahalıya)
1. K9 sonucunu ekle (`python3 scripts/real/summarize_results.py`).
2. **K2-iyi:** `data/real/libero_goal_tr2en_good.json` (iyi çevirmen). `scripts/real/libero_eval.py` içindeki `MAPPINGS`'ye eklenip koşulur, ~6 dk.
3. 10 görevin tamamı, görev başına 5 bölüm: `TASKS="" bash scripts/real/run_arms.sh 5 ...` (kol başına ~1 saat).
4. π0.5 (`lerobot/pi05_libero_finetuned_v044`): 8 GB'a sığmayabilir, Modal'da değerlendirilmeli (birkaç $).
5. Aşama 2: SmolVLA'yı TR+EN karışık ince ayarla eğitmek (Modal, ~20 $). K1'in 0'dan ne kadar kurtulduğuna bakılır.
