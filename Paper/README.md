# Turkish instructions for VLA policies on LIBERO

Evaluates how vision-language-action policies respond to Turkish task instructions on LIBERO-Goal.

## Layout

Every folder is split in two:

- `real/`: the published pipeline (code, data and results that the paper relies on).
- `other/`: internal sanity checks, pretests and notes. Not part of the release.

```
scripts/real/   libero_eval.py, run_arms.sh, summarize_results.py, translate_tr2en.py
scripts/other/  backbone_pretest.py, make_vqa_set.py (uses the MahutKol simulation scene)
data/real/      LIBERO-Goal instruction mappings (English -> Turkish / back-translation / wrong task)
data/other/     VQA pretest set
results/real/   LIBERO eval outputs + libero_summary.csv
results/other/  backbone pretest outputs
docs/real/      instruction writing guide for annotators (Turkish)
docs/other/     planning notes (Turkish)
```

## Setup (once, from `Paper/`)

LIBERO lives in its own venv that also sees the lerobot venv's packages:

```bash
BASE=$(~/.venvs/lerobot/bin/python -c "import sys;print(sys.base_prefix)")
$BASE/bin/python3 -m venv --system-site-packages .venv_libero
echo "$HOME/.venvs/lerobot/lib/python3.10/site-packages" > .venv_libero/lib/python3.10/site-packages/zz_lerobot.pth
.venv_libero/bin/pip install "hf-libero>=0.1.3,<0.2.0"
mkdir -p .libero && echo n | LIBERO_CONFIG_PATH=$PWD/.libero .venv_libero/bin/python -c "import libero.libero"
```

## Run

```bash
python scripts/real/translate_tr2en.py                                        # K2 + K9en mapping files (once)
bash scripts/real/run_arms.sh 2 HuggingFaceVLA/smolvla_libero K0 K1 K2 K9 empty  # 2 episodes per task
python3 scripts/real/summarize_results.py                                     # table + results/real/libero_summary.csv
```

Arms: `K0` English, `K1` Turkish zero-shot, `K2` Turkish translated back to English, `K9`/`K9en` another
task's instruction (Turkish/English), `empty` no instruction. Margin = success(K1) − success(K9).
