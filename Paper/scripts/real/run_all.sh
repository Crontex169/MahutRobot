#!/usr/bin/env bash
# Every suite x every arm (incl. each translator K2_<backend>), then the summary table.
# Resumable: skips arms that already have eval_info.json and K2_<backend> arms whose translation file is missing.
# Usage (from anywhere): bash scripts/real/run_all.sh [N_EPISODES_PER_TASK] [POLICY]
# Env: SUITES="libero_goal ...", ARMS="K0 K2_nllb ..." to narrow; TASKS/PARALLEL are passed on to run_arms.sh.
set -u
cd "$(dirname "$0")/../.."
N=${1:-2}; POLICY=${2:-HuggingFaceVLA/smolvla_libero}
SUITES=${SUITES:-libero_goal libero_spatial libero_object libero_10}
ARMS=${ARMS:-K0 K1 K2 K2_nllb K2_tgemma K2_tgemma_gloss K2_google K9}
for S in $SUITES; do
  TODO=""
  for A in $ARMS; do
    if [ -f "results/real/libero/${POLICY##*/}_${S}_${A}_s1000/eval_info.json" ]; then echo "skip $S $A (done)"; continue; fi
    if [[ $A == K2_* ]] && [ ! -f "data/real/tr2en/${S}_${A#K2_}.json" ]; then echo "skip $S $A (no translation file)"; continue; fi
    TODO="$TODO $A"
  done
  echo "### $S:${TODO:- nothing to do}"
  [ -n "$TODO" ] && SUITE=$S bash scripts/real/run_arms.sh "$N" "$POLICY" $TODO
done
python3 scripts/real/summarize_results.py
