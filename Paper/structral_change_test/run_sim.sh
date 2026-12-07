#!/usr/bin/env bash
# Closed-loop LIBERO eval of the one-word arms (SC_verb SC_noun SC_function SC_please) on goal + spatial,
# same tasks/episodes/seed as the K0 runs in results/real/libero, so results are paired with K0.
# Resumable: arms with eval_info.json are skipped. One process at a time (two do not fit in 8 GB).
# Usage (from anywhere): bash structral_change_test/run_sim.sh [N_EPISODES_PER_TASK]
# Env: SUITES, ARMS, TASKS (default "[1,4,6,8,9]"), OUT (default structral_change_test/results/sim)
set -u
cd "$(dirname "$0")/.."
export LIBERO_CONFIG_PATH=$PWD/.libero MUJOCO_GL=egl
N=${1:-2}; POLICY=HuggingFaceVLA/smolvla_libero
SUITES=${SUITES:-libero_goal libero_spatial}
ARMS=${ARMS:-SC_verb SC_noun SC_function SC_please}
TASKS=${TASKS-[1,4,6,8,9]}
OUT=${OUT:-structral_change_test/results/sim}
mkdir -p "$OUT/log"
for S in $SUITES; do
  for A in $ARMS; do
    if [ -f "$OUT/${POLICY##*/}_${S}_${A}_s1000/eval_info.json" ]; then echo "skip $S $A (done)"; continue; fi
    echo "== $S $A $(date +%T)"
    .venv_libero/bin/python scripts/real/libero_eval.py --arm "$A" --suite "$S" --policy "$POLICY" --n "$N" --batch 1 \
        --out-root "$OUT" ${TASKS:+--env.task_ids=$TASKS} > "$OUT/log/${S}_$A.log" 2>&1
    echo "$S $A $(grep -o "'pc_success': [0-9.]*" "$OUT/log/${S}_$A.log" | tail -1)"
  done
done
python3 structral_change_test/sim_summary.py "$OUT"
