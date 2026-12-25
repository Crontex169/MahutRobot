#!/usr/bin/env bash
# Evaluate several instruction arms with a pretrained checkpoint on a LIBERO suite (no training).
# Usage (from anywhere): bash scripts/real/run_arms.sh [N_EPISODES_PER_TASK] [POLICY] [ARMS...]
# Env: SUITE=libero_goal|libero_spatial|libero_object|libero_10 (default libero_goal), TASKS="[1,4,6,8,9]" task subset (TASKS="" -> all 10 tasks), PARALLEL=1 processes at once,
#      EXTRA="--env.control_mode=absolute" extra lerobot-eval args (X-VLA needs absolute control).
set -u
cd "$(dirname "$0")/../.."
export LIBERO_CONFIG_PATH=$PWD/.libero MUJOCO_GL=egl
N=${1:-3}; POLICY=${2:-HuggingFaceVLA/smolvla_libero}; shift 2 || true
ARMS=${@:-K0 K1 K9 empty}
SUITE=${SUITE:-libero_goal}
LOG=${LOG:-results/real/libero/log}
mkdir -p "$LOG"
# One process per arm (async vector envs crash with EGL). Each process needs ~3.5 GB GPU, so 1 at a time on 8 GB.
TASKS=${TASKS-[1,4,6,8,9]}
PARALLEL=${PARALLEL:-1}
i=0
for A in $ARMS; do
  echo "== $A $(date +%T)"
  .venv_libero/bin/python scripts/real/libero_eval.py --arm "$A" --suite "$SUITE" --policy "$POLICY" --n "$N" --batch 1 \
      ${TASKS:+--env.task_ids=$TASKS} ${EXTRA:-} > "$LOG/${POLICY##*/}_${SUITE}_$A.log" 2>&1 &
  i=$((i+1)); [ $((i % PARALLEL)) -eq 0 ] && wait
done
wait
for A in $ARMS; do echo "$A $(grep -o "'pc_success': [0-9.]*" "$LOG/${POLICY##*/}_${SUITE}_$A.log" | tail -1)"; done
