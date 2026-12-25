#!/usr/bin/env bash
# Closed-loop LIBERO-Para runs (LIBERO-Goal, 10 tasks x N episodes, episode i = paraphrase i = init state i).
# Resumable: X-VLA runs one lerobot-eval per task (a finished task's eval_info.json is skipped), VLA-Adapter saves
# after every episode (vla_adapter_eval.py partial.json). A stop loses only the task / episode in progress.
# Usage (from anywhere): bash scripts/real/para_runs.sh <xvla|vla_adapter> [ARMS...]   (default arm PARA_EN)
# Env: N=40 episodes per task (<= number of paraphrases per task in data/real/para/).
set -u
cd "$(dirname "$0")/../.."
export LIBERO_CONFIG_PATH=$PWD/.libero MUJOCO_GL=egl
MODEL=$1; shift
ARMS=${@:-PARA_EN}
N=${N:-40}
OUT=results/real/libero_para
LOG=$OUT/log
mkdir -p "$LOG"
for A in $ARMS; do
  if [ "$MODEL" = xvla ]; then
    for T in 0 1 2 3 4 5 6 7 8 9; do
      D=$OUT/t$T/xvla-libero_libero_goal_${A}_s1000
      [ -f "$D/eval_info.json" ] && { echo "skip xvla $A task $T (done)"; continue; }
      rm -rf "$D"  # an unfinished lerobot-eval run cannot resume: redo this task
      echo "== xvla $A task $T $(date +%T)"
      .venv_libero/bin/python scripts/real/libero_eval.py --arm "$A" --pin-init --suite libero_goal --policy lerobot/xvla-libero \
          --n "$N" --batch 1 --out-root "$OUT/t$T" --env.task_ids="[$T]" --env.control_mode=absolute \
          > "$LOG/xvla_${A}_t$T.log" 2>&1
      grep -o "'pc_success': [0-9.]*" "$LOG/xvla_${A}_t$T.log" | tail -1
      [ -f "$D/eval_info.json" ] || echo "FAILED xvla $A task $T (see log)"
    done
  else
    D=$OUT/vla_adapter_libero_goal_${A}_s1000
    [ -f "$D/eval_info.json" ] && { echo "skip vla_adapter $A (done)"; continue; }
    echo "== vla_adapter $A $(date +%T)"
    PYTHONPATH=$HOME/.venvs/vla_adapter_src/VLA-Adapter $HOME/.venvs/vla_adapter/bin/python \
        scripts/real/vla_adapter_eval.py --arm "$A" --suite libero_goal --n "$N" --tasks 0,1,2,3,4,5,6,7,8,9 \
        --out-root "$OUT" >> "$LOG/vla_adapter_$A.log" 2>&1
    grep -o "'pc_success': [0-9.]*" "$LOG/vla_adapter_$A.log" | tail -1
  fi
done
