#!/usr/bin/env bash
# Aşama 1: eğitimsiz kollar, hazır checkpoint, LIBERO-Goal. Kullanım: bash scripts/asama1.sh [N] [policy] [kollar...]
set -u
cd "$(dirname "$0")/.."
export LIBERO_CONFIG_PATH=$PWD/.libero MUJOCO_GL=egl
N=${1:-3}; POLICY=${2:-HuggingFaceVLA/smolvla_libero}; shift 2 || true
KOLLAR=${@:-K0 K1 K9 bos}
mkdir -p sonuclar/libero/log
# Kollar paralel ayrı süreçler (async vektör ortam EGL ile çöküyor; tek ortam/süreç çalışıyor)
# 8 GB GPU: süreç başına ~3.5 GB, yani 1 süreç (her süreç görev başına bir EGL ortamı kurar). GOREVLER="" -> 10 görevin hepsi.
GOREVLER=${GOREVLER-[1,4,6,8,9]}
PARALEL=${PARALEL:-1}
i=0
for K in $KOLLAR; do
  echo "== $K $(date +%T)"
  .venv_libero/bin/python scripts/libero_eval.py --kol "$K" --policy "$POLICY" --n "$N" --batch 1 \
      ${GOREVLER:+--env.task_ids=$GOREVLER} > "sonuclar/libero/log/${POLICY##*/}_$K.log" 2>&1 &
  i=$((i+1)); [ $((i % PARALEL)) -eq 0 ] && wait
done
wait
for K in $KOLLAR; do echo "$K $(grep -o "'pc_success': [0-9.]*" "sonuclar/libero/log/${POLICY##*/}_$K.log" | tail -1)"; done
