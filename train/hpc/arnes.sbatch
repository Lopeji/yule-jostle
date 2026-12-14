#!/usr/bin/env bash
# The training job, submitted by train/hpc/arnes.sh (which sets the resources and these variables):
#   RUN, HOURS, ROOT, YULE_CACHE, TEACHER_GAMES, TEACHER_DEPTH
# Set CONTAINER=none to run with the host's Python instead of the container (for testing off the cluster).
set -euo pipefail

: "${RUN:?}" "${HOURS:?}" "${ROOT:?}" "${YULE_CACHE:?}"
CPUS=${SLURM_CPUS_PER_TASK:-$(nproc)}
WORKERS=$(( CPUS > 3 ? CPUS - 2 : 1 ))
NODE_BIN="$YULE_CACHE/node/bin"
export PATH="$NODE_BIN:$PATH"
cd "$ROOT"

# Python in the container, with Node on its PATH (for the TypeScript opponents) and pytest beside it.
if [ "${CONTAINER:-apptainer}" = none ]; then
  py() { (cd "$ROOT/train" && python3 "$@"); }
  DEVICE=${DEVICE:-cpu}
else
  export APPTAINERENV_PREPEND_PATH="$NODE_BIN"
  export APPTAINERENV_PYTHONPATH="$ROOT/train:$YULE_CACHE/py"
  # The home folder is mounted in the container already; anything else (a clone or cache elsewhere) must be bound.
  BINDS=()
  for dir in "$ROOT" "$YULE_CACHE"; do
    case "$dir/" in "$HOME"/*) ;; *) BINDS+=(--bind "$dir") ;; esac
  done
  py() { apptainer exec --nv ${BINDS[@]+"${BINDS[@]}"} --pwd "$ROOT/train" "$YULE_CACHE/pytorch.sif" python "$@"; }
  DEVICE=${DEVICE:-cuda}
fi

echo "== $(date) on $(hostname): run '$RUN', $HOURS h, $CPUS cores, $WORKERS self-play workers, device $DEVICE"
[ "$DEVICE" = cuda ] && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
py -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# 1. The Python rules must replay the TypeScript games exactly before any GPU time is spent on them.
echo "== Checking the Python rules against the TypeScript ones"
node scripts/export-traces.ts --games 1000
py -m pytest -q -p no:cacheprovider

# 2. Teacher games for pre-training (once per checkout), spread over the cores.
if [ ! -f train/teacher.jsonl.gz ]; then
  echo "== Playing ${TEACHER_GAMES:-4000} teacher games at depth ${TEACHER_DEPTH:-2} on $CPUS cores"
  PER=$(( (${TEACHER_GAMES:-4000} + CPUS - 1) / CPUS ))
  for i in $(seq 1 "$CPUS"); do
    node scripts/teacher-games.ts --games "$PER" --depth "${TEACHER_DEPTH:-2}" --seed "$i" \
      --out "train/teacher-part-$i.jsonl.gz" 2>/dev/null &
  done
  wait
  cat train/teacher-part-*.jsonl.gz > train/teacher.jsonl.gz.tmp  # gzip members join into one stream
  mv train/teacher.jsonl.gz.tmp train/teacher.jsonl.gz
  rm -f train/teacher-part-*.jsonl.gz
fi

# 3. Train. Resumes from runs/$RUN/latest.pt when it exists.
echo "== Training"
py -m yule.train --out "runs/$RUN" --hours "$HOURS" \
  --workers "$WORKERS" --worker-device "$DEVICE" --device "$DEVICE" --games $(( WORKERS * 64 )) \
  --teacher teacher.jsonl.gz --pretrain-steps 3000 \
  --eval-every 10 --eval-games 100 --eval-sims 64 --yardstick minimax:2 ${TRAIN_EXTRA:-}

# 4. Final strength check against the computer players, saved next to the checkpoints.
echo "== Final evaluation"
py -m yule.evaluate "runs/$RUN/best.pt" --vs random minimax:2 minimax:3 --games "${FINAL_GAMES:-100}" --sims 128 \
  | tee "train/runs/$RUN/final-eval.txt"
echo "== Done $(date)"
