#!/usr/bin/env bash
# The training job, submitted by train/hpc/arnes.sh (which sets the resources and these variables):
#   RUN, HOURS, ROOT, YULE_CACHE, TEACHER_GAMES, CONFIG
# Set CONTAINER=none to run with the host's Python instead of the container (for testing off the cluster),
# and CONFIG to use another file in train/configs (default arnes.json).
set -euo pipefail

: "${RUN:?}" "${HOURS:?}" "${ROOT:?}" "${YULE_CACHE:?}"
CPUS=${SLURM_CPUS_PER_TASK:-$(nproc)}
WORKERS=$(( CPUS > 3 ? CPUS - 2 : 1 ))
CONFIG=${CONFIG:-arnes.json}
TEACHER_GAMES=${TEACHER_GAMES:-6000}
TEACHER_DEPTH=3  # configs/arnes.json pre-trains on data/teacher-d3-*
NODE_BIN="$YULE_CACHE/node/bin"
export PATH="$NODE_BIN:$PATH"
cd "$ROOT"

# Python in the container, with Node on its PATH (for the TypeScript opponents) and pytest beside it.
if [ "${CONTAINER:-apptainer}" = none ]; then
  py() { (cd "$ROOT/train" && python3 "$@"); }
else
  export APPTAINERENV_PREPEND_PATH="$NODE_BIN"
  export APPTAINERENV_PYTHONPATH="$ROOT/train:$YULE_CACHE/py"
  # The home folder is mounted in the container already; anything else (a clone or cache elsewhere) must be bound.
  BINDS=()
  for dir in "$ROOT" "$YULE_CACHE"; do
    case "$dir/" in "$HOME"/*) ;; *) BINDS+=(--bind "$dir") ;; esac
  done
  py() { apptainer exec --nv ${BINDS[@]+"${BINDS[@]}"} --pwd "$ROOT/train" "$YULE_CACHE/pytorch.sif" python "$@"; }
fi

echo "== $(date) on $(hostname): run '$RUN', $HOURS h, $CPUS cores, $WORKERS self-play workers, config $CONFIG"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
py -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# 1. The Python rules must replay the TypeScript games exactly before any GPU time is spent on them.
echo "== Checking the Python rules against the TypeScript ones"
node scripts/export-traces.ts --games 2000
py -m pytest -q -p no:cacheprovider

# 2. Head-start games from the alpha-beta engine (once per checkout), one process per core.
mkdir -p train/data
if ! ls train/data/teacher-d"$TEACHER_DEPTH"-*.jsonl.gz >/dev/null 2>&1; then
  echo "== Playing $TEACHER_GAMES head-start games at depth $TEACHER_DEPTH on $CPUS cores"
  PER=$(( (TEACHER_GAMES + CPUS - 1) / CPUS ))
  pids=()
  for i in $(seq 1 "$CPUS"); do
    node scripts/teacher-games.ts --depth "$TEACHER_DEPTH" --games "$PER" --seed "$i" \
      --out "train/data/teacher-d$TEACHER_DEPTH-$i.jsonl.gz.part" &
    pids+=($!)
  done
  wait "${pids[@]}"
  for f in train/data/teacher-d"$TEACHER_DEPTH"-*.jsonl.gz.part; do mv "$f" "${f%.part}"; done
fi

# 3. Pre-train, then self-play and train. Resumes from runs/$RUN/latest.pt when it exists.
echo "== Training"
py -m yule.run --config "configs/$CONFIG" --out "runs/$RUN" --hours "$HOURS" --workers "$WORKERS" ${TRAIN_EXTRA:-}

# 4. Final strength check against the alpha-beta players, saved next to the checkpoints.
echo "== Final evaluation"
DEVICE=$(py -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")
for opponent in ${FINAL_OPPONENTS:-minimax:3 timed:1000}; do
  printf '%s: ' "$opponent"
  py -m yule.opponent --net "runs/$RUN/latest.pt" --opponent "$opponent" --games "${FINAL_GAMES:-100}" \
    --simulations 128 --device "$DEVICE"
done | tee "train/runs/$RUN/final-eval.txt"
echo "== Done $(date)"
