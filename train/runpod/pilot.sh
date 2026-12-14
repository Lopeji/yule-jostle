#!/usr/bin/env bash
# The pilot: measure what a training run costs and check that the network learns.
#   bash train/runpod/pilot.sh            (in tmux, so it survives a closed connection)
#
# Everything it writes goes to $DATA under /workspace: the pod's volume disk, or a network
# volume if one is attached. Both survive stopping the pod.
#
# The pod stops itself when the script ends, whether it succeeded or failed, and in any case
# after MAX_HOURS of wall time, so a crash or a hang can't leave the GPU billing.
# Set KEEP_POD=1 to keep it running (for example to look around after a failure).
set -euo pipefail
REPO=${REPO:-/workspace/yule-jostle}
DATA=${DATA:-/workspace/data}
TEACHER_GAMES=${TEACHER_GAMES:-6000}
MAX_HOURS=${MAX_HOURS:-3}
cd "$REPO"
source train/runpod/pod.sh

if [ "${KEEP_POD:-0}" != "1" ]; then
  require_self_stop
  trap 'echo "pilot ended (exit $?): stopping the pod"; stop_this_pod' EXIT
  ( sleep "$(python3 -c "print(int($MAX_HOURS * 3600))")"; echo "wall-clock cap of $MAX_HOURS h reached: stopping the pod"; stop_this_pod ) &
fi

bash train/runpod/setup.sh
mkdir -p "$DATA/teacher" "$DATA/runs"
ln -sfn "$DATA/teacher" train/data

# 1. A quick check that 28 GPU workers, training and the evaluation all work, before spending time.
(cd train && python -m yule.run --config configs/pilot.json --out "$DATA/runs/check" --iterations 1 --no-teacher 2>&1 | tee -a "$DATA/runs/check.log")

# 2. Head-start games from the alpha-beta engine, depth 3, one process per core.
CORES=$(nproc)
PER=$(( (TEACHER_GAMES + CORES - 1) / CORES ))
if ! ls train/data/teacher-d3-*.jsonl.gz >/dev/null 2>&1; then
  start=$(date +%s)
  for i in $(seq 1 "$CORES"); do
    node scripts/teacher-games.ts --depth 3 --games "$PER" --seed "$i" --out "train/data/teacher-d3-$i.jsonl.gz" &
  done
  wait
  echo "{\"event\": \"teacher games\", \"games\": $(( PER * CORES )), \"cores\": $CORES, \"seconds\": $(( $(date +%s) - start ))}" | tee -a "$DATA/runs/pilot-timing.jsonl"
fi

# 3. Pre-train, then self-play and train until the time limit in the config.
(cd train && python -m yule.run --config configs/pilot.json --out "$DATA/runs/pilot" 2>&1 | tee -a "$DATA/runs/pilot.log")
