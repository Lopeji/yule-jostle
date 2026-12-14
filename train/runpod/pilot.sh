#!/usr/bin/env bash
# The pilot: measure what a training run costs and check that the network learns.
#   bash train/runpod/pilot.sh            (with nohup or in tmux, so it survives a closed connection)
#
# Everything it writes goes to $DATA.
#
# The pod stops itself when the script ends, whether it succeeded or failed, and in any case
# after MAX_HOURS of wall time, so a crash or a hang can't leave the GPU billing.
# A pod with no volume disk loses its files when it stops. For one, set GRACE_MINUTES: when the
# run ends, the script creates $DATA/done and waits up to that long for the results to be copied
# off (signalled by creating $DATA/collected) before stopping the pod. The cap still applies.
# Set KEEP_POD=1 to keep the pod running (for example to look around after a failure).
#
# CORES (default: nproc) sets the head-start game processes; WORKERS overrides the config's
# self-play workers. Set both on a pod whose nproc reports the host's cores, not the pod's.
set -euo pipefail
REPO=${REPO:-/workspace/yule-jostle}
DATA=${DATA:-/workspace/data}
TEACHER_GAMES=${TEACHER_GAMES:-6000}
MAX_HOURS=${MAX_HOURS:-3}
GRACE_MINUTES=${GRACE_MINUTES:-0}
CORES=${CORES:-$(nproc)}
WORKERS=${WORKERS:-}
cd "$REPO"
source train/runpod/pod.sh
mkdir -p "$DATA/teacher" "$DATA/runs"
RUN_ARGS=(--config configs/pilot.json)
if [ -n "$WORKERS" ]; then RUN_ARGS+=(--workers "$WORKERS"); fi

finish() {
  local code=$?
  echo "{\"event\": \"pilot ended\", \"exit\": $code, \"time\": \"$(date -u +%FT%TZ)\"}" >> "$DATA/runs/pilot-timing.jsonl"
  touch "$DATA/done"
  if [ "${KEEP_POD:-0}" = "1" ]; then return; fi
  if [ "$GRACE_MINUTES" -gt 0 ]; then
    echo "waiting up to $GRACE_MINUTES min for the results to be collected"
    local deadline=$(( $(date +%s) + GRACE_MINUTES * 60 ))
    while [ ! -e "$DATA/collected" ] && [ "$(date +%s)" -lt "$deadline" ]; do sleep 10; done
  fi
  echo "pilot ended (exit $code): stopping the pod"
  stop_this_pod
}
trap finish EXIT

if [ "${KEEP_POD:-0}" != "1" ]; then
  require_self_stop
  ( sleep "$(python3 -c "print(int($MAX_HOURS * 3600))")"; echo "wall-clock cap of $MAX_HOURS h reached: stopping the pod"; stop_this_pod ) &
fi

bash train/runpod/setup.sh
ln -sfn "$DATA/teacher" train/data

# 1. A quick check that the GPU workers, training and the evaluation all work, before spending time.
(cd train && python -m yule.run "${RUN_ARGS[@]}" --out "$DATA/runs/check" --iterations 1 --no-teacher 2>&1 | tee -a "$DATA/runs/check.log")

# 2. Head-start games from the alpha-beta engine, depth 3, one process per core.
PER=$(( (TEACHER_GAMES + CORES - 1) / CORES ))
if ! ls train/data/teacher-d3-*.jsonl.gz >/dev/null 2>&1; then
  start=$(date +%s)
  pids=()
  for i in $(seq 1 "$CORES"); do
    node scripts/teacher-games.ts --depth 3 --games "$PER" --seed "$i" --out "train/data/teacher-d3-$i.jsonl.gz" &
    pids+=($!)
  done
  wait "${pids[@]}"   # not a bare wait, which would also wait for the wall-clock cap
  echo "{\"event\": \"teacher games\", \"games\": $(( PER * CORES )), \"cores\": $CORES, \"seconds\": $(( $(date +%s) - start ))}" | tee -a "$DATA/runs/pilot-timing.jsonl"
fi

# 3. Pre-train, then self-play and train until the time limit in the config.
(cd train && python -m yule.run "${RUN_ARGS[@]}" --out "$DATA/runs/pilot" 2>&1 | tee -a "$DATA/runs/pilot.log")
