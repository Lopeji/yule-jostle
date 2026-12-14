#!/usr/bin/env bash
# Copy a run's results off a pod with no volume disk by pushing them to a branch.
# Start it next to pilot.sh (which must run with GRACE_MINUTES). It waits for the pilot to end,
# tests the final network against stronger opponents, commits the results to a new branch, pushes
# it with the deploy key in $KEY, and then tells pilot.sh that it may stop the pod.
#   KEY=/root/.ssh/yule_write nohup bash train/runpod/collect.sh > /workspace/collect.log 2>&1 &
set -uo pipefail
REPO=${REPO:-/workspace/yule-jostle}
DATA=${DATA:-/workspace/data}
RUN=${RUN:-$DATA/runs/pilot}
BRANCH=${BRANCH:-pilot-results}
OUT=${OUT:-results/pilot-$(date -u +%F)}
OPPONENTS=${OPPONENTS:-minimax:4 timed:1000}
EVAL_GAMES=${EVAL_GAMES:-40}
EVAL_TIMEOUT=${EVAL_TIMEOUT:-900}
cd "$REPO"

while [ ! -e "$DATA/done" ]; do sleep 20; done
echo "$(date -u +%TZ) pilot ended; testing the final network"

# The final network alone, without the optimiser's state.
(cd train && python - "$RUN" <<'PY'
import sys, torch
run = sys.argv[1]
ck = torch.load(f"{run}/latest.pt", map_location="cpu")
torch.save({"net": ck["net"], "iteration": ck["iteration"], "net_config": ck["net_config"]}, f"{run}/net-final.pt")
print("final network from iteration", ck["iteration"])
PY
)

pids=()
for spec in $OPPONENTS; do
  (cd train && timeout "$EVAL_TIMEOUT" python -m yule.opponent --net "$RUN/net-final.pt" --opponent "$spec" \
    --games "$EVAL_GAMES" --simulations 128 --device cuda > "$DATA/eval-$spec.json" 2> "$DATA/eval-$spec.err") &
  pids+=($!)
done
wait "${pids[@]}"
echo "$(date -u +%TZ) tests done"

mkdir -p "$OUT"
cp "$RUN/log.jsonl" "$RUN/config.json" "$RUN/net-final.pt" "$OUT/"
cp "$RUN/net-00000.pt" "$OUT/net-pretrained.pt"
cp "$DATA/runs/pilot-timing.jsonl" "$OUT/"
cp "$DATA/runs/check/log.jsonl" "$OUT/check-log.jsonl"
for spec in $OPPONENTS; do
  if [ -s "$DATA/eval-$spec.json" ]; then
    echo "{\"opponent\": \"$spec\", \"result\": $(< "$DATA/eval-$spec.json")}"
  else
    echo "{\"opponent\": \"$spec\", \"error\": \"no result within $EVAL_TIMEOUT s\"}"
  fi
done > "$OUT/final-evals.jsonl"
tail -n +1 "$OUT/final-evals.jsonl"

git checkout -q -b "$BRANCH"
git add -f "$OUT"
git -c user.name=Lopeji -c user.email=64215106+Lopeji@users.noreply.github.com \
  commit -q -m "Results of the training pilot on a Runpod GPU pod"
if GIT_SSH_COMMAND="ssh -i $KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes" git push -q origin "$BRANCH"; then
  echo "$(date -u +%TZ) pushed $BRANCH"
  touch "$DATA/collected"
else
  echo "$(date -u +%TZ) push failed"
fi
