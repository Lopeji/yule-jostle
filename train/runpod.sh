#!/usr/bin/env bash
# Set up and start a training run on a Runpod pod (image runpod/pytorch, CUDA 12.8+).
#
#   git clone https://github.com/<you>/yule-jostle /workspace/yule-jostle
#   cd /workspace/yule-jostle && bash train/runpod.sh pilot
#
# /workspace is the network volume, so the repo, teacher games, checkpoints
# and logs survive a stopped or replaced pod. Running the script again resumes
# the run from its last checkpoint. The run goes in a tmux session named after
# it: `tmux attach -t pilot` to watch, Ctrl-b d to leave it running.
set -euo pipefail

RUN=${1:-pilot}
HOURS=${HOURS:-1.5}
WORKERS=${WORKERS:-$(( $(nproc) - 2 ))}
TEACHER_GAMES=${TEACHER_GAMES:-4000}
TEACHER_DEPTH=${TEACHER_DEPTH:-2}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

# Node 22+ for the TypeScript players (teacher games and the yardstick opponent).
if ! node -e 'process.exit(+process.versions.node.split(".")[0] < 22)' 2>/dev/null; then
  curl -fsSL https://deb.nodesource.com/setup_22.x | bash -
  apt-get install -y nodejs
fi
command -v tmux >/dev/null || apt-get install -y tmux
npm ci --silent
pip install --quiet numpy pytest

# The Python rules must agree with the TypeScript ones before any money is spent on them.
node scripts/export-traces.ts --games 1000
(cd train && python -m pytest -q)

# Teacher games, split over the CPUs.
if [ ! -f train/teacher.jsonl.gz ]; then
  PARTS=$(nproc)
  PER=$(( (TEACHER_GAMES + PARTS - 1) / PARTS ))
  for i in $(seq 1 "$PARTS"); do
    node scripts/teacher-games.ts --games "$PER" --depth "$TEACHER_DEPTH" --seed "$i" --out "train/teacher-$i.jsonl.gz" 2>/dev/null &
  done
  wait
  cat train/teacher-*.jsonl.gz > train/teacher.jsonl.gz  # concatenated gzip members read as one stream
  rm train/teacher-*.jsonl.gz
fi

tmux new-session -d -s "$RUN" "cd $ROOT/train && python -m yule.train --out runs/$RUN --hours $HOURS \
  --workers $WORKERS --worker-device cuda --games $(( WORKERS * 32 )) \
  --teacher teacher.jsonl.gz --pretrain-steps 3000 --eval-every 5 --eval-games 100 \
  --yardstick minimax:2 2>&1 | tee -a runs/$RUN.out"
echo "Started run '$RUN' in tmux. Log: train/runs/$RUN/log.jsonl"
