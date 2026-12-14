#!/usr/bin/env bash
# Train Yule Jostle on the Arnes cluster (SLING) with one command, run on the login node:
#
#   bash train/hpc/arnes.sh                 # run "arnes", 24 hours on one GPU
#   HOURS=4 bash train/hpc/arnes.sh test    # a short run named "test"
#
# The steps are in train/hpc/ARNES.md. This script:
#   1. downloads Node 24 into ~/.cache/yule-jostle (no root needed);
#   2. pulls a PyTorch container image and installs pytest beside it;
#   3. submits train/hpc/arnes.sbatch to the gpu partition.
# Everything that needs the internet happens here, on the login node, so the
# job itself needs no network. Running the script again with the same name
# resumes the run from its last checkpoint.
#
# Settings (environment variables):
#   HOURS      training time, default 24 (the gpu partition allows up to 4 days)
#   CPUS       CPU cores to ask for, default 32 (self-play workers = CPUS - 2)
#   IMAGE      container image, default docker://pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
#   TEACHER_GAMES  head-start games from the alpha-beta engine, default 6000 (depth 3)
#   CONFIG     the run's settings, a file in train/configs, default arnes.json
#   SBATCH_EXTRA   extra sbatch options, e.g. "--reservation=xyz" or "--constraint=h100"
set -euo pipefail

RUN=${1:-arnes}
HOURS=${HOURS:-24}
CPUS=${CPUS:-32}
IMAGE=${IMAGE:-docker://pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime}
CACHE=${YULE_CACHE:-$HOME/.cache/yule-jostle}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$CACHE"

say() { printf '\n== %s\n' "$*"; }

# 1. Node 24 (the TypeScript players and the head-start games run on it).
if ! "$CACHE/node/bin/node" -e 'process.exit(+process.versions.node.split(".")[0]>=24?0:1)' 2>/dev/null; then
  say "Downloading Node 24"
  BASE=https://nodejs.org/dist/latest-v24.x
  SUMS=$(curl -fsSL "$BASE/SHASUMS256.txt")
  FILE=$(printf '%s\n' "$SUMS" | awk '/linux-x64\.tar\.xz$/ {print $2}')
  curl -fsSL -o "$CACHE/$FILE" "$BASE/$FILE"
  (cd "$CACHE" && printf '%s\n' "$SUMS" | grep " $FILE\$" | sha256sum -c -)
  rm -rf "$CACHE/node" && mkdir -p "$CACHE/node"
  tar -xJf "$CACHE/$FILE" -C "$CACHE/node" --strip-components=1
  rm "$CACHE/$FILE"
fi
echo "Node $("$CACHE/node/bin/node" --version)"

# 2. The PyTorch container, and pytest for the rules check.
SIF="$CACHE/$(echo "${IMAGE#docker://}" | tr '/:' '__').sif"
if [ ! -f "$SIF" ]; then
  say "Pulling $IMAGE (a few GB, takes a few minutes)"
  apptainer pull "$SIF" "$IMAGE"
fi
if [ ! -d "$CACHE/py/pytest" ]; then
  say "Installing pytest"
  apptainer exec "$SIF" python -m pip install --quiet --target "$CACHE/py" pytest
fi
ln -sfn "$SIF" "$CACHE/pytorch.sif"

# 3. Submit.
mkdir -p "$ROOT/train/runs"
say "Submitting run '$RUN': $HOURS h on 1 GPU and $CPUS cores"
MINUTES=$(awk -v h="$HOURS" 'BEGIN { printf "%d", h * 60 + 60 }')  # one extra hour for setup and the last evaluation
# shellcheck disable=SC2086
JOB=$(sbatch --parsable \
  --job-name="yule-$RUN" --partition=gpu --gpus=1 --nodes=1 --ntasks=1 \
  --cpus-per-task="$CPUS" --mem=64G --time="$MINUTES" \
  --output="$ROOT/train/runs/$RUN-%j.out" \
  --export=ALL,RUN="$RUN",HOURS="$HOURS",YULE_CACHE="$CACHE",ROOT="$ROOT",TEACHER_GAMES="${TEACHER_GAMES:-6000}",CONFIG="${CONFIG:-arnes.json}" \
  ${SBATCH_EXTRA:-} "$ROOT/train/hpc/arnes.sbatch")

cat <<EOF

Submitted job $JOB.
  Queue:     squeue --me
  Output:    tail -f $ROOT/train/runs/$RUN-$JOB.out
  Progress:  tail -f $ROOT/train/runs/$RUN/log.jsonl
  Cancel:    scancel $JOB      (run the same command again later to resume)
EOF
