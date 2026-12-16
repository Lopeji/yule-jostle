#!/usr/bin/env bash
# Train Yule Jostle on the Arnes cluster (SLING) with one command, typed on the login node:
#
#   bash train/hpc/arnes.sh                 # run "arnes", 24 hours on one GPU
#   HOURS=4 bash train/hpc/arnes.sh test    # a short run named "test"
#
# The steps are in train/hpc/ARNES.md. Nothing heavy runs on the login node: it only
# checks whether files exist and calls srun and sbatch. This script:
#   1. the first time, runs the setup on a compute node with srun (bash arnes.sh --setup):
#      it downloads Node 24 into ~/.cache/yule-jostle (no root needed), pulls a PyTorch
#      container image (Apptainer builds the .sif there) and installs pytest beside it;
#   2. submits train/hpc/arnes.sbatch to the gpu partition with sbatch.
# The setup is the only step that needs the internet, so the GPU job itself needs no
# network. Running the script again with the same name resumes the run from its last
# checkpoint, and skips the setup.
#
# Settings (environment variables):
#   HOURS      training time, default 24 (the gpu partition allows up to 4 days)
#   CPUS       CPU cores for the GPU job, default 32 (self-play workers = CPUS - 2)
#   IMAGE      container image, default docker://pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
#   TEACHER_GAMES  head-start games from the alpha-beta engine, default 6000 (depth 3)
#   CONFIG     the run's settings, a file in train/configs, default arnes.json
#   SBATCH_EXTRA   extra sbatch options for the GPU job, e.g. "--reservation=xyz" or "--constraint=h100"
#   SETUP_CPUS     cores for the setup step, default 8
#   SETUP_EXTRA    extra srun options for the setup step, e.g. "--partition=all"
set -euo pipefail

IMAGE=${IMAGE:-docker://pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime}
CACHE=${YULE_CACHE:-$HOME/.cache/yule-jostle}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SELF="$ROOT/train/hpc/arnes.sh"
SIF="$CACHE/$(echo "${IMAGE#docker://}" | tr '/:' '__').sif"

say() { printf '\n== %s\n' "$*"; }

# The setup: runs on a compute node (through srun below), never on the login node.
setup() {
  mkdir -p "$CACHE"
  echo "Setup on $(hostname)"

  # Node 24 (the TypeScript players and the head-start games run on it).
  if ! "$CACHE/node/bin/node" -e 'process.exit(+process.versions.node.split(".")[0]>=24?0:1)' 2>/dev/null; then
    say "Downloading Node 24"
    local base=https://nodejs.org/dist/latest-v24.x sums file
    sums=$(curl -fsSL "$base/SHASUMS256.txt")
    file=$(printf '%s\n' "$sums" | awk '/linux-x64\.tar\.xz$/ {print $2}')
    curl -fsSL -o "$CACHE/$file" "$base/$file"
    (cd "$CACHE" && printf '%s\n' "$sums" | grep " $file\$" | sha256sum -c -)
    rm -rf "$CACHE/node" && mkdir -p "$CACHE/node"
    tar -xJf "$CACHE/$file" -C "$CACHE/node" --strip-components=1
    rm "$CACHE/$file"
  fi
  echo "Node $("$CACHE/node/bin/node" --version)"

  # The PyTorch container (written to a temporary name, so a stopped pull is never mistaken
  # for a finished one), and pytest for the rules check.
  if [ ! -f "$SIF" ]; then
    say "Pulling $IMAGE (a few GB; building the .sif takes a while and prints nothing)"
    rm -f "$SIF.part"
    apptainer pull "$SIF.part" "$IMAGE"
    mv "$SIF.part" "$SIF"
  fi
  if [ ! -d "$CACHE/py/pytest" ]; then
    say "Installing pytest"
    apptainer exec "$SIF" python -m pip install --quiet --target "$CACHE/py" pytest
  fi
  ln -sfn "$SIF" "$CACHE/pytorch.sif"
  say "Setup done"
}

if [ "${1:-}" = --setup ]; then
  setup
  exit
fi

RUN=${1:-arnes}
HOURS=${HOURS:-24}
CPUS=${CPUS:-32}

# 1. The setup, on a compute node. Only file checks happen here on the login node.
if [ ! -x "$CACHE/node/bin/node" ] || [ ! -f "$SIF" ] || [ ! -d "$CACHE/py/pytest" ]; then
  if [ -n "${SLURM_JOB_ID:-}" ]; then
    setup  # already inside a Slurm allocation (e.g. started with srun): set up right here
  else
    say "Setting up on a compute node with srun (the first time only: 10-60 minutes)"
    # shellcheck disable=SC2086
    srun --job-name=yule-setup --nodes=1 --ntasks=1 --cpus-per-task="${SETUP_CPUS:-8}" \
      --mem=32G --time=02:00:00 ${SETUP_EXTRA:-} \
      env YULE_CACHE="$CACHE" IMAGE="$IMAGE" bash "$SELF" --setup
  fi
fi
ln -sfn "$SIF" "$CACHE/pytorch.sif"

# 2. Submit the training job.
mkdir -p "$ROOT/train/runs"
say "Submitting run '$RUN': $HOURS h on 1 GPU and $CPUS cores"
MINUTES=$(awk -v h="$HOURS" 'BEGIN { printf "%d", h * 60 + 60 }')  # one extra hour for the rules check, head-start games and the last evaluation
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
