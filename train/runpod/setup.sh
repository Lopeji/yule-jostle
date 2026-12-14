#!/usr/bin/env bash
# Prepare a fresh Runpod pod (PyTorch image) for training. Idempotent.
#
# Expects the repository at $REPO (default /workspace/yule-jostle). To get it there, either
#   - clone it with a read-only GitHub token kept as a Runpod secret:
#       git clone https://$GITHUB_TOKEN@github.com/Lopeji/yule-jostle.git /workspace/yule-jostle
#   - or send it from your computer: git archive -o yj.tar HEAD, then runpodctl send yj.tar
#     (and runpodctl receive <code> on the pod, then tar -xf yj.tar -C /workspace/yule-jostle).
set -euo pipefail
REPO=${REPO:-/workspace/yule-jostle}
cd "$REPO"

# Node 24 runs the TypeScript engine directly (traces, head-start games, the move server).
if ! command -v node >/dev/null || [ "$(node -p 'process.versions.node.split(".")[0]')" -lt 24 ]; then
  curl -fsSL https://deb.nodesource.com/setup_24.x | bash -
  apt-get install -y nodejs
fi
node --version

python -m pip install -q "numpy>=1.26" "pytest>=8"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# Check the Python rules against the TypeScript ones on this machine before spending GPU time.
node scripts/export-traces.ts --games 2000
(cd train && python -m pytest -q)
