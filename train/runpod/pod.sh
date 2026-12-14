# Helpers for a script running on a Runpod pod. Source this file.
# runpodctl comes with Runpod pods, with an API key for the pod in its environment.

stop_this_pod() {
  runpodctl pod stop "$RUNPOD_POD_ID" 2>/dev/null || runpodctl stop pod "$RUNPOD_POD_ID"
}

# Fail now, not hours later, if this pod can't stop itself.
require_self_stop() {
  if [ -z "${RUNPOD_POD_ID:-}" ] || ! command -v runpodctl >/dev/null; then
    echo "This pod can't stop itself (no runpodctl or RUNPOD_POD_ID). Set KEEP_POD=1 to run anyway." >&2
    exit 1
  fi
  if ! { runpodctl pod get "$RUNPOD_POD_ID" >/dev/null 2>&1 || runpodctl get pod "$RUNPOD_POD_ID" >/dev/null 2>&1; }; then
    echo "runpodctl can't read this pod, so it couldn't stop it either. Set KEEP_POD=1 to run anyway." >&2
    exit 1
  fi
}
