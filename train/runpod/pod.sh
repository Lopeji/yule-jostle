# Helpers for a script running on a Runpod pod. Source this file.
# Runpod gives each pod an API key in RUNPOD_API_KEY, which the v2 API accepts for the pod's own
# reads and actions. (The runpodctl on the image may refuse it, so it is only a fallback.)

RUNPOD_API=${RUNPOD_API:-https://api.runpod.io/v2}
# stop keeps the pod's volume disk; terminate deletes the pod. Use terminate on a pod with no
# volume disk, whose files a stop would wipe anyway.
POD_END_ACTION=${POD_END_ACTION:-stop}

stop_this_pod() {
  curl -fsS -X POST -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" \
    -d "{\"action\": \"$POD_END_ACTION\"}" "$RUNPOD_API/pods/$RUNPOD_POD_ID/action" >/dev/null \
    || runpodctl stop pod "$RUNPOD_POD_ID"
}

# Fail now, not hours later, if this pod can't stop itself.
require_self_stop() {
  if [ -z "${RUNPOD_POD_ID:-}" ] || [ -z "${RUNPOD_API_KEY:-}" ]; then
    echo "This pod can't stop itself (no RUNPOD_POD_ID or RUNPOD_API_KEY). Set KEEP_POD=1 to run anyway." >&2
    exit 1
  fi
  if ! curl -fsS -o /dev/null -H "Authorization: Bearer $RUNPOD_API_KEY" "$RUNPOD_API/pods/$RUNPOD_POD_ID"; then
    echo "The Runpod API refuses this pod's key, so it couldn't stop itself either. Set KEEP_POD=1 to run anyway." >&2
    exit 1
  fi
}
