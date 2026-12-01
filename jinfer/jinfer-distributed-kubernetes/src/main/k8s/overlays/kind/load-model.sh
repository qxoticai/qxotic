#!/bin/sh
# Copies a GGUF into every jinfer-pp pod waiting in its wait-for-model init container.
#   load-model.sh <model.gguf> [namespace] [--context <kube-context>]
# Without --context, kubectl's current context is used.
set -eu
[ $# -ge 1 ] || { echo "usage: $0 <model.gguf> [namespace] [--context <kube-context>]" >&2; exit 2; }
model="$1"; shift
ns=jinfer-pp
ctx=""
while [ $# -gt 0 ]; do
  case "$1" in
    --context) [ $# -ge 2 ] || { echo "--context needs a value" >&2; exit 2; }; ctx="$2"; shift 2 ;;
    --context=*) ctx="${1#--context=}"; shift ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) ns="$1"; shift ;;
  esac
done
k() {
  if [ -n "$ctx" ]; then kubectl --context "$ctx" -n "$ns" "$@"; else kubectl -n "$ns" "$@"; fi
}
for pod in $(k get pods -l app=jinfer-pp -o name); do
  pod="${pod#pod/}"
  state=$(k get pod "$pod" -o jsonpath='{.status.initContainerStatuses[0].state.running}')
  [ -n "$state" ] || { echo "$pod: not waiting for a model, skipped"; continue; }
  if k exec -c wait-for-model "$pod" -- test -f /models/.ready 2>/dev/null; then
    continue # copied already, the init container is finishing
  fi
  echo "$pod: copying $(basename "$model")"
  k cp -c wait-for-model "$model" "$pod:/models/model.gguf"
  k exec -c wait-for-model "$pod" -- touch /models/.ready
done
