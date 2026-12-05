#!/bin/sh
# One image, two roles, chosen by the StatefulSet ordinal in HOSTNAME (jinfer-pp-<n>):
#   ordinal 0  -> rank 0: jinfer server (OpenAI API on :8080) + the pipeline driver
#   ordinal n  -> rank n: a worker stage (DistributedWorkerMain) on the ring port
set -eu
ordinal="${HOSTNAME##*-}"
CP="/app/jinfer.jar:/app/lib/*"
JAVA="java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED ${JAVA_OPTS:-}"
: "${JINFER_DISTRIBUTED_MODEL:?set JINFER_DISTRIBUTED_MODEL to the GGUF path}"
if [ "$ordinal" = "0" ]; then
  : "${JINFER_API_KEY:?rank 0 binds a non-loopback address: set JINFER_API_KEY}"
  exec $JAVA -cp "$CP" com.qxotic.jinfer.cli.Main server \
    -m "$JINFER_DISTRIBUTED_MODEL" --host 0.0.0.0 --port "${JINFER_PORT:-8080}" \
    --api-key "$JINFER_API_KEY" "$@"
else
  exec $JAVA -cp "$CP" com.qxotic.jinfer.distributed.DistributedWorkerMain \
    --model "$JINFER_DISTRIBUTED_MODEL" "$@"
fi
