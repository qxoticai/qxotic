# jinfer-distributed-kubernetes

Runs a Llama-family model (`llama`, `minicpm`, `mistral3`, `smollm3`) over several processes or Kubernetes pods by **pipeline parallelism**, for models too big for one node.
It is a jinfer `ModelProvider`: `Models.load`, `ChatEngine`, `jinfer server`, the CLI and the LangChain4j / Spring AI integrations use it unchanged.
Runtime: [`jota-distributed`](../../jota/jota-distributed/README.md).

Part of the jinfer build (listed in `jinfer/pom.xml` `<modules>`); to build it alone:

```bash
mvn -pl jinfer/jinfer-distributed-kubernetes -am verify
```

## How it runs

```text
rank 0 (jinfer)                 rank 1                 rank K
tokenizer, chat, sampling       layers [0, a)          layers [.., L-1]: K/V of every row,
embed ──── hidden [n, dim] ───► ... ─── hidden ───►    tail of the queried rows only
head ◄──────────────────────── finished [outputs, dim] ───────────────┘
```

- Rank 0 loads only `token_embd`, `output_norm` and `output` (once when tied), plus the tokenizer.
- A worker loads only its layers' tensors from its copy of the GGUF (filtered `ModelLoader.loadTensors`: the other tensors are never paged in), and no tokenizer.
- K/V caches are per sequence and stay on their worker; only `dim` floats per row cross the network, and on the way back only the queried rows (one per decode step, all for `Batch.score`).
- A batch longer than `maxTokens` is cut into micro-batches that travel back to back: stage k computes chunk i while stage k+1 computes chunk i−1.
- Every rank reads the same metadata into the same `ModelProgram`; the plan is refused if the fingerprints (configuration + tensor table) differ.
- The per-layer code is jinfer's own (`LlamaLayers`, which `Llama` runs too): results agree with `Llama` to float rounding.

`ContextModel` contract: `ingest` / `logits` as `Llama` (same validation and errors), `resumeAt` / `reset` work (workers attend only `[0, startPos + tokens)`), `checkpointCodec()` is empty (the prompt cache keeps live sessions; block checkpoints are off). Closing a state frees its K/V on every worker.

## Configuration

System property, or the environment variable of the same name upper-cased with `_` (`jinfer.distributed.context` → `JINFER_DISTRIBUTED_CONTEXT`).

| property | default | meaning |
|---|---|---|
| `jinfer.distributed` | `off` | `off`: the bundled Llama runs. `inproc`: driver + workers as threads of this JVM. `tcp` / `kubernetes`: one rank per process. |
| `jinfer.distributed.workers` | 2 | workers in `inproc` mode |
| `jinfer.distributed.context` | 4096 | K/V tokens per sequence on every worker (capped by the model) |
| `jinfer.distributed.maxTokens` | 256 | rows of a micro-batch |
| `jinfer.distributed.maxSequences` | 6 | states open at once; ≥ `jinfer.cache.sessions` (4) + generating ones |
| `jinfer.distributed.objective` | `MIN_BOTTLENECK` | or `MIN_STAGES`, `FIT_ONLY` |
| `jinfer.distributed.safetyMargin` | 0.10 | memory kept free on each rank |
| `jinfer.distributed.token` | empty | shared secret checked in the TCP handshake |
| `jinfer.distributed.connectTimeoutSeconds` | 300 | how long ranks wait for each other |
| `jinfer.distributed.reservedBytes` | 1 GiB | memory a rank keeps for itself; at least its maximum heap (`-Xmx`, by default ¼ of RAM or of the container limit) + 256 MiB, unless `nodeMemory` is set |
| `jinfer.distributed.nodeMemory` | cgroup limit | memory a rank reports to the planner; in `inproc` mode the detected memory is shared equally between the ranks of the one JVM |
| `jinfer.distributed.heartbeatSeconds` | 2 | liveness pings on idle ring links; a link silent for 5 intervals fails the ring (0 = off) |
| `jinfer.distributed.model` | | GGUF path of a worker (or `--model`) |

Ranks and peers (`tcp` / `kubernetes`) come from jota-distributed's topology providers: `-Djota.distributed.rank` + `-Djota.distributed.peers=host0:7070,host1:7070,...`, `JOTA_DIST_RANK` + `JOTA_DIST_PEERS`, or inside a StatefulSet `JOTA_DIST_SERVICE` + `JOTA_DIST_WORLD_SIZE` (rank = pod ordinal).

## Running

`CP` = the shaded jinfer-cli jar (`jinfer-cli/target/jinfer.jar`: its `package` shades), this jar and the two jota-distributed jars; `JVM` = `--add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED`.

One machine, for a try (driver and 2 workers in one JVM):

```bash
java $JVM -cp "$CP" -Djinfer.distributed=inproc com.qxotic.jinfer.cli.Main chat -m model.gguf
```

Several processes:

```bash
P=-Djota.distributed.peers=host0:7070,host1:7070,host2:7070
# ranks 1 and 2
java $JVM -cp "$CP" -Djota.distributed.rank=1 $P com.qxotic.jinfer.distributed.DistributedWorkerMain --model model.gguf
java $JVM -cp "$CP" -Djota.distributed.rank=2 $P com.qxotic.jinfer.distributed.DistributedWorkerMain --model model.gguf
# rank 0: any jinfer entry point
java $JVM -cp "$CP" -Djinfer.distributed=tcp -Djota.distributed.rank=0 $P com.qxotic.jinfer.cli.Main server -m model.gguf
```

A worker serves one driver after another: when rank 0 stops or a rank fails, it waits for the next driver (`--once` serves one and exits). Its weights stay loaded when the next plan gives it the same tensors (the usual case: same model, same ranks), so a restarted rank 0 does not make every worker read its layers again; a different plan releases them and loads the new set.

Exit status, each with an `ERROR` log line naming the cause (for `kubectl logs` and the pod's last state):

| status | cause | when |
|---:|---|---|
| 0 | the driver shut the ring down | `--once` |
| 1 | a rank or a link failed | `--once`; otherwise the worker waits for the next driver |
| 2 | bad arguments, model missing or not a Llama checkpoint, rank 0 started as a worker | always |
| 3 | plan mismatch: the driver runs another model or ring size | `--once`; otherwise the worker keeps waiting (a rolled-out driver may match) |
| 4 | out of memory, typically while loading the owned layers (the ring is told why before the JVM exits) | always: retrying would fail the same way |

The model check compares the name, configuration and tensor shapes, not the weight bytes: two fine-tunes of the same base pass it.

Kubernetes: `src/main/docker` (image: the shaded jinfer jar + this jar + the jota-distributed jars; one entry point that picks the role from the pod ordinal) and `src/main/k8s/base` (kustomize base: StatefulSet with `podManagementPolicy: Parallel`, headless Service with `publishNotReadyAddresses`, API Service on pod 0, ReadOnlyMany model volume, PodDisruptionBudget, NetworkPolicy). Pod memory limits are what the planner sees.

```bash
kubectl create secret generic jinfer-pp \
  --from-literal=ring-token="$(openssl rand -hex 32)" --from-literal=api-key="$(openssl rand -hex 32)"
kubectl apply -k jinfer/jinfer-distributed-kubernetes/src/main/k8s/base
```

`src/main/k8s/overlays/kind`: a smoke test on an existing kind (or any small) cluster, in namespace `jinfer-pp`, writing nothing to the nodes: each pod gets the GGUF in an `emptyDir`, copied by `load-model.sh` while an init container waits; limits 3 Gi, context 2 048. Build the image with podman as `localhost/jinfer-pp:0.4.0`, `kind load image-archive`, then follow the overlay's header. A replaced pod waits for the model again (rerun `load-model.sh`).

The server sizes its context from the model's maximum: the backend reports the planned `context` as that maximum, so `jinfer server` opens states the workers can hold.

## Tests

`mvn verify` runs without any model:

- `DistributedLlamaTest`: a random Llama (biases, tied head, MiniCPM scales, NoPE, attention temperature) over 1–3 in-process workers against `Llama` on the same weights: prefill, decode, chunked prefill, every output of a scored batch, rewind, interleaved sequences, slot release, errors.
- `GgufTcpRingTest`: the same model written as a GGUF (with `rope_freqs`), driver + 2 workers over TCP loopback, each worker loading its layers from the file.
- `MultiProcessTest`: two worker JVMs running `DistributedWorkerMain`.
- `WorkerMainTest`: weights kept across two drivers (loaded once), released when the tensor set changes or a load fails; exit status for a plan mismatch and for rank 0 started as a worker.
- `DistributedLlamaProviderTest`: `Models.load` picks the bundled Llama when off, this provider with `-Djinfer.distributed=inproc`.

`RealModelInProcessTest` (tag `integration`) runs Llama 3.2 1B Q8_0, SmolLM3 3B Q4_K_M and MiniCPM5 1B Q8_0 through `Models.load` on 2 in-process workers against the bundled model: 64 greedy steps, a 300-token `score` (every row), a 2 000-token prompt in micro-batches of 256. `mvn ... test -Dsurefire.excludedGroups= -Dgroups=integration` with the models in `../models` (`jinfer/scripts/download-models.sh`); `-Dreal.models=<substring>` picks one. The jam backends are test dependencies, so the weights are packed as in a deployment.

Once the JIT has compiled the kernels, the pipeline is bit-identical to the bundled model (measured on all three models). Before that it is not: a cold first `Llama` state drifts from a second one by up to 4e-2 of the logits' range. So the real-model test warms up first and compares the pipeline against a control (a second bundled state): drift ≤ max(1e-4, 4 × control), same argmax. The synthetic tests compare to 1e-4 of the logits' range; an off-by-one RoPE position on the workers fails them. The reference must be fed the same micro-batches as the pipeline cuts: a different batch shape changes the rounding.

## Limits

- Llama family only; other families need their own segment builder and step kernels.
- One sequence generating at a time in `jinfer server` (one generation worker): decode crosses the ring once per token, so the gain is capacity, not speed (K+1 network hops per token).
- A failure ends the ring: the call that meets a lost or silent stage throws `StageFailedException` (with the rank), later calls on it fail fast with the same cause, live sequences are lost, closing states stays safe. Over TCP rank 0 then rebuilds the ring by itself as soon as the workers listen again (workers serve one driver after another; measured on kind: 18 s after a worker pod was deleted, no rank 0 restart). Meanwhile `jinfer server` answers 500 and stays ready (it has no model-health hook); a conversation retained by the prompt cache fails once, then is recomputed.
- Liveness: pings on idle links every `heartbeatSeconds`; a link silent for 5 intervals (a vanished pod, a frozen JVM) fails the ring. A stage whose kernel hangs while its JVM runs is not detected (its pings continue).
- No TLS (keep the ring port behind the NetworkPolicy and the shared token).
