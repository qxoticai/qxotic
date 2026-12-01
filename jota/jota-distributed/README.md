# jota-distributed

Pipeline parallelism for models too big for one node, with **no change to TIR or `jota-stablehlo`**.
A model is cut into contiguous ranges of layers; each range runs on one rank; ranks form a ring and pass activations to the next one.
`jota-distributed-api` holds the types and SPIs (it depends only on `jota-core` and `jota-memory`); this module is the runtime.

## Model

```text
rank 0 (driver)          rank 1                rank K
 input segments ─ h ─► layers [0, a) ─ h ─► … ─► layers [.., L) + tail ─ y ─► rank 0: output segments
```

- A **`ModelProgram`** is an ordered list of `SegmentSpec`s: `INPUT` (embedding), `LAYER`s, `OUTPUT` (head), each a list of `Step`s over named buffers (`WEIGHT`, `STATE`, `ACTIVATION`, `WORKSPACE`).
- Steps: `KernelStep` (a `StepKernel` by name: native jinfer/jam code or any host code), `GraphStep` (opaque graph bytes in a declared format), `CopyStep` (view to view, e.g. KV append), `ViewStep` (named view, e.g. the valid prefix of a cache).
- Shapes and views use `Dim`s resolved per micro-batch: `tokens`, `outputs`, `startPos`, `context`, constants and sums.
- `STATE` buffers are per sequence and never leave their rank; only boundary activations cross the network.
- Every rank builds the same `ModelProgram` from its own copy of the model; the driver checks the `ModelFingerprint`.

## Planning

`LinearPartitionPlanner` pins input/output segments on rank 0 and splits the layer segments over ranks 1..K in order.
A range fits when weights + state (`contextCapacity × maxSequences`) + workspace + channel buffers stay under the rank's usable memory minus the safety margin.
Objectives: `MIN_BOTTLENECK` (dynamic programming over the slowest stage), `MIN_STAGES` (fewest non-empty ranks; the others forward activations), `FIT_ONLY` (greedy).
An infeasible cluster gets reasons, the missing bytes and a lower bound on the number of workers.
The resulting `DistributedProgram` holds segment ranges, not code; `BinaryProgramCodec` encodes it deterministically and its SHA-256 is the program hash.

## Runtime

Start-up and control messages travel the ring like data, so they stay ordered with it:

1. `HELLO`: the driver sends its `NodeSpec`; each worker appends its own; the driver gets the cluster back.
2. The driver plans; `PLAN` carries the encoded program; each worker checks hash and fingerprint, loads only its weights (`WeightSource`), allocates its buffers and forwards it.
3. `OPEN` / `CLOSE` allocate and free a sequence's state on every stage; `DATA` carries one micro-batch.
4. `SHUTDOWN` stops every worker; `ABORT` (any failure, with the failing rank's report) reaches the driver, which fails every open sequence with `StageFailedException`.

`RingDriver.start(config)` returns a `DistributedSession`; `session.open()` returns a `RemoteSequence` whose `submit` / `receive` pipeline micro-batches (several chunks of a prompt may be in flight at once).
`RingWorker.serve(config)` runs a worker until shutdown or failure.
A worker reads the next micro-batch into a pooled buffer while it computes the current one.

Transports (`TransportProvider`, ServiceLoader): `inprocess` (pipes in one JVM, for tests) and `tcp` (one connection per ring link, `TCP_NODELAY`, handshake with protocol version, ranks and an optional shared token; frames are a 16-byte prefix `[u8 type][u8 flags][u16 reserved][u32 headerBytes][u64 payloadBytes]`, the opaque header, then the raw little-endian payload, in one gathering write).
Heartbeats are transport `CONTROL` frames, never delivered.
The ring encodes its own 32-byte `RingHeader` (version, `RingMessage` kind, sequence, micro-batch, `startPos`, `tokens`, `outputs`) into the frame header (`RingHeaderCodec`).
A peer with another protocol version (mixed images during a rolling update) is refused with both versions named.
`NetLayerIndependenceTest` keeps the communication packages (`cluster`, `transport`, `tcp`, `inprocess`, `topology`, `io`) free of any reference to the pipeline packages.
A rank accepts one connection per sender: a second one (a restarted sender while the old ring still runs) is answered "busy" and the sender retries; each connect attempt is bounded (2 s) and resolves the peer's name again, so a peer replaced by a rolling update is reached as soon as it listens.

Topology (`TopologyProvider`, ServiceLoader, first that applies):

| provider | configuration |
|---|---|
| `static` | `-Djota.distributed.rank=1 -Djota.distributed.peers=host0:7070,host1:7070,...` |
| `env` | `JOTA_DIST_RANK`, `JOTA_DIST_PEERS` |
| `kubernetes` | inside a StatefulSet pod: rank = ordinal of `HOSTNAME`, peers = `<sts>-<i>.<JOTA_DIST_SERVICE>.<POD_NAMESPACE>.svc.<domain>:<JOTA_DIST_PORT>`, `JOTA_DIST_WORLD_SIZE` = replicas; no Kubernetes client |

`NodeResources.memoryLimitBytes()` reads the cgroup memory limit (v2, then v1), else the physical memory.

## Test

```bash
cd jota && mvn -pl jota-distributed -am test
```

`ToyModel` (test sources) is a small f32 model shaped like a transformer: per-layer causal mixing over a per-sequence cache, and a lazy "tail" that returns only the queried rows.
The ring tests check that 1, 2 and 3 workers, in-process and over TCP loopback, give the plain-Java reference **bit for bit**, including pipelined chunks, interleaved sequences, pass-through ranks, failures and rejected plans.

## Not yet

Multi-dimensional `Batch.Positions` in the ring header (a `RingHeaderCodec` version, not a transport change); link bandwidth/latency measurement for the cost model; re-planning from measured stage times; a `GraphStep` kernel for TIR graphs (a separate module on top of `jota-tensor` + `jota-stablehlo`, unchanged).

The jinfer backend that runs Llama-family models on this runtime is `jinfer/jinfer-distributed-kubernetes`.
