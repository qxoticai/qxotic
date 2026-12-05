# jota-distributed-api

Types and SPIs to describe, plan and run a model cut into pipeline stages over several nodes (pipeline parallelism, inference).
Depends only on `jota-core` and `jota-memory`: no `jota-tensor`, no TIR, no `jota-stablehlo`, no jinfer.
The runtime (planner, codec, transports, topology, ring) is [`jota-distributed`](../jota-distributed/README.md); the jinfer backend that uses both is [`jinfer-distributed-kubernetes`](../../jinfer/jinfer-distributed-kubernetes/README.md).

## Packages (`com.qxotic.jota.distributed.*`)

| package | what it holds |
|---|---|
| `cluster` | what is available: `NodeSpec` (rank, address, `DeviceSpec`s with memory and throughput), `LinkSpec`, `ClusterSpec`; `LocalIdentity` + `PeerAddress` (this rank and the ring); `TopologyProvider` SPI (where rank and peers come from) |
| `program` | what the model needs: `ModelProgram` = ordered `SegmentSpec`s (`INPUT`, `LAYER`s, `OUTPUT`), each with named `BufferSpec`s (`WEIGHT`, `STATE` per sequence, `ACTIVATION`, `WORKSPACE`) and `Step`s (`KernelStep`, `GraphStep` = opaque graph bytes, `CopyStep`, `ViewStep`); shapes are `Dim`s (`tokens`, `outputs`, `startPos`, `context`, constants, sums) resolved per micro-batch; `SegmentResources` for the planner; `StepKernel` SPI and `WeightSource` (what a stage runs and loads); `ModelFingerprint` |
| `plan` | the cut: `Planner` SPI, `PlanOptions` (context, sequences, micro-batch rows, `Objective`, safety margin), `PlanResult` (`Feasible` / `Infeasible` with reasons), `DistributedProgram` (a `StagePlan` per rank, a `ChannelPlan` per ring link, a hash) and its codec SPI |
| `transport` | send/receive SPI: `TransportProvider` → `Transport` → `OutboundChannel` / `InboundChannel`; a `Frame` is a type, an opaque header owned by the layer above, and the size of the raw payload that follows. The transport never reads the header: the ring's fields (`RingHeader` in `jota-distributed`) can change without a transport change |
| `session` | what the driver (rank 0) calls: `DistributedSession.open()` → `RemoteSequence.submit(input, MicroBatch)` / `receive(output)`; `DistributedException`, `StageFailedException` (with the failing rank), `PlanMismatchException` |

## Rules the types enforce

- Consecutive segments agree on their boundary activation; roles come in order `INPUT`, `LAYER`…, `OUTPUT`; at least one layer.
- Only weights may use block-quantized types; activations and state are dense.
- `STATE` buffers are per sequence and never leave their rank: only boundary activations cross the network.
- A `DistributedProgram` has one stage per rank (rank 0 = driver) and one link per rank (a ring).

## Test

```bash
cd jota && mvn -pl jota-distributed-api -am test
```
