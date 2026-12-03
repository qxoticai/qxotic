# jota-backend-isolated

Run risky native code — backends such as XLA or IREE, model loading, LLM calls — in a **child JVM**, so that a native crash fails the calls instead of killing your JVM.

A SIGSEGV, `abort()`, native OOM or driver hang inside native code cannot be caught by the JVM.
This module moves that code to a separate process, talks to it over a private Unix domain socket, and turns a child crash into an `IsolatedCrashException` that carries the exit code, the child's stderr tail and the HotSpot fatal error log (`hs_err_pid*.log`).

Pure Java, no native code, and nothing from jota. How it is built (processes, threads, packages, flows, with diagrams): [ARCHITECTURE.md](ARCHITECTURE.md). Remaining work: `../../_arnaud/isolated-jvms/TODO-backend-jvm-isolation.md`.

Why a separate process: HotSpot turns only a few native faults into Java errors, a SIGSEGV in a foreign function is fatal; native libraries (LLVM inside the IREE compiler and the XLA plugins) install their own signal handlers, so restoring the JVM's after each call narrows the window but does not make a crash recoverable; `abort()`, `exit()`, `std::terminate` or a GPU driver hang cannot be intercepted at all; GraalVM isolates and class loaders separate the heap, not the address space.
It is not a security sandbox: the child runs as the same user, with the same rights.

It is used at service level (coarse, cheap): the child loads what it needs from a path (model weights never cross the channel) and exposes a few methods (`load`, `generate`...); per call traffic is kilobytes, negligible against the work done.

## Use

```java
try (IsolatedJvm child = IsolatedJvm.start(IsolationConfig.defaults())) {
    byte[] reply = child.invoke("llm", "generate", request);          // blocking
    child.callStreaming("llm", "generate", request, token -> show(token)) // streamed
         .get();
} catch (IsolatedCrashException e) {
    log.warn(e.report().summary());   // exit code, signal, hs_err header, stderr tail
}
```

`IsolatedSupervisor` keeps one child available, restarts it after a crash and replays state through `onStart` hooks (for example, reloading the model):

```java
var supervisor = new IsolatedSupervisor(config, 3, Duration.ofMinutes(5));
supervisor.onStart(jvm -> jvm.invoke("llm", "load", modelPath));
supervisor.invoke("llm", "generate", request);
```

Only crashes (`IsolatedCrashException`: died, killed for a timeout or a missed heartbeat, lost connection) count towards giving up; a child closed on purpose or a failing start hook does not.
`supervisor.enableWarmSpare()` keeps a second child started, its `onStart` hooks already run, in the background: after a crash the next call takes it at once instead of waiting for a JVM start and a model reload; it costs a second process holding what the hooks load (memory, a GPU context).
`supervisor.health()` is a snapshot for logs and metrics: state (`IDLE`, `RUNNING`, `DOWN`, `GAVE_UP`, `CLOSED`), pid and uptime, the ready spare's pid, starts, start failures, crashes (total and within the window), last crash; starts, crashes and giving up are also logged through `System.Logger`.

## Writing a service (child side)

Implement `com.qxotic.jota.runtime.isolated.spi.IsolatedService` and list it in `META-INF/services/com.qxotic.jota.runtime.isolated.spi.IsolatedService` on the child's classpath (by default the child uses the parent's classpath).
Payloads are opaque bytes; `Wire` writes and reads typed fields.
`CallContext.emit` streams items, `CallContext.isCancelled` reports a cancel or timeout from the parent.
On the parent side, `IsolatedJvm.start(...)` returns the call's id with its future: `requestCancel(id)` asks the service to stop and still waits for its answer (e.g. a partial result), while cancelling the future gives up on the answer.
Pass bulk data (tensors, logits) through a `SharedMemoryFile` (in `/dev/shm` on Linux) instead of inline in frames.
For repeated calls, the creating side takes files from a `SharedMemoryPool` (size classes, bounded idle files; `discard()` the lease of a failed call, as the other side may still write into it) and the other side keeps them mapped with `SharedMemoryMappings` (checks the file identity on each open, so a recycled path is mapped again).

The built-in `system` service answers `ping`, `echo`, `pid`, `property`, `sleep`, `stream`, `fail`; its crash methods (`halt`, `segv`, `abort`) only work in a child started with `-Djota.isolated.testCrashes=true`.

## Behaviour

- The parent binds the socket in a private (`rwx------`) temp directory; the child connects and proves itself with a random token passed in its environment (not on the command line, visible in `ps`). No port, no network exposure.
- Frames are `int length | byte type | long callId | payload`, big-endian, length-checked (`maxFrameBytes`, default 256 MiB); types `HELLO`, `REQUEST`, `RESPONSE`, `ERROR`, `STREAM`, `CANCEL`, `GOODBYE`, `PING` / `PONG`. Payloads are opaque bytes, never Java serialization; a remote exception arrives as `IsolatedRemoteException` (remote class name, message, the child's stack trace as its cause), never as the remote class itself.
- Each side writes frames from a single writer thread (a thread interrupted while writing would close the channel).
- One worker thread by default (`serverThreads`): native libraries often keep per-thread state.
- Cancelling is a flag, never a thread interrupt: interrupting native code is unsafe.
- A call timeout cancels the call; with `timeoutAction(KILL)` it kills the child instead, since a native call that hangs never sees the flag.
- `heartbeat(interval, timeout)` pings the child's I/O thread and kills a child that stops answering (wedged but alive); long calls do not trip it.
- The child halts as soon as the parent's socket closes or the parent process exits.
- When the work directory's path is too long for a Unix domain socket (more than 100 bytes: macOS allows 104, Linux 108), the socket is bound in a short private directory under `/tmp` instead, deleted once the child is connected.
- Shared memory files are named `jota-shm-<creator pid>-*.bin`; a new `SharedMemoryPool` deletes those whose creator is gone (a parent killed before it could delete them would otherwise hold RAM in `/dev/shm`).
- A clean `close()` deletes the temp work directory unless it holds an `hs_err` file.
- With `logDirectory(dir)` each start writes its own `child-<start time>.out` / `.err` (and `hs_err_pid<pid>.log`) there, the newest `maxLogFiles` starts are kept, and the crash report names the files; without it, the output goes to `child.out` / `child.err` in the temp work directory, and a supervisor keeps only the work directory of the last crashed child.
- A crash report (`IsolatedCrashException.report()`) has the exit code and what it means (the signal on Unix, the NTSTATUS such as `0xC0000005 EXCEPTION_ACCESS_VIOLATION` on Windows), the `hs_err` header (fault, problematic frame), the tail of the child's stderr and the paths of its output files; a child that exits before connecting (bad JVM option, missing class) reports its stderr too.

## Costs and limits

- A child start costs a JVM start (≈ 0.3–1 s with the parent's classpath); a model load usually dominates. `warmSpare` hides it after a crash.
- A small frame round trip over the Unix socket is ≈ 10–30 µs: free per token, too much per tensor op.
- The child has its own heap; data loaded there from a file (a mapped model) lives only in the child.
- Stream items are handed to `onItem` on the parent's reader thread: a slow consumer delays every other call's frames of that child (and the socket then throttles the child). Hand items off to another thread if the consumer can be slow.
- Tested on Linux only; Windows (NTSTATUS exit codes decoded, temp dir instead of `/dev/shm`) and macOS (short socket path fallback) have not been run.

## Test

```bash
cd jota && mvn -pl jota-backend-isolated test
```

The tests crash real children (halt, SIGKILL, a real SIGSEGV and a libc `abort()` through FFM, SIGSTOP for the heartbeat, SIGKILL of a parent JVM) and check that the test JVM survives and no child is left behind.
