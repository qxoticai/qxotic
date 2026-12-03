# jota-backend-isolated — architecture

How the module is built: processes, threads, packages, and the main flows. What it does and how to configure it is in the [README](README.md).

## Two processes

The parent (your JVM) never runs the risky native code. It starts a child JVM, talks to it over a private Unix domain socket, and passes bulk data through shared memory files.

```mermaid
flowchart LR
    subgraph parent["Parent JVM"]
        app["application"]
        sup["IsolatedSupervisor<br/>restart, warm spare, health"]
        jvm["IsolatedJvm<br/>reader / writer / heartbeat threads"]
        pool["SharedMemoryPool"]
        app --> sup
        app --> pool
        sup --> jvm
    end

    subgraph child["Child JVM"]
        main["IsolatedServerMain<br/>reader / workers / writer"]
        sys["SystemService<br/>system"]
        user["your IsolatedService"]
        maps["SharedMemoryMappings"]
        main --> sys
        main --> user
        user --> maps
    end

    jvm <== "Unix domain socket<br/>frames" ==> main
    pool -. "/dev/shm files" .- maps
```

The module (root package, `wire`, `server`, `spi`) uses nothing from jota: any native work (an LLM call, a model load) can be isolated as a service.

## Packages

```mermaid
flowchart TB
    spi["spi<br/>IsolatedService, CallContext"]
    wire["wire<br/>Frame, FrameType, FrameIO, Wire"]
    root["root<br/>IsolatedJvm, IsolatedSupervisor, IsolationConfig,<br/>SharedMemoryFile / Pool / Mappings, exceptions"]
    server["server<br/>IsolatedServerMain, SystemService"]

    root --> wire
    root --> server
    server --> wire
    server --> spi
```

The child finds services with `ServiceLoader` through `META-INF/services/com.qxotic.jota.runtime.isolated.spi.IsolatedService`; `SystemService` is built in.

## Starting a child

```mermaid
sequenceDiagram
    autonumber
    participant P as IsolatedJvm.start (parent)
    participant OS as OS
    participant C as IsolatedServerMain (child)

    P->>OS: private work dir (rwx------), bind Unix socket<br/>(short /tmp dir if the path exceeds 100 bytes)
    P->>OS: spawn java ... IsolatedServerMain <socket><br/>token in the environment, not on the command line
    par accept or early exit
        P->>P: wait for accept()
    and
        OS-->>P: process.onExit() → crash report with stderr<br/>(bad JVM option, missing class)
    end
    C->>P: connect
    C->>C: watch the parent process: halt(3) when it exits
    C->>P: HELLO (protocol version, pid, token)
    P->>P: check version, token and pid = the spawned process
    P->>P: start reader + writer threads (and heartbeat if configured)
    Note over P,C: ready: calls may flow
```

## A call

Frames are `int length | byte type | long callId | payload`, big-endian and length-checked. Each side writes from one writer thread; the child runs calls on a fixed worker pool (`serverThreads`, default 1, because native libraries often keep per-thread state).

```mermaid
sequenceDiagram
    autonumber
    participant A as caller
    participant W as parent writer
    participant R as parent reader
    participant CR as child reader
    participant CW as child worker
    participant CWr as child writer

    A->>W: invoke / callStreaming → future (callId)
    W->>CR: REQUEST(callId, service, method, payload)
    CR->>CW: dispatch to the service
    loop streaming
        CW->>CWr: CallContext.emit(item)
        CWr->>R: STREAM(callId, item)
        R->>A: onItem(item) on the reader thread
    end
    alt success
        CWr->>R: RESPONSE(callId, bytes)
        R->>A: complete future
    else service threw
        CWr->>R: ERROR(callId, class, message, stack)
        R->>A: IsolatedRemoteException
    end
    opt cancel or timeout
        A->>W: CANCEL(callId): a flag the service polls, never an interrupt
        Note over A,CW: timeoutAction(KILL): kill the child instead,<br/>a hung native call never sees the flag
    end
    opt heartbeat
        W->>CR: PING
        CR->>R: PONG, answered by the child's reader:<br/>long calls do not trip it
    end
```

## Crash and restart

```mermaid
sequenceDiagram
    autonumber
    participant A as caller
    participant S as IsolatedSupervisor
    participant J as IsolatedJvm (old)
    participant C as child (old)
    participant N as IsolatedJvm (new or warm spare)

    C--xC: SIGSEGV / abort / OOM / missed heartbeat
    J->>J: process exit or connection lost
    J->>J: CrashReport: exit code + signal/NTSTATUS,<br/>hs_err header, stderr tail, log paths
    J-->>A: every pending call fails: IsolatedCrashException
    A->>S: next call
    alt crashes in window ≤ maxRestarts
        S->>N: take the warm spare, or start a child
        S->>N: run onStart hooks (reload model, ...)
        S->>N: forward the call
    else too many crashes
        S-->>A: GAVE_UP: every call fails for good
    end
```

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> RUNNING: first call starts a child
    RUNNING --> DOWN: crash, or child closed
    DOWN --> RUNNING: next call starts a child (or takes the spare)
    DOWN --> GAVE_UP: more than maxRestarts crashes within the window
    IDLE --> CLOSED: close()
    RUNNING --> CLOSED: close()
    DOWN --> CLOSED: close()
    GAVE_UP --> CLOSED: close()
```

Only `IsolatedCrashException` counts as a crash; a child closed on purpose or a failing start hook does not.

## Shared memory

```mermaid
flowchart LR
    subgraph parent
        pool["SharedMemoryPool<br/>size classes (≤ 12.5 % or 1 MiB waste),<br/>bounded idle list"]
        lease["Lease<br/>one call at a time;<br/>discard() after a failed call"]
    end
    subgraph shm["/dev/shm"]
        f["jota-shm-&lt;creator pid&gt;-*.bin"]
    end
    subgraph child
        maps["SharedMemoryMappings<br/>kept mapped; file identity checked,<br/>a recycled path is mapped again"]
    end
    pool --> lease --> f
    maps --> f
    pool -. "on creation: delete files whose creator pid is gone" .-> f
```

## Threads

| side | thread | role |
|---|---|---|
| parent | `isolated-accept` | waits for the child's connection at start-up |
| parent | reader (per child) | reads frames, completes futures, runs stream callbacks |
| parent | writer (per child) | the only writer of the socket (an interrupted writer would close it) |
| parent | heartbeat (optional) | sends PING, kills a child whose PONG is late |
| parent | supervisor spare starter (optional) | starts the warm spare and runs its hooks |
| child | reader | reads frames; answers PING; sets cancel flags; halts when the parent closes |
| child | `isolated-worker` × `serverThreads` | runs service calls |
| child | writer | the only writer of the socket |
| child | parent watcher | `ProcessHandle.parent().onExit()` → `halt(3)` |

## Design rules

- A crash in the child must never reach the parent: no lock is held across a remote call, every wait has a failure path (process exit, connection loss, heartbeat, timeout).
- Bytes only on the wire: no Java serialization; a remote exception arrives as `IsolatedRemoteException` (class name, message, remote stack as cause).
- Cancel is a flag, never an interrupt: interrupting native code is unsafe.
- The child exits with `halt`, never `exit`: a wedged native library must not keep it alive in a shutdown hook.
- Not a security sandbox: the child runs as the same user; the socket's private directory and the token keep other local processes out.
