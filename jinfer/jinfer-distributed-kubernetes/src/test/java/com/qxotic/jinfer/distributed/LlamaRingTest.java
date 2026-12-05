package com.qxotic.jinfer.distributed;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class LlamaRingTest {

    private static final long GIB = 1L << 30;

    @Test
    void detectedMemoryReservesTheHeapAndTheJvmOverhead() {
        DistributedSettings settings = DistributedSettings.defaults(); // 1 GiB reserve
        assertEquals(
                8 * GIB + LlamaRing.JVM_OVERHEAD, LlamaRing.reservedBytes(settings, 8 * GIB, 1));
        assertEquals(GIB, LlamaRing.reservedBytes(settings, 256L << 20, 1)); // reserve is a floor
        assertEquals(GIB, LlamaRing.reservedBytes(settings, Long.MAX_VALUE, 1)); // no heap limit
    }

    @Test
    void inProcessRanksCountTheSharedHeapOnce() {
        DistributedSettings settings = DistributedSettings.defaults().withMode("inproc");
        assertEquals(
                8 * GIB + LlamaRing.JVM_OVERHEAD, LlamaRing.reservedBytes(settings, 8 * GIB, 0));
        assertEquals(GIB, LlamaRing.reservedBytes(settings, 8 * GIB, 1)); // the reserve only
        assertEquals(GIB, LlamaRing.reservedBytes(settings, 8 * GIB, 2));
    }

    @Test
    void anExplicitNodeMemoryIsPlannedAsStated() {
        DistributedSettings settings = DistributedSettings.defaults().withMemory(GIB, 0);
        assertEquals(0, LlamaRing.reservedBytes(settings, 8 * GIB, 0));
        assertEquals(GIB, LlamaRing.nodeMemory(settings, 64 * GIB, 3));
        assertEquals(GIB, LlamaRing.nodeMemory(settings.withMode("inproc"), 64 * GIB, 3));
    }

    @Test
    void inProcessRanksShareTheDetectedMemory() {
        DistributedSettings tcp = DistributedSettings.defaults().withMode("tcp");
        assertEquals(64 * GIB, LlamaRing.nodeMemory(tcp, 64 * GIB, 4)); // one host per rank
        DistributedSettings inproc = DistributedSettings.defaults().withMode("inproc");
        assertEquals(16 * GIB, LlamaRing.nodeMemory(inproc, 64 * GIB, 4)); // one host, 4 ranks
    }
}
