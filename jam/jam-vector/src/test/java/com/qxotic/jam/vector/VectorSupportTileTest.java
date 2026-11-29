package com.qxotic.jam.vector;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class VectorSupportTileTest {

    @Test
    void theWidthIsExactlyAShapeTheKernelsRunOn() {
        assertEquals(256, VectorSupport.vectorWidth(null, 256));
        assertEquals(256, VectorSupport.vectorWidth(" ", 256));
        assertEquals(128, VectorSupport.vectorWidth(" 128 ", 256));
        for (String bad : new String[] {"64", "1024", "100", "abc"}) {
            IllegalArgumentException e =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> VectorSupport.vectorWidth(bad, 256),
                            bad);
            assertTrue(e.getMessage().startsWith("jam.vector.width must be"), e.getMessage());
        }
    }

    @Test
    void theWideBandNeedsGraalCe25Point4OrNewer() {
        assertTrue(VectorSupport.wideBand(true, "GraalVM CE 25.4.4.1.1+1.1"));
        assertTrue(VectorSupport.wideBand(true, "GraalVM CE 26.0.1+3.1"));
        assertFalse(VectorSupport.wideBand(true, "GraalVM CE 25.2.4+7.1"));
        assertFalse(VectorSupport.wideBand(true, "Oracle GraalVM 25.2.4+7.1"));
        assertTrue(VectorSupport.wideBand(true, "Oracle GraalVM 25.4.4.1.1+1.1"));
        assertFalse(VectorSupport.wideBand(false, "GraalVM CE 25.4.4.1.1+1.1"), "C2 on a CE build");
        assertFalse(VectorSupport.wideBand(false, ""), "OpenJDK C2");
    }

    @Test
    void bandGemmPanelsStayAlignedToPanelGranule() {
        for (int m : new int[] {1, 3, 15, 16, 17, 63, 64, 65, 255, 256, 257, 1024, 4096, 5120}) {
            for (int threads : new int[] {1, 2, 3, 4, 8, 16}) {
                BandGemm.Plan plan = new BandGemm.Plan(32, m, 256, 256, threads);
                assertEquals(0, plan.start(0));
                int last = plan.panels - 1;
                assertEquals(m, plan.start(last) + plan.rows(last));
                for (int p = 0; p < plan.panels; p++) {
                    assertEquals(
                            0,
                            plan.start(p) % BandGemm.PANEL_GRANULE,
                            "m=" + m + " threads=" + threads + " p=" + p);
                    assertTrue(plan.rows(p) > 0);
                    if (p + 1 < plan.panels) {
                        assertEquals(plan.start(p) + plan.rows(p), plan.start(p + 1));
                    }
                }
            }
        }
    }
}
