package com.qxotic.jinfer.models.clipstral;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;

final class AreaResizeTest {

    /**
     * Every branch against OpenCV's own output ({@code scripts/clipstral-reference.py resize}): a
     * whole-number shrink, a fractional one, growth, one axis each way, and the same size.
     */
    @Test
    void matchesOpenCv() throws IOException {
        List<String> lines;
        try (InputStream in = AreaResizeTest.class.getResourceAsStream("area-resize.txt")) {
            lines = new String(in.readAllBytes(), StandardCharsets.US_ASCII).lines().toList();
        }
        int cases = lines.size() / 3;
        for (int i = 0; i < lines.size(); i += 3) {
            int[] size =
                    Arrays.stream(lines.get(i).split(" ")).mapToInt(Integer::parseInt).toArray();
            assertArrayEquals(
                    floats(lines.get(i + 2)),
                    AreaResize.resize(
                            floats(lines.get(i + 1)), size[0], size[1], 3, size[2], size[3]),
                    1e-6f,
                    lines.get(i));
        }
        assertEquals(5, cases);
    }

    private static float[] floats(String line) {
        String[] cells = line.split(" ");
        float[] values = new float[cells.length];
        for (int i = 0; i < cells.length; i++) values[i] = Float.parseFloat(cells[i]);
        return values;
    }

    /** The reference's keep_ratio: Python's round (half to even), then up to whole 28s. */
    @Test
    void targetSizeKeepsTheRatioInWholeMergedPatches() {
        assertArrayEquals(new int[] {448, 392}, Vision.targetSize(600, 519, 448, 28));
        assertArrayEquals(new int[] {336, 448}, Vision.targetSize(70, 100, 448, 28));
        assertArrayEquals(new int[] {112, 448}, Vision.targetSize(500, 2000, 448, 28));
        assertArrayEquals(new int[] {168, 672}, Vision.targetSize(200, 900, 672, 28));
        assertArrayEquals(
                new int[] {28, 448}, Vision.targetSize(57, 896, 448, 28)); // 28.5 rounds down
        assertArrayEquals(new int[] {28, 448}, Vision.targetSize(1, 5000, 448, 28));
    }
}
