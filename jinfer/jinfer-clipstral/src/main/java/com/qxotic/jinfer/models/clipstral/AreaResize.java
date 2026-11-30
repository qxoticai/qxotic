package com.qxotic.jinfer.models.clipstral;

import java.util.Arrays;

/**
 * OpenCV's {@code resize(..., INTER_AREA)} of a float image, the resize the model was trained
 * behind: every target pixel is the mean of the source area it covers when both axes shrink, and
 * OpenCV's stand-in for that otherwise, a bilinear blend weighted by the covered fraction.
 */
final class AreaResize {
    private AreaResize() {}

    /** {@code source}, interleaved {@code [height, width, channels]}, at the target size. */
    static float[] resize(
            float[] source, int height, int width, int channels, int toHeight, int toWidth) {
        // OpenCV derives the step from the rounded inverse, so do the same
        double inverseX = (double) toWidth / width, inverseY = (double) toHeight / height;
        double scaleX = 1 / inverseX, scaleY = 1 / inverseY;
        float[] out = new float[toHeight * toWidth * channels];
        if (scaleX >= 1 && scaleY >= 1) {
            mean(
                    source,
                    width,
                    channels,
                    out,
                    toWidth,
                    new Taps(width, toWidth, scaleX),
                    new Taps(height, toHeight, scaleY));
            return out;
        }
        int[] left = new int[toWidth];
        float[] blendX = new float[toWidth];
        for (int dx = 0; dx < toWidth; dx++) {
            left[dx] = Math.min((int) Math.floor(dx * scaleX), width - 1);
            blendX[dx] = left[dx] == width - 1 ? 0f : fraction(dx, left[dx], inverseX);
        }
        for (int dy = 0; dy < toHeight; dy++) {
            int sy = (int) Math.floor(dy * scaleY);
            float blendY = fraction(dy, sy, inverseY);
            int top = Math.min(sy, height - 1) * width * channels;
            int bottom = Math.min(sy + 1, height - 1) * width * channels;
            for (int dx = 0; dx < toWidth; dx++) {
                int a = left[dx] * channels, b = Math.min(left[dx] + 1, width - 1) * channels;
                float fx = blendX[dx];
                for (int c = 0; c < channels; c++) {
                    float upper = source[top + a + c] * (1f - fx) + source[top + b + c] * fx;
                    float lower = source[bottom + a + c] * (1f - fx) + source[bottom + b + c] * fx;
                    out[(dy * toWidth + dx) * channels + c] =
                            upper * (1f - blendY) + lower * blendY;
                }
            }
        }
        return out;
    }

    /** The area mean: each source row gathered along x, then spread over the rows it feeds. */
    private static void mean(
            float[] source, int width, int channels, float[] out, int toWidth, Taps x, Taps y) {
        float[] row = new float[toWidth * channels];
        for (int j = 0; j < y.count; j++) {
            Arrays.fill(row, 0f);
            int from = y.source[j] * width * channels;
            for (int k = 0; k < x.count; k++) {
                int s = from + x.source[k] * channels, d = x.target[k] * channels;
                for (int c = 0; c < channels; c++) row[d + c] += source[s + c] * x.weight[k];
            }
            int to = y.target[j] * toWidth * channels;
            for (int i = 0; i < row.length; i++) out[to + i] += y.weight[j] * row[i];
        }
    }

    /** How far target cell {@code d} reaches past source cell {@code s}, as a blend weight. */
    private static float fraction(int d, int s, double inverse) {
        float f = (float) ((d + 1) - (s + 1) * inverse);
        return f <= 0 ? 0f : f - (float) Math.floor(f);
    }

    /** One axis of the area mean: which source cells each target cell covers, and how much. */
    private static final class Taps {
        final int[] target, source;
        final float[] weight;
        int count;

        Taps(int size, int toSize, double scale) {
            target = new int[size * 2];
            source = new int[size * 2];
            weight = new float[size * 2];
            for (int d = 0; d < toSize; d++) {
                double from = d * scale, to = from + scale;
                double cell = Math.min(scale, size - from);
                int last = Math.min((int) Math.floor(to), size - 1);
                int first = Math.min((int) Math.ceil(from), last);
                if (first - from > 1e-3) add(d, first - 1, (first - from) / cell);
                for (int s = first; s < last; s++) add(d, s, 1 / cell);
                if (to - last > 1e-3) add(d, last, Math.min(Math.min(to - last, 1), cell) / cell);
            }
        }

        private void add(int d, int s, double w) {
            target[count] = d;
            source[count] = s;
            weight[count++] = (float) w;
        }
    }
}
