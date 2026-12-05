package com.qxotic.jota.distributed.program;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.qxotic.jota.DataType;
import com.qxotic.jota.Shape;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class ProgramModelTest {

    private static final BufferSpec H =
            BufferSpec.activation("h", DataType.FP32, Dim.tokens(), Dim.of(4));

    private static SegmentSpec layer(String name, BufferSpec in, BufferSpec out) {
        return new SegmentSpec(
                name,
                "layer",
                SegmentRole.LAYER,
                in.equals(out) ? List.of(in) : List.of(in, out),
                in.name(),
                out.name(),
                List.of(
                        new Step.KernelStep(
                                "k", List.of(in.name()), List.of(out.name()), Map.of())));
    }

    private static SegmentResources none() {
        return new SegmentResources(0, 0, 0, 0, 0, 0);
    }

    @Test
    void shapesResolvePerMicroBatch() {
        ShapeExpr s = ShapeExpr.of(Dim.sum(Dim.startPos(), Dim.tokens()), Dim.of(8));
        assertEquals(Shape.flat(13, 8), s.resolve(new DimBindings(3, 1, 10, 64)));
        assertEquals(4L * 4 * 4, H.byteSize(DimBindings.capacity(4, 64)));
    }

    @Test
    void outputsCannotExceedTokens() {
        assertThrows(IllegalArgumentException.class, () -> new DimBindings(2, 3, 0, 8));
    }

    @Test
    void boundariesMustChain() {
        BufferSpec other = BufferSpec.activation("g", DataType.FP32, Dim.tokens(), Dim.of(4));
        ModelFingerprint m = new ModelFingerprint("m", "0");
        new ModelProgram(m, List.of(layer("a", H, H), layer("b", H, H)), List.of(none(), none()));
        IllegalArgumentException e =
                assertThrows(
                        IllegalArgumentException.class,
                        () ->
                                new ModelProgram(
                                        m,
                                        List.of(layer("a", H, H), layer("b", other, other)),
                                        List.of(none(), none())));
        assertEquals("b reads 'g' but a writes 'h'", e.getMessage());
    }

    @Test
    void rolesComeInOrder() {
        ModelFingerprint m = new ModelFingerprint("m", "0");
        SegmentSpec head =
                new SegmentSpec(
                        "head", "head", SegmentRole.OUTPUT, List.of(H), "h", null, List.of());
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        new ModelProgram(
                                m, List.of(head, layer("a", H, H)), List.of(none(), none())));
    }

    @Test
    void onlyWeightsMayBeQuantized() {
        BufferSpec.weight("w", DataType.Q4_0, 32, 32);
        assertThrows(
                IllegalArgumentException.class,
                () -> BufferSpec.activation("x", DataType.Q4_0, Dim.tokens()));
    }

    @Test
    void boundaryMustBeDeclaredAsActivation() {
        BufferSpec w = BufferSpec.weight("h", DataType.FP32, 4);
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        new SegmentSpec(
                                "a", "layer", SegmentRole.LAYER, List.of(w), "h", "h", List.of()));
    }
}
