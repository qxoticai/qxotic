package com.qxotic.jinfer.kernels;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.Builder;
import com.qxotic.format.gguf.GGMLType;
import com.qxotic.format.gguf.GGUF;
import com.qxotic.format.gguf.GGUFFormatException;
import com.qxotic.format.gguf.TensorEntry;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.List;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class ModelLoaderTest {

    @Test
    void diagnosesConfinedWeightsBeforeMapping(@TempDir Path dir) throws Exception {
        Path file = Files.write(dir.resolve("weights.bin"), new byte[Float.BYTES]);
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ);
                Arena arena = Arena.ofConfined()) {
            var failure =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> ModelLoader.loadTensors(channel, 0, List.of(), arena));
            assertTrue(failure.getMessage().contains("Confined arenas"));
            assertTrue(arena.scope().isAlive());
        }
    }

    /**
     * A GGUF whose tensor table promises more bytes than the file holds fails by name, not deep in
     * a view.
     */
    @Test
    void aTruncatedFileNamesTheTensorAndTheSizes(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("header-only.gguf");
        GGUF.write(
                Builder.newBuilder()
                        .putTensor(
                                TensorEntry.create(
                                        "blk.0.attn_q.weight", new long[] {4, 4}, GGMLType.F32, 0))
                        .build(),
                file);
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ);
                Arena arena = Arena.ofShared()) {
            GGUF gguf = GGUF.read(file);
            var failure =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> ModelLoader.loadTensors(channel, gguf, arena));
            assertTrue(failure.getMessage().contains("blk.0.attn_q.weight"), failure.getMessage());
            assertTrue(failure.getMessage().contains("truncated"), failure.getMessage());
            assertTrue(failure.getMessage().contains("64"), failure.getMessage()); // 4*4 floats
        }
    }

    @Test
    void rejectsUnalignedEmbeddedTensorData(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("model.gguf");
        GGUF.write(Builder.newBuilder().build(), file);
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ);
                Arena arena = Arena.ofShared()) {
            var failure =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> ModelLoader.loadTensors(channel, 1, List.of(), arena));
            assertTrue(failure.getMessage().contains("4-byte aligned"), failure.getMessage());
        }
    }

    @Test
    void mapsAnEmbeddedGgufThroughItsRelocatedHeader(@TempDir Path dir) throws Exception {
        // a GGUF sitting at byte 4096 of a larger file, as an entry of a self-archive does
        Path standalone = dir.resolve("model.gguf");
        GGUF.write(
                Builder.newBuilder()
                        .putTensor(TensorEntry.create("w", new long[] {2}, GGMLType.F32, 0))
                        .build(),
                standalone);
        byte[] header = Files.readAllBytes(standalone);
        long dataOffset = GGUF.read(standalone).getTensorDataOffset();
        byte[] payload =
                ByteBuffer.allocate(2 * Float.BYTES)
                        .order(ByteOrder.LITTLE_ENDIAN)
                        .putFloat(1.5f)
                        .putFloat(-2.5f)
                        .array();
        int base = 4096;
        byte[] archive = new byte[base + (int) dataOffset + payload.length];
        System.arraycopy(header, 0, archive, base, header.length);
        System.arraycopy(payload, 0, archive, base + (int) dataOffset, payload.length);
        Path file = Files.write(dir.resolve("archive"), archive);

        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ);
                Arena arena = Arena.ofShared()) {
            channel.position(base);
            GGUF embedded = GGUF.read(channel).at(base);
            var tensors = ModelLoader.loadTensors(channel, embedded, arena);
            MemorySegment w = tensors.get("w").memory().base();
            assertEquals(1.5f, w.get(ValueLayout.JAVA_FLOAT_UNALIGNED, 0));
            assertEquals(-2.5f, w.get(ValueLayout.JAVA_FLOAT_UNALIGNED, Float.BYTES));
        }
    }

    @Test
    void anEmbeddedGgufWhoseFileEndsEarlyNamesTheTensor(@TempDir Path dir) throws Exception {
        Path standalone = dir.resolve("model.gguf");
        GGUF.write(
                Builder.newBuilder()
                        .putTensor(TensorEntry.create("w", new long[] {2}, GGMLType.F32, 0))
                        .build(),
                standalone);
        byte[] header = Files.readAllBytes(standalone);
        int base = 4096;
        byte[] archive = new byte[base + header.length]; // the tensor bytes never made it in
        System.arraycopy(header, 0, archive, base, header.length);
        Path file = Files.write(dir.resolve("archive"), archive);

        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ);
                Arena arena = Arena.ofShared()) {
            channel.position(base);
            GGUF embedded = GGUF.read(channel).at(base);
            var failure =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> ModelLoader.loadTensors(channel, embedded, arena));
            assertTrue(failure.getMessage().contains("w"), failure.getMessage());
        }
    }

    @Test
    void anUnalignedRelocationIsRejected(@TempDir Path dir) throws Exception {
        Path standalone = dir.resolve("model.gguf");
        GGUF.write(Builder.newBuilder().build(), standalone);
        GGUF gguf = GGUF.read(standalone);
        try (FileChannel channel = FileChannel.open(standalone, StandardOpenOption.READ);
                Arena arena = Arena.ofShared()) {
            var failure =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> ModelLoader.loadTensors(channel, gguf.at(3), arena));
            assertTrue(failure.getMessage().contains("4-byte aligned"), failure.getMessage());
        }
    }

    @Test
    void mapsOnlyTensorData(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("model.gguf");
        GGUF.write(
                Builder.newBuilder()
                        .putTensor(TensorEntry.create("test", new long[] {1}, GGMLType.F32, 0))
                        .build(),
                file);
        GGUF gguf = GGUF.read(file);
        Files.write(file, new byte[68], StandardOpenOption.APPEND);

        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ);
                Arena arena = Arena.ofShared()) {
            var tensors = ModelLoader.loadTensors(channel, gguf, arena);
            assertEquals(Float.BYTES, tensors.get("test").memory().base().byteSize());
        }
    }

    @Test
    void validatesBoundedTensorData() {
        GGUF gguf =
                Builder.newBuilder()
                        .putTensor(TensorEntry.create("weight", new long[] {4}, GGMLType.F32, 8))
                        .build();
        TensorEntry weight = gguf.getTensor("weight");
        long required = gguf.getTensorDataOffset() + weight.offset() + weight.byteSize();

        ModelLoader.requireComplete(gguf, required, "model.gguf");
        assertThrows(
                IllegalArgumentException.class,
                () -> ModelLoader.requireComplete(gguf, required - 1, "model.gguf"));
    }

    @Test
    void rejectsNegativeTensorOffsets() {
        GGUF gguf =
                Builder.newBuilder()
                        .putTensor(TensorEntry.create("weight", new long[] {1}, GGMLType.F32, -1))
                        .build(false);

        assertThrows(
                IllegalArgumentException.class,
                () -> ModelLoader.requireComplete(gguf, Long.MAX_VALUE, "model.gguf"));
    }

    private static Path part(
            Path dir,
            int fileNo,
            int fileCount,
            int partNo,
            int statedCount,
            int total,
            String name,
            float a,
            float b)
            throws Exception {
        Path file = dir.resolve(String.format("m-%05d-of-%05d.gguf", fileNo, fileCount));
        Builder builder =
                Builder.newBuilder()
                        .putUnsignedShort("split.no", (short) (partNo - 1))
                        .putUnsignedShort("split.count", (short) statedCount)
                        .putInteger("split.tensors.count", total)
                        .putTensor(TensorEntry.create(name, new long[] {2}, GGMLType.F32, 0));
        if (fileNo == 1) builder.putString("general.architecture", "llama");
        Files.deleteIfExists(file);
        GGUF.write(builder.build(), file);
        byte[] header = Files.readAllBytes(file);
        ByteBuffer bytes =
                ByteBuffer.allocate((int) GGUF.read(file).getTensorDataOffset() + 2 * Float.BYTES)
                        .order(ByteOrder.LITTLE_ENDIAN);
        bytes.put(header).position(bytes.capacity() - 2 * Float.BYTES).putFloat(a).putFloat(b);
        return Files.write(file, bytes.array());
    }

    private static Path part(Path dir, int no, int total, String name, float a, float b)
            throws Exception {
        return part(dir, no, 2, no, 2, total, name, a, b);
    }

    @Test
    void mapsTheTensorsOfEveryPartOfASplit(@TempDir Path dir) throws Exception {
        part(dir, 1, 2, "a", 1.5f, -2.5f);
        Path second = part(dir, 2, 2, "b", 3.5f, 4.5f);
        GGUF header = ModelLoader.readModelHeader(second);
        assertEquals("llama", header.getString("general.architecture"));
        try (Arena arena = Arena.ofShared()) {
            var tensors = ModelLoader.loadTensors(second, header, arena);
            assertEquals(2, tensors.size());
            MemoryView<MemorySegment> a = tensors.get("a"), b = tensors.get("b");
            assertEquals(
                    -2.5f,
                    a.memory().base().get(ValueLayout.JAVA_FLOAT_UNALIGNED, a.byteOffset() + 4));
            assertEquals(
                    3.5f, b.memory().base().get(ValueLayout.JAVA_FLOAT_UNALIGNED, b.byteOffset()));
        }
    }

    /** One part through the one-file form would be a model missing the other parts' weights. */
    @Test
    void theOneFileFormRefusesAPartOfASplit(@TempDir Path dir) throws Exception {
        Path first = part(dir, 1, 2, "a", 1.5f, -2.5f);
        try (FileChannel channel = FileChannel.open(first);
                Arena arena = Arena.ofShared()) {
            var failure =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> ModelLoader.loadTensors(channel, GGUF.read(first), arena));
            assertTrue(failure.getMessage().contains("2 files"), failure.getMessage());
        }
    }

    /** As upstream's Qwen 4, whose first part is the metadata alone. */
    @Test
    void aPartWithoutTensorsMapsNothing(@TempDir Path dir) throws Exception {
        Path first = dir.resolve("m-00001-of-00002.gguf");
        GGUF.write(
                Builder.newBuilder()
                        .putUnsignedShort("split.no", (short) 0)
                        .putUnsignedShort("split.count", (short) 2)
                        .putInteger("split.tensors.count", 1)
                        .build(),
                first);
        part(dir, 2, 1, "b", 3.5f, 4.5f);
        try (Arena arena = Arena.ofShared()) {
            var tensors = ModelLoader.loadTensors(first, ModelLoader.readModelHeader(first), arena);
            assertEquals(Set.of("b"), tensors.keySet());
        }
    }

    @Test
    void missingPartIsNamed(@TempDir Path dir) throws Exception {
        Path first = part(dir, 1, 2, "a", 1.5f, -2.5f);
        try (Arena arena = Arena.ofShared()) {
            GGUF gguf = ModelLoader.readModelHeader(first);
            NoSuchFileException failure =
                    assertThrows(
                            NoSuchFileException.class,
                            () -> ModelLoader.loadTensors(first, gguf, arena));
            assertTrue(failure.getMessage().contains("m-00002-of-00002.gguf"));
        }
    }

    @Test
    void wrongSplitNoOrCountIsRefused(@TempDir Path dir) throws Exception {
        Path first = part(dir, 1, 2, 1, 2, 2, "a", 1f, 2f);
        part(dir, 2, 2, 1, 2, 2, "b", 3f, 4f);
        try (Arena arena = Arena.ofShared()) {
            GGUF gguf = ModelLoader.readModelHeader(first);
            GGUFFormatException failure =
                    assertThrows(
                            GGUFFormatException.class,
                            () -> ModelLoader.loadTensors(first, gguf, arena));
            assertTrue(failure.getMessage().contains("part 1 of 2"), failure.getMessage());
        }

        part(dir, 2, 2, 2, 3, 2, "b", 3f, 4f);
        try (Arena arena = Arena.ofShared()) {
            GGUF gguf = ModelLoader.readModelHeader(first);
            GGUFFormatException failure =
                    assertThrows(
                            GGUFFormatException.class,
                            () -> ModelLoader.loadTensors(first, gguf, arena));
            assertTrue(failure.getMessage().contains("part 2 of 3"), failure.getMessage());
        }
    }

    @Test
    void duplicateTensorAcrossPartsIsRefused(@TempDir Path dir) throws Exception {
        Path first = part(dir, 1, 2, "a", 1f, 2f);
        part(dir, 2, 2, "a", 3f, 4f);
        try (Arena arena = Arena.ofShared()) {
            GGUF gguf = ModelLoader.readModelHeader(first);
            GGUFFormatException failure =
                    assertThrows(
                            GGUFFormatException.class,
                            () -> ModelLoader.loadTensors(first, gguf, arena));
            assertTrue(failure.getMessage().contains("tensor a"), failure.getMessage());
        }
    }

    @Test
    void tensorCountMismatchIsRefused(@TempDir Path dir) throws Exception {
        Path first = part(dir, 1, 5, "a", 1f, 2f);
        part(dir, 2, 5, "b", 3f, 4f);
        try (Arena arena = Arena.ofShared()) {
            GGUF gguf = ModelLoader.readModelHeader(first);
            GGUFFormatException failure =
                    assertThrows(
                            GGUFFormatException.class,
                            () -> ModelLoader.loadTensors(first, gguf, arena));
            assertTrue(failure.getMessage().contains("states 5 tensors"), failure.getMessage());
        }
    }

    @Test
    void splitPartUnderPlainNameAndNumberedNonSplitAreRefused(@TempDir Path dir) throws Exception {
        Path renamed = dir.resolve("m.gguf");
        Files.move(part(dir, 2, 3, 2, 3, 3, "b", 1f, 2f), renamed);
        try (Arena arena = Arena.ofShared()) {
            GGUF gguf = ModelLoader.readModelHeader(renamed);
            GGUFFormatException failure =
                    assertThrows(
                            GGUFFormatException.class,
                            () -> ModelLoader.loadTensors(renamed, gguf, arena));
            assertTrue(failure.getMessage().contains("part 2 of 3"), failure.getMessage());
        }

        Path numberedPlain = dir.resolve("x-00001-of-00002.gguf");
        GGUF.write(
                Builder.newBuilder().putString("general.architecture", "llama").build(),
                numberedPlain);
        Files.copy(numberedPlain, dir.resolve("x-00002-of-00002.gguf"));
        try (Arena arena = Arena.ofShared()) {
            GGUF gguf = ModelLoader.readModelHeader(numberedPlain);
            GGUFFormatException failure =
                    assertThrows(
                            GGUFFormatException.class,
                            () -> ModelLoader.loadTensors(numberedPlain, gguf, arena));
            assertTrue(
                    failure.getMessage().contains("x-00001-of-00002.gguf"), failure.getMessage());
        }
    }

    @Test
    void oneOfOneSplitLoadsCleanly(@TempDir Path dir) throws Exception {
        Path only = part(dir, 1, 1, 1, 1, 1, "a", 1.5f, -2.5f);
        try (Arena arena = Arena.ofShared()) {
            var tensors = ModelLoader.loadTensors(only, ModelLoader.readModelHeader(only), arena);
            assertEquals(Set.of("a"), tensors.keySet());
        }
    }

    @Test
    void singleFileWithZeroSplitNumberingLoadsAsRegularModel(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("m-00000-of-00000.gguf");
        GGUF gguf = Builder.newBuilder().putString("general.architecture", "llama").build();
        GGUF.write(gguf, file);
        try (Arena arena = Arena.ofShared()) {
            var tensors = ModelLoader.loadTensors(file, ModelLoader.readModelHeader(file), arena);
            assertEquals(Set.of(), tensors.keySet());
        }
    }

    @Test
    void aLaterPartsOwnHeaderIsRefusedByName(@TempDir Path dir) throws Exception {
        part(dir, 1, 2, "a", 1.5f, -2.5f);
        Path second = part(dir, 2, 2, "b", 3.5f, 4.5f);
        try (Arena arena = Arena.ofShared()) {
            var refused =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> ModelLoader.loadTensors(second, GGUF.read(second), arena));
            assertTrue(refused.getMessage().contains("readModelHeader"), refused.getMessage());
        }
    }
}
