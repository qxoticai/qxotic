package com.qxotic.format.gguf.impl;

import com.qxotic.format.gguf.GGMLType;
import com.qxotic.format.gguf.GGUF;
import com.qxotic.format.gguf.GGUFFormatException;
import com.qxotic.format.gguf.MetadataValueType;
import com.qxotic.format.gguf.TensorEntry;
import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.ReadableByteChannel;
import java.nio.channels.SeekableByteChannel;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Comparator;
import java.util.Deque;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

final class ReaderImpl {
    static final int GGUF_MAGIC = 0x46554747;
    static final int ALIGNMENT_DEFAULT_VALUE = 32; // must be a power of 2
    static final String ALIGNMENT_KEY = "general.alignment";

    /** The only version read or written: v2 is found only in files converted in 2023. */
    static final int GGUF_VERSION = 3;

    /** ggml's GGML_MAX_NAME (64) less the NUL terminator: the longest name llama.cpp loads. */
    static final int MAX_TENSOR_NAME_BYTES = 63;

    private static final int METADATA_VALUE_TYPES = MetadataValueType.values().length;
    private int version;
    private int alignment;
    private Map<String, Object> metadata;
    private Map<String, TypeDescriptor> metadataTypes;
    private long totalBytesRead;

    private final ByteBuffer BB_8 = ByteBuffer.allocate(Long.BYTES).order(ByteOrder.LITTLE_ENDIAN);

    GGUF readImpl(ReadableByteChannel byteChannel) throws IOException {
        // The header of the file.
        int tensorCount = readHeader(byteChannel); // gguf_header_t header;
        // Tensor infos, which can be used to locate the tensor data.
        // gguf_tensor_info_t tensor_infos[header.tensor_count];
        Map<String, TensorEntry> tensorInfos = new LinkedHashMap<>(Math.min(tensorCount, 1024));
        for (int i = 0; i < tensorCount; ++i) {
            TensorEntry ti = readTensorEntry(byteChannel);
            if (tensorInfos.containsKey(ti.name())) {
                throw new GGUFFormatException("Duplicate tensor name: " + ti.name());
            }
            tensorInfos.put(ti.name(), ti);
        }
        requireSizedSlots(tensorInfos.values());
        // Padding to the nearest multiple of `ALIGNMENT`.
        // uint8_t _padding[ALIGNMENT - (sizeof(header + tensor_infos) % ALIGNMENT)];
        int padding = (int) GGUFImpl.padding(totalBytesRead, getAlignment());

        // Tensor data.
        //
        // This is arbitrary binary data corresponding to the weights of the model. This data should
        // be close or identical to the data in the original model file, but may be different due to
        // quantization or other optimizations for inference. Any such deviations should be recorded
        // in the metadata or as part of the architecture definition.
        //
        // Each tensor's data must be stored within this array, and located through its
        // `tensor_infos` entry.
        // The offset of each tensor's data must be a multiple of `ALIGNMENT`, and the space between
        // tensors should be padded to `ALIGNMENT` bytes.
        // uint8_t tensor_data[];
        long tensorDataOffset = totalBytesRead + padding;
        return new GGUFImpl(
                this.version, tensorDataOffset, this.metadata, this.metadataTypes, tensorInfos);
    }

    /**
     * Each tensor's size, from its shape and type, must match the room the file gives it: up to the
     * next tensor, alignment padding only, as llama.cpp requires. A tensor may also lie wholly
     * inside another, or share its bytes (Q and K as views of a stacked QK); two tensors that cross
     * are refused. The first tensor starts the data. A type that sizes its tensors wrong (a fork's
     * layout under an upstream id) fails here instead of decoding garbage. The last tensor's end is
     * the loader's to check: a header does not know the file's length.
     */
    private void requireSizedSlots(Collection<TensorEntry> tensors) {
        List<TensorEntry> byOffset = new ArrayList<>(tensors);
        byOffset.sort( // an enclosing tensor before what it holds
                Comparator.comparingLong(TensorEntry::offset)
                        .thenComparing(Comparator.comparingLong(ReaderImpl::end).reversed()));
        Deque<TensorEntry> enclosing = new ArrayDeque<>(); // the innermost last
        long slot = 0; // where the last outermost tensor ends: the data's start at first
        String before = "the tensor data's start";
        for (TensorEntry tensor : byOffset) {
            while (!enclosing.isEmpty() && end(enclosing.getLast()) <= tensor.offset()) {
                enclosing.removeLast();
            }
            if (enclosing.isEmpty()) {
                long gap = tensor.offset() - slot;
                if (gap >= getAlignment()) {
                    throw new GGUFFormatException(
                            gap
                                    + " unused bytes lie between "
                                    + before
                                    + " and "
                                    + describe(tensor)
                                    + ": a type sizes its tensors wrong");
                }
                slot = end(tensor);
                before = describe(tensor);
            } else if (end(tensor) > end(enclosing.getLast())) {
                throw new GGUFFormatException(
                        "Tensors overlap without one holding the other, "
                                + describe(enclosing.getLast())
                                + " and "
                                + describe(tensor)
                                + ": a type sizes its tensors wrong");
            }
            enclosing.addLast(tensor);
        }
    }

    private static long end(TensorEntry tensor) {
        long end = tensor.offset() + tensor.byteSize();
        if (end < 0)
            throw new GGUFFormatException("The data of " + describe(tensor) + " ends past 2^63");
        return end;
    }

    private static String describe(TensorEntry tensor) {
        return "tensor "
                + tensor.name()
                + " ("
                + tensor.byteSize()
                + " bytes of "
                + tensor.ggmlType()
                + " at offset "
                + tensor.offset()
                + ")";
    }

    private GGMLType readGGMLType(ReadableByteChannel byteChannel, String tensorName)
            throws IOException {
        int ggmlTypeId = readInt(byteChannel); // ggml_type type;
        try {
            return GGMLType.fromId(ggmlTypeId);
        } catch (IllegalArgumentException e) { // not chained: its message would repeat ours
            throw new GGUFFormatException(
                    "Tensor " + tensorName + " has unknown GGML type ID " + ggmlTypeId);
        }
    }

    private TensorEntry readTensorEntry(ReadableByteChannel byteChannel) throws IOException {
        // The name of the tensor: a standard GGUF string of at most 63 bytes.
        byte[] nameBytes = readStringBytes(byteChannel); // gguf_string_t name;
        if (nameBytes.length > MAX_TENSOR_NAME_BYTES) {
            throw new GGUFFormatException(
                    "Tensor name too long (>"
                            + MAX_TENSOR_NAME_BYTES
                            + " bytes): "
                            + nameBytes.length);
        }
        String name = new String(nameBytes, StandardCharsets.UTF_8);
        // The number of shape in the tensor. Currently at most 4, but this may change in the
        // future. Unsigned: read as signed, a corrupt high bit is negative and would size the
        // array.
        int n_dimensions =
                plausible(
                        Integer.toUnsignedLong(readInt(byteChannel)), // uint32_t n_dimensions;
                        4,
                        "Tensor " + name + " dimension count");
        // The shape of the tensor.
        long[] dimensions = new long[n_dimensions]; // uint64_t shape[n_dimensions];
        for (int i = 0; i < n_dimensions; ++i) {
            dimensions[i] = readLong(byteChannel);
        }
        // The type of the tensor.
        GGMLType ggmlType = readGGMLType(byteChannel, name); // ggml_type type;
        // The offset of the tensor's data in this file in bytes.
        // This offset is relative to `tensor_data`, not to the start
        // of the file, to make it easier for writers to write the file.
        // Readers should consider exposing this offset relative to the
        // file to make it easier to read the data.
        // Must be a multiple of `ALIGNMENT`.
        long offset = readLong(byteChannel); // uint64_t offset;
        if (offset % getAlignment() != 0) {
            throw new GGUFFormatException(
                    "Tensor offset " + offset + " is not aligned to " + getAlignment());
        }
        try {
            return TensorEntry.create(name, dimensions, ggmlType, offset);
        } catch (IllegalArgumentException e) { // a non-positive or overflowing shape
            throw new GGUFFormatException(e.getMessage(), e);
        }
    }

    // a truncated or corrupt header reads garbage into a length field; refusing it here keeps
    // the failure a GGUFFormatException instead of an ArithmeticException or a multi-GB
    // allocation attempt (the largest real vocabularies are a few hundred thousand entries)
    private static final int MAX_STRING_BYTES = 1 << 28;
    private static final int MAX_COUNT = 1 << 26;

    private static int plausible(long value, int max, String what) { // int max: the cast is exact
        if (value < 0 || value > max) {
            throw new GGUFFormatException(
                    what + " is not plausible: " + Long.toUnsignedString(value));
        }
        return (int) value;
    }

    private String readString(ReadableByteChannel byteChannel) throws IOException {
        return new String(readStringBytes(byteChannel), StandardCharsets.UTF_8);
    }

    private static final int STREAM_INITIAL_BYTES = 64 * 1024;
    private static final int STREAM_INITIAL_ELEMS = 4096;

    private static void requireRemaining(ReadableByteChannel byteChannel, long requiredBytes)
            throws IOException {
        if (byteChannel instanceof SeekableByteChannel) {
            SeekableByteChannel sbc = (SeekableByteChannel) byteChannel;
            long remaining = sbc.size() - sbc.position();
            if (requiredBytes > remaining) {
                throw new EOFException("Unexpected end of stream: the file is truncated");
            }
        }
    }

    private byte[] readStringBytes(ReadableByteChannel byteChannel) throws IOException {
        // A string in GGUF.
        // The length of the string, in bytes.
        int len =
                plausible(
                        readLong(byteChannel), MAX_STRING_BYTES, "string length"); // uint64_t len;
        requireRemaining(byteChannel, len);
        if (len <= STREAM_INITIAL_BYTES || byteChannel instanceof SeekableByteChannel) {
            byte[] bytes = new byte[len]; // char string[len];
            readBytes(byteChannel, bytes);
            return bytes;
        }
        // Streaming channel: grow proportionally to bytes actually read so a tiny corrupt header
        // cannot trigger a 256 MiB allocation before hitting EOF.
        byte[] bytes = new byte[STREAM_INITIAL_BYTES];
        int filled = 0;
        while (filled < len) {
            int chunk = Math.min(len - filled, bytes.length - filled);
            readFully(byteChannel, ByteBuffer.wrap(bytes, filled, chunk));
            filled += chunk;
            if (filled < len && filled == bytes.length) {
                bytes = Arrays.copyOf(bytes, Math.min(len, bytes.length * 2));
            }
        }
        return bytes;
    }

    private int readHeader(ReadableByteChannel byteChannel) throws IOException {
        // Magic number to announce that this is a GGUF file.
        // Must be `GGUF` at the byte level: `0x47` `0x47` `0x55` `0x46`.
        // Your executor might do little-endian byte order, so it might be
        // check for 0x46554747 and letting the endianness cancel out.
        // Consider being *very* explicit about the byte order here.
        int magic = readInt(byteChannel); //    uint32_t magic;
        if (magic != GGUF_MAGIC) {
            throw new GGUFFormatException("Not a GGUF file: it must start with the bytes 'GGUF'");
        }
        // The version of the format implemented.
        this.version = readInt(byteChannel); // uint32_t version;
        if (version != GGUF_VERSION) {
            throw new GGUFFormatException(
                    "Unsupported GGUF version "
                            + Integer.toUnsignedString(version)
                            + ": only version "
                            + GGUF_VERSION
                            + " is read");
        }
        // The number of tensors in the file.
        // This is explicit, instead of being included in the metadata, to ensure it is always
        // present
        // for loading the tensors.
        int tensorCount = plausible(readLong(byteChannel), MAX_COUNT, "tensor_count");
        // The number of metadata key-value pairs.
        int metadataKeyValueCount =
                plausible(readLong(byteChannel), MAX_COUNT, "metadata_kv_count");
        // The metadata key-value pairs.
        // gguf_metadata_kv_t metadata_kv[metadata_kv_count];
        int initialMetaCap = Math.min(metadataKeyValueCount, 1024);
        this.metadata = new LinkedHashMap<>(initialMetaCap);
        this.metadataTypes = new LinkedHashMap<>(initialMetaCap);
        for (int i = 0; i < metadataKeyValueCount; ++i) {
            // The key of the metadata. It is a standard GGUF string, with the following caveats:
            // - It must be a valid ASCII string.
            // - It must be a hierarchical key, where each segment is `lower_snake_case` and
            // separated by a `.`.
            // - It must be at most 2^16-1/65535 bytes long.
            // Any keys that do not follow these rules are invalid.
            String key = readString(byteChannel); // gguf_string_t key;
            if (key.length() >= (1 << 16)) {
                throw new GGUFFormatException("Metadata key too long: " + key.length());
            }
            if (!isValidKey(key)) {
                throw new GGUFFormatException("Invalid metadata key format: " + key);
            }

            // The type of the value.
            // Must be one of the `gguf_metadata_value_type` values.
            MetadataValueType valueType =
                    readMetadataValueType(byteChannel); // gguf_metadata_value_type value_type;
            // The value.
            Object value = readMetadataValueOfType(byteChannel, key, valueType);
            if (metadata.containsKey(key)) {
                throw new GGUFFormatException("Duplicate metadata key: " + key);
            }
            boolean descriptorExists = metadataTypes.containsKey(key);
            if (valueType == MetadataValueType.ARRAY) {
                if (!descriptorExists) {
                    throw new GGUFFormatException("Missing array type descriptor for key: " + key);
                }
            } else if (descriptorExists) {
                throw new GGUFFormatException(
                        "Unexpected type descriptor for non-array key: " + key);
            }

            metadata.put(key, value);
            if (valueType != MetadataValueType.ARRAY) {
                metadataTypes.put(key, TypeDescriptor.scalar(valueType));
            }
        }

        return tensorCount;
    }

    /** A key of lowercase letters, digits, '_', '-' and '.', as the reader and writer accept. */
    static boolean isValidKey(String key) {
        for (int i = 0; i < key.length(); i++) {
            char c = key.charAt(i);
            boolean valid =
                    ('a' <= c && c <= 'z')
                            || ('0' <= c && c <= '9')
                            || c == '_'
                            || c == '-'
                            || c == '.';
            if (!valid) {
                return false;
            }
        }
        return true;
    }

    private Object readArray(ReadableByteChannel byteChannel, String key) throws IOException {
        // Any value type is valid, including arrays.
        MetadataValueType componentType =
                readMetadataValueType(byteChannel); // gguf_metadata_value_type type;
        if (componentType == MetadataValueType.ARRAY) {
            throw new GGUFFormatException("Cannot read array of arrays");
        }
        // Record the array descriptor.
        this.metadataTypes.put(key, TypeDescriptor.array(componentType));
        // Number of elements, not bytes.
        int len = plausible(readLong(byteChannel), MAX_COUNT, "array length"); // uint64_t len;
        int elemMinBytes;
        switch (componentType) {
            case UINT8:
            case INT8:
            case BOOL:
                elemMinBytes = 1;
                break;
            case UINT16:
            case INT16:
                elemMinBytes = 2;
                break;
            case UINT32:
            case INT32:
            case FLOAT32:
                elemMinBytes = 4;
                break;
            case UINT64:
            case INT64:
            case FLOAT64:
            case STRING:
                elemMinBytes = 8;
                break;
            default:
                throw new GGUFFormatException("Found array of unknown type " + componentType);
        }
        requireRemaining(byteChannel, (long) len * elemMinBytes);
        boolean direct = len <= STREAM_INITIAL_ELEMS || byteChannel instanceof SeekableByteChannel;
        int init = direct ? len : STREAM_INITIAL_ELEMS;
        // The array of values.
        // gguf_metadata_value_t array[len];
        switch (componentType) {
            case UINT8:
            case INT8:
                byte[] bytes = new byte[init];
                for (int i = 0; i < len; ++i) {
                    if (i == bytes.length)
                        bytes = Arrays.copyOf(bytes, Math.min(len, bytes.length * 2));
                    bytes[i] = readByte(byteChannel);
                }
                return bytes;
            case UINT16:
            case INT16:
                short[] shorts = new short[init];
                for (int i = 0; i < len; ++i) {
                    if (i == shorts.length)
                        shorts = Arrays.copyOf(shorts, Math.min(len, shorts.length * 2));
                    shorts[i] = readShort(byteChannel);
                }
                return shorts;
            case UINT32:
            case INT32:
                int[] ints = new int[init];
                for (int i = 0; i < len; ++i) {
                    if (i == ints.length)
                        ints = Arrays.copyOf(ints, Math.min(len, ints.length * 2));
                    ints[i] = readInt(byteChannel);
                }
                return ints;
            case UINT64:
            case INT64:
                long[] longs = new long[init];
                for (int i = 0; i < len; ++i) {
                    if (i == longs.length)
                        longs = Arrays.copyOf(longs, Math.min(len, longs.length * 2));
                    longs[i] = readLong(byteChannel);
                }
                return longs;
            case FLOAT32:
                float[] floats = new float[init];
                for (int i = 0; i < len; ++i) {
                    if (i == floats.length)
                        floats = Arrays.copyOf(floats, Math.min(len, floats.length * 2));
                    floats[i] = readFloat(byteChannel);
                }
                return floats;
            case FLOAT64:
                double[] doubles = new double[init];
                for (int i = 0; i < len; ++i) {
                    if (i == doubles.length)
                        doubles = Arrays.copyOf(doubles, Math.min(len, doubles.length * 2));
                    doubles[i] = readDouble(byteChannel);
                }
                return doubles;
            case BOOL:
                boolean[] booleans = new boolean[init];
                for (int i = 0; i < len; ++i) {
                    if (i == booleans.length)
                        booleans = Arrays.copyOf(booleans, Math.min(len, booleans.length * 2));
                    booleans[i] = readBoolean(byteChannel);
                }
                return booleans;
            case STRING:
                String[] strings = new String[init];
                for (int i = 0; i < len; ++i) {
                    if (i == strings.length)
                        strings = Arrays.copyOf(strings, Math.min(len, strings.length * 2));
                    strings[i] = readString(byteChannel);
                }
                return strings;
            default:
                throw new GGUFFormatException("Found array of unknown type " + componentType);
        }
    }

    private Object readMetadataValueOfType(
            ReadableByteChannel byteChannel, String key, MetadataValueType valueType)
            throws IOException {
        switch (valueType) {
            case UINT8: // fall-through
            case INT8:
                return readByte(byteChannel);
            case UINT16: // fall-through
            case INT16:
                return readShort(byteChannel);
            case UINT32: // fall-through
            case INT32:
                return readInt(byteChannel);
            case FLOAT32:
                return readFloat(byteChannel);
            case UINT64: // fall-through
            case INT64:
                return readLong(byteChannel);
            case FLOAT64:
                return readDouble(byteChannel);
            case BOOL:
                return readBoolean(byteChannel);
            case STRING:
                return readString(byteChannel);
            case ARRAY:
                return readArray(byteChannel, key);
            default:
                throw new GGUFFormatException("Unknown metadata value type: " + valueType);
        }
    }

    private ByteBuffer readFully(ReadableByteChannel byteChannel, ByteBuffer byteBuffer)
            throws IOException {
        while (byteBuffer.position() < byteBuffer.limit()) {
            int bytesRead = byteChannel.read(byteBuffer);
            if (bytesRead < 0) {
                throw new EOFException("Unexpected end of stream: the file is truncated");
            } else if (bytesRead > 0) {
                totalBytesRead += bytesRead;
            }
        }
        return byteBuffer;
    }

    private void readBytes(ReadableByteChannel byteChannel, byte[] bytes) throws IOException {
        readFully(byteChannel, ByteBuffer.wrap(bytes));
    }

    private byte readByte(ReadableByteChannel byteChannel) throws IOException {
        return readFully(byteChannel, BB_8.clear().limit(1)).get(0);
    }

    private boolean readBoolean(ReadableByteChannel byteChannel) throws IOException {
        return readByte(byteChannel) != 0;
    }

    private short readShort(ReadableByteChannel byteChannel) throws IOException {
        return readFully(byteChannel, BB_8.clear().limit(2)).getShort(0);
    }

    private int readInt(ReadableByteChannel byteChannel) throws IOException {
        return readFully(byteChannel, BB_8.clear().limit(4)).getInt(0);
    }

    private long readLong(ReadableByteChannel byteChannel) throws IOException {
        return readFully(byteChannel, BB_8.clear().limit(8)).getLong(0);
    }

    private float readFloat(ReadableByteChannel byteChannel) throws IOException {
        return Float.intBitsToFloat(readInt(byteChannel));
    }

    private double readDouble(ReadableByteChannel byteChannel) throws IOException {
        return Double.longBitsToDouble(readLong(byteChannel));
    }

    private MetadataValueType readMetadataValueType(ReadableByteChannel byteChannel)
            throws IOException {
        int index = readInt(byteChannel);
        if (index < 0 || index >= METADATA_VALUE_TYPES) { // checked: no exception to chain
            throw new GGUFFormatException("Invalid metadata value type index: " + index);
        }
        return MetadataValueType.fromIndex(index);
    }

    private int getAlignment() {
        if (alignment != 0) {
            return alignment;
        }
        if (metadataTypes.containsKey(ALIGNMENT_KEY)
                && metadataTypes.get(ALIGNMENT_KEY).type() != MetadataValueType.UINT32) {
            throw new GGUFFormatException(
                    "general.alignment must be UINT32 but was "
                            + metadataTypes.get(ALIGNMENT_KEY).type());
        }
        alignment =
                Math.toIntExact(
                        ((Number) metadata.getOrDefault(ALIGNMENT_KEY, ALIGNMENT_DEFAULT_VALUE))
                                .longValue());
        if (alignment <= 0 || (alignment & (alignment - 1)) != 0) {
            throw new GGUFFormatException(
                    "alignment must be a positive power of two but was " + alignment);
        }
        return alignment;
    }
}
