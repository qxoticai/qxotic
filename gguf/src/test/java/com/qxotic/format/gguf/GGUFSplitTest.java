package com.qxotic.format.gguf;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;

/**
 * Pure naming and path rules for {@link GGUF#splitNames(String)} and {@link GGUF#splitPaths(Path)}.
 */
public class GGUFSplitTest {

    @Test
    public void plainNamesAreTheirOwnSinglePart() {
        assertEquals(List.of("m-Q8_0.gguf"), GGUF.splitNames("m-Q8_0.gguf"));
        assertEquals(List.of("weights.bin"), GGUF.splitNames("weights.bin"));
        Path plain = Path.of("models/m-Q8_0.gguf");
        assertEquals(List.of(plain), GGUF.splitPaths(plain));
    }

    @Test
    public void anyPartGivesEveryPartInOrder() {
        List<String> expected =
                List.of(
                        "m-Q8_0-00001-of-00003.gguf",
                        "m-Q8_0-00002-of-00003.gguf",
                        "m-Q8_0-00003-of-00003.gguf");
        for (String name : expected) {
            assertEquals(expected, GGUF.splitNames(name));
        }

        List<String> prefixed =
                List.of(
                        "Q8_0/m-00001-of-00003.gguf",
                        "Q8_0/m-00002-of-00003.gguf",
                        "Q8_0/m-00003-of-00003.gguf");
        assertEquals(prefixed, GGUF.splitNames("Q8_0/m-00002-of-00003.gguf"));

        List<String> backslashPrefixed =
                List.of(
                        "sub\\m-00001-of-00003.gguf",
                        "sub\\m-00002-of-00003.gguf",
                        "sub\\m-00003-of-00003.gguf");
        assertEquals(backslashPrefixed, GGUF.splitNames("sub\\m-00002-of-00003.gguf"));

        List<Path> expectedPaths =
                List.of(
                        Path.of("dir/Q8_0/m-00001-of-00003.gguf"),
                        Path.of("dir/Q8_0/m-00002-of-00003.gguf"),
                        Path.of("dir/Q8_0/m-00003-of-00003.gguf"));
        assertEquals(expectedPaths, GGUF.splitPaths(Path.of("dir/Q8_0/m-00002-of-00003.gguf")));
    }

    @Test
    public void singlePartSplitAndExtensionCaseArePreserved() {
        assertEquals(List.of("m-00001-of-00001.gguf"), GGUF.splitNames("m-00001-of-00001.gguf"));
        assertEquals(
                List.of("M-00001-of-00002.GGUF", "M-00002-of-00002.GGUF"),
                GGUF.splitNames("M-00002-of-00002.GGUF"));
        assertEquals(
                List.of(Path.of("M-00001-of-00002.GGUF"), Path.of("M-00002-of-00002.GGUF")),
                GGUF.splitPaths(Path.of("M-00002-of-00002.GGUF")));
    }

    @Test
    public void invalidOrNonLlamaCppNumberingReturnsSingleton() {
        for (String name :
                List.of(
                        "m-1-of-3.gguf",
                        "m-00001-of-00003.bin",
                        "m-00001-of-00003.gguf.part",
                        "m_00001-of-00003.gguf",
                        "00001-of-00003.gguf",
                        "sub/00001-of-00003.gguf",
                        "sub\\00001-of-00003.gguf",
                        "m-00000-of-00000.gguf",
                        "m-00000-of-00002.gguf",
                        "m-00004-of-00003.gguf")) {
            assertEquals(List.of(name), GGUF.splitNames(name), name);
            Path p = Path.of(name);
            assertEquals(List.of(p), GGUF.splitPaths(p), name);
        }
    }

    @Test
    public void rejectsNullInputs() {
        assertThrows(NullPointerException.class, () -> GGUF.splitNames(null));
        assertThrows(NullPointerException.class, () -> GGUF.splitPaths(null));
    }
}
