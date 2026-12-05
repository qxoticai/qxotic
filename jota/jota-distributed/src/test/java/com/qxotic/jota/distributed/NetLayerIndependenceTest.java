package com.qxotic.jota.distributed;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jota.distributed.cluster.TopologyProvider;
import com.qxotic.jota.distributed.tcp.TcpTransport;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.URISyntaxException;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileSystem;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;

/**
 * The communication layer (ranks, peers, discovery, byte channels) must stay independent of the
 * pipeline layers, so that it can move to a module of its own. Scans the class files of the
 * communication packages, in both jars, for any reference to a pipeline package: class names appear
 * in a class file's constant pool as plain {@code com/qxotic/...} text.
 */
class NetLayerIndependenceTest {

    private static final String ROOT = "com/qxotic/jota/distributed/";
    private static final List<String> NET =
            List.of("cluster", "transport", "tcp", "inprocess", "topology", "io");
    private static final List<String> PIPELINE =
            List.of("program", "plan", "session", "ring", "planner", "codec");

    @Test
    void netPackagesDoNotReferToThePipeline() throws Exception {
        List<String> violations = new ArrayList<>();
        int scanned = 0;
        // one class from each jar: the api jar (cluster, transport) and this module's
        for (Class<?> anchor : List.of(TopologyProvider.class, TcpTransport.class)) {
            Path root = classRoot(anchor);
            for (String pkg : NET) {
                Path dir = root.resolve(ROOT + pkg);
                if (!Files.isDirectory(dir)) {
                    continue;
                }
                try (Stream<Path> files = Files.list(dir)) {
                    for (Path f : files.filter(p -> p.toString().endsWith(".class")).toList()) {
                        scanned++;
                        String text =
                                new String(Files.readAllBytes(f), StandardCharsets.ISO_8859_1);
                        for (String forbidden : PIPELINE) {
                            if (text.contains(ROOT + forbidden + "/")) {
                                violations.add(pkg + "/" + f.getFileName() + " -> " + forbidden);
                            }
                        }
                    }
                }
            }
        }
        assertTrue(scanned > 20, "scanned only " + scanned + " classes");
        assertEquals(List.of(), violations);
    }

    /** The directory, or the root of the jar, holding {@code anchor}'s classes. */
    private static Path classRoot(Class<?> anchor) throws URISyntaxException {
        var uri = anchor.getProtectionDomain().getCodeSource().getLocation().toURI();
        Path location = Path.of(uri);
        if (Files.isDirectory(location)) {
            return location;
        }
        try {
            FileSystem jar = FileSystems.newFileSystem(location, Map.of());
            return jar.getPath("/");
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
