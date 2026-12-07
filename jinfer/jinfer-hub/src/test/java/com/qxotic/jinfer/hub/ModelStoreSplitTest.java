package com.qxotic.jinfer.hub;

import static org.junit.jupiter.api.Assertions.*;

import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** End-to-end HTTP and shared-hub-cache tests for split GGUF handling in {@link ModelStore}. */
class ModelStoreSplitTest {

    private static final String COMMIT_1 = "a".repeat(40);
    private static final String COMMIT_2 = "b".repeat(40);

    @Test
    void huggingFaceRootAndQuantSubfolderSplitsResolveFindAndRemove(@TempDir Path root)
            throws Exception {
        try (FileServer server = FileServer.start()) {
            RepositorySource hf = new HuggingFaceSource(URI.create(server.url("")));

            String p1 = "model-Q4_K_M-00001-of-00003.gguf";
            String p2 = "model-Q4_K_M-00002-of-00003.gguf";
            String p3 = "model-Q4_K_M-00003-of-00003.gguf";
            String b1 = "hdr-1", b2 = "weights-22", b3 = "weights-333";
            serveHfRefs(server, "acme/split-gguf", COMMIT_1);
            server.serve(
                            "/api/models/acme/split-gguf/tree/main",
                            hfTree(
                                    hfEntry(p1, b1),
                                    hfEntry(p2, b2),
                                    hfEntry(p3, b3),
                                    hfEntry("model-Q8_0.gguf", "q8")))
                    .serve(
                            "/api/models/acme/split-gguf/tree/" + COMMIT_1,
                            hfTree(
                                    hfEntry(p1, b1),
                                    hfEntry(p2, b2),
                                    hfEntry(p3, b3),
                                    hfEntry("model-Q8_0.gguf", "q8")))
                    .serve("/acme/split-gguf/resolve/" + COMMIT_1 + "/" + p1, b1)
                    .serve("/acme/split-gguf/resolve/" + COMMIT_1 + "/" + p2, b2)
                    .serve("/acme/split-gguf/resolve/" + COMMIT_1 + "/" + p3, b3);

            ModelStore store = ModelStore.of(root, hf);
            assertEquals(p1, store.select("hf.co/acme/split-gguf:Q4_K_M"));

            Path first = store.resolve("hf.co/acme/split-gguf:Q4_K_M");
            assertEquals(root.resolve("hf.co/acme/split-gguf/" + p1), first);
            assertEquals(b1, Files.readString(first));
            assertEquals(b2, Files.readString(first.resolveSibling(p2)));
            assertEquals(b3, Files.readString(first.resolveSibling(p3)));

            ModelStore offline = ModelStore.of(root);
            assertEquals(Optional.of(first), offline.find("hf.co/acme/split-gguf:Q4_K_M"));
            assertEquals(Optional.of(first), offline.find("hf.co/acme/split-gguf/" + p3));
            assertEquals(
                    List.of(
                            new ModelStore.Cached(
                                    "hf.co/acme/split-gguf/" + p1,
                                    b1.length() + b2.length() + b3.length())),
                    offline.cached().stream().filter(c -> c.ref().contains("split-gguf")).toList());

            assertTrue(store.remove("hf.co/acme/split-gguf:Q4_K_M"));
            assertFalse(Files.exists(first));
            assertFalse(Files.exists(first.resolveSibling(p2)));
            assertFalse(Files.exists(first.resolveSibling(p3)));
            assertFalse(Files.exists(root.resolve("hf.co/acme/split-gguf/Q4_K_M")));

            // Quant subfolder discovered case-insensitively (:q8_0 -> Q8_0/)
            String s1 = "Q8_0/m-Q8_0-00001-of-00002.gguf";
            String s2 = "Q8_0/m-Q8_0-00002-of-00002.gguf";
            serveHfRefs(server, "acme/sub-gguf", COMMIT_1);
            server.serve("/api/models/acme/sub-gguf/tree/main", hfTree(hfEntry("README.md", "hi")))
                    .serve(
                            "/api/models/acme/sub-gguf/tree/main/Q8_0",
                            hfTree(hfEntry(s1, "sub-1"), hfEntry(s2, "sub-22")))
                    .serve(
                            "/api/models/acme/sub-gguf/tree/" + COMMIT_1,
                            hfTree(hfEntry("README.md", "hi")))
                    .serve(
                            "/api/models/acme/sub-gguf/tree/" + COMMIT_1 + "/Q8_0",
                            hfTree(hfEntry(s1, "sub-1"), hfEntry(s2, "sub-22")))
                    .serve("/acme/sub-gguf/resolve/" + COMMIT_1 + "/" + s1, "sub-1")
                    .serve("/acme/sub-gguf/resolve/" + COMMIT_1 + "/" + s2, "sub-22");

            assertEquals(s1, store.select("hf.co/acme/sub-gguf:q8_0"));
            Path subFirst = store.resolve("hf.co/acme/sub-gguf:q8_0");
            assertEquals(root.resolve("hf.co/acme/sub-gguf/" + s1), subFirst);
            assertEquals(
                    "sub-22",
                    Files.readString(subFirst.resolveSibling("m-Q8_0-00002-of-00002.gguf")));
            assertEquals(Optional.of(subFirst), offline.find("hf.co/acme/sub-gguf:q8_0"));
            assertTrue(store.remove("hf.co/acme/sub-gguf:q8_0"));
            assertFalse(Files.exists(subFirst));
            assertFalse(Files.exists(subFirst.resolveSibling("m-Q8_0-00002-of-00002.gguf")));

            // Quant subfolder whose single model does not repeat the quant in its filename
            String u1 = "Q8_0/model-00001-of-00002.gguf";
            String u2 = "Q8_0/model-00002-of-00002.gguf";
            serveHfRefs(server, "acme/unnamed-sub", COMMIT_1);
            server.serve(
                            "/api/models/acme/unnamed-sub/tree/main",
                            hfTree(hfEntry("README.md", "hi")))
                    .serve(
                            "/api/models/acme/unnamed-sub/tree/main/Q8_0",
                            hfTree(hfEntry(u1, "u-1"), hfEntry(u2, "u-22")))
                    .serve(
                            "/api/models/acme/unnamed-sub/tree/" + COMMIT_1,
                            hfTree(hfEntry("README.md", "hi")))
                    .serve(
                            "/api/models/acme/unnamed-sub/tree/" + COMMIT_1 + "/Q8_0",
                            hfTree(hfEntry(u1, "u-1"), hfEntry(u2, "u-22")))
                    .serve("/acme/unnamed-sub/resolve/" + COMMIT_1 + "/" + u1, "u-1")
                    .serve("/acme/unnamed-sub/resolve/" + COMMIT_1 + "/" + u2, "u-22");

            assertEquals(u1, store.select("hf.co/acme/unnamed-sub:Q8_0"));
            Path unnamedFirst = store.resolve("hf.co/acme/unnamed-sub:Q8_0");
            assertEquals(root.resolve("hf.co/acme/unnamed-sub/" + u1), unnamedFirst);
            assertEquals(
                    List.of(unnamedFirst),
                    store.pullAll(List.of("hf.co/acme/unnamed-sub:Q8_0"), false));
            assertEquals(Optional.of(unnamedFirst), offline.find("hf.co/acme/unnamed-sub:Q8_0"));
            assertEquals(
                    List.of(new ModelStore.Cached("hf.co/acme/unnamed-sub/" + u1, 7)),
                    offline.cached().stream()
                            .filter(c -> c.ref().contains("unnamed-sub"))
                            .toList());
            assertTrue(store.remove("hf.co/acme/unnamed-sub:Q8_0"));
            assertFalse(Files.exists(unnamedFirst));
            assertFalse(Files.exists(unnamedFirst.resolveSibling("model-00002-of-00002.gguf")));
        }
    }

    @Test
    void subfolderOnlyRepoMatchesAnyCaseFolderAndListsFoldersOnMiss(@TempDir Path root)
            throws Exception {
        try (FileServer server = FileServer.start()) {
            RepositorySource hf = new HuggingFaceSource(URI.create(server.url("")));
            String s1 = "q8_0/m-00001-of-00002.gguf";
            String s2 = "q8_0/m-00002-of-00002.gguf";
            serveHfRefs(server, "acme/folder-only", COMMIT_1);
            server.serve(
                            "/api/models/acme/folder-only/tree/main",
                            hfTree(
                                    hfEntry("README.md", "hi"),
                                    "{\"type\":\"directory\",\"path\":\"q8_0\"}",
                                    "{\"type\":\"directory\",\"path\":\"BF16\"}"))
                    .serve(
                            "/api/models/acme/folder-only/tree/main/q8_0",
                            hfTree(hfEntry(s1, "one"), hfEntry(s2, "two")));

            ModelStore store = ModelStore.of(root, hf);
            assertEquals(s1, store.select("hf.co/acme/folder-only:Q8_0"));

            ModelNotFoundException miss =
                    assertThrows(
                            ModelNotFoundException.class,
                            () -> store.select("hf.co/acme/folder-only:Q5_K_M"));
            assertTrue(
                    miss.getMessage()
                            .contains("no Q5_K_M in acme/folder-only; folders: BF16, q8_0"),
                    miss.getMessage());
            assertEquals(0, server.hits("/api/models/acme/folder-only/tree/main/Q5_K_M"));
        }
    }

    @Test
    void modelScopeSplitResolvesFindsOfflineAndRemoves(@TempDir Path root) throws Exception {
        try (FileServer server = FileServer.start()) {
            RepositorySource ms =
                    new RepositorySource(ModelRef.Host.MODELSCOPE, URI.create(server.url("")));
            String p1 = "ms-Q8_0-00001-of-00002.gguf";
            String p2 = "ms-Q8_0-00002-of-00002.gguf";
            String b1 = "ms-part-1", b2 = "ms-part-222";
            String filesJson =
                    "{\"Data\":{\"Files\":[" + msEntry(p1, b1) + "," + msEntry(p2, b2) + "]}}";
            server.serve("/api/v1/models/acme/ms-split/repo/files", filesJson)
                    .serve("/models/acme/ms-split/resolve/master/" + p1, b1)
                    .serve("/models/acme/ms-split/resolve/master/" + p2, b2);

            ModelStore store = ModelStore.of(root, ms);
            Path first = store.resolve("modelscope.cn/acme/ms-split:Q8_0");
            assertEquals(root.resolve("modelscope.cn/acme/ms-split/" + p1), first);
            assertEquals(b1, Files.readString(first));
            assertEquals(b2, Files.readString(first.resolveSibling(p2)));
            assertEquals(
                    Optional.of(first),
                    ModelStore.of(root).find("modelscope.cn/acme/ms-split:Q8_0"));
            assertEquals(
                    List.of(
                            new ModelStore.Cached(
                                    "modelscope.cn/acme/ms-split/" + p1,
                                    b1.length() + b2.length())),
                    ModelStore.of(root).cached().stream()
                            .filter(c -> c.ref().contains("ms-split"))
                            .toList());
            assertTrue(store.remove("modelscope.cn/acme/ms-split:Q8_0"));
            assertFalse(Files.exists(first));
            assertFalse(Files.exists(first.resolveSibling(p2)));
        }
    }

    @Test
    void failedSplitPartDoesNotPublishPartOneAndOrphanCanBeRemoved(@TempDir Path root)
            throws Exception {
        try (FileServer server = FileServer.start()) {
            RepositorySource hf = new HuggingFaceSource(URI.create(server.url("")));
            String p1 = "m-Q8_0-00001-of-00003.gguf";
            String p2 = "m-Q8_0-00002-of-00003.gguf";
            String p3 = "m-Q8_0-00003-of-00003.gguf";
            var failPart3 = new AtomicBoolean(true);
            serveHfRefs(server, "acme/fail-gguf", COMMIT_1);
            server.serve(
                            "/api/models/acme/fail-gguf/tree/" + COMMIT_1,
                            hfTree(hfEntry(p1, "one"), hfEntry(p2, "two"), hfEntry(p3, "three")))
                    .serve("/acme/fail-gguf/resolve/" + COMMIT_1 + "/" + p1, "one")
                    .serve("/acme/fail-gguf/resolve/" + COMMIT_1 + "/" + p2, "two")
                    .respond(
                            "/acme/fail-gguf/resolve/" + COMMIT_1 + "/" + p3,
                            exchange -> {
                                if (failPart3.get()) {
                                    byte[] body = "err".getBytes(StandardCharsets.UTF_8);
                                    exchange.sendResponseHeaders(500, body.length);
                                    try (OutputStream out = exchange.getResponseBody()) {
                                        out.write(body);
                                    }
                                    exchange.close();
                                    return;
                                }
                                byte[] body = "three".getBytes(StandardCharsets.UTF_8);
                                exchange.sendResponseHeaders(200, body.length);
                                try (OutputStream out = exchange.getResponseBody()) {
                                    out.write(body);
                                }
                                exchange.close();
                            });

            ModelStore store = ModelStore.of(root, hf);
            assertThrows(
                    UncheckedIOException.class, () -> store.resolve("hf.co/acme/fail-gguf:Q8_0"));
            assertEquals(
                    0,
                    server.hits("/acme/fail-gguf/resolve/" + COMMIT_1 + "/" + p1),
                    "part 1 is only fetched after every tail part succeeds");
            assertEquals(1, server.hits("/acme/fail-gguf/resolve/" + COMMIT_1 + "/" + p2));
            assertEquals(Optional.empty(), store.find("hf.co/acme/fail-gguf:Q8_0"));
            assertTrue(Files.isRegularFile(root.resolve("hf.co/acme/fail-gguf/" + p2)));

            failPart3.set(false);
            Path recovered = store.resolve("hf.co/acme/fail-gguf:Q8_0");
            assertEquals(
                    1,
                    server.hits("/acme/fail-gguf/resolve/" + COMMIT_1 + "/" + p2),
                    "already-complete tail shard is skipped on resume");
            assertEquals("one", Files.readString(recovered));
            assertEquals("two", Files.readString(recovered.resolveSibling(p2)));
            assertEquals("three", Files.readString(recovered.resolveSibling(p3)));

            // Removing an orphaned partial split cleans up all remaining shards
            Files.delete(recovered);
            assertTrue(store.remove("hf.co/acme/fail-gguf/" + p3));
            assertFalse(Files.exists(root.resolve("hf.co/acme/fail-gguf/" + p2)));
            assertFalse(Files.exists(root.resolve("hf.co/acme/fail-gguf/" + p3)));
        }
    }

    @Test
    void splitSummaryDescribesColdResumeAndPartialUpdates() {
        ModelRef ref = ModelRef.parse("hf.co/acme/split:Q8_0");
        assertEquals(
                "download hf.co/acme/split:Q8_0 (3 parts, 3.0 KB)",
                ModelStore.splitSummary(ref, 3, 3, 3072, 3072, false));
        assertEquals(
                "download hf.co/acme/split:Q8_0 (2 of 3 parts, 2.0 KB)",
                ModelStore.splitSummary(ref, 3, 2, 3072, 2048, false));
        assertEquals(
                "download hf.co/acme/split:Q8_0 (3 parts, 1.5 KB remaining)",
                ModelStore.splitSummary(ref, 3, 3, 3072, 1536, false));
        assertEquals(
                "download hf.co/acme/split:Q8_0 (3 parts)",
                ModelStore.splitSummary(ref, 3, 3, 0, 0, true));
        assertEquals(
                "download hf.co/acme/split:Q8_0 (1 of 3 parts, 512 B)",
                ModelStore.splitSummary(ref, 3, 1, 3072, 512, false));
    }

    @Test
    void refreshReusesUnchangedPartsUpdatesChangedPartAndRepairsIncompletePinnedSplit(
            @TempDir Path root) throws Exception {
        try (FileServer server = FileServer.start()) {
            RepositorySource hf = new HuggingFaceSource(URI.create(server.url("")));
            String p1 = "m-Q8_0-00001-of-00002.gguf";
            String p2 = "m-Q8_0-00002-of-00002.gguf";
            String url1 = "/acme/refresh-gguf/resolve/" + COMMIT_1 + "/" + p1;
            String url2 = "/acme/refresh-gguf/resolve/" + COMMIT_1 + "/" + p2;
            serveHfRefs(server, "acme/refresh-gguf", COMMIT_1);
            server.serve(
                            "/api/models/acme/refresh-gguf/tree/" + COMMIT_1,
                            hfTree(hfEntry(p1, "part1-v1"), hfEntry(p2, "part2-v1")))
                    .serve(url1, "part1-v1")
                    .serve(url2, "part2-v1");

            ModelStore store = ModelStore.of(root, hf);
            Path first = store.resolve("hf.co/acme/refresh-gguf:Q8_0");
            assertEquals(1, server.hits(url1));
            assertEquals(1, server.hits(url2));

            // 1. Unchanged refresh: 0 extra file downloads
            assertEquals(
                    List.of(first), store.pullAll(List.of("hf.co/acme/refresh-gguf:Q8_0"), false));
            assertEquals(1, server.hits(url1));
            assertEquals(1, server.hits(url2));

            // 2. Only part 2 changes: part 1 is reused, part 2 downloads
            server.serve(
                            "/api/models/acme/refresh-gguf/tree/" + COMMIT_1,
                            hfTree(hfEntry(p1, "part1-v1"), hfEntry(p2, "part2-v2")))
                    .serve(url2, "part2-v2");
            assertEquals(
                    List.of(first), store.pullAll(List.of("hf.co/acme/refresh-gguf:Q8_0"), false));
            assertEquals(1, server.hits(url1));
            assertEquals(2, server.hits(url2));
            assertEquals("part2-v2", Files.readString(first.resolveSibling(p2)));

            // 3. Commit-pinned missing tail part is repaired without re-fetching intact parts
            String pinned = "hf.co/acme/refresh-gguf@" + COMMIT_1 + "/" + p1;
            Path pinnedFirst = store.resolve(pinned);
            assertEquals(2, server.hits(url1));
            assertEquals(3, server.hits(url2));
            Files.delete(pinnedFirst.resolveSibling(p2));
            assertEquals(List.of(pinnedFirst), store.pullAll(List.of(pinned), false));
            assertTrue(Files.isRegularFile(pinnedFirst.resolveSibling(p2)));
            assertEquals(2, server.hits(url1), "intact part 1 is reused when repairing missing p2");
            assertEquals(4, server.hits(url2));

            // 3-part repair with missing p3 preserves both intact tail shard p2 and p1
            String r1 = "tri-Q8_0-00001-of-00003.gguf";
            String r2 = "tri-Q8_0-00002-of-00003.gguf";
            String r3 = "tri-Q8_0-00003-of-00003.gguf";
            String rUrl1 = "/acme/tri-gguf/resolve/" + COMMIT_1 + "/" + r1;
            String rUrl2 = "/acme/tri-gguf/resolve/" + COMMIT_1 + "/" + r2;
            String rUrl3 = "/acme/tri-gguf/resolve/" + COMMIT_1 + "/" + r3;
            serveHfRefs(server, "acme/tri-gguf", COMMIT_1);
            server.serve(
                            "/api/models/acme/tri-gguf/tree/" + COMMIT_1,
                            hfTree(hfEntry(r1, "r1"), hfEntry(r2, "r2"), hfEntry(r3, "r3")))
                    .serve(rUrl1, "r1")
                    .serve(rUrl2, "r2")
                    .serve(rUrl3, "r3");
            Path triPinned = store.resolve("hf.co/acme/tri-gguf@" + COMMIT_1 + "/" + r1);
            Files.delete(triPinned.resolveSibling(r3));
            assertEquals(
                    List.of(triPinned),
                    store.pullAll(List.of("hf.co/acme/tri-gguf@" + COMMIT_1 + "/" + r1), false));
            assertEquals(1, server.hits(rUrl1));
            assertEquals(1, server.hits(rUrl2), "intact tail shard p2 is reused");
            assertEquals(2, server.hits(rUrl3));

            // 4. Force re-downloads both parts
            store.pullAll(List.of("hf.co/acme/refresh-gguf:Q8_0"), true);
            assertEquals(3, server.hits(url1));
            assertEquals(5, server.hits(url2));
        }
    }

    @Test
    void sharedHubCacheSplitUpgradeTracksDetachedSizeAndRemovesCleanly(@TempDir Path hubCache)
            throws Exception {
        try (FileServer server = FileServer.start()) {
            RepositorySource hf = new HuggingFaceSource(URI.create(server.url("")));
            ModelRef ref = ModelRef.parse("hf.co/acme/hub-split:Q8_0");
            String p1 = "m-Q8_0-00001-of-00002.gguf";
            String p2 = "m-Q8_0-00002-of-00002.gguf";
            RemoteFile f1 = new RemoteFile(p1, 5, ModelStorePullTest.hash("same1"));
            RemoteFile f2Old = new RemoteFile(p2, 4, ModelStorePullTest.hash("old2"));
            RemoteFile f2New = new RemoteFile(p2, 6, ModelStorePullTest.hash("new222"));

            server.serve("/acme/hub-split/resolve/" + COMMIT_1 + "/" + p1, "same1")
                    .serve("/acme/hub-split/resolve/" + COMMIT_1 + "/" + p2, "old2")
                    .serve("/acme/hub-split/resolve/" + COMMIT_2 + "/" + p1, "same1")
                    .serve("/acme/hub-split/resolve/" + COMMIT_2 + "/" + p2, "new222");

            Hub.fetchInto(ref, f2Old, COMMIT_1, hubCache, hf, false, false, false);
            Hub.fetchInto(ref, f1, COMMIT_1, hubCache, hf, false, true, false);
            Path refFile = hubCache.resolve("models--acme--hub-split/refs/main");
            assertEquals(COMMIT_1, Files.readString(refFile));

            // Stage COMMIT_2 tail first: refs/main stays on COMMIT_1 until part 1 lands
            Path newPart2 = Hub.fetchInto(ref, f2New, COMMIT_2, hubCache, hf, false, false, false);
            assertEquals(COMMIT_1, Files.readString(refFile));
            Path newPart1 = Hub.fetchInto(ref, f1, COMMIT_2, hubCache, hf, false, true, false);
            assertEquals(COMMIT_2, Files.readString(refFile));

            assertEquals(
                    List.of(new ModelStore.Cached("hf.co/acme/hub-split/" + p1, 11)),
                    ModelStore.collapseSplits(Hub.cached(hubCache)));
            // COMMIT_1 part 1 shares blob with COMMIT_2 (counts 0), only old2 (4 B) is freed
            assertEquals(
                    List.of(
                            new ModelStore.Cached(
                                    "hf.co/acme/hub-split@" + COMMIT_1 + "/" + p1, 4)),
                    ModelStore.collapseSplits(Hub.detached(hubCache)));

            Path oldPart1 =
                    hubCache.resolve("models--acme--hub-split/snapshots/" + COMMIT_1 + "/" + p1);
            Path oldPart2 =
                    hubCache.resolve("models--acme--hub-split/snapshots/" + COMMIT_1 + "/" + p2);
            assertTrue(Hub.remove(oldPart1, hubCache));
            assertTrue(Hub.remove(oldPart2, hubCache));
            assertEquals("same1", Files.readString(newPart1));
            assertEquals("new222", Files.readString(newPart2));
        }
    }

    @Test
    void mixedLfsOrPartiallyFlatSplitStaysInOneCache(@TempDir Path root) throws Exception {
        try (FileServer server = FileServer.start()) {
            RepositorySource hf = new HuggingFaceSource(URI.create(server.url("")));
            ModelRef ref = ModelRef.parse("hf.co/acme/mix-split:Q8_0");
            RemoteFile hashed1 = new RemoteFile("m-00001-of-00002.gguf", 3, "a".repeat(64));
            RemoteFile hashed2 = new RemoteFile("m-00002-of-00002.gguf", 3, "b".repeat(64));
            RemoteFile unhashed1 = new RemoteFile("m-00001-of-00002.gguf", 3, null);

            assertTrue(
                    ModelStore.useHubCache(
                            true,
                            p -> root.resolve(p),
                            ref,
                            List.of(hashed1, hashed2),
                            COMMIT_1,
                            hf));
            assertFalse(
                    ModelStore.useHubCache(
                            true,
                            p -> root.resolve(p),
                            ref,
                            List.of(unhashed1, hashed2),
                            COMMIT_1,
                            hf));

            Path existingPart2 = root.resolve("m-00002-of-00002.gguf");
            Files.writeString(existingPart2, "flat");
            assertFalse(
                    ModelStore.useHubCache(
                            true,
                            p -> root.resolve(p),
                            ref,
                            List.of(hashed1, hashed2),
                            COMMIT_1,
                            hf));
        }
    }

    private static void serveHfRefs(FileServer server, String repoId, String commit) {
        server.serve(
                "/api/models/" + repoId + "/refs",
                "{\"branches\":[{\"name\":\"main\",\"targetCommit\":\""
                        + commit
                        + "\"}],\"tags\":[]}");
    }

    private static String hfTree(String... entries) {
        return "[" + String.join(",", entries) + "]";
    }

    private static String hfEntry(String path, String payload) throws Exception {
        return "{\"type\":\"file\",\"path\":\""
                + path
                + "\",\"size\":"
                + payload.length()
                + ",\"lfs\":{\"oid\":\""
                + ModelStorePullTest.hash(payload)
                + "\"}}";
    }

    private static String msEntry(String path, String payload) throws Exception {
        return "{\"Type\":\"blob\",\"Path\":\""
                + path
                + "\",\"Size\":"
                + payload.length()
                + ",\"Sha256\":\""
                + ModelStorePullTest.hash(payload)
                + "\"}";
    }
}
