package com.qxotic.jinfer.hub;

import com.qxotic.format.gguf.GGUF;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.System.Logger.Level;
import java.nio.charset.StandardCharsets;
import java.nio.file.AccessDeniedException;
import java.nio.file.DirectoryNotEmptyException;
import java.nio.file.FileStore;
import java.nio.file.FileVisitOption;
import java.nio.file.FileVisitResult;
import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.Path;
import java.nio.file.SimpleFileVisitor;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.function.BiConsumer;
import java.util.function.Function;
import java.util.regex.Pattern;

/**
 * The model cache: a {@link ModelRef} in, a local path out, downloading only what is missing.
 *
 * <p>THE CACHE IS THE REF. {@code hf.co/unsloth/gemma-4-E2B-it-GGUF:Q8_0} lands at {@code
 * <root>/hf.co/unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q8_0.gguf}: subfolders are preserved, and
 * a named revision joins the repository directory as {@code repo@revision}. The mapping is
 * injective and reversible, so a path tells you where it came from and a ref tells you where it
 * will land. It is also exactly the tree {@code scripts/download-models.sh} populates and the test
 * {@code TestModels} reads, so a checkout that has downloaded its fixtures is already a warm cache.
 * Flat and obvious on purpose: {@code ls} and {@code rm -rf} are the management commands.
 *
 * <p>A store is an INSTANCE: {@link #standard()} for the ambient root ({@code -Djinfer.models} &gt;
 * {@code $JINFER_MODELS} &gt; the platform's cache directory) with the two shipped sources, {@link
 * #of} to build your own - a scratch root for a test, or a store with NO sources, which is the
 * offline story made explicit: cache hits resolve, misses fail without touching the network. {@code
 * standard()} builds fresh on every call, so a test that sets {@code jinfer.models} sees it.
 *
 * <p>SOURCES are tried in the order they were given; the first that serves the ref wins. A source
 * that fails (network down, repository answered "no") is not silently skipped: the fallback is
 * logged at WARNING and the success of a non-primary source at INFO. A miss everywhere throws the
 * LAST source's own answer - the most specific message there is, and the one a single-source store
 * would have given - with every earlier failure loud in the log.
 *
 * <p>ONE exception to the flat layout, for sharing: with the DEFAULT root (by value - {@code
 * of(standard().root())} keeps it), an {@code hf.co} download is written into the Hugging Face hub
 * cache in its own layout, so the bytes are immediately visible to llama.cpp, {@code hf download}
 * and everything else that reads that layout - and theirs to us, which the read side always does.
 * An EXPLICIT root opts out: it says "my cache lives here, all of it", and it is also the
 * documented escape hatch for a full disk, so nothing may leak elsewhere. ModelScope always uses
 * the flat layout - there is no shared convention to join.
 *
 * <p>Format policy lives HERE, not in the grammar. {@link ModelRef} parses any repository path;
 * this class knows that jinfer loads GGUF, and refuses a repository that ships none BEFORE any
 * bytes move rather than after a caller waits for twenty gigabytes.
 *
 * <p>READ-ONLY is a supported deployment: point {@code root} at a mounted, pre-populated cache.
 * {@link #find}, {@link #cached} and cache hits through {@link #resolve} all work; a miss fails
 * with "cache root is not writable"; {@link #remove} reports the filesystem's refusal. Sources are
 * read-only too - no source ever writes into the store beyond the one path it was handed.
 *
 * <p>Nothing in the inference engine calls this. Resolution happens in a CLI, before {@code
 * Models.load}, so a Java caller that passes a path gets exactly that path and no library load ever
 * touches the network.
 *
 * <pre>{@code
 * ModelStore store = ModelStore.standard();
 * // downloads on a cache miss, returns the cached file on a hit:
 * Path model = store.resolve("unsloth/Llama-3.2-1B-Instruct-GGUF:Q8_0");
 * }</pre>
 *
 * <p>Pair with {@code Models.load(model, arena)} to run the resolved file.
 */
public final class ModelStore {

    private enum Policy {
        USE_CACHE,
        REFRESH,
        REDOWNLOAD
    }

    private static final System.Logger LOG = System.getLogger(ModelStore.class.getName());

    /** llama.cpp's default, so a bare repository means the same file in both tools. */
    private static final String DEFAULT_QUANT = "Q4_K_M";

    private final Path root;
    private final boolean hubShare;
    private final List<ModelSource> sources;

    private ModelStore(Path root, boolean hubShare, List<ModelSource> sources) {
        this.root = root;
        this.hubShare = hubShare;
        this.sources = sources;
    }

    /**
     * The ambient store: the root from {@code -Djinfer.models} / {@code $JINFER_MODELS} / the
     * platform cache directory, with Hugging Face and ModelScope as sources. Built FRESH on every
     * call - the ambient lookups (property, env) happen now, so a test that sets {@code
     * jinfer.models} gets a store that honors it.
     */
    public static ModelStore standard() {
        return of(ambientRoot(), new HuggingFaceSource(), new ModelScopeSource());
    }

    /**
     * A store over {@code root} fed by {@code sources}, in the order given. No sources means a
     * store that can only serve what the root already holds - the offline deployment, without a
     * flag. The hub-cache write-through applies when {@code root} IS the platform default by value,
     * wherever the caller got it.
     */
    public static ModelStore of(Path root, ModelSource... sources) {
        Objects.requireNonNull(root, "root");
        Path normalized = root.toAbsolutePath().normalize();
        // a hub cache this user cannot write (a read-only mount) is still read; a miss lands in
        // root
        boolean hubShare =
                normalized.equals(platformCache().resolve("jinfer").toAbsolutePath().normalize())
                        && writable(Hub.cache());
        return new ModelStore(normalized, hubShare, List.of(sources));
    }

    /** Where downloads land, and the first place a ref is looked for. */
    public Path root() {
        return root;
    }

    static Path ambientRoot() {
        String property = System.getProperty("jinfer.models");
        if (property != null && !property.isBlank()) {
            return Path.of(property);
        }
        String env = System.getenv("JINFER_MODELS");
        if (env != null && !env.isBlank()) {
            return Path.of(env);
        }
        return platformCache().resolve("jinfer");
    }

    /**
     * The user's home: on POSIX $HOME, which a container sets while the JDK's user.home comes from
     * the passwd file; on Windows user.home, where a $HOME is a shell's (Git Bash), not the user's.
     */
    static String home() {
        String home = System.getenv("HOME");
        return isWindows() || home == null || home.isBlank()
                ? System.getProperty("user.home")
                : home;
    }

    private static boolean isWindows() {
        return System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("win");
    }

    private static Path platformCache() {
        String home = home();
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        if (isWindows()) {
            String localAppData = System.getenv("LOCALAPPDATA");
            return localAppData != null && !localAppData.isBlank()
                    ? Path.of(localAppData)
                    : Path.of(home, "AppData", "Local");
        }
        if (os.contains("mac") || os.contains("darwin")) {
            return Path.of(home, "Library", "Caches");
        }
        String xdg = System.getenv("XDG_CACHE_HOME");
        return xdg != null && !xdg.isBlank() ? Path.of(xdg) : Path.of(home, ".cache");
    }

    /**
     * Marks the root per the Cache Directory Tagging Standard, so backup tools (borg, restic,
     * rsync) skip it. Model weights are re-downloadable by definition and nobody wants hundreds of
     * gigabytes of them in a backup. Best effort - a cache that cannot be tagged still works.
     */
    private static void tagCacheDirectory(Path root) {
        Path tag = root.resolve("CACHEDIR.TAG");
        try {
            if (!Files.exists(tag)) {
                Files.createDirectories(root);
                Files.writeString(
                        tag,
                        "Signature: 8a477f597d28d172789f06886806bc55\n"
                                + "# This file marks this directory as jinfer's model cache.\n"
                                + "# Its contents can be re-downloaded and need not be backed"
                                + " up.\n",
                        StandardCharsets.UTF_8);
            }
        } catch (IOException ignored) {
            // the tag is a courtesy to backup tools, never a precondition for a download
        }
    }

    // ---- the API ----

    /** Whether {@code model} is a model ref ({@code [host/]owner/repo[@rev][/path][:quant]}). */
    public static boolean isRef(String model) {
        return ModelRef.isRef(model);
    }

    /**
     * The one door for a remote model. {@code owner/repo} is a ref and {@code hf.co} carries it;
     * naming a host reaches another source. A local path and a URL each get their own remedy: a hub
     * page's URL, the ref to use instead.
     */
    public static void requireRef(String model) {
        if (isRef(model)) {
            return;
        }
        String value = model == null ? "" : model.strip();
        if (value.isEmpty()) {
            throw new IllegalArgumentException(
                    "a model ref is required: owner/repo[:quant], or"
                            + " modelscope.cn/owner/repo[:quant] for another source");
        }
        refuseUrl(value);
        if (ModelRef.isPathShape(value)) {
            throw new IllegalArgumentException(
                    "'"
                            + model
                            + "' is a local path, not a model ref. Use modelPath(...) for a local"
                            + " file, or name a repository: owner/repo[:quant].");
        }
        if (ModelRef.namesAHost(value)) { // spelled like a host, but not one the table knows
            throw new IllegalArgumentException(
                    "'"
                            + model
                            + "' does not name a known host. Use hf.co/owner/repo[:quant] or"
                            + " modelscope.cn/owner/repo[:quant], or drop the host and let hf.co"
                            + " carry it: owner/repo[:quant].");
        }
        if (ModelRef.isBareRefShape(value)) { // shaped like a ref, but a file here answers to it
            throw new IllegalArgumentException(
                    "'"
                            + model
                            + "' names a file here, not a repository. Pass it with modelPath(...),"
                            + " or name a host to force the remote: hf.co/"
                            + value
                            + ".");
        }
        throw new IllegalArgumentException(
                "'"
                        + model
                        + "' is not a model ref. Use modelPath(...) for a local file, or name a"
                        + " repository: owner/repo[:quant], for example"
                        + " unsloth/gemma-4-E2B-it-GGUF:Q4_K_M, or"
                        + " modelscope.cn/Qwen/Qwen3-0.6B-GGUF:Q8_0 for another source");
    }

    private static String quantOf(ModelRef ref) {
        return ref.quant() == null ? DEFAULT_QUANT : ref.quant();
    }

    /**
     * A local path or a remote ref. A ref names its host; everything else is a file on this
     * machine. A URL is refused, naming the ref to use when it is a hub page. For a split GGUF,
     * every part is ensured present and part 1's path is returned.
     *
     * @throws ModelNotFoundException when it names nothing that exists or can be reached
     */
    public Path resolve(String pathOrRef) {
        return resolve(pathOrRef, Policy.USE_CACHE);
    }

    /**
     * The repository-relative path of the file {@code ref} names: its {@code /path}, checked to
     * exist, or the file its {@code :quant} selects, chosen exactly as {@link #resolve} would
     * choose it. Nothing is downloaded: for a caller that reads the file its own way, a GGUF header
     * by a bounded request where resolve would bring the model.
     */
    public String select(String ref) {
        requireRef(ref);
        ModelRef parsed = whole(ModelRef.parse(ref));
        List<ModelSource> serving = sources.stream().filter(s -> s.supports(parsed)).toList();
        if (serving.isEmpty() || offlineSource() != null) { // no listing: the quant's last answer
            String known = selected(parsed);
            if (known != null) return known;
        }
        requireOnlineFor(parsed.toString(), lookedIn(parsed), Policy.USE_CACHE);
        if (serving.isEmpty()) {
            throw new UncheckedIOException(
                    new IOException(parsed + ": no source in this store serves " + parsed.host()));
        }
        String file;
        try {
            file = select(parsed, serving.getFirst()).path();
        } catch (IOException e) {
            throw new UncheckedIOException("could not resolve " + parsed + ": " + why(e), e);
        } catch (IllegalArgumentException e) {
            throw answered(parsed, e);
        }
        remember(parsed, file);
        return file;
    }

    private Path resolve(String pathOrRef, Policy policy) {
        if (ModelRef.isRef(pathOrRef)) {
            return resolveRef(whole(ModelRef.parse(pathOrRef)), policy);
        }
        refuseUrl(pathOrRef);
        Path local = localFile(pathOrRef);
        if (local == null) {
            throw new ModelNotFoundException(
                    pathOrRef,
                    "no such model file: '"
                            + pathOrRef
                            + "'. A model ref is owner/repo[:quant], for example"
                            + " unsloth/gemma-4-E2B-it-GGUF:Q4_K_M, or"
                            + " modelscope.cn/Qwen/Qwen3-0.6B-GGUF:Q8_0 for another source",
                    null);
        }
        return local;
    }

    /**
     * {@link #resolve} for several arguments at once, downloading the missing ones CONCURRENTLY - a
     * cold start with a model plus an mmproj pays the slower download, not the sum. Paths return in
     * input order; the first failure cancels the rest (their partial state resumes later) and is
     * the one thrown. A single argument resolves on the calling thread.
     */
    // no dedup, no aggregate progress bar (concurrent downloads print named lines, see
    // Fetch.Progress), no shared disk-space budget. Add each when someone actually hits it.
    public List<Path> resolveAll(List<String> pathOrRefs) {
        return resolveAll(pathOrRefs, Policy.USE_CACHE);
    }

    /**
     * Checks upstream for updates, reusing content only when its published checksum matches. {@code
     * force} bypasses completed-file reuse. A failed refresh preserves the published file; each
     * input is independent. Mutable pulls require network access, even when cached. See
     * PULL-REFRESH.md for publication and offline invariants.
     */
    public List<Path> pullAll(List<String> pathOrRefs, boolean force) {
        return resolveAll(pathOrRefs, force ? Policy.REDOWNLOAD : Policy.REFRESH);
    }

    private List<Path> resolveAll(List<String> pathOrRefs, Policy policy) {
        pathOrRefs.forEach(ModelStore::refuseUrl); // before any download starts, not after
        if (pathOrRefs.size() <= 1 || Fetch.oneAtATime()) {
            return pathOrRefs.stream().map(ref -> resolve(ref, policy)).toList();
        }
        // at most 4 files in flight (x up to 8 chunk connections each, see
        // JINFER_DOWNLOAD_THREADS). A fixed constant, not a knob - add the env var when a real
        // pull is throttled by it.
        try (var pool = Executors.newFixedThreadPool(Math.min(4, pathOrRefs.size()))) {
            List<Future<Path>> futures =
                    pathOrRefs.stream().map(r -> pool.submit(() -> resolve(r, policy))).toList();
            List<Path> paths = new ArrayList<>(futures.size());
            try {
                for (var future : futures) {
                    paths.add(future.get());
                }
            } catch (ExecutionException e) {
                futures.forEach(f -> f.cancel(true)); // siblings leave resumable .part files
                switch (e.getCause()) {
                    case RuntimeException runtime -> throw runtime;
                    case Error error -> throw error;
                    case Throwable other -> throw new IllegalStateException(other);
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                futures.forEach(f -> f.cancel(true));
                throw new IllegalStateException("interrupted while resolving models", e);
            }
            return paths;
        }
    }

    /** A URL is never a model: download it and pass the path, or pass the ref a hub page names. */
    private static void refuseUrl(String pathOrRef) {
        if (pathOrRef != null && pathOrRef.contains("://")) {
            throw new IllegalArgumentException(ModelRef.notAReference(pathOrRef));
        }
    }

    /**
     * {@link #resolve} without the download: the cached file this ref or path names, or empty. Same
     * lookup order as resolve - jinfer's own cache first, then the Hugging Face hub cache - so a
     * hit here is exactly the file resolve would return without fetching. Never touches the
     * network, which is what makes it safe to call from a test or a {@code list} command. A URL is
     * refused, as {@link #resolve} refuses it. A split GGUF matches only when every part is
     * present, returning part 1's path (any part may be named).
     */
    public Optional<Path> find(String pathOrRef) {
        if (ModelRef.isRef(pathOrRef)) {
            try {
                return Optional.ofNullable(cachedFile(whole(ModelRef.parse(pathOrRef))));
            } catch (IOException e) {
                throw new UncheckedIOException("could not look up " + pathOrRef + ": " + why(e), e);
            }
        }
        refuseUrl(pathOrRef);
        return Optional.ofNullable(localFile(pathOrRef));
    }

    /**
     * The file this string names, or null when it names none. A directory is refused by name rather
     * than reported as missing.
     */
    private static Path localFile(String path) {
        try {
            Path candidate = Path.of(path);
            if (Files.isDirectory(candidate)) {
                throw new IllegalArgumentException(
                        "'" + path + "' is a directory; a model or companion is a single file");
            }
            return Files.isRegularFile(candidate) ? candidate : null;
        } catch (InvalidPathException notAPath) {
            return null;
        }
    }

    /** Where {@link #cachedFile} looks for {@code ref}, as a refusal names it. */
    private String lookedIn(ModelRef ref) {
        Path own = folderDir(ref);
        if (!ref.host().equals(ModelRef.Host.HF.name)) return own.toString();
        Path hub = Hub.repoFolder(ref, Hub.cache());
        return own + " or " + hub;
    }

    /**
     * A source's "no" ({@link ModelSource}: the repository's answer as the cause) as the store says
     * it, a ref that names nothing; any other refusal is the ref's own fault and stays as it is.
     */
    private static IllegalArgumentException answered(ModelRef ref, IllegalArgumentException e) {
        return e instanceof ModelNotFoundException || !(e.getCause() instanceof IOException)
                ? e
                : new ModelNotFoundException(ref.toString(), e.getMessage(), e.getCause());
    }

    private static void requireOnlineFor(String what, String where, Policy policy) {
        String offline = offlineSource();
        if (offline == null) return;
        // offline, a cache miss names nothing reachable: not found to every caller
        if (policy == Policy.USE_CACHE)
            throw new ModelNotFoundException(
                    what,
                    what
                            + " is not cached in "
                            + where
                            + ", and "
                            + offline
                            + " forbids downloading",
                    null);
        throw new IllegalStateException(
                "cannot refresh " + what + ": " + offline + " forbids remote checks and downloads");
    }

    /**
     * The setting that switched offline mode on, named for the refusal; null when online. {@code
     * -Djinfer.offline} decides when set, else {@code JINFER_OFFLINE}; an unrecognized value counts
     * as unset.
     */
    private static String offlineSource() {
        Boolean property = flag(System.getProperty("jinfer.offline"));
        if (property != null) return property ? "-Djinfer.offline" : null;
        return Boolean.TRUE.equals(flag(System.getenv("JINFER_OFFLINE"))) ? "JINFER_OFFLINE" : null;
    }

    /**
     * on, true, 1, yes and off, false, 0, no, in any case; null for anything else, unset included.
     */
    static Boolean flag(String value) {
        if (value == null) return null;
        return switch (value.strip().toLowerCase(Locale.ROOT)) {
            case "1", "true", "on", "yes" -> true;
            case "0", "false", "off", "no" -> false;
            default -> null;
        };
    }

    /**
     * Every cached GGUF, named the way you would ASK for it again - the inverse of resolution, and
     * the one thing a shell cannot do here: {@code find} knows the paths, but only this knows which
     * of them are refs.
     *
     * <p>A file under a known host is returned as its REF, rendered with {@code /} whatever the
     * platform separator is. Anything else - a tree predating the hub, a file an older jinfer
     * fetched from a plain URL - is returned as its absolute PATH. Both forms are valid {@code
     * --model} arguments, and neither is guessed: this never invents a ref for a file that has
     * none. Sorted; the cache's own scaffolding is never a GGUF.
     *
     * <p>GGUF files in the shared Hugging Face hub cache are listed too, as refs - they resolve
     * without a download, whichever tool put them there, and with the default root that tool may
     * well have been jinfer itself. Only {@code .gguf} files: that cache also holds every tokenizer
     * and config the Python stack ever fetched, none of which is a {@code --model}. Split GGUFs
     * collapse to one entry under part 1 with their combined size.
     */
    public List<Cached> cached() {
        return merged(ownCached(), Hub.cached(Hub.cache()));
    }

    /**
     * One entry per ref, the copy {@link #resolve} would serve: the store's own before the hub's.
     */
    static List<Cached> merged(List<Cached> own, List<Cached> hub) {
        Map<String, Cached> byRef = new TreeMap<>();
        for (Cached c : collapseSplits(own)) byRef.putIfAbsent(c.ref(), c);
        for (Cached c : collapseSplits(hub)) byRef.putIfAbsent(c.ref(), c);
        return List.copyOf(byRef.values());
    }

    /** A split is one model under its first part's name, as large as its parts together. */
    static List<Cached> collapseSplits(List<Cached> entries) {
        Map<String, Cached> byRef = new TreeMap<>();
        for (Cached c : entries) byRef.putIfAbsent(c.ref(), c);
        for (Cached c : List.copyOf(byRef.values())) {
            String first = GGUF.splitNames(c.ref()).getFirst();
            if (first.equals(c.ref()) || !byRef.containsKey(first)) continue;
            byRef.remove(c.ref());
            byRef.computeIfPresent(
                    first, (ref, whole) -> new Cached(ref, whole.sizeBytes() + c.sizeBytes()));
        }
        return List.copyOf(byRef.values());
    }

    /**
     * GGUFs in Hugging Face cache versions no branch or tag names: ones a pull replaced, or ones
     * pinned to a commit. Each is a ref {@link #remove} takes, and its size is what removing it
     * frees, a file shared with a named version counting zero, so the sizes add up to what removing
     * all of them frees.
     */
    public List<Cached> detached() {
        return collapseSplits(Hub.detached(Hub.cache()));
    }

    /** One cache entry: the ref (or path) to ask for it again, and its size on disk. */
    public record Cached(String ref, long sizeBytes) {}

    private List<Cached> ownCached() {
        if (!Files.isDirectory(root)) {
            return List.of();
        }
        List<Cached> found = new ArrayList<>();
        try {
            visitFiles(
                    root,
                    (file, attrs) -> {
                        if (isGguf(file.getFileName().toString()))
                            found.add(
                                    new Cached(
                                            asRefOrPath(root, root.relativize(file)),
                                            attrs.size()));
                    });
        } catch (IOException e) {
            throw new UncheckedIOException(
                    "could not read the model cache at " + root + ": " + why(e), e);
        }
        return found;
    }

    /**
     * Every regular file under {@code start}, with its attributes. An entry the walk cannot read is
     * logged and skipped, so one locked directory does not cost a listing its siblings; only {@code
     * start} itself failing throws.
     */
    static void visitFiles(Path start, BiConsumer<Path, BasicFileAttributes> onFile)
            throws IOException {
        Files.walkFileTree(
                start,
                EnumSet.of(FileVisitOption.FOLLOW_LINKS), // the hub cache is links into blobs/
                Integer.MAX_VALUE,
                new SimpleFileVisitor<>() {
                    @Override
                    public FileVisitResult visitFile(Path file, BasicFileAttributes attrs) {
                        if (attrs.isRegularFile()) onFile.accept(file, attrs);
                        return FileVisitResult.CONTINUE;
                    }

                    @Override
                    public FileVisitResult visitFileFailed(Path file, IOException e) {
                        // a dangling link is not a model; skipped without a word, as always
                        if (Files.isSymbolicLink(file)) return FileVisitResult.CONTINUE;
                        LOG.log(
                                Level.WARNING,
                                "skipped {0}: {1}",
                                file,
                                e.getClass().getSimpleName());
                        return FileVisitResult.CONTINUE;
                    }
                });
    }

    /** A ref when the first segment is a host we know, else the absolute path. Never a guess. */
    private static String asRefOrPath(Path root, Path relative) {
        if (ModelRef.lookup(relative.getName(0).toString()) == null) {
            return root.resolve(relative).toString();
        }
        StringBuilder ref = new StringBuilder();
        for (Path segment : relative) {
            if (!ref.isEmpty()) {
                ref.append('/');
            }
            ref.append(segment);
        }
        return ref.toString();
    }

    /**
     * Deletes the one file {@link #find} returns for {@code pathOrRef} (every part on disk for a
     * split GGUF), and the folders that leaves empty. A file by path is deleted only inside this
     * store's root: anywhere else it is the caller's. False when nothing was cached; {@link
     * #pullAll} refreshes without removing.
     */
    public boolean remove(String pathOrRef) {
        refuseUrl(pathOrRef);
        if (!ModelRef.isRef(pathOrRef)) {
            return removeOwnFile(pathOrRef);
        }
        ModelRef parsed = ModelRef.parse(pathOrRef);
        ModelRef ref = whole(parsed);
        try {
            Path first = cachedFirst(ref);
            if (first == null && !parsed.equals(ref)) {
                first = cachedFirst(parsed);
            }
            if (first == null) {
                return false;
            }
            boolean removed = false;
            for (Path part : GGUF.splitPaths(first)) removed |= removeCached(part);
            return removed;
        } catch (IOException e) {
            throw new UncheckedIOException("could not remove " + ref + ": " + why(e), e);
        }
    }

    private boolean removeCached(Path cached) throws IOException {
        if (cached.toAbsolutePath().startsWith(root)) {
            // our flat cache: the file is the entry
            if (!Files.deleteIfExists(cached)) return false;
            pruneEmpty(cached.toAbsolutePath().getParent(), root);
            return true;
        }
        // else the shared hub cache: only THIS entry, and its blob once nothing else links it;
        // everything beyond that belongs to other snapshots and other tools
        return Files.exists(cached, java.nio.file.LinkOption.NOFOLLOW_LINKS)
                && Hub.remove(
                        cached.toAbsolutePath().normalize(),
                        Hub.cache().toAbsolutePath().normalize());
    }

    private boolean removeOwnFile(String path) {
        Path file;
        try {
            file = Path.of(path).toAbsolutePath().normalize();
        } catch (InvalidPathException notAPath) {
            return false;
        }
        if (!file.startsWith(root)) return false;
        List<Path> parts = GGUF.splitPaths(file);
        if (parts.stream().noneMatch(Files::isRegularFile)) return false;
        try {
            boolean removed = false;
            for (Path part : parts) {
                if (part.startsWith(root) && Files.isRegularFile(part)) {
                    removed |= Files.deleteIfExists(part);
                }
            }
            if (removed) pruneEmpty(file.getParent(), root);
            return removed;
        } catch (IOException e) {
            throw new UncheckedIOException("could not remove " + path + ": " + why(e), e);
        }
    }

    /** Deletes {@code dir}, then each parent below {@code stop}, for as long as they are empty. */
    static void pruneEmpty(Path dir, Path stop) throws IOException {
        for (Path d = dir; d.startsWith(stop) && !d.equals(stop); d = d.getParent()) {
            try {
                Files.deleteIfExists(d);
            } catch (DirectoryNotEmptyException notEmpty) {
                return;
            }
        }
    }

    // ---- resolution ----

    /** The cached file for {@code ref}, fetching it from the first source that can. */
    private Path resolveRef(ModelRef ref, Policy policy) {
        try {
            if (policy == Policy.USE_CACHE) {
                Path cached = cachedFile(ref);
                if (cached != null) return cached;
            } else if (policy == Policy.REFRESH
                    && Hub.isCommit(ref.revisionOrDefault())
                    && !ref.path().isEmpty()
                    && ref.quant() == null) {
                Path cached = cachedExact(ref);
                if (cached != null && allPartsPresent(cached)) return cached;
            }
            // Before creating lock files, requesting metadata, or touching a published entry.
            requireOnlineFor(ref.toString(), lookedIn(ref), policy);
            Path key =
                    hubShare && ref.host().equals(ModelRef.Host.HF.name)
                            ? Hub.publicationKey(ref, Hub.cache())
                            : repoDir(ref);
            return Fetch.locked(key, () -> fetchRef(ref, policy));
        } catch (IOException e) {
            // the cause carries the only actionable part (refused proxy, DNS, TLS, timeout)
            throw new UncheckedIOException("could not resolve " + ref + ": " + why(e), e);
        }
    }

    private Path fetchRef(ModelRef ref, Policy policy) {
        List<ModelSource> serving = sources.stream().filter(s -> s.supports(ref)).toList();
        if (serving.isEmpty()) {
            throw new UncheckedIOException(
                    new IOException(
                            ref
                                    + ": no source in this store serves "
                                    + ref.host()
                                    + (sources.isEmpty()
                                            ? " (this store was built with no sources -"
                                                    + " ModelStore.of(root) is the offline store)"
                                            : "")));
        }
        for (int i = 0; i < serving.size(); i++) {
            ModelSource source = serving.get(i);
            boolean last = i == serving.size() - 1;
            try {
                Path path = fetchPipeline(ref, source, policy);
                if (i > 0) {
                    LOG.log(Level.INFO, "{0} resolved by {1}", ref, source);
                }
                return path;
            } catch (IllegalArgumentException e) {
                if (last || !(e.getCause() instanceof Fetch.HttpStatusException)) {
                    throw answered(ref, e); // the ref's fault, or the last word
                }
                warn(source, ref, e);
            } catch (Fetch.HttpStatusException e) {
                // a download refused with 401/403 is the same "no" as a refused listing
                Exception failure =
                        e.status == 401 || e.status == 403
                                ? new ModelNotFoundException(
                                        ref.toString(), RepositorySource.denied(ref), e)
                                : new UncheckedIOException(
                                        "could not resolve " + ref + ": " + why(e), e);
                if (last) {
                    if (failure instanceof IllegalArgumentException denied) throw denied;
                    throw (UncheckedIOException) failure;
                }
                warn(source, ref, e);
            } catch (IOException e) {
                if (last) {
                    throw new UncheckedIOException("could not resolve " + ref + ": " + why(e), e);
                }
                warn(source, ref, e);
            }
        }
        throw new AssertionError("unreachable: the last source either serves or throws");
    }

    /** A fallback is never silent: who failed, on what, and why, before the next source tries. */
    private static void warn(ModelSource source, ModelRef ref, Exception e) {
        LOG.log(Level.WARNING, "{0} could not serve {1}: {2}", source, ref, e.getMessage());
    }

    private record FetchContext(ModelSource source, Policy policy, String commit, boolean shared) {}

    private record FetchResult(Path path, boolean fetched) {}

    private Path fetchPipeline(ModelRef ref, ModelSource source, Policy policy) throws IOException {
        String commit =
                source instanceof RepositorySource repository ? repository.commitFor(ref) : null;
        ModelRef downloadRef =
                commit == null
                        ? ref
                        : new ModelRef(
                                ref.host(),
                                ref.owner(),
                                ref.repo(),
                                commit,
                                ref.path(),
                                ref.quant());
        Selection selected = selectWithListing(downloadRef, source);
        RemoteFile file = selected.file();
        List<String> parts = GGUF.splitNames(file.path());
        List<RemoteFile> partFiles =
                parts.size() == 1 ? List.of(file) : splitFiles(ref, parts, selected.siblings());
        boolean shared = useHubCache(ref, partFiles, commit, source);
        var ctx = new FetchContext(source, policy, commit, shared);
        if (policy != Policy.USE_CACHE) {
            Path dir =
                    shared
                            ? under(
                                    Hub.repoFolder(ref, Hub.cache())
                                            .resolve("snapshots")
                                            .resolve(commit),
                                    parentOf(file.path()))
                            : pathOf(ref, parentOf(file.path()));
            requireSelectableIn(ref, file, dir);
            Fetch.announce("checking " + ref);
        }
        if (partFiles.size() == 1) {
            return fetchPart(ref, downloadRef, file, ctx, true, true).path();
        }
        long total = 0;
        long remaining = 0;
        boolean unknownSize = false;
        int toFetch = 0;
        for (RemoteFile part : partFiles) {
            if (part.sizeBytes() < 0) unknownSize = true;
            else total += part.sizeBytes();
            if (shared) {
                Path blob =
                        Hub.repoFolder(ref, Hub.cache()).resolve("blobs").resolve(part.sha256());
                if (!reusableBlob(blob, part, policy)) {
                    toFetch++;
                    long left = Fetch.replacementRemainingBytes(blob, part.sizeBytes());
                    if (left < 0) unknownSize = true;
                    else remaining += left;
                }
            } else {
                Path partDest = pathOf(ref, part.path());
                if (!reusableFlat(partDest, part, policy)) {
                    toFetch++;
                    long left =
                            policy == Policy.USE_CACHE
                                    ? Fetch.remainingBytes(partDest, part.sizeBytes())
                                    : Fetch.replacementRemainingBytes(partDest, part.sizeBytes());
                    if (left < 0) unknownSize = true;
                    else remaining += left;
                }
            }
        }
        Path spaceTarget = shared ? Hub.cache().resolve(file.path()) : pathOf(ref, file.path());
        requireDiskSpace(spaceTarget, remaining);
        if (toFetch > 0 && (policy != Policy.REFRESH || shared)) {
            Fetch.announce(
                    splitSummary(ref, partFiles.size(), toFetch, total, remaining, unknownSize));
        }
        boolean fetchedTail = false;
        for (int i = 1; i < partFiles.size(); i++) {
            RemoteFile part = partFiles.get(i);
            fetchedTail |=
                    fetchPart(
                                    exact(ref, part.path()),
                                    exact(downloadRef, part.path()),
                                    part,
                                    ctx,
                                    false,
                                    false)
                            .fetched();
        }
        // the first part last, updating the HF branch ref only after every shard is present
        return fetchPart(ref, downloadRef, partFiles.getFirst(), ctx, true, !fetchedTail).path();
    }

    static String splitSummary(
            ModelRef ref,
            int totalParts,
            int toFetch,
            long totalBytes,
            long remainingBytes,
            boolean unknownSize) {
        String parts =
                toFetch == totalParts
                        ? totalParts + " parts"
                        : toFetch + " of " + totalParts + " parts";
        if (unknownSize || remainingBytes <= 0) {
            return "download " + ref + " (" + parts + ")";
        }
        String size =
                toFetch == totalParts && remainingBytes < totalBytes
                        ? Fetch.size(remainingBytes) + " remaining"
                        : Fetch.size(remainingBytes);
        return "download " + ref + " (" + parts + ", " + size + ")";
    }

    private static List<RemoteFile> splitFiles(
            ModelRef ref, List<String> parts, List<RemoteFile> siblings) {
        List<RemoteFile> files = new ArrayList<>(parts.size());
        for (String part : parts) {
            files.add(
                    siblings.stream()
                            .filter(f -> f.path().equals(part))
                            .findFirst()
                            .orElseThrow(
                                    () ->
                                            new ModelNotFoundException(
                                                    ref.toString(),
                                                    ref.repoId() + " has no " + part,
                                                    null)));
        }
        return files;
    }

    boolean useHubCache(ModelRef ref, List<RemoteFile> files, String commit, ModelSource source) {
        return useHubCache(hubShare, path -> pathOf(ref, path), ref, files, commit, source);
    }

    static boolean useHubCache(
            boolean hubShare,
            Function<String, Path> pathOf,
            ModelRef ref,
            List<RemoteFile> files,
            String commit,
            ModelSource source) {
        return hubShare
                && source instanceof RepositorySource
                && ref.host().equals(ModelRef.Host.HF.name)
                && commit != null
                && files.stream()
                        .allMatch(
                                f ->
                                        !Files.exists(pathOf.apply(f.path()))
                                                && Hub.isSha256(f.sha256()));
    }

    private FetchResult fetchPart(
            ModelRef ref,
            ModelRef downloadRef,
            RemoteFile file,
            FetchContext ctx,
            boolean publish,
            boolean announceUpToDate)
            throws IOException {
        Path dest = pathOf(ref, file.path());
        if (!ctx.shared()) {
            if (reusableFlat(dest, file, ctx.policy())) {
                return new FetchResult(dest, false);
            }
            if (ctx.policy() == Policy.REFRESH) {
                Path cached = cachedExact(exact(ref, file.path()));
                if (cached != null
                        && (!publish || cached.equals(cachedFile(ref)))
                        && Fetch.matches(cached, file.sizeBytes(), file.sha256())) {
                    if (announceUpToDate) Fetch.announce("up to date: " + ref);
                    return new FetchResult(cached, false);
                }
            }
        }
        if (ctx.shared()) {
            Path blob = Hub.repoFolder(ref, Hub.cache()).resolve("blobs").resolve(file.sha256());
            boolean reused = reusableBlob(blob, file, ctx.policy());
            Path published =
                    Hub.fetchInto(
                            ref,
                            file,
                            ctx.commit(),
                            Hub.cache(),
                            (RepositorySource) ctx.source(),
                            ctx.policy() == Policy.REDOWNLOAD,
                            publish,
                            announceUpToDate);
            return new FetchResult(published, !reused);
        }
        requireWritable(dest);
        requireDiskSpace(
                dest,
                ctx.policy() == Policy.USE_CACHE
                        ? Fetch.remainingBytes(dest, file.sizeBytes())
                        : Fetch.replacementRemainingBytes(dest, file.sizeBytes()));
        tagCacheDirectory(root);
        Fetch.announce("download " + ref.host() + "/" + ref.repoId() + "/" + file.path());
        if (ctx.policy() == Policy.USE_CACHE) ctx.source().fetch(downloadRef, file, dest);
        else
            Fetch.replace(
                    dest,
                    file.sizeBytes(),
                    file.sha256(),
                    stage -> ctx.source().fetch(downloadRef, file, stage));
        return new FetchResult(dest, true);
    }

    private static boolean reusableFlat(Path dest, RemoteFile file, Policy policy)
            throws IOException {
        return policy == Policy.USE_CACHE
                && Files.isRegularFile(dest)
                && (file.sizeBytes() < 0 || Files.size(dest) == file.sizeBytes());
    }

    private static boolean reusableBlob(Path blob, RemoteFile file, Policy policy)
            throws IOException {
        return policy != Policy.REDOWNLOAD
                && Files.isRegularFile(blob)
                && (file.sizeBytes() < 0 || Files.size(blob) == file.sizeBytes());
    }

    /** An exact filename must not fall through to quant selection when it is absent. */
    private Path cachedExact(ModelRef ref) throws IOException {
        Path own = pathOf(ref, ref.path());
        if (Files.isRegularFile(own)) return own;
        Path shared = Hub.cachedPath(ref, Hub.cache());
        return shared != null && Files.isRegularFile(shared) ? shared : null;
    }

    /** Refuse a rename/alias collision rather than succeed and keep serving a stale shadow. */
    private static void requireSelectableIn(ModelRef ref, RemoteFile selected, Path dir)
            throws IOException {
        if (ref.quant() == null && ref.path().equals(selected.path())) return;
        if (!Files.isDirectory(dir)) return;
        try (var entries = Files.list(dir)) {
            var names = new TreeSet<String>();
            entries.filter(Files::isRegularFile)
                    .map(p -> p.getFileName().toString())
                    .filter(ModelStore::isModelGguf)
                    .forEach(names::add);
            String selectedName = nameOf(selected.path());
            names.add(selectedName);
            boolean quantFolder = ref.path().isEmpty() && !parentOf(selected.path()).isEmpty();
            require(
                    selectedName.equals(selectCachedModel(ref, List.copyOf(names), quantFolder)),
                    ref
                            + " would not uniquely select "
                            + selectedName
                            + " from cached files "
                            + names
                            + " - name the intended repository file explicitly: "
                            + selected.path());
        }
    }

    /**
     * A store rooted on a read-only mount still serves every cache hit; a MISS is where the write
     * would happen, and that is refused by name rather than as the staging error the source would
     * surface.
     */
    private void requireWritable(Path dest) {
        if (!writable(dest.getParent())) {
            String refused = "cache root is not writable: " + root;
            throw new UncheckedIOException(
                    refused, new IOException(refused)); // the words, not the class
        }
    }

    /**
     * An IOException in words, as the end of a message: java.nio names a refused file by its path
     * alone, and its class name is no reason a user can act on.
     */
    static String why(IOException e) {
        if (e instanceof AccessDeniedException refused && refused.getReason() == null)
            return "permission denied: '" + refused.getFile() + "'";
        return e.getMessage() != null ? e.getMessage() : e.getClass().getSimpleName();
    }

    /** Whether a file can be made at {@code path}: its nearest existing folder is writable. */
    private static boolean writable(Path path) {
        Path dir = existing(path);
        return dir != null && Files.isWritable(dir);
    }

    /** {@code path}, or its nearest ancestor that exists; null when none does. */
    private static Path existing(Path path) {
        while (path != null && !Files.exists(path)) {
            path = path.getParent();
        }
        return path;
    }

    /**
     * The one file {@code ref} selects, from the source's listing.
     *
     * <p>The listing - never a file extension - decides whether the ref's path names a file or a
     * folder, which is what keeps the grammar free of formats: {@code .safetensors} and a folder
     * called {@code Qwen2.5} both work without a special case. The parent is listed first; if the
     * path's last segment is not a FILE there, the path is treated as a folder and listed - a
     * failure or an empty answer means the path names nothing, and the parent's contents make the
     * menu.
     */
    private record Selection(RemoteFile file, List<RemoteFile> siblings) {}

    RemoteFile select(ModelRef ref, ModelSource source) throws IOException {
        return selectWithListing(ref, source).file();
    }

    Selection selectWithListing(ModelRef ref, ModelSource source) throws IOException {
        String location = ref.path();
        if (!location.isEmpty()) {
            String parent = parentOf(location);
            String last = nameOf(location);
            List<RemoteFile> siblings = source.list(ref, parent);
            for (RemoteFile file : siblings) {
                if (nameOf(file.path()).equals(last)) {
                    require(ref.quant() == null, ModelRef.namedTwice(location, ref.quant()));
                    return new Selection(file, siblings);
                }
            }
            String nothingThere =
                    "no '"
                            + last
                            + "' in "
                            + ref.repoId()
                            + (parent.isEmpty() ? "" : "/" + parent)
                            + ". Contains: "
                            + names(siblings);
            List<RemoteFile> inside;
            try {
                inside = source.list(ref, location);
            } catch (IOException | IllegalArgumentException notAFolder) {
                throw new ModelNotFoundException(ref.toString(), nothingThere, null);
            }
            if (inside.isEmpty()) {
                throw new ModelNotFoundException(ref.toString(), nothingThere, null);
            }
            return new Selection(byQuant(ref, location, inside), inside);
        }
        RepositorySource.Listing listing =
                source instanceof RepositorySource repository
                        ? repository.listWithFolders(ref, "")
                        : new RepositorySource.Listing(source.list(ref, ""), null);
        List<RemoteFile> rootFiles = listing.files();
        List<String> rootFolders = listing.folders();
        try {
            return new Selection(byQuant(ref, "", rootFiles), rootFiles);
        } catch (IllegalArgumentException rootMiss) {
            boolean hasRootGgufs = rootFiles.stream().anyMatch(f -> isModelGguf(nameOf(f.path())));
            if (hasRootGgufs && !(rootMiss instanceof ModelNotFoundException)) {
                throw rootMiss;
            }
            String folder = quantOf(ref);
            Selection found = null;
            if (rootFolders != null && !rootFolders.isEmpty()) {
                String matched =
                        rootFolders.stream()
                                .filter(f -> f.equals(folder))
                                .findFirst()
                                .orElseGet(
                                        () ->
                                                rootFolders.stream()
                                                        .filter(f -> f.equalsIgnoreCase(folder))
                                                        .findFirst()
                                                        .orElse(null));
                if (matched != null) found = listQuantFolder(ref, matched, source);
                if (found == null && !hasRootGgufs && !hasSafetensors(rootFiles)) {
                    throw new ModelNotFoundException(
                            ref.toString(),
                            "no "
                                    + folder
                                    + " in "
                                    + ref.repoId()
                                    + "; folders: "
                                    + String.join(
                                            ", ",
                                            rootFolders.stream()
                                                    .distinct()
                                                    .sorted(String.CASE_INSENSITIVE_ORDER)
                                                    .toList()),
                            null);
                }
            } else {
                found = listQuantFolder(ref, folder, source);
                if (found == null && !folder.equals(folder.toUpperCase(Locale.ROOT))) {
                    found = listQuantFolder(ref, folder.toUpperCase(Locale.ROOT), source);
                }
            }
            if (found == null) {
                throw rootMiss;
            }
            return found;
        }
    }

    private Selection listQuantFolder(ModelRef ref, String folder, ModelSource source) {
        List<RemoteFile> subFiles;
        try {
            subFiles = source.list(ref, folder);
        } catch (IOException | IllegalArgumentException noSubfolder) {
            return null;
        }
        List<RemoteFile> models =
                subFiles.stream().filter(f -> isModelGguf(nameOf(f.path()))).toList();
        if (models.isEmpty()) {
            return null;
        }
        if (models.size() == 1) {
            return new Selection(models.getFirst(), subFiles);
        }
        return new Selection(byQuant(ref, folder, subFiles), subFiles);
    }

    /**
     * The single file matching this ref's quant inside {@code folder}, or a message saying why not.
     */
    private RemoteFile byQuant(ModelRef ref, String folder, List<RemoteFile> files) {
        List<RemoteFile> models =
                files.stream().filter(f -> isModelGguf(nameOf(f.path()))).toList();
        if (models.isEmpty()) {
            throw noGguf(ref, folder, files);
        }
        // one GGUF and no quant asked for: that is the model, whatever it is called. An EXPLICIT
        // quant never falls back - a caller who named one and got another has been lied to.
        if (models.size() == 1 && ref.quant() == null) {
            return models.get(0);
        }
        List<String> named = ofQuant(ref, models.stream().map(f -> nameOf(f.path())).toList());
        List<RemoteFile> matches =
                models.stream().filter(f -> named.contains(nameOf(f.path()))).toList();
        if (matches.size() == 1) {
            return matches.get(0);
        }
        if (matches.isEmpty()) {
            throw new ModelNotFoundException(
                    ref.toString(),
                    "no "
                            + quantOf(ref)
                            + " in "
                            + ref.repoId()
                            + (folder.isEmpty() ? "" : "/" + folder)
                            + "; available: "
                            + quants(models),
                    null);
        }
        throw new IllegalArgumentException(
                quantOf(ref)
                        + " matches "
                        + matches.size()
                        + " files in "
                        + ref.repoId()
                        + (folder.isEmpty() ? "" : "/" + folder)
                        + " - name the one you want:"
                        + menu(ref, matches, files));
    }

    /**
     * A repository with no GGUF in it. Refused HERE, before a download, because the alternative is
     * a caller waiting for twenty gigabytes of safetensors and then being told jinfer cannot open
     * them.
     */
    private static boolean hasSafetensors(List<RemoteFile> files) {
        return files.stream()
                .anyMatch(f -> nameOf(f.path()).toLowerCase(Locale.ROOT).endsWith(".safetensors"));
    }

    private static IllegalArgumentException noGguf(
            ModelRef ref, String folder, List<RemoteFile> files) {
        String where = ref.repoId() + (folder.isEmpty() ? "" : "/" + folder);
        if (hasSafetensors(files)) {
            return new IllegalArgumentException(
                    where
                            + " has no GGUF files (it ships safetensors): convert it with"
                            + " llama.cpp's convert_hf_to_gguf.py, or use a GGUF repackage of the"
                            + " same model.");
        }
        return new IllegalArgumentException(
                where + " has no .gguf files. Contains: " + names(files));
    }

    // ---- the cache ----

    private static boolean isLaterPart(String path) {
        return !GGUF.splitNames(path).getFirst().equals(path);
    }

    /** {@code ref} with a split's later part replaced by its first: any part names the model. */
    private static ModelRef whole(ModelRef ref) {
        if (ref.path().isEmpty()) return ref;
        String first = GGUF.splitNames(ref.path()).getFirst();
        return first.equals(ref.path()) ? ref : exact(ref, first);
    }

    private static ModelRef exact(ModelRef ref, String path) {
        return new ModelRef(ref.host(), ref.owner(), ref.repo(), ref.revision(), path, null);
    }

    /**
     * Where a repository-relative file lives (or would live) in the cache: subfolders preserved, a
     * NAMED revision folded into the repository directory. Every segment is validated because the
     * listing that produced it is remote input.
     */
    Path pathOf(ModelRef ref, String repoRelative) {
        return under(repoDir(ref), repoRelative);
    }

    /** {@code repoRelative} resolved beneath {@code base}, every segment checked for escape. */
    static Path under(Path base, String repoRelative) {
        Path at = base;
        for (String segment : repoRelative.split("/")) {
            if (segment.isEmpty()) {
                continue;
            }
            require(
                    !segment.equals(".")
                            && !segment.equals("..")
                            && segment.indexOf('\\') < 0
                            && segment.indexOf('\0') < 0,
                    "'" + repoRelative + "' would escape the cache");
            at = at.resolve(segment);
        }
        return at;
    }

    /**
     * The file a quant last selected, kept as huggingface_hub keeps refs/main and ollama a tag's
     * manifest: online always lists and rewrites it, offline answers from it.
     */
    private Path selection(ModelRef ref) {
        return folderDir(ref).resolve("quants").resolve(ref.quant().toLowerCase(Locale.ROOT));
    }

    private String selected(ModelRef ref) {
        if (ref.quant() == null) return null;
        try {
            String file = Files.readString(selection(ref)).strip();
            return file.isEmpty() ? null : file;
        } catch (IOException | InvalidPathException none) {
            return null;
        }
    }

    private void remember(ModelRef ref, String file) {
        if (ref.quant() == null) return;
        try {
            Hub.writeRef(selection(ref), file);
        } catch (IOException | InvalidPathException ignored) {
            // ponytail: best effort; a read-only cache only loses the offline answer
        }
    }

    private Path repoDir(ModelRef ref) {
        return anyCase(anyCase(root.resolve(ref.host()), ref.owner()), ref.cacheRepo());
    }

    /**
     * {@code parent/name}, or the folder already there under {@code name} in another case. Both
     * hubs read an id in any case, so {@code LiquidAI/d1-2B-gguf} is {@code LiquidAI/d1-2B-GGUF}:
     * one folder, one download, found offline whichever spelling came first. Always the spelling on
     * disk, read from the listing: a file system that ignores case (macOS, Windows) finds the
     * folder under any spelling, and the lock keyed by the path must be one for all of them.
     */
    static Path anyCase(Path parent, String name) {
        Path exact = parent.resolve(name);
        try (var entries = Files.list(parent)) {
            return entries.filter(e -> e.getFileName().toString().equalsIgnoreCase(name))
                    .min(
                            Comparator.comparing(
                                            (Path e) -> !e.getFileName().toString().equals(name))
                                    .thenComparing(Comparator.naturalOrder()))
                    .orElse(exact);
        } catch (IOException noFolder) {
            return exact; // ponytail: a missing or unreadable folder keeps the exact spelling
        }
    }

    /**
     * The cached file this ref selects, or null - checked BEFORE the network, so a warm resolve
     * costs no request, which is also what makes {@code JINFER_OFFLINE} usable.
     *
     * <p>Looks in jinfer's own cache first, then in the Hugging Face hub cache, so a file fetched
     * by {@code hf download}, {@code llama-server -hf} or anything else that writes that layout is
     * found rather than downloaded again - and with the default root, jinfer's own downloads land
     * there too ({@link Hub#fetchInto}).
     */
    private static boolean allPartsPresent(Path first) {
        for (Path part : GGUF.splitPaths(first)) {
            if (!Files.isRegularFile(part)) return false;
        }
        return true;
    }

    private Path cachedFile(ModelRef ref) throws IOException {
        Path first = cachedFirst(ref);
        return first != null && allPartsPresent(first) ? first : null;
    }

    /** The cached file {@code ref} names, a split's first part whether or not the rest is there. */
    private Path cachedFirst(ModelRef ref) throws IOException {
        Path named = pathOf(ref, ref.path());
        if (!ref.path().isEmpty() && Files.isRegularFile(named)) return named;
        Path dir = folderDir(ref);
        Path own = cachedIn(ref, dir, false);
        if (own == null && ref.path().isEmpty()) {
            own = cachedIn(ref, anyCase(dir, quantOf(ref)), true);
        }
        if (own != null) {
            return own;
        }
        Path shared = Hub.cachedPath(ref, Hub.cache());
        if (!ref.path().isEmpty() && shared != null && Files.isRegularFile(shared)) return shared;
        Path inHub = cachedIn(ref, shared, false);
        if (inHub == null && ref.path().isEmpty() && shared != null) {
            inHub = cachedIn(ref, anyCase(shared, quantOf(ref)), true);
        }
        return inHub;
    }

    private static Path cachedIn(ModelRef ref, Path dir, boolean quantFolder) throws IOException {
        if (dir == null || !Files.isDirectory(dir)) {
            return null;
        }
        try (var entries = Files.list(dir)) {
            List<String> models =
                    entries.filter(Files::isRegularFile)
                            .map(p -> p.getFileName().toString())
                            .filter(ModelStore::isModelGguf)
                            .sorted()
                            .toList();
            String selected = selectCachedModel(ref, models, quantFolder);
            return selected == null ? null : dir.resolve(selected);
        }
    }

    /** The same selection rule for current lookup and the cache a pull would publish. */
    private static String selectCachedModel(
            ModelRef ref, List<String> models, boolean quantFolder) {
        if (models.size() == 1 && (ref.quant() == null || quantFolder)) return models.getFirst();
        List<String> matches = ofQuant(ref, models);
        return matches.size() == 1 ? matches.getFirst() : null;
    }

    /**
     * Refuses a download that cannot fit, BEFORE it starts. Running out of disk partway through a
     * large file is the most reported model-download failure there is (ollama has carried an open
     * report since 2023, huggingface_hub one since 2025), and the error you get when it happens
     * never mentions disk. Ten percent headroom, because a filesystem at 100% is its own kind of
     * broken. {@code JINFER_SKIP_DISK_CHECK=1} opts out - some network mounts report their free
     * space as zero, the escape hatch huggingface_hub had to add for Azure.
     */
    static void requireDiskSpace(Path dest, long size) {
        if (size <= 0 || "1".equals(System.getenv("JINFER_SKIP_DISK_CHECK"))) {
            return;
        }
        FileStore store;
        long free;
        try {
            Path existing = existing(dest.getParent());
            if (existing == null) return;
            store = Files.getFileStore(existing);
            free = store.getUsableSpace();
        } catch (IOException unknown) {
            return; // a filesystem that will not say is not one we should refuse over
        }
        long needed = size + size / 10;
        if (free < needed) {
            throw new IllegalStateException(
                    "not enough space for "
                            + dest.getFileName()
                            + ": it needs "
                            + Fetch.size(size)
                            + " (plus headroom) and "
                            + store
                            + " has "
                            + Fetch.size(free)
                            + " free. Free some space, or point JINFER_MODELS at another disk.");
        }
    }

    /** The folder a ref would search on disk: its path, unless the path named a file. */
    private Path folderDir(ModelRef ref) {
        String location = ref.path();
        if (location.isEmpty()) {
            return repoDir(ref);
        }
        Path named = pathOf(ref, location);
        return Files.isRegularFile(named) ? named.getParent() : named;
    }

    // ---- matching ----

    /**
     * Filename prefixes that mark a file as a COMPANION of a model rather than a model: a media
     * projector, a draft head. This is a naming convention of GGUF repositories - the same kind of
     * knowledge as a quant name - and it exists so that a quant search cannot answer with a
     * projector, which is a real collision in repositories shipping both {@code model-f16.gguf} and
     * {@code mmproj-model-f16.gguf}.
     */
    private static final List<String> COMPANIONS = List.of("mmproj", "mtp");

    static boolean isGguf(String fileName) {
        return fileName.toLowerCase(Locale.ROOT).endsWith(".gguf");
    }

    /** A model file: a .gguf that is not one of a model's companions, nor a split's later part. */
    private static boolean isModelGguf(String fileName) {
        return isGguf(fileName)
                && !isLaterPart(fileName)
                && COMPANIONS.stream().noneMatch(prefix -> startsWith(fileName, prefix));
    }

    private static boolean startsWith(String fileName, String prefix) {
        return fileName.toLowerCase(Locale.ROOT).startsWith(prefix.toLowerCase(Locale.ROOT));
    }

    /**
     * The files among {@code names} that are {@code ref}'s quant, its {@code :QUANT} or llama.cpp's
     * default: each ends in {@code -<QUANT>.gguf} or {@code .<QUANT>.gguf}, a split's first part
     * too. A file named after the repository's model ({@link ModelRef#modelOf}) is its quant only
     * when the quant is the whole rest of its name, so {@code :Q4_0} is never {@code
     * LFM2.5-350M-QAD-Q4_0.gguf} and {@code :Q4_K} never {@code Q4_K_M}. The same rule online and
     * in the cache, so a cached {@code QAD-Q4_0} never stands in for {@code Q4_0}.
     */
    static List<String> ofQuant(ModelRef ref, List<String> names) { // package-visible for its test
        String quant = quantOf(ref);
        String model = ModelRef.modelOf(ref.repo());
        return names.stream().filter(name -> isQuant(name, quant, model)).toList();
    }

    private static final Pattern GGUF_SUFFIX = Pattern.compile("(?i)(-\\d{5}-of-\\d{5})?\\.gguf$");

    static String stemOf(String fileName) {
        return GGUF_SUFFIX.matcher(fileName).replaceFirst("");
    }

    private static boolean isQuant(String name, String quant, String model) {
        String stem = stemOf(name);
        int cut = stem.length() - quant.length() - 1;
        if (cut <= 0 || !stem.regionMatches(true, cut + 1, quant, 0, quant.length())) {
            return false;
        }
        // an underscore joins a quant's own parts too (Q4_K_XL), so it ends the name only before
        // a whole tag: inflect_nano_v2_q8_0 is Q8_0, and Q4_K_XL is never K_XL
        char join = stem.charAt(cut);
        if ("-.".indexOf(join) < 0 && !(join == '_' && quant.matches("(?i)[a-z]+\\d.*"))) {
            return false;
        }
        String own = stem.substring(0, cut);
        // ponytail: a file named after another model is its quant by its ending alone, so
        // m-QAD-Q4_0 beside m-Q4_0 is a menu there, not a pick
        return own.equalsIgnoreCase(model) || !isVariantOf(own, model);
    }

    /** Whether {@code name} is {@code model} and more: {@code m-QAD} is a variant of {@code m}. */
    private static boolean isVariantOf(String name, String model) {
        return name.length() > model.length()
                && name.regionMatches(true, 0, model, 0, model.length())
                && "-._".indexOf(name.charAt(model.length())) >= 0;
    }

    // ---- small helpers ----

    static String nameOf(String path) {
        int slash = path.lastIndexOf('/');
        return slash < 0 ? path : path.substring(slash + 1);
    }

    private static String parentOf(String path) {
        int slash = path.lastIndexOf('/');
        return slash < 0 ? "" : path.substring(0, slash);
    }

    /**
     * The candidates as copy-pasteable refs with their sizes, smallest first - a menu rather than a
     * list dumped into a sentence. Ambiguity is always resolved by NAMING one, never by guessing,
     * so the message's job is to make naming a copy and a paste.
     */
    private static String menu(ModelRef ref, List<RemoteFile> matches, List<RemoteFile> allFiles) {
        Map<String, Long> sizeByPath = HashMap.newHashMap(allFiles.size());
        for (RemoteFile f : allFiles) sizeByPath.put(f.path(), f.sizeBytes());
        record Candidate(String path, long sizeBytes) {}
        List<Candidate> sorted =
                matches.stream()
                        .map(f -> new Candidate(f.path(), splitSize(f, sizeByPath)))
                        .sorted(
                                Comparator.comparingLong(Candidate::sizeBytes)
                                        .thenComparing(Candidate::path))
                        .toList();
        int width = sorted.stream().mapToInt(c -> c.path().length()).max().orElse(0);
        StringBuilder out = new StringBuilder();
        for (Candidate c : sorted) {
            out.append("\n  ")
                    .append(ref.host())
                    .append('/')
                    .append(ref.repoId())
                    .append('/')
                    .append(c.path())
                    .append(" ".repeat(width - c.path().length()))
                    .append("   ")
                    .append(Fetch.size(c.sizeBytes()));
        }
        return out.toString();
    }

    private static long splitSize(RemoteFile file, Map<String, Long> sizeByPath) {
        List<String> parts = GGUF.splitNames(file.path());
        if (parts.size() <= 1) return file.sizeBytes();
        long total = 0;
        for (String part : parts) {
            Long partSize = sizeByPath.get(part);
            if (partSize == null || partSize < 0) return file.sizeBytes();
            total += partSize;
        }
        return total;
    }

    private static String names(List<RemoteFile> files) {
        return String.join(", ", files.stream().map(f -> nameOf(f.path())).sorted().toList());
    }

    /**
     * What a caller may write after the colon: each file's name past the stem every file shares
     * ({@code LFM2.5-350M-Q8_0.gguf} offers {@code Q8_0}), or the whole names when they share none.
     */
    static String quants(List<RemoteFile> files) {
        List<String> stems =
                files.stream().map(f -> stemOf(nameOf(f.path()))).distinct().sorted().toList();
        String first = stems.getFirst(), last = stems.getLast(); // sorted: their prefix is all's
        int shared = 0;
        while (shared < Math.min(first.length(), last.length())
                && first.charAt(shared) == last.charAt(shared)) shared++;
        // a quant starts after a '-' or '.', never inside a word or a tag (Q4_0 vs Q4_K_M)
        while (shared > 0 && "-.".indexOf(first.charAt(shared - 1)) < 0) shared--;
        int cut = shared;
        if (stems.size() < 2 || cut == 0 || stems.stream().anyMatch(s -> s.length() == cut))
            return names(files);
        return String.join(", ", stems.stream().map(s -> s.substring(cut)).toList());
    }

    private static void require(boolean condition, String message) {
        if (!condition) {
            throw new IllegalArgumentException(message);
        }
    }
}
