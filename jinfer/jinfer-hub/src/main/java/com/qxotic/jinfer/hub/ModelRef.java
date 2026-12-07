package com.qxotic.jinfer.hub;

import java.net.URI;
import java.net.URISyntaxException;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * A model reference: one string that names a model in a remote repository.
 *
 * <pre>
 *   [host/]owner/repo[@revision][/path][:quant]
 *
 *   unsloth/Qwen3.5-4B-GGUF                                              the default quant at the root
 *   unsloth/Qwen3.5-4B-GGUF:Q8_0                                         pick a quant
 *   LiquidAI/LFM2.5-VL-3B-GGUF/mmproj-LFM2.5-VL-3B-Q8_0.gguf             pick a file: the vision projector
 *   unsloth/gemma-4-E2B-it-GGUF/mtp-gemma-4-E2B-it.gguf                  or the MTP draft head
 *   unsloth/gemma-4-E2B-it-GGUF/MTP/mtp-gemma-4-E2B-it-Q8_0.gguf         a file in a subfolder
 *   unsloth/Qwen3.5-4B-GGUF@a1b2c3d:Q8_0                                 pin a revision (branch, tag, commit)
 *   hf.co/unsloth/Qwen3.5-4B-GGUF:Q8_0                                   the default host, written out
 *   modelscope.cn/unsloth/Qwen3.5-4B-GGUF:Q8_0                           ModelScope, the other host
 *   huggingface.co/unsloth/Qwen3.5-4B-GGUF:Q8_0                          the browser's spelling, same ref
 * </pre>
 *
 * <p>Position is the whole grammar: {@code /path} says WHERE, {@code :quant} says WHICH, {@code
 * @revision} says WHEN. A ref is never a URL - no scheme, no query, no {@code /blob/} browser
 * view: a pasted link is refused with the ref to use instead ({@link #notAReference}). The host table ({@link Host}) is closed and the default is hardcoded, so one string still
 * means one thing on every machine, in a script and in a config file alike.
 *
 * <p>The host is optional and defaults to {@link Host#HF}, matching what llama.cpp's {@code -hf}
 * and {@code from_pretrained} already accept. Naming a host is how a ref reaches any OTHER source:
 * {@code modelscope.cn/owner/repo}. An explicit host always wins over the default.
 *
 * <p>Three rules keep a host-less ref from swallowing a local path, so no working path changes
 * meaning by gaining a default host: a file that EXISTS under that name wins, anything spelling a
 * path ({@code ./x}, {@code /x}, {@code ~/x}, a backslash, a drive letter) is a path, and {@code
 * owner/model.gguf} is a path too, because no repository is named after a model file. A dot in the
 * first segment reserves it for the host table, so a misspelled host is reported, never read as an
 * owner.
 *
 * <p>Whether a path names a file or a folder is answered by the repository listing, never by an
 * extension. What jinfer will LOAD is {@link ModelStore}'s call, not this record's.
 */
public record ModelRef(
        String host, String owner, String repo, String revision, String path, String quant) {

    /**
     * A host jinfer can talk to as a repository. The row is the one place a host is declared: its
     * canonical ref name plus the transport details {@link RepositorySource} uses (base URL,
     * prefix, token and mirror variables, default branch). Adding a host is one enum constant.
     */
    enum Host {
        HF(
                "hf.co",
                "main",
                "HF_TOKEN",
                "HF_ENDPOINT",
                "https://huggingface.co",
                "",
                "huggingface.co",
                "www.huggingface.co"),
        MODELSCOPE(
                "modelscope.cn",
                "master",
                "MODELSCOPE_API_TOKEN",
                "MODELSCOPE_ENDPOINT",
                "https://modelscope.cn",
                "/models",
                "www.modelscope.cn");

        final String name;
        final String defaultRevision;
        final String tokenEnv;
        final String endpointEnv;
        final String defaultBase;
        final String prefix;

        /**
         * Other spellings of the same host, as a browser shows them; the ref keeps {@link #name}.
         */
        final List<String> aliases;

        Host(
                String name,
                String defaultRevision,
                String tokenEnv,
                String endpointEnv,
                String defaultBase,
                String prefix,
                String... aliases) {
            this.name = name;
            this.defaultRevision = defaultRevision;
            this.tokenEnv = tokenEnv;
            this.endpointEnv = endpointEnv;
            this.defaultBase = defaultBase;
            this.prefix = prefix;
            this.aliases = List.of(aliases);
        }

        /** The base URL, honoring this host's mirror variable ({@code HF_ENDPOINT} etc.). */
        String base() {
            String endpoint = System.getenv(endpointEnv);
            if (endpoint == null || endpoint.isBlank()) {
                return defaultBase;
            }
            String trimmed = endpoint.strip();
            return trimmed.endsWith("/") ? trimmed.substring(0, trimmed.length() - 1) : trimmed;
        }
    }

    /** The host this name spells, canonical or an alias ({@code huggingface.co}), or null. */
    static Host lookup(String name) {
        String canonical = name.toLowerCase(Locale.ROOT);
        for (Host host : Host.values()) {
            if (host.name.equals(canonical) || host.aliases.contains(canonical)) {
                return host;
            }
        }
        return null;
    }

    public ModelRef {
        component(host, "host", NAME);
        component(owner, "owner", NAME);
        component(repo, "repository", NAME);
        if (revision != null) {
            component(revision, "revision", REVISION);
        }
        if (quant != null) {
            component(quant, "quant", NAME);
        }
        for (String segment : segments(path)) {
            component(segment, "path segment", FILE);
        }
        // what a listing would find out too, said before any fetch
        require(quant == null || !namesAFile(path), namedTwice(path, quant));
    }

    /**
     * Whether {@code candidate} names a model ref. Naming a known host makes one outright; a
     * host-less {@code owner/repo} makes one too, unless a file of that name already exists, in
     * which case the file wins - no working local path changes meaning by gaining a default host.
     */
    static boolean isRef(String candidate) {
        return isHostQualified(candidate)
                || (isBareRefShape(candidate) && !existsAsFile(candidate));
    }

    /**
     * Why {@code url} is refused, with the ref to use when it is a hub page: the reference is
     * jinfer's one spelling of a model, and the provider is named so the user checks it.
     */
    static String notAReference(String url) {
        ModelRef ref = suggestionFor(url);
        if (ref == null) {
            return "'"
                    + url
                    + "' is a URL, not a model reference: download the file and pass its local"
                    + " path, or name a model on hf.co or modelscope.cn as owner/repo[:quant]";
        }
        return "'"
                + url
                + "' is a URL, not a model reference.\nUse: "
                + ref
                + "\nThat is "
                + ref.owner()
                + "'s repository on "
                + ref.host()
                + ": check it is the publisher you meant to trust.";
    }

    /** Hugging Face's own sections, names no user can take: never an owner. */
    private static final List<String> HF_SECTIONS =
            List.of(
                    "datasets",
                    "spaces",
                    "docs",
                    "blog",
                    "papers",
                    "collections",
                    "learn",
                    "posts");

    /**
     * The ref to suggest for a hub page's URL, never a way in: a URL is refused, and this only
     * names what to use instead, or null. The pages: the repository page, a folder ({@code
     * tree/<rev>[/dir]}, ModelScope's {@code files} and {@code summary}) or a file ({@code
     * blob/<rev>/<file>}, {@code resolve/<rev>/<file>}, ModelScope's {@code
     * file/view/<rev>/<file>}). The default branch is dropped, any other revision kept, and a root
     * file named {@code <model>-<QUANT>.gguf} is suggested as {@code :QUANT} ({@link #quantOf}).
     * Segments are split before they are decoded, and one holding an encoded slash gives no ref: a
     * wrong suggestion is worse than none.
     */
    static ModelRef suggestionFor(String url) {
        URI uri;
        try {
            uri = new URI(url.strip());
        } catch (URISyntaxException e) {
            return null;
        }
        String scheme = uri.getScheme() == null ? "" : uri.getScheme().toLowerCase(Locale.ROOT);
        Host host = uri.getHost() == null ? null : lookup(uri.getHost());
        if (!List.of("http", "https").contains(scheme)
                || host == null
                || uri.getRawPath() == null) {
            return null; // a browser's link to a hub, nothing else
        }
        List<String> parts = new ArrayList<>();
        for (String raw : uri.getRawPath().split("/")) {
            String part = URLDecoder.decode(raw.replace("+", "%2B"), StandardCharsets.UTF_8);
            if (part.contains("/")) return null; // an encoded slash would move a boundary
            if (!part.isEmpty()) parts.add(part);
        }
        if (!host.prefix.isEmpty()) { // ModelScope's models live under /models
            if (parts.isEmpty() || !parts.getFirst().equals(host.prefix.substring(1))) return null;
            parts.removeFirst();
        } else if (!parts.isEmpty() && HF_SECTIONS.contains(parts.getFirst())) {
            return null; // the site's own pages and its other kinds of repository
        }
        if (parts.size() < 2) return null;
        String ref = host.name + "/" + parts.get(0) + "/" + parts.get(1);
        List<String> rest = parts.subList(2, parts.size());
        if (rest.size() >= 2 && rest.get(0).equals("file") && rest.get(1).equals("view")) {
            rest = rest.subList(1, rest.size()); // ModelScope's file page: file/view/<rev>/<file>
        }
        if (rest.size() == 1 && List.of("files", "summary").contains(rest.getFirst())) {
            rest = List.of(); // ModelScope's file list and model card: the repository
        }
        if (!rest.isEmpty()) {
            if (rest.size() < 2
                    || !List.of("tree", "blob", "resolve", "view").contains(rest.get(0))) {
                return null;
            }
            if (!rest.get(1).equals(host.defaultRevision)) ref += "@" + rest.get(1);
            if (rest.size() > 2) {
                String file = String.join("/", rest.subList(2, rest.size()));
                String quant = quantOf(parts.get(1), file);
                if (quant != null) {
                    try {
                        return parse(ref + ":" + quant);
                    } catch (IllegalArgumentException unparsed) {
                        // the file's own name stays
                    }
                }
                ref += "/" + file;
            }
        }
        try {
            return parse(ref);
        } catch (IllegalArgumentException e) {
            return null;
        }
    }

    /**
     * QUANT when {@code file} is the root's {@code <model>-<QUANT>.gguf} (or any part {@code
     * <model>-<QUANT>-00001-of-0000N.gguf} of a split), the model being the repository's name
     * without its {@code -GGUF}, else null. The whole remainder is the most specific quant the name
     * allows ({@code QAD-Q4_0}, never its {@code Q4_0}), so {@code :QUANT} loads this very file and
     * no other ({@link ModelStore#ofQuant}). A file in a folder keeps its path, as a root file
     * could win its quant.
     */
    static String quantOf(String repo, String file) {
        String model = modelOf(repo) + "-";
        if (file.contains("/")
                || !file.regionMatches(true, 0, model, 0, model.length())
                || !ModelStore.isGguf(file)) {
            return null;
        }
        String stem = ModelStore.stemOf(file);
        if (stem.length() <= model.length()) {
            return null;
        }
        String quant = stem.substring(model.length());
        return quant.matches("(?i)([a-z0-9]+-)?[a-z]+[0-9][a-z0-9_]*") ? quant : null;
    }

    /** The model a repository is named for: its name without a {@code -GGUF}. */
    static String modelOf(String repo) {
        return repo.replaceFirst("(?i)[-_.]gguf$", "");
    }

    /** Whether the first segment spells a host the closed table knows. */
    static boolean isHostQualified(String candidate) {
        String first = firstSegment(candidate);
        return first != null && lookup(first) != null;
    }

    /**
     * Whether the first segment is SPELLED like a host, whether or not the table knows it. A dot
     * reserves the segment: {@code example.org/owner/repo} is a misspelled host, never an owner
     * called {@code example.org}. Without the rule a typo in a host silently becomes a repository
     * nobody owns, and its 404 is the first hint of it.
     */
    static boolean namesAHost(String candidate) {
        String first = firstSegment(candidate);
        return first != null && first.indexOf('.') >= 0;
    }

    /**
     * Whether {@code candidate} is shaped like a host-less {@code owner/repo[...]}: two segments or
     * more, spelling neither a URL, nor a filesystem path, nor a host. What each SEGMENT may
     * contain is the record's business, checked once in its constructor.
     */
    static boolean isBareRefShape(String candidate) {
        if (candidate == null || candidate.isBlank()) {
            return false;
        }
        String rest = candidate.strip();
        if (rest.contains("://") || isPathShape(rest) || namesAHost(rest)) {
            return false;
        }
        List<String> parts = segments(rest);
        // owner/repo names a REPOSITORY, and no repository is called model.gguf or tokenizer.json:
        // a two-segment string ending in a file's extension is a relative path. Three segments or
        // more is the file-in-repository form (owner/repo/mmproj-F32.gguf), untouched.
        return parts.size() >= 2 && !(parts.size() == 2 && namesAFile(parts.get(1)));
    }

    /**
     * A file named by its path and by a quant both, refused here or once a listing says it is one.
     */
    static String namedTwice(String path, String quant) {
        return path
                + " already names a file, so ':"
                + quant
                + "' has nothing to choose - drop one of them";
    }

    /** A file someone means to load, never the name of a repository. */
    private static boolean namesAFile(String segment) {
        String lower = segment.toLowerCase(Locale.ROOT);
        return lower.endsWith(".gguf") || lower.endsWith(".safetensors") || lower.endsWith(".json");
    }

    /**
     * Whether the string spells a path on this machine rather than a repository: a leading {@code
     * /}, {@code .} or {@code ~}, any backslash, or a drive letter. The one place that rule lives.
     */
    static boolean isPathShape(String value) {
        return value.startsWith("/")
                || value.startsWith(".")
                || value.startsWith("~")
                || value.indexOf('\\') >= 0
                || (value.length() >= 2
                        && Character.isLetter(value.charAt(0))
                        && value.charAt(1) == ':');
    }

    /** The text before the first {@code /}, or null when the string has no segments to split. */
    private static String firstSegment(String candidate) {
        if (candidate == null || candidate.isBlank()) {
            return null;
        }
        String rest = candidate.strip();
        int slash = rest.indexOf('/');
        return slash > 0 ? rest.substring(0, slash) : null;
    }

    /** Whether this string already names a file here. An unparseable path is simply not one. */
    private static boolean existsAsFile(String candidate) {
        try {
            return Files.exists(Path.of(candidate.strip()));
        } catch (InvalidPathException notAPath) {
            return false;
        }
    }

    /** Parses a ref, per the grammar in the class note. */
    public static ModelRef parse(String ref) {
        require(ref != null && !ref.isBlank(), "empty model ref");
        if (ref.contains("://")) throw new IllegalArgumentException(notAReference(ref));
        String rest = ref.strip();
        String first = firstSegment(rest);
        Host host = first == null ? null : lookup(first);
        if (host != null) {
            rest = rest.substring(first.length() + 1);
        } else {
            require(isBareRefShape(rest), shape(ref)); // host-less: hf.co carries it
            host = Host.HF;
        }
        List<String> parts = segments(rest); // empty segments, a trailing '/' too, drop out
        require(parts.size() >= 2, shape(ref));

        String repository = parts.get(1);
        int revisionAt = repository.indexOf('@');
        int repositoryColon = repository.indexOf(':');
        if (revisionAt >= 0) {
            int revisionEnd = repositoryColon > revisionAt ? repositoryColon : repository.length();
            require(
                    revisionEnd > revisionAt + 1,
                    "empty revision after '@' in '" + ref + "': name a branch, tag or commit");
            require(repositoryColon < 0 || revisionAt < repositoryColon, shape(ref));
            // a revision is one segment: refs/pr/N and refs/convert/... are not it, nor is what
            // follows
            // them a path, so say so instead of treating pr/N as a file
            require(
                    !repository.substring(revisionAt + 1, revisionEnd).equals("refs"),
                    "a revision is a branch, a tag or a commit, not a refs/... path; name the"
                            + " commit");
        }

        // the quant is a colon in the FINAL segment
        String last = parts.get(parts.size() - 1);
        String quant = null;
        int colon = last.lastIndexOf(':');
        if (colon >= 0) {
            quant = last.substring(colon + 1);
            require(
                    !quant.isBlank(),
                    "empty quant after ':' in '" + ref + "': name one, as owner/repo:Q4_K_M");
            parts.set(parts.size() - 1, last.substring(0, colon));
            require(!parts.get(parts.size() - 1).isEmpty(), shape(ref));
        }

        String owner = parts.get(0);
        String repo = parts.get(1);
        String revision = null;
        int at = repo.indexOf('@');
        if (at >= 0) {
            revision = repo.substring(at + 1);
            repo = repo.substring(0, at);
        }
        List<String> path = parts.subList(2, parts.size());
        return new ModelRef(host.name, owner, repo, revision, String.join("/", path), quant);
    }

    private static List<String> segments(String path) {
        List<String> parts = new ArrayList<>();
        for (String segment : path.split("/")) {
            if (!segment.isEmpty()) {
                parts.add(segment);
            }
        }
        return parts;
    }

    /** What a ref looks like - the message every malformed one gets, so it teaches the grammar. */
    private static String shape(String ref) {
        return "not a model ref: '"
                + ref
                + "'. A model ref is owner/repo[:quant], for example"
                + " unsloth/gemma-4-E2B-it-GGUF:Q4_K_M, which hf.co carries. Name a host to reach"
                + " another source: hf.co/owner/repo[:quant] or"
                + " modelscope.cn/owner/repo[:quant].";
    }

    /**
     * What a field may not hold beyond a control character. A hub name (owner, repository, quant,
     * host) is spliced into a URL as it is: nothing a URL would escape or read as syntax, a space
     * included. A revision may hold a %, as {@code refs%2Fpr%2F1} spells a pull request's. A path
     * segment is percent-encoded into the URL, so a space or a # is fine; only what no file system
     * takes in a file name is refused.
     */
    private static final String NAME = " ?#%<>\"{}|^`", REVISION = " ?#<>\"{}|^`", FILE = "<>\"|?*";

    /**
     * Every field becomes a directory or file name under the cache root, so every field must be ONE
     * path component. Without this, a ref could write a downloaded file wherever it liked.
     */
    private static void component(String value, String what, String refused) {
        require(value != null && !value.isBlank(), "empty " + what);
        // a ref's one ':' is its quant's, last: any other is misplaced, not a bad name
        require(
                value.indexOf(':') < 0,
                what
                        + " '"
                        + value
                        + "' holds a ':': a :quant comes once, last: owner/repo[/path]:quant");
        require(
                value.indexOf('/') < 0
                        && value.indexOf('\\') < 0
                        && value.indexOf('\0') < 0
                        && !value.equals(".")
                        && !value.equals(".."),
                what + " must be a single path component, not '" + value + "'");
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            require(
                    c >= ' ' && c != 0x7f && refused.indexOf(c) < 0,
                    what
                            + " holds a character no hub name has: "
                            + (c <= ' ' || c == 0x7f
                                    ? String.format("U+%04X", (int) c)
                                    : "'" + c + "'"));
        }
    }

    /** This ref's host as a protocol row, or null when the host names nothing jinfer ships. */
    Host hostKind() {
        return lookup(host);
    }

    /** The revision this ref means, explicit or the host's own. */
    String revisionOrDefault() {
        Host kind = hostKind();
        require(kind != null, "unknown host: " + host);
        return revision == null ? kind.defaultRevision : revision;
    }

    /** {@code owner/repo} - what an error should say when the file is not the point. */
    public String repoId() {
        return owner + "/" + repo;
    }

    /** The repository directory in the cache; a named revision joins the repo directory. */
    String cacheRepo() {
        return revision == null ? repo : repo + "@" + revision;
    }

    /** The repository's web page, for a message that has to send someone to accept a licence. */
    String repoUrl() {
        Host kind = hostKind();
        require(kind != null, "unknown host: " + host);
        return kind.base() + kind.prefix + "/" + repoId();
    }

    @Override
    public String toString() {
        StringBuilder ref = new StringBuilder(host).append('/').append(repoId());
        if (revision != null) {
            ref.append('@').append(revision);
        }
        if (!path.isEmpty()) {
            ref.append('/').append(path);
        }
        if (quant != null) {
            ref.append(':').append(quant);
        }
        return ref.toString();
    }

    private static void require(boolean condition, String message) {
        if (!condition) {
            throw new IllegalArgumentException(message);
        }
    }
}
