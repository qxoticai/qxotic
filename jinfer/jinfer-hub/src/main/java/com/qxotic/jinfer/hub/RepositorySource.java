package com.qxotic.jinfer.hub;

import com.qxotic.format.json.Json;
import java.io.IOException;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The protocol of one repository host: listing, fetch URLs, credentials. Both shipped hosts serve a
 * repository the same way - {@code <base><prefix>/owner/repo/resolve/<revision>/<file>},
 * redirecting to a signed CDN URL - so only the listing API and the {@link ModelRef.Host} row
 * differ. Package-visible: the public door is a named subclass ({@link HuggingFaceSource}, {@link
 * ModelScopeSource}), because the name is what the store's fallback log should say.
 */
class RepositorySource implements ModelSource {

    private final ModelRef.Host host;
    private final String base;

    RepositorySource(ModelRef.Host host, URI endpoint) {
        this.host = host;
        if (endpoint == null) {
            this.base = host.base(); // the env mirror variable, read at construction
        } else {
            String trimmed = endpoint.toASCIIString().strip();
            this.base =
                    trimmed.endsWith("/") ? trimmed.substring(0, trimmed.length() - 1) : trimmed;
        }
    }

    @Override
    public boolean supports(ModelRef ref) {
        return ref.host().equals(host.name);
    }

    record Listing(List<RemoteFile> files, List<String> folders) {}

    @Override
    public List<RemoteFile> list(ModelRef ref, String dir) throws IOException {
        return listWithFolders(ref, dir).files();
    }

    Listing listWithFolders(ModelRef ref, String dir) throws IOException {
        return switch (host) {
            case HF -> listHuggingFace(ref, dir);
            case MODELSCOPE -> listModelScope(ref, dir);
        };
    }

    @Override
    public void fetch(ModelRef ref, RemoteFile file, Path into) throws IOException {
        Fetch.download(
                fileUrl(ref, ref.revisionOrDefault(), file.path()),
                into,
                ModelStore.nameOf(file.path()),
                file.sizeBytes(),
                file.sha256(),
                headers());
    }

    /** {@code <base><prefix>/owner/repo/resolve/<revision>/<file>} - a 302 to a signed CDN URL. */
    String fileUrl(ModelRef ref, String revision, String file) {
        return base
                + host.prefix
                + "/"
                + ref.repoId()
                + "/resolve/"
                + revision
                + "/"
                + encoded(file);
    }

    /**
     * A file path as a URL path: every byte but a letter, a digit, {@code -._~} and the slashes
     * percent-encoded, so a space or a # in a file name is never read as syntax.
     */
    static String encoded(String path) {
        StringBuilder out = new StringBuilder();
        for (byte b : path.getBytes(StandardCharsets.UTF_8)) {
            int c = b & 0xff;
            if (c < 0x80 && (Character.isLetterOrDigit(c) || "-._~/".indexOf(c) >= 0))
                out.append((char) c);
            else
                out.append('%')
                        .append(Character.toUpperCase(Character.forDigit(c >> 4, 16)))
                        .append(Character.toUpperCase(Character.forDigit(c & 15, 16)));
        }
        return out.toString();
    }

    /**
     * The commit this ref's revision names, or null when the repository's refs do not name it. The
     * hub layout keys snapshots by commit, so joining it starts here; a ref already pinned to a
     * commit needs no request. Hugging Face only - ModelScope has no shared cache layout to join. A
     * failed request fails the load, as the listing after it would: a rate limit waited out here is
     * not waited out again there.
     */
    String commitFor(ModelRef ref) throws IOException {
        if (host != ModelRef.Host.HF) {
            return null;
        }
        if (Hub.isCommit(ref.revisionOrDefault())) {
            return ref.revisionOrDefault();
        }
        Map<String, Object> body =
                Json.parseMap(get(ref, base + "/api/models/" + ref.repoId() + "/refs"));
        for (String kind : new String[] {"branches", "tags"}) {
            for (Object entry : Json.queryList(body, kind).orElse(List.of())) {
                if (entry instanceof Map<?, ?> map
                        && ref.revisionOrDefault().equals(map.get("name"))
                        && map.get("targetCommit") instanceof String commit
                        && Hub.isCommit(commit)) {
                    return commit;
                }
            }
        }
        return null;
    }

    /**
     * {@code /api/models/owner/repo/tree/<rev>/<path>}: a JSON array, sha256 under {@code lfs.oid}.
     */
    private Listing listHuggingFace(ModelRef ref, String path) throws IOException {
        String url =
                base
                        + "/api/models/"
                        + ref.repoId()
                        + "/tree/"
                        + ref.revisionOrDefault()
                        + (path.isEmpty() ? "" : "/" + encoded(path));
        List<RemoteFile> files = new ArrayList<>();
        List<String> folders = new ArrayList<>();
        for (Object entry : Json.parseList(get(ref, url))) {
            if (!(entry instanceof Map<?, ?> map)) {
                continue;
            }
            Object type = map.get("type");
            if ("directory".equals(type)) {
                String folder = ModelStore.nameOf(str(map.get("path")));
                if (!folder.isBlank()) folders.add(folder);
                continue;
            }
            if (!"file".equals(type)) {
                continue;
            }
            // a plain file's "oid" is a git blob sha1, not content: only LFS entries carry a
            // sha256, and every GGUF worth downloading is one
            String sha256 =
                    map.get("lfs") instanceof Map<?, ?> lfs && lfs.get("oid") instanceof String oid
                            ? oid
                            : null;
            files.add(new RemoteFile(str(map.get("path")), num(map.get("size")), sha256));
        }
        return new Listing(files, folders);
    }

    /** {@code /api/v1/models/owner/repo/repo/files}: {@code Data.Files}, sha256 on every entry. */
    private Listing listModelScope(ModelRef ref, String path) throws IOException {
        String url =
                base
                        + "/api/v1/models/"
                        + ref.repoId()
                        + "/repo/files?Revision="
                        + ref.revisionOrDefault()
                        + "&Root="
                        + encoded(path);
        Map<String, Object> body = Json.parseMap(get(ref, url));
        List<Object> entries =
                Json.queryList(body, "Data", "Files")
                        .orElseThrow(
                                () ->
                                        new IOException(
                                                "unexpected listing for "
                                                        + ref.repoId()
                                                        + " from "
                                                        + url
                                                        + " - API changed?"));
        List<RemoteFile> files = new ArrayList<>();
        List<String> folders = new ArrayList<>();
        for (Object entry : entries) {
            if (!(entry instanceof Map<?, ?> map)) {
                continue;
            }
            Object type = map.get("Type");
            if ("tree".equals(type)) {
                String folder = ModelStore.nameOf(str(map.get("Path")));
                if (!folder.isBlank()) folders.add(folder);
            } else if ("blob".equals(type)) {
                files.add(
                        new RemoteFile(
                                str(map.get("Path")),
                                num(map.get("Size")),
                                map.get("Sha256") instanceof String s && !s.isBlank() ? s : null));
            }
        }
        return new Listing(files, folders);
    }

    /**
     * What a 401/403 means to a user, for a listing or a download alike. Hugging Face answers 401
     * for a repository that does not exist too, so the message hedges on existence first.
     */
    static String denied(ModelRef ref) {
        ModelRef.Host host = ref.hostKind();
        String token = host == null ? "the host's token variable" : host.tokenEnv;
        return ref.repoId()
                + " does not exist, or is gated or private: check the name, or accept its licence"
                + " at "
                + ref.repoUrl()
                + " and set "
                + token
                + (host == ModelRef.Host.HF ? " (or log in once with: hf auth login)" : "");
    }

    /**
     * A listing GET, translating the failures a user can actually fix: a gated repository, and one
     * that is not there. Both surface as {@link IllegalArgumentException} caused by the status, so
     * the store can tell "this source answered no" from "this source is down".
     */
    private String get(ModelRef ref, String url) throws IOException {
        try {
            return Fetch.getString(url, headers());
        } catch (Fetch.HttpStatusException e) {
            // ModelScope answers a burst of requests 403 too, its body coded 10013201001: a source
            // that is busy, not a repository that is missing
            if (e.status == 403 && e.getMessage().contains("10013201001")) {
                throw new IOException(
                        host.name
                                + " is limiting requests from this machine: try again in a minute",
                        e);
            }
            if (e.status == 401 || e.status == 403) {
                throw new ModelNotFoundException(ref.toString(), denied(ref), e);
            }
            if (e.status == 404) {
                throw new ModelNotFoundException(
                        ref.toString(),
                        "no repository "
                                + ref.repoId()
                                + " at revision "
                                + ref.revisionOrDefault()
                                + " on "
                                + host.name
                                + " ("
                                + ref.repoUrl()
                                + ")",
                        e);
            }
            throw e;
        }
    }

    /**
     * Credentials for this source's endpoint: never sent over plaintext HTTP, and the ambient
     * {@code hf auth login} token file is sent only to the official Hugging Face origin.
     */
    Map<String, String> headers() {
        return headers(host, base);
    }

    static Map<String, String> headers(ModelRef.Host host, String base) {
        Map<String, String> headers = new LinkedHashMap<>();
        headers.put("User-Agent", "jinfer-hub");
        URI uri = URI.create(base);
        if (!"https".equalsIgnoreCase(uri.getScheme())) return headers;
        String token = System.getenv(host.tokenEnv);
        if ((token == null || token.isBlank())
                && host == ModelRef.Host.HF
                && Fetch.sameOrigin(uri, URI.create(host.defaultBase))) {
            token = huggingFaceTokenFile();
        }
        if (token != null && !token.isBlank()) {
            headers.put("Authorization", "Bearer " + token.strip());
        }
        return headers;
    }

    /** {@code $HF_TOKEN_PATH} &gt; {@code $HF_HOME/token} &gt; the default, as every HF client. */
    private static String huggingFaceTokenFile() {
        String explicit = System.getenv("HF_TOKEN_PATH");
        String home = System.getenv("HF_HOME");
        Path token;
        if (explicit != null && !explicit.isBlank()) {
            token = Path.of(explicit);
        } else if (home != null && !home.isBlank()) {
            token = Path.of(home, "token");
        } else {
            token = Path.of(ModelStore.home(), ".cache", "huggingface", "token");
        }
        try {
            return Files.isRegularFile(token)
                    ? Files.readString(token, StandardCharsets.UTF_8)
                    : null;
        } catch (IOException e) {
            return null; // an unreadable token file is not a reason to fail a public download
        }
    }

    private static String str(Object value) {
        return value instanceof String s ? s : "";
    }

    private static long num(Object value) {
        return value instanceof Number n ? n.longValue() : -1;
    }

    @Override
    public String toString() {
        return host.name + " via " + base;
    }
}
