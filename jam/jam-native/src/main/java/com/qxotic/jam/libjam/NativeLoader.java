package com.qxotic.jam.libjam;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.Locale;

/**
 * Loads the bundled native {@code libjam} for the current OS/arch.
 *
 * <p>The fat {@code jam-native} jar carries one native library per platform under {@code
 * /com/qxotic/jam/native/<os>-<arch>/<libname>} (e.g. {@code linux-x86-64/libjam.so}, {@code
 * darwin-aarch64/libjam.dylib}, {@code windows-x86-64/jam.dll}). At first use this class detects
 * the platform, extracts the matching library once to {@code <cache>/jinfer/jam/<sha256>/<libname>}
 * (see {@link #cacheDir}; the digest is the {@code <libname>.sha256} beside it in the jar), and
 * {@link System#load(String) loads} it; later runs reuse that copy.
 *
 * <p>Overrides, in order:
 *
 * <ol>
 *   <li>{@code -Djam.native.library.path=/abs/path/to/libjam.so} (or {@code
 *       JAM_NATIVE_LIBRARY_PATH}) - load that file directly;
 *   <li>a bundled resource for {@code <os>-<arch>} - extract &amp; load (the normal path);
 *   <li>fallback {@code System.loadLibrary("jam")} - for dev runs with the lib on {@code
 *       java.library.path}.
 * </ol>
 */
final class NativeLoader {
    private NativeLoader() {}

    private static boolean loaded;

    /** The library the user named explicitly, or "" to look for the bundled one. */
    static String override() {
        return config("jam.native.library.path", "");
    }

    static synchronized void load() {
        if (loaded) return;

        String override = override();
        if (!override.isEmpty()) {
            System.load(override);
            loaded = true;
            return;
        }

        String os = os(), arch = arch(), lib = System.mapLibraryName("jam"), res = resource();
        InputStream in = NativeLoader.class.getResourceAsStream(res);
        if (in == null) { // dev fallback: rely on java.library.path
            try {
                System.loadLibrary("jam");
                loaded = true;
                return;
            } catch (UnsatisfiedLinkError e) {
                throw new UnsatisfiedLinkError(
                        "jam: no bundled native library at "
                                + res
                                + ", and 'jam' is not on java.library.path (os="
                                + os
                                + " arch="
                                + arch
                                + ")");
            }
        }
        // One copy per library build, named by the .sha256 the build ships beside it: every run
        // shares it, and nothing piles up (Windows cannot delete a loaded DLL at exit). The cache
        // is the user's own (see cacheDir), so an existing copy is trusted as is.
        try (InputStream src = in;
                InputStream sum = NativeLoader.class.getResourceAsStream(res + ".sha256")) {
            if (sum == null) throw new UnsatisfiedLinkError("jam: " + res + ".sha256 missing");
            String sha = new String(sum.readNBytes(64), StandardCharsets.US_ASCII);
            if (!isSha256Hex(sha)) {
                throw new UnsatisfiedLinkError("jam: invalid " + res + ".sha256");
            }
            Path path = cacheDir().resolve(sha).resolve(lib);
            if (!isVerifiedCopy(path, sha)) {
                Files.createDirectories(path.getParent());
                // write aside, then rename: a concurrent run never sees a half-written file
                Path part = Files.createTempFile(path.getParent(), lib, ".part");
                Files.copy(src, part, StandardCopyOption.REPLACE_EXISTING);
                try {
                    Files.move(
                            part,
                            path,
                            StandardCopyOption.ATOMIC_MOVE,
                            StandardCopyOption.REPLACE_EXISTING);
                } catch (IOException e) {
                    // Windows: another run's copy is in place (and loaded); verify it before use
                    Files.deleteIfExists(part);
                    if (!isVerifiedCopy(path, sha)) throw e;
                }
            }
            try {
                System.load(path.toAbsolutePath().toString());
            } catch (UnsatisfiedLinkError e) {
                throw new UnsatisfiedLinkError(
                        e.getMessage() + " (is its directory mounted noexec?)");
            }
            loaded = true;
        } catch (IOException e) {
            throw new UnsatisfiedLinkError("jam: failed to extract " + res + ": " + e);
        }
    }

    private static boolean isSha256Hex(String sha) {
        if (sha.length() != 64) return false;
        for (int i = 0; i < 64; i++) {
            if (!HexFormat.isHexDigit(sha.charAt(i))) return false;
        }
        return true;
    }

    private static boolean isVerifiedCopy(Path path, String expectedSha) {
        if (!Files.exists(path) || Files.isSymbolicLink(path)) return false;
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            try (InputStream fileIn = Files.newInputStream(path)) {
                byte[] buf = new byte[8192];
                for (int n; (n = fileIn.read(buf)) >= 0; ) md.update(buf, 0, n);
            }
            return expectedSha.equalsIgnoreCase(HexFormat.of().formatHex(md.digest()));
        } catch (IOException | NoSuchAlgorithmException e) {
            return false;
        }
    }

    /**
     * Where extracted libraries live: {@code jinfer/jam} in the user's cache directory, found as
     * jinfer finds its own ({@code $XDG_CACHE_HOME} or {@code ~/.cache} on Linux, {@code
     * ~/Library/Caches} on macOS, {@code %LOCALAPPDATA%} on Windows), so it is private to the user;
     * a private temporary directory when there is no writable home cache.
     */
    private static Path cacheDir() throws IOException {
        String os = os(), home = System.getenv("HOME");
        if (home == null || home.isEmpty() || os.equals("windows"))
            home = System.getProperty("user.home"); // a Windows $HOME is a shell's (Git Bash)
        String local = System.getenv("LOCALAPPDATA"), xdg = System.getenv("XDG_CACHE_HOME");
        Path dir =
                switch (os) {
                    case "windows" ->
                            local != null && !local.isEmpty()
                                    ? Path.of(local)
                                    : Path.of(home, "AppData", "Local");
                    case "darwin" -> Path.of(home, "Library", "Caches");
                    default -> // the XDG spec ignores a relative XDG_CACHE_HOME
                            xdg != null && xdg.startsWith("/")
                                    ? Path.of(xdg)
                                    : Path.of(home, ".cache");
                };
        try {
            if (dir.isAbsolute())
                return Files.createDirectories(dir.resolve("jinfer").resolve("jam"));
        } catch (IOException ignored) {
            // fall through to a private temp dir
        }
        Path tmp = Files.createTempDirectory("jinfer-jam-");
        tmp.toFile().deleteOnExit();
        return tmp;
    }

    /** Whether this jar carries a library for the current OS/arch. */
    static boolean bundled() {
        return NativeLoader.class.getResource(resource()) != null;
    }

    private static String resource() {
        // jam.dll / libjam.dylib / libjam.so
        return "/com/qxotic/jam/native/" + os() + "-" + arch() + "/" + System.mapLibraryName("jam");
    }

    /**
     * Resolve {@code -Dprop}, else its env form ({@code jam.x.y} → {@code JAM_X_Y}: upper-case,
     * dots→underscores), else {@code def}. The env form matches the native {@code JAM_*} vars;
     * shared by NativeJAM's binding selector.
     */
    static String config(String prop, String def) {
        String v = System.getProperty(prop);
        if (v == null || v.isEmpty())
            v = System.getenv(prop.toUpperCase(Locale.ROOT).replace('.', '_'));
        return (v == null || v.isEmpty()) ? def : v;
    }

    static String os() {
        String s = System.getProperty("os.name", "").toLowerCase();
        if (s.contains("win")) return "windows";
        if (s.contains("mac") || s.contains("darwin")) return "darwin";
        if (s.contains("linux")) return "linux";
        return s.replaceAll("[^a-z0-9]+", "");
    }

    static String arch() {
        String a = System.getProperty("os.arch", "").toLowerCase();
        switch (a) {
            case "amd64":
            case "x86_64":
            case "x64":
                return "x86-64";
            case "aarch64":
            case "arm64":
                return "aarch64";
            default:
                return a.replaceAll("[^a-z0-9]+", "");
        }
    }
}
