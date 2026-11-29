package com.qxotic.jinfer.fetch;

import java.io.IOException;
import java.net.URI;
import java.nio.file.NoSuchFileException;
import java.util.Locale;
import java.util.Map;
import java.util.ServiceLoader;
import java.util.concurrent.ScheduledThreadPoolExecutor;

/** The process-wide choices behind {@link Transport}, made once, when this class first loads. */
final class Transports {
    static final Transport SYSTEM = choose();
    static final Transport OFFLINE =
            (uri, headers, timeout) -> {
                throw new NoSuchFileException("offline: no request to " + uri);
            };
    static final ScheduledThreadPoolExecutor DEADLINES = deadlines();

    private static Transport choose() {
        for (Transport provided : ServiceLoader.load(Transport.class)) {
            return provided;
        }
        if (CurlTransport.available()) {
            return new CurlTransport();
        }
        return (uri, headers, timeout) -> {
            throw new IOException(
                    "no HTTP transport: this build leaves out the JDK client and curl is not on"
                            + " the PATH; install curl to fetch "
                            + uri);
        };
    }

    private static ScheduledThreadPoolExecutor deadlines() {
        ScheduledThreadPoolExecutor executor =
                new ScheduledThreadPoolExecutor(
                        1,
                        task -> {
                            Thread thread = new Thread(task, "fetch-deadline");
                            thread.setDaemon(true);
                            return thread;
                        });
        executor.setRemoveOnCancelPolicy(true);
        return executor;
    }

    /**
     * An http(s) URI with a host, or an IOException: anything else is a fetch failure, not a crash.
     */
    static void requireHttp(URI uri) throws IOException {
        String scheme = uri.getScheme() == null ? "" : uri.getScheme().toLowerCase(Locale.ROOT);
        if (!scheme.equals("http") && !scheme.equals("https") || uri.getHost() == null)
            throw new IOException("not an http(s) URL: " + uri);
    }

    /** Request headers checked: a line break, NUL, or CTL is a smuggled request line. */
    static void requireClean(Map<String, String> headers) throws IOException {
        for (Map.Entry<String, String> header : headers.entrySet()) {
            String name = header.getKey();
            String value = header.getValue();
            if (!isValidHeaderName(name)) {
                throw new IOException("invalid header name: '" + sanitizeName(name) + "'");
            }
            if (value == null || hasInvalidHeaderValueChar(value)) {
                // Never echo header values (Authorization, Cookie, etc.) into error messages.
                throw new IOException("invalid header value for '" + name + "'");
            }
        }
    }

    static boolean sameOrigin(URI a, URI b) {
        if (a == null || b == null) return false;
        String schemeA = a.getScheme();
        String schemeB = b.getScheme();
        String hostA = a.getHost();
        String hostB = b.getHost();
        if (schemeA == null || schemeB == null || hostA == null || hostB == null) return false;
        return schemeA.equalsIgnoreCase(schemeB)
                && hostA.equalsIgnoreCase(hostB)
                && effectivePort(a, schemeA) == effectivePort(b, schemeB);
    }

    static boolean isSensitiveHeader(String name) {
        return name.equalsIgnoreCase("Authorization")
                || name.equalsIgnoreCase("Cookie")
                || name.equalsIgnoreCase("Proxy-Authorization");
    }

    private static int effectivePort(URI uri, String scheme) {
        int port = uri.getPort();
        if (port > 0) return port;
        if (scheme.equalsIgnoreCase("http")) return 80;
        if (scheme.equalsIgnoreCase("https")) return 443;
        return -1;
    }

    private static boolean isValidHeaderName(String name) {
        if (name == null || name.isBlank()) return false;
        for (int i = 0; i < name.length(); i++) {
            char ch = name.charAt(i);
            if (ch <= 0x20 || ch >= 0x7F || ch == ':') return false;
        }
        return true;
    }

    private static boolean hasInvalidHeaderValueChar(String value) {
        for (int i = 0; i < value.length(); i++) {
            char ch = value.charAt(i);
            if (ch == '\r' || ch == '\n' || ch == '\0' || ch == 0x7F || (ch < 0x20 && ch != '\t')) {
                return true;
            }
        }
        return false;
    }

    private static String sanitizeName(String name) {
        if (name == null) return "null";
        StringBuilder sb = new StringBuilder(name.length());
        for (int i = 0; i < name.length(); i++) {
            char ch = name.charAt(i);
            sb.append(ch < 0x20 || ch >= 0x7F ? '?' : ch);
        }
        return sb.toString();
    }

    private Transports() {}
}
