package com.qxotic.jinfer.fetch;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.Proxy;
import java.net.ProxySelector;
import java.net.SocketAddress;
import java.net.URI;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.function.UnaryOperator;
import java.util.stream.Collectors;

/**
 * {@code HTTP_PROXY} / {@code HTTPS_PROXY} / {@code NO_PROXY}, which Java does not read on its own.
 *
 * <p>A {@link java.net.http.HttpClient} built without a selector uses NO proxy at all, and even
 * {@link ProxySelector#getDefault()} only honors the {@code -Dhttps.proxyHost} system properties.
 * Every other model downloader (curl, the Hugging Face clients, ollama) follows the environment
 * variables, so a corporate laptop or a machine behind a regional mirror expects them to work here
 * too. Without this the failure is a connect timeout with nothing to suggest.
 *
 * <p>The variables are read as curl reads them, so a JVM build and a native image (whose transport
 * is curl) take the same route: lowercase first, then uppercase, and {@code http_proxy} only in
 * lowercase - curl ignores {@code HTTP_PROXY} as its httpoxy defence (CVE-2016-5385).
 *
 * <p>The environment wins when it is set; otherwise the JVM's own default selector applies, so
 * {@code -Dhttps.proxyHost} keeps working for callers who configure Java that way.
 */
final class Proxies {

    private Proxies() {}

    static ProxySelector selector() {
        return selector(System::getenv);
    }

    static ProxySelector selector(UnaryOperator<String> getenv) { // the seam for tests
        String https = env(getenv, "https_proxy", "HTTPS_PROXY");
        String http = env(getenv, "http_proxy", null);
        if (https == null && http == null) {
            return ProxySelector.getDefault();
        }
        return new EnvProxySelector(http, https, env(getenv, "no_proxy", "NO_PROXY"));
    }

    private static String env(UnaryOperator<String> getenv, String lower, String upper) {
        String value = getenv.apply(lower);
        if ((value == null || value.isBlank()) && upper != null) {
            value = getenv.apply(upper);
        }
        return value == null || value.isBlank() ? null : value.strip();
    }

    static final class EnvProxySelector extends ProxySelector { // package-private for tests

        private final Proxy http;
        private final Proxy https;
        private final List<String> noProxy;

        EnvProxySelector(String httpUrl, String httpsUrl, String noProxy) {
            this.http = parse(httpUrl);
            this.https = parse(httpsUrl);
            this.noProxy =
                    noProxy == null
                            ? List.of()
                            : Arrays.stream(noProxy.split(","))
                                    .map(s -> s.strip().toLowerCase(Locale.ROOT))
                                    // ".example.com" is the most common spelling; it means the
                                    // same as "example.com" (curl, requests, wget agree)
                                    .map(s -> s.startsWith(".") ? s.substring(1) : s)
                                    .filter(s -> !s.isEmpty())
                                    .collect(Collectors.toUnmodifiableList());
        }

        private static Proxy parse(String url) {
            if (url == null) {
                return null;
            }
            try {
                URI uri = URI.create(url.contains("://") ? url : "http://" + url);
                String scheme = uri.getScheme();
                if (scheme == null
                        || (!scheme.equalsIgnoreCase("http")
                                && !scheme.equalsIgnoreCase("https"))) {
                    return null;
                }
                String host = uri.getHost();
                if (host == null || host.isEmpty()) {
                    return null;
                }
                int port = uri.getPort();
                if (port <= 0) {
                    port = scheme.equalsIgnoreCase("https") ? 443 : 80;
                }
                return new Proxy(Proxy.Type.HTTP, InetSocketAddress.createUnresolved(host, port));
            } catch (RuntimeException malformed) {
                return null; // a broken proxy variable must not make direct access impossible
            }
        }

        @Override
        public List<Proxy> select(URI uri) {
            String host = uri.getHost() == null ? "" : uri.getHost().toLowerCase(Locale.ROOT);
            for (String exempt : noProxy) {
                // curl's rule: a bare name matches the host and any subdomain of it
                if (exempt.equals("*") || host.equals(exempt) || host.endsWith("." + exempt)) {
                    return List.of(Proxy.NO_PROXY);
                }
            }
            Proxy chosen = "https".equalsIgnoreCase(uri.getScheme()) ? https : http;
            return List.of(chosen == null ? Proxy.NO_PROXY : chosen);
        }

        @Override
        public void connectFailed(URI uri, SocketAddress address, IOException failure) {
            // nothing to fail over to: the caller sees the IOException with the address in it
        }
    }
}
