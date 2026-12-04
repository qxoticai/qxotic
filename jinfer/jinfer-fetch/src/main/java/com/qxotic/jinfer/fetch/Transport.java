package com.qxotic.jinfer.fetch;

import java.io.Closeable;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * One HTTP GET. Everything a hub download needs is here: the status, the headers (Range in,
 * Content-Range and Location out) and the body as a stream. Redirects are not followed by {@link
 * #get}; {@link #follow} does, dropping credentials when the host changes.
 *
 * <p>{@link #system()} is the transport a program should use: the JDK client when it is on the
 * class path, otherwise {@code curl} on the PATH. A native image excludes the JDK client with
 * {@code -H:ServiceLoaderFeatureExcludeServiceProviders=com.qxotic.jinfer.fetch.JdkTransport} and
 * carries no TLS stack of its own; the system's does the work.
 */
public interface Transport {
    /** A response: the body is read by the caller and closed with the response. */
    interface Response extends Closeable {
        int status();

        /** Every value of a header, by case-insensitive name, in order; empty when absent. */
        List<String> headers(String name);

        /** The first value of a header, by case-insensitive name; null when absent. */
        default String header(String name) {
            List<String> values = headers(name);
            return values.isEmpty() ? null : values.get(0);
        }

        InputStream body();
    }

    /**
     * One GET; a 3xx comes back as a 3xx. {@code timeout} bounds the wait for the status and
     * headers; the body is the caller's to bound, see {@link #deadline}.
     */
    Response get(URI uri, Map<String, String> headers, Duration timeout) throws IOException;

    /**
     * A GET that follows up to five redirects. The Authorization header does not follow a redirect
     * to another origin (host, scheme or port): the CDN URL is signed, and some CDNs refuse a
     * credential alongside it.
     */
    default Response follow(URI uri, Map<String, String> headers, Duration timeout)
            throws IOException {
        URI current = uri;
        Map<String, String> currentHeaders = headers;
        for (int redirect = 0; ; redirect++) {
            Response response = get(current, currentHeaders, timeout);
            int status = response.status();
            if (status != 301 && status != 302 && status != 303 && status != 307 && status != 308) {
                return response;
            }
            String location = response.header("location");
            response.close();
            if (location == null || redirect == 5) {
                throw new IOException("redirect loop or missing Location for " + uri);
            }
            URI next;
            try {
                next = current.resolve(location);
            } catch (IllegalArgumentException e) {
                throw new IOException("bad Location '" + location + "' from " + current, e);
            }
            // another origin, a plain-http hop or another port included, never sees credentials
            if (!Transports.sameOrigin(current, next)) {
                Map<String, String> stripped = new LinkedHashMap<>();
                currentHeaders.forEach(
                        (k, v) -> {
                            if (!Transports.isSensitiveHeader(k)) stripped.put(k, v);
                        });
                currentHeaders = stripped;
            }
            current = next;
        }
    }

    /**
     * The response, closed by force after {@code timeout} if the caller is still reading it: a
     * stalled body then fails its read, saying so, instead of hanging the thread. Closing it
     * earlier cancels.
     */
    static Response deadline(Response response, Duration timeout) {
        AtomicBoolean expired = new AtomicBoolean();
        ScheduledFuture<?> close =
                Transports.DEADLINES.schedule(
                        () -> {
                            expired.set(true);
                            // on a thread of its own: a close that waits for the transfer to
                            // unwind must not hold up the other deadlines
                            Thread closer =
                                    new Thread(
                                            () -> {
                                                try {
                                                    response.close();
                                                } catch (IOException ignored) {
                                                    // the read already failed or completed
                                                }
                                            },
                                            "fetch-deadline-close");
                            closer.setDaemon(true);
                            closer.start();
                        },
                        timeout.toNanos(),
                        TimeUnit.NANOSECONDS);
        return new Response() {
            @Override
            public int status() {
                return response.status();
            }

            @Override
            public List<String> headers(String name) {
                return response.headers(name);
            }

            @Override
            public InputStream body() {
                // a read the deadline cut fails as the bare "closed" of the stream underneath
                return new FilterInputStream(response.body()) {
                    @Override
                    public int read() throws IOException {
                        try {
                            return in.read();
                        } catch (IOException e) {
                            throw named(e);
                        }
                    }

                    @Override
                    public int read(byte[] b, int off, int len) throws IOException {
                        try {
                            return in.read(b, off, len);
                        } catch (IOException e) {
                            throw named(e);
                        }
                    }

                    private IOException named(IOException e) {
                        if (!expired.get()) return e;
                        return new IOException(
                                "the transfer did not finish within "
                                        + timeout.toSeconds()
                                        + " s: stalled or too slow",
                                e);
                    }
                };
            }

            @Override
            public void close() throws IOException {
                close.cancel(false);
                response.close();
            }
        };
    }

    /** The JDK client when its provider is on the class path, otherwise curl on the PATH. */
    static Transport system() {
        return Transports.SYSTEM;
    }

    /**
     * Offline: every request fails, as a {@link java.nio.file.NoSuchFileException} naming the URL,
     * before anything is connected. A cache that holds this transport cannot fetch, and a miss
     * reads as the missing file it is. The mode is decided once, where a program reads its knob,
     * and handed down; nothing below has a flag to check or forget.
     */
    static Transport offline() {
        return Transports.OFFLINE;
    }
}
