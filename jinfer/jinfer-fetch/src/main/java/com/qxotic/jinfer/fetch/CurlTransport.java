package com.qxotic.jinfer.fetch;

import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.TimeUnit;

/**
 * {@code curl -sS -D - URL}: the headers arrive on stdout ahead of the body, so one stream carries
 * the whole response. Redirects are not followed ({@code -L} is not given). A transfer curl gives
 * up on is reported when the body reaches its end, so a truncated download cannot pass for a
 * complete one.
 *
 * <p>Hardening: no shell, every argument its own argv entry; {@code -q} so a user's curlrc cannot
 * redirect the transfer; the URL must be http or https, so it can never read as an option; request
 * headers travel in a config block on stdin, never in argv, so a token is not on the process list;
 * the timeout is a stall detector ({@code --speed-time}), the one curl has that spans headers.
 */
final class CurlTransport implements Transport {

    static final int MAX_HEADER_LINE_BYTES = 16 * 1024;
    static final int MAX_HEADERS = 256;
    static final int MAX_HEADER_BYTES = 256 * 1024;
    static final int MAX_INFO_RESPONSES = 8;
    static final int MAX_STDERR_BYTES = 64 * 1024;

    static boolean available() {
        Process probe = null;
        try {
            probe = new ProcessBuilder("curl", "--version").redirectErrorStream(true).start();
            final InputStream out = probe.getInputStream();
            Thread drainer =
                    new Thread(
                            () -> {
                                try {
                                    byte[] sink = new byte[4096];
                                    while (out.read(sink) >= 0) {
                                        // discard probe output so pipe never fills
                                    }
                                } catch (IOException ignored) {
                                }
                            },
                            "curl-probe-drain");
            drainer.setDaemon(true);
            drainer.start();
            if (!probe.waitFor(5, TimeUnit.SECONDS)) {
                terminate(probe);
                return false;
            }
            return probe.exitValue() == 0;
        } catch (IOException e) {
            return false;
        } catch (InterruptedException e) {
            if (probe != null) terminate(probe);
            Thread.currentThread().interrupt();
            return false;
        }
    }

    @Override
    public Response get(URI url, Map<String, String> headers, Duration timeout) throws IOException {
        Transports.requireHttp(url); // http(s) only: the URL can never read as an option
        Transports.requireClean(headers); // the config block takes a line break as a second line
        long stall = Math.max(1, (timeout.toMillis() + 999) / 1000);
        long connectTimeout = Math.min(30L, stall);
        List<String> command =
                new ArrayList<>(
                        List.of(
                                "curl",
                                "-q",
                                "-sS",
                                "--connect-timeout",
                                Long.toString(connectTimeout),
                                "--speed-time",
                                Long.toString(stall),
                                "--speed-limit",
                                "1",
                                "-K",
                                "-",
                                "-D",
                                "-",
                                // behind a proxy, -D would also print the tunnel's own 200 block
                                "--suppress-connect-headers",
                                "--",
                                url.toString()));
        Process process = new ProcessBuilder(command).start();
        boolean handedOff = false;
        try {
            StringBuilder config = new StringBuilder();
            headers.forEach(
                    (name, value) ->
                            config.append("header = \"")
                                    .append(
                                            (name + ": " + value)
                                                    .replace("\\", "\\\\")
                                                    .replace("\"", "\\\""))
                                    .append("\"\n"));
            try (var stdin = process.getOutputStream()) {
                stdin.write(config.toString().getBytes(StandardCharsets.UTF_8));
            }
            InputStream out = new BufferedInputStream(process.getInputStream(), 1 << 16);

            int status;
            int infoResponses = 0;
            Map<String, List<String>> received = new HashMap<>();
            do { // a 1xx block, should one come, precedes the real one
                String statusLine = line(out);
                if (statusLine == null) throw failure(process, url);
                String[] parts = statusLine.split(" ", 3);
                try {
                    status = Integer.parseInt(parts[1]);
                } catch (RuntimeException e) {
                    throw new IOException(
                            "curl: unexpected status line '" + statusLine + "' from " + url);
                }
                received.clear();
                int headerCount = 0;
                int headerBytes = 0;
                for (String header = line(out);
                        header != null && !header.isEmpty();
                        header = line(out)) {
                    if (++headerCount > MAX_HEADERS) {
                        throw new IOException("curl: too many response headers from " + url);
                    }
                    headerBytes += header.length();
                    if (headerBytes > MAX_HEADER_BYTES) {
                        throw new IOException("curl: response headers exceed limit from " + url);
                    }
                    int colon = header.indexOf(':');
                    if (colon > 0)
                        received.computeIfAbsent(
                                        header.substring(0, colon).strip().toLowerCase(Locale.ROOT),
                                        name -> new ArrayList<>())
                                .add(header.substring(colon + 1).strip());
                }
                if (status / 100 == 1 && ++infoResponses > MAX_INFO_RESPONSES) {
                    throw new IOException("curl: too many 1xx informational responses from " + url);
                }
            } while (status / 100 == 1);

            int finalStatus = status;
            InputStream body =
                    new FilterInputStream(out) {
                        private boolean ended;

                        @Override
                        public int read() throws IOException {
                            int b = super.read();
                            if (b < 0) ended();
                            return b;
                        }

                        @Override
                        public int read(byte[] b, int off, int len) throws IOException {
                            int n = super.read(b, off, len);
                            if (n < 0) ended();
                            return n;
                        }

                        private void ended() throws IOException {
                            if (ended) return;
                            ended = true;
                            try {
                                if (!process.waitFor(30, TimeUnit.SECONDS)) {
                                    terminate(process);
                                    throw new IOException("curl did not exit after " + url);
                                }
                            } catch (InterruptedException e) {
                                terminate(process);
                                Thread.currentThread().interrupt();
                                throw new IOException("interrupted while fetching " + url, e);
                            }
                            if (process.exitValue() != 0) throw failure(process, url);
                        }

                        @Override
                        public void close() throws IOException {
                            // terminate first: a reader blocked in the buffered stream holds its
                            // lock, and only curl's exit (pipe EOF) releases it; closing first
                            // would wait for that
                            terminate(process);
                            super.close();
                        }
                    };
            Response response =
                    new Response() {
                        @Override
                        public int status() {
                            return finalStatus;
                        }

                        @Override
                        public List<String> headers(String name) {
                            return received.getOrDefault(name.toLowerCase(Locale.ROOT), List.of());
                        }

                        @Override
                        public InputStream body() {
                            return body;
                        }

                        @Override
                        public void close() throws IOException {
                            body.close();
                        }
                    };
            handedOff = true;
            return response;
        } finally {
            if (!handedOff) terminate(process);
        }
    }

    /** curl's own words from stderr, or its exit code when it had none. */
    private static IOException failure(Process process, URI url) throws IOException {
        try {
            if (!process.waitFor(2, TimeUnit.SECONDS)) {
                terminate(process);
            }
        } catch (InterruptedException e) {
            terminate(process);
            Thread.currentThread().interrupt();
        }
        String error =
                new String(
                                drainLimited(process.getErrorStream(), MAX_STDERR_BYTES),
                                StandardCharsets.UTF_8)
                        .strip();
        return new IOException(
                error.isEmpty()
                        ? "curl exited with "
                                + (process.isAlive() ? "no response" : process.exitValue())
                                + " for "
                                + url
                        : error);
    }

    private static void terminate(Process process) {
        process.destroy();
        boolean interrupted = Thread.interrupted();
        try {
            if (!process.waitFor(2, TimeUnit.SECONDS)) {
                process.destroyForcibly();
                process.waitFor(2, TimeUnit.SECONDS);
            }
        } catch (InterruptedException e) {
            interrupted = true;
            process.destroyForcibly();
        } finally {
            if (interrupted) Thread.currentThread().interrupt();
        }
    }

    private static byte[] drainLimited(InputStream in, int maxBytes) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream(Math.min(4096, maxBytes));
        byte[] buf = new byte[4096];
        int remaining = maxBytes;
        int n;
        while (remaining > 0 && (n = in.read(buf, 0, Math.min(buf.length, remaining))) >= 0) {
            out.write(buf, 0, n);
            remaining -= n;
        }
        return out.toByteArray();
    }

    /** One header line, CRLF stripped; null at end of stream. */
    private static String line(InputStream in) throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream(80);
        int b;
        while ((b = in.read()) >= 0 && b != '\n') {
            if (bytes.size() >= MAX_HEADER_LINE_BYTES) {
                throw new IOException(
                        "curl: response header line exceeds " + MAX_HEADER_LINE_BYTES + " bytes");
            }
            bytes.write(b);
        }
        if (b < 0 && bytes.size() == 0) return null;
        String line = bytes.toString(StandardCharsets.ISO_8859_1);
        return line.endsWith("\r") ? line.substring(0, line.length() - 1) : line;
    }
}
