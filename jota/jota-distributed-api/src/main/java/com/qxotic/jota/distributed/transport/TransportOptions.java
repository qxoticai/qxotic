package com.qxotic.jota.distributed.transport;

import java.time.Duration;
import java.util.Objects;

/**
 * @param connectTimeout how long to keep retrying a connection to a peer that is not up yet
 * @param queueDepth messages a channel buffers before the sender blocks
 * @param sharedToken secret every rank must present when connecting (empty = none)
 * @param heartbeatInterval a link idle this long gets a ping (a transport control frame); zero = no
 *     pings and no silence detection (transports that cannot go silent ignore both)
 * @param silenceTimeout a receiver waiting this long without a byte closes the link as failed; must
 *     exceed the interval (default five intervals: pings ride the same CPUs as the compute)
 */
public record TransportOptions(
        Duration connectTimeout,
        int queueDepth,
        String sharedToken,
        Duration heartbeatInterval,
        Duration silenceTimeout) {

    public TransportOptions {
        Objects.requireNonNull(connectTimeout, "connectTimeout");
        Objects.requireNonNull(sharedToken, "sharedToken");
        Objects.requireNonNull(heartbeatInterval, "heartbeatInterval");
        Objects.requireNonNull(silenceTimeout, "silenceTimeout");
        if (queueDepth <= 0) {
            throw new IllegalArgumentException("queueDepth must be > 0");
        }
        if (heartbeatInterval.isNegative()
                || (!heartbeatInterval.isZero()
                        && silenceTimeout.compareTo(heartbeatInterval) <= 0)) {
            throw new IllegalArgumentException(
                    "silenceTimeout "
                            + silenceTimeout
                            + " must exceed heartbeatInterval "
                            + heartbeatInterval);
        }
    }

    public TransportOptions(Duration connectTimeout, int queueDepth, String sharedToken) {
        this(
                connectTimeout,
                queueDepth,
                sharedToken,
                DEFAULT_HEARTBEAT,
                DEFAULT_HEARTBEAT.multipliedBy(5));
    }

    private static final Duration DEFAULT_HEARTBEAT = Duration.ofSeconds(2);

    public static TransportOptions defaults() {
        return new TransportOptions(Duration.ofMinutes(5), 2, "");
    }

    public TransportOptions withConnectTimeout(Duration timeout) {
        return new TransportOptions(
                timeout, queueDepth, sharedToken, heartbeatInterval, silenceTimeout);
    }

    public TransportOptions withSharedToken(String token) {
        return new TransportOptions(
                connectTimeout, queueDepth, token, heartbeatInterval, silenceTimeout);
    }

    /** {@code interval} zero disables both pings and silence detection. */
    public TransportOptions withHeartbeat(Duration interval, Duration silence) {
        return new TransportOptions(connectTimeout, queueDepth, sharedToken, interval, silence);
    }
}
