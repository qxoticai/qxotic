package com.qxotic.jinfer.codecs;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;
import java.time.Duration;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class FfmpegVideoCodecTest {

    @Test
    void seekTimeNeverRoundsPastTheRequestedFrame() {
        assertEquals("1.166", FfmpegVideoCodec.seekTime(Duration.ofNanos(1_166_666_667)));
        assertEquals("0.018", FfmpegVideoCodec.seekTime(Duration.ofNanos(18_750_000)));
    }

    @Test
    void framesAtCommandValidatesTimestampsAndPinsFileInputs(@TempDir Path dir) {
        Path video = dir.resolve("-clip.mkv");
        assertThrows(IllegalArgumentException.class, () -> FfmpegVideoCodec.framesAtCommand(video));
        assertThrows(
                IllegalArgumentException.class,
                () -> FfmpegVideoCodec.framesAtCommand(video, (Duration[]) null));
        assertThrows(
                IllegalArgumentException.class,
                () -> FfmpegVideoCodec.framesAtCommand(video, Duration.ofMillis(-1)));
        assertThrows(
                IllegalArgumentException.class,
                () -> FfmpegVideoCodec.framesAtCommand(video, Duration.ZERO, null));
        Duration[] tooMany = new Duration[FfmpegVideoCodec.MAX_FRAMES + 1];
        Arrays.fill(tooMany, Duration.ZERO);
        assertThrows(
                IllegalArgumentException.class,
                () -> FfmpegVideoCodec.framesAtCommand(video, tooMany));

        List<String> cmd =
                FfmpegVideoCodec.framesAtCommand(video, Duration.ZERO, Duration.ofSeconds(1));
        long whitelists = cmd.stream().filter("-protocol_whitelist"::equals).count();
        assertEquals(2, whitelists, cmd.toString());
        assertTrue(cmd.contains(Ffmpeg.fileInput(video)), cmd.toString());
    }

    @Test
    void oneProbeAnswersBothPropertiesUntilTheFileChanges(@TempDir Path dir) throws Exception {
        Assumptions.assumeTrue(onPath("ffmpeg") && onPath("ffprobe"), "needs ffmpeg and ffprobe");
        Path video = dir.resolve("clip.mkv");
        FfmpegVideoCodec codec = new FfmpegVideoCodec();
        clip(video, 2, 10);
        assertEquals(Duration.ofSeconds(2), codec.totalDuration(video));
        assertEquals(Duration.ofMillis(100), codec.framePeriod(video));
        clip(video, 3, 5); // the same path rewritten: probed afresh
        assertEquals(Duration.ofSeconds(3), codec.totalDuration(video));
        assertEquals(Duration.ofMillis(200), codec.framePeriod(video));
    }

    /**
     * A sound track longer than the picture: the last frame is the video stream's, not the file's.
     */
    @Test
    void anAudioTrackOutlastingTheVideoDoesNotMoveTheLastFrame(@TempDir Path dir) throws Exception {
        Assumptions.assumeTrue(onPath("ffmpeg") && onPath("ffprobe"), "needs ffmpeg and ffprobe");
        Path video = dir.resolve("clip.mp4");
        run(
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=64x48:rate=10:duration=2",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=3",
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac",
                video.toString());
        FfmpegVideoCodec codec = new FfmpegVideoCodec();
        assertEquals(Duration.ofSeconds(2), codec.totalDuration(video));
        assertEquals(4, codec.span(video, 4).frames().size());
    }

    private static void run(String... command) throws Exception {
        Process p = new ProcessBuilder(command).redirectErrorStream(true).start();
        String output = new String(p.getInputStream().readAllBytes());
        assertEquals(0, p.waitFor(), output);
    }

    private static void clip(Path video, int seconds, int fps) throws Exception {
        Process p =
                new ProcessBuilder(
                                List.of(
                                        "ffmpeg",
                                        "-y",
                                        "-loglevel",
                                        "error",
                                        "-f",
                                        "lavfi",
                                        "-i",
                                        "testsrc=size=64x48:rate=" + fps + ":duration=" + seconds,
                                        "-c:v",
                                        "ffv1",
                                        video.toString()))
                        .redirectErrorStream(true)
                        .start();
        p.getInputStream().readAllBytes();
        assertEquals(0, p.waitFor(), "ffmpeg");
    }

    private static boolean onPath(String tool) {
        try {
            Process p = new ProcessBuilder(tool, "-version").redirectErrorStream(true).start();
            p.getInputStream().readAllBytes();
            return p.waitFor() == 0;
        } catch (Exception absent) {
            return false;
        }
    }
}
