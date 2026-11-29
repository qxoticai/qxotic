package com.qxotic.jinfer.codecs;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Shared command construction for {@code ffmpeg} and {@code ffprobe}: pins {@code
 * -protocol_whitelist} per input and prefixes filesystem paths with {@code file:} so leading-{@code
 * -} filenames or {@code http:}/{@code concat:} strings cannot inject options or protocols.
 */
final class Ffmpeg {

    private Ffmpeg() {}

    static String fileInput(Path path) {
        return "file:" + path.toAbsolutePath().normalize();
    }

    static List<String> ffmpegBase() {
        return new ArrayList<>(List.of("ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"));
    }

    static List<String> ffmpegInput(String whitelist, String input, String... inputArgs) {
        List<String> cmd = ffmpegBase();
        appendInput(cmd, whitelist, input, inputArgs);
        return cmd;
    }

    static void appendInput(List<String> cmd, String whitelist, String input, String... inputArgs) {
        cmd.add("-protocol_whitelist");
        cmd.add(whitelist);
        for (String arg : inputArgs) {
            cmd.add(arg);
        }
        cmd.add("-i");
        cmd.add(input);
    }

    static List<String> ffprobe(Path path, String... extraArgs) {
        List<String> cmd =
                new ArrayList<>(List.of("ffprobe", "-v", "error", "-protocol_whitelist", "file"));
        for (String arg : extraArgs) {
            cmd.add(arg);
        }
        cmd.add("-i");
        cmd.add(fileInput(path));
        return cmd;
    }

    static void appendPpmPipe(List<String> cmd) {
        cmd.addAll(List.of("-f", "image2pipe", "-vcodec", "ppm", "-pix_fmt", "rgb24", "-"));
    }
}
