package com.qxotic.jota.runtime.xla;

import com.qxotic.jota.runtime.KernelCachePaths;
import com.qxotic.jota.runtime.xla.pjrt.PjrtApi;
import com.qxotic.jota.runtime.xla.pjrt.PjrtClient;
import com.qxotic.jota.stablehlo.portable.StableHloVersion;
import java.nio.file.Path;
import java.util.Optional;

/**
 * The process-wide XLA backend: the configured PJRT plugin and its one client, shared by every
 * {@code xla} device. Created on first use and kept for the life of the process.
 */
final class XlaBackend {

    private static XlaBackend instance;
    private static RuntimeException failure;

    private final XlaConfig config;
    private final PjrtApi api;
    private final PjrtClient client;
    private final XlaPrograms.Format format;
    private final StableHloVersion target;
    private final Path dumpDir;
    private final int cacheSize;
    private final boolean verify;
    private final boolean sync;
    private final XlaExecutableStore store;

    private XlaBackend(XlaConfig config) {
        this.config = config;
        this.format = XlaPrograms.Format.parse(config.get(XlaConfig.FORMAT, "portable"));
        this.dumpDir = config.get(XlaConfig.DUMP_DIR).map(Path::of).orElse(null);
        this.cacheSize = Integer.parseInt(config.get(XlaConfig.CACHE_SIZE, "256"));
        this.verify = Boolean.parseBoolean(config.get(XlaConfig.VERIFY, "false"));
        this.sync = Boolean.parseBoolean(config.get(XlaConfig.SYNC, "false"));
        this.api = XlaPlugin.load(config);
        this.target = XlaPrograms.target(api);
        this.client = createClient(config, api);
        boolean disk = Boolean.parseBoolean(config.get(XlaConfig.DISK_CACHE, "true"));
        this.store =
                disk && api.supports("PJRT_Executable_Serialize")
                        ? new XlaExecutableStore(
                                KernelCachePaths.programRoot(XlaRuntimeProvider.XLA)
                                        .resolve("executables"),
                                XlaExecutableStore.fingerprint(
                                        api.library(), api.version(), client.platformVersion()),
                                XlaExecutableStore.parseSize(
                                        config.get(XlaConfig.DISK_CACHE_MAX, "1g")))
                        : XlaExecutableStore.disabled();
        store.prune(null); // applies a lowered bound before anything new is stored
    }

    private static PjrtClient createClient(XlaConfig config, PjrtApi api) {
        var spec = config.lookup(XlaConfig.CLIENT_OPTIONS);
        if (spec.isEmpty()) {
            return PjrtClient.create(api);
        }
        var options = XlaClientOptions.parse(spec.get().value());
        try {
            return PjrtClient.create(api, options);
        } catch (RuntimeException e) {
            throw new IllegalStateException(
                    "PJRT plugin "
                            + api.library()
                            + " refused client options "
                            + XlaClientOptions.describe(options)
                            + " (from "
                            + spec.get().describeOrigin()
                            + "): "
                            + e.getMessage(),
                    e);
        }
    }

    /**
     * The backend of this process, created from {@link XlaConfig#fromEnvironment()} on first call.
     * A failed creation is remembered and rethrown: the plugin is not loaded twice.
     */
    static synchronized XlaBackend get() {
        if (instance == null) {
            if (failure != null) {
                throw failure;
            }
            try {
                instance = new XlaBackend(XlaConfig.fromEnvironment());
            } catch (RuntimeException e) {
                failure = e;
                throw e;
            }
        }
        return instance;
    }

    /** True when a plugin is configured, without loading it. */
    static boolean isConfigured() {
        return XlaPlugin.configured(XlaConfig.fromEnvironment()).isPresent();
    }

    XlaConfig config() {
        return config;
    }

    PjrtApi api() {
        return api;
    }

    PjrtClient client() {
        return client;
    }

    XlaPrograms.Format format() {
        return format;
    }

    StableHloVersion target() {
        return target;
    }

    Optional<Path> dumpDir() {
        return Optional.ofNullable(dumpDir);
    }

    boolean verify() {
        return verify;
    }

    /** {@link XlaConfig#SYNC}: wait for each execution instead of dispatching it. */
    boolean sync() {
        return sync;
    }

    int cacheSize() {
        return cacheSize;
    }

    XlaExecutableStore store() {
        return store;
    }
}
