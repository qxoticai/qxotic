/* The C tests' few helpers, libtoknroll's and libjinfer's: checks, a process per scenario, stderr
 * captured, threads, files; POSIX and Windows.
 *
 * A library reads its settings once, as its runtime starts, so each scenario runs in a fresh process:
 * `test` runs them all, a child each; `test <name>` runs one, here, its variable set first. Checks print
 * to stdout, so a scenario may capture stderr whole. */
#ifndef TEST_H
#define TEST_H
#if defined(_WIN32)
#  define _CRT_SECURE_NO_WARNINGS     /* fopen, getenv, freopen: the standard ones, not MSVC's _s variants */
#  define _CRT_NONSTDC_NO_WARNINGS
#elif !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L     /* setenv, fork, alarm: before any system header */
#endif
#include <fcntl.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#  include <direct.h>
#  include <io.h>
#  include <process.h>
#  include <windows.h>
#  define NL "\r\n"                   /* the end of a line the library writes: Java's line separator */
#else
#  include <pthread.h>
#  include <sys/stat.h>
#  include <sys/wait.h>
#  include <unistd.h>
#  define NL "\n"
#endif

#define COUNT(a) ((int) (sizeof (a) / sizeof *(a)))

/* ---- checks: each failure says where, and what it saw ---- */

static int failures;
#define FAIL_AT(...) (printf("    %s:%d: ", __FILE__, __LINE__), printf(__VA_ARGS__), printf("\n"), failures++)

#define CHECK(cond) do { if (!(cond)) FAIL_AT("%s", #cond); } while (0)
#define CHECK_EQ(got, want) do { long long g_ = (long long) (got), w_ = (long long) (want); \
    if (g_ != w_) FAIL_AT("%s is %lld, want %lld", #got, g_, w_); } while (0)
#define CHECK_STR(got, want) do { const char *g_ = (got), *w_ = (want); \
    if (!g_ || strcmp(g_, w_)) FAIL_AT("%s is \"%s\", want \"%s\"", #got, g_ ? g_ : "(null)", w_); } while (0)
#define CHECK_HAS(got, part) do { const char *g_ = (got), *p_ = (part); \
    if (!g_ || !strstr(g_, p_)) FAIL_AT("%s is \"%s\", which lacks \"%s\"", #got, g_ ? g_ : "(null)", p_); } while (0)

/* A call returned code, and the thread's last error says so: the same code, a message holding part ("" after
 * a success). last_error is the library's own: toknroll_last_error, jinfer_last_error. */
#define CHECK_ERROR(got, code, last_error, part) do { long long g_ = (long long) (got); int32_t c_ = 99; \
    const char* m_ = last_error(&c_); \
    if (g_ != (code) || c_ != (code) || !m_ || !strstr(m_, part) || ((code) == 0 && *m_)) \
        FAIL_AT("%s is %lld, last error %d \"%s\"; want %d, \"%s\"", #got, g_, (int) c_, m_ ? m_ : "(null)", (int) (code), part); \
    } while (0)
#define CHECK_NULL_ERROR(got, code, last_error, part) CHECK_ERROR((got) ? 1 : (code), code, last_error, part)   /* 1: not NULL */
#define CHECK_LAST(code, last_error, part) CHECK_ERROR(code, code, last_error, part)   /* a call whose return cannot say */
#define CHECK_CLEAR(last_error) CHECK_ERROR(0, 0, last_error, "")

/* ---- files, under target/ctest ---- */

#define TMP(name) "target/ctest/" name

static void make_dir(const char* path) {
#ifdef _WIN32
    _mkdir(path);
#else
    mkdir(path, 0755);
#endif
}

static void write_file(const char* path, const void* data, size_t size) {
    FILE* f = fopen(path, "wb");
    if (!f) { printf("    cannot write %s\n", path); exit(2); }
    fwrite(data, 1, size, f);
    fclose(f);
}

/* a file renamed to a UTF-8 name: Windows' C runtime reads names in the ANSI code page, so the wide call */
static inline void rename_utf8(const char* from, const char* to) {
#ifdef _WIN32
    wchar_t wide_from[1024], wide_to[1024];
    MultiByteToWideChar(CP_UTF8, 0, from, -1, wide_from, 1024);
    MultiByteToWideChar(CP_UTF8, 0, to, -1, wide_to, 1024);
    _wremove(wide_to);
    if (_wrename(wide_from, wide_to)) { printf("    cannot rename to %s\n", to); exit(2); }
#else
    if (rename(from, to)) { printf("    cannot rename to %s\n", to); exit(2); }
#endif
}

/* stderr into a file, the runtime's own writes included; captured_stderr reads it back, the caller frees */
static void capture_stderr(void) {
    if (!freopen(TMP("stderr.txt"), "wb", stderr)) { printf("    cannot capture stderr\n"); exit(2); }
}

/* a captured file's text, the caller frees */
static char* captured(const char* path) {
    FILE* f = fopen(path, "rb");
    char* text = (char*) calloc(1, 1 << 20);
    if (f) { (void) !fread(text, 1, (1 << 20) - 1, f); fclose(f); }   /* ponytail: a MiB of output is plenty */
    return text;
}

static char* captured_stderr(void) {
    fflush(stderr);
    return captured(TMP("stderr.txt"));
}

/* stdout into a file at its descriptor, the runtime's native writes included; captured_stdout gives the
 * descriptor back, for the checks' own lines, and reads the file */
static int stdout_kept = -1;
static inline void capture_stdout(void) {
    fflush(stdout);
    int file = open(TMP("stdout.txt"), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    stdout_kept = dup(1);
    dup2(file, 1);
    close(file);
}

static inline char* captured_stdout(void) {
    fflush(stdout);
    dup2(stdout_kept, 1);
    close(stdout_kept);
    return captured(TMP("stdout.txt"));
}

/* ---- threads ---- */

typedef void (*thread_fn)(void* arg);
typedef struct { thread_fn fn; void* arg; } thread_start;
#ifdef _WIN32
typedef HANDLE thread_t;
static DWORD WINAPI thread_main(LPVOID p) { thread_start s = *(thread_start*) p; free(p); s.fn(s.arg); return 0; }
#else
typedef pthread_t thread_t;
static void* thread_main(void* p) { thread_start s = *(thread_start*) p; free(p); s.fn(s.arg); return NULL; }
#endif

static thread_t thread_run(thread_fn fn, void* arg) {
    thread_start* s = (thread_start*) malloc(sizeof *s);
    s->fn = fn;
    s->arg = arg;
#ifdef _WIN32
    return CreateThread(NULL, 0, thread_main, s, 0, NULL);
#else
    pthread_t t;
    pthread_create(&t, NULL, thread_main, s);
    return t;
#endif
}

static void thread_join(thread_t t) {
#ifdef _WIN32
    WaitForSingleObject(t, INFINITE);
    CloseHandle(t);
#else
    pthread_join(t, NULL);
#endif
}

/* ---- scenarios ---- */

typedef struct {
    const char* name;
    void (*run)(void);
    const char* env;   /* "NAME=value" set before it runs, or NULL */
} scenario;

static void env_set(const char* name, const char* value) {   /* NULL removes it; value is UTF-8 */
#ifdef _WIN32
    wchar_t wname[64], wvalue[1024];   /* set wide, so a non-ASCII value is not the ANSI code page's */
    if (!MultiByteToWideChar(CP_UTF8, 0, name, -1, wname, 64)) wname[0] = 0;
    if (!MultiByteToWideChar(CP_UTF8, 0, value ? value : "", -1, wvalue, 1024)) wvalue[0] = 0;
    _wputenv_s(wname, wvalue);
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}

/* A scenario's end when what it needs is not here, said why: counted apart, never a pass, and failing the
 * run unless CTEST_ALLOW_SKIP is set, so a machine without the cache cannot look covered. */
#define SKIPPED 77   /* its exit status, automake's */
static void skip(const char* format, ...) {
    va_list args;
    va_start(args, format);
    printf("    skipped: ");
    vprintf(format, args);
    printf("\n");
    va_end(args);
    exit(SKIPPED);
}

/* none of the libraries' variables the shell may have set, but the scenario's own */
static void scenario_env(const scenario* s) {
    static const char* const libraries[] = {"TOKNROLL_LOG", "TOKNROLL_OPTIONS", "TOKNROLL_CACHE_ROOT", "JINFER_LOG",
                                            "JINFER_OPTIONS", "JINFER_MODELS", "TOKNROLL_PROGRESS", "JINFER_PROGRESS"};
    for (int k = 0; k < COUNT(libraries); k++) env_set(libraries[k], NULL);
    if (s->env) {
        char name[64];
        snprintf(name, sizeof name, "%.*s", (int) (strchr(s->env, '=') - s->env), s->env);
        env_set(name, strchr(s->env, '=') + 1);
    }
}

/* main: every scenario, a child each, or the one named here. The parent sets a child's variables too, so
 * they are in its environment from its start: a DLL's own C runtime copies the environment as it loads. */
/* the seconds a scenario may take: past them a hang fails it, the run going on (a scenario may set less) */
enum { WATCHDOG = 600 };

static const char* test_self;   /* this program, for a scenario that runs another in a process of its own */

static int test_main(int argc, char** argv, const scenario* scenarios, int count) {
    test_self = argv[0];
    setvbuf(stdout, NULL, _IONBF, 0);
    make_dir("target/ctest");
    if (argc > 1) {
        for (int i = 0; i < count; i++) {
            if (strcmp(argv[1], scenarios[i].name)) continue;
            scenario_env(&scenarios[i]);
#ifndef _WIN32
            alarm(WATCHDOG);   /* Windows: the runner waits only so long */
#endif
            scenarios[i].run();
            return failures ? 1 : 0;
        }
        printf("no scenario %s\n", argv[1]);
        return 2;
    }
    int failed = 0, skipped = 0;
    for (int i = 0; i < count; i++) {
        if (scenarios[i].name[0] == '.') continue;   /* a helper another scenario runs by name, not a scenario */
        /* the scenario's own variable is its alone: what it was before comes back after */
        char name[64] = "", before[1024] = "";
        const char* had = NULL;
        if (scenarios[i].env) {
            snprintf(name, sizeof name, "%.*s", (int) (strchr(scenarios[i].env, '=') - scenarios[i].env), scenarios[i].env);
            if ((had = getenv(name))) snprintf(before, sizeof before, "%s", had);
        }
        scenario_env(&scenarios[i]);
#ifdef _WIN32
        const char* args[] = {argv[0], scenarios[i].name, NULL};
        HANDLE child = (HANDLE) _spawnv(_P_NOWAIT, argv[0], args);
        if (WaitForSingleObject(child, WATCHDOG * 1000) == WAIT_TIMEOUT) {
            TerminateProcess(child, 124);
            WaitForSingleObject(child, INFINITE);
            printf("    timed out after %d s\n", WATCHDOG);
        }
        DWORD exited = 1;
        GetExitCodeProcess(child, &exited);
        CloseHandle(child);
        int code = (int) exited;
#else
        pid_t pid = fork();
        if (pid == 0) { execl(argv[0], argv[0], scenarios[i].name, (char*) NULL); _exit(127); }
        int status = 0;
        waitpid(pid, &status, 0);
        int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        if (WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM) printf("    timed out after %d s\n", WATCHDOG);
        else if (WIFSIGNALED(status)) printf("    killed by signal %d\n", WTERMSIG(status));
#endif
        if (*name) env_set(name, had ? before : NULL);
        printf("%s %s\n", code == 0 ? "ok  " : code == SKIPPED ? "skip" : "FAIL", scenarios[i].name);
        failed += code != 0 && code != SKIPPED;
        skipped += code == SKIPPED;
    }
    printf("%d of %d scenarios passed, %d skipped\n", count - failed - skipped, count, skipped);
    int allowed = getenv("CTEST_ALLOW_SKIP") != NULL;
    if (skipped && !allowed) printf("a skipped scenario fails the run: cache what it names, or set CTEST_ALLOW_SKIP=1\n");
    return failed || (skipped && !allowed) ? 1 : 0;
}

#endif
