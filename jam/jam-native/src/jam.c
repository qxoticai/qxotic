/* jam engine: contexts, ISA detection, errors, and jam_mm dispatch.
 * The actual multiply lives in the per-ISA kernel TUs (scalar floor in jam_kernels_generic.c). */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#  define _GNU_SOURCE   /* dladdr */
#endif
#include "jam_internal.h"
#include "kernels/jam_mxfp4.h"
#include "kernels/jam_nvfp4.h"
#include "kernels/jam_q1_0.h"
#include "kernels/jam_lowbit.h"
#include "jam_kquant.h"

#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "jam_thread.h"
#include <stdatomic.h>

_Static_assert(sizeof(void*) == 8 && sizeof(size_t) == 8,
               "jam's Java binding passes pointers and sizes as 64-bit values");

/* ---- process-wide state, set once as the library loads ---- */

/* UE4M3 -> float table (jam_nvfp4.h): ldexpf is a libm call, too slow for the NVFP4 hot loops. */
float jam_ue4m3_lut[256];
int jam_debug;                         /* JAM_DEBUG: the dispatch on stderr */
#ifdef JAM_HAVE_METAL
int jam_metal_profile;                 /* JAM_METAL_PROFILE: Metal's per-call timings on stderr */
#endif
static _Atomic unsigned g_fork_gen;    /* bumped in every forked child: a context remembers its own */

#ifndef _WIN32
#include <dlfcn.h>
static void jam_after_fork(void) { atomic_fetch_add(&g_fork_gen, 1); }
#endif

/* A switch in the environment: set, and none of "", "0", "false", "no". */
static int env_on(const char* name) {
    const char* v = getenv(name);
    return v && *v && strcmp(v, "0") && strcmp(v, "false") && strcmp(v, "no");
}

__attribute__((constructor)) static void jam_load(void) {
    for (int i = 0; i < 256; ++i) jam_ue4m3_lut[i] = jam_ue4m3_to_float((uint8_t) i);
    jam_debug = env_on("JAM_DEBUG");
#ifdef JAM_HAVE_METAL
    jam_metal_profile = env_on("JAM_METAL_PROFILE");
#endif
#ifndef _WIN32
    /* The fork handler stays registered for the life of the process, so the library stays loaded:
     * after an unload (dlclose, a JNI library going with its class loader) the next fork would call
     * into unmapped code. Pinned, an unload succeeds and changes nothing. */
    Dl_info self;
    if (dladdr((const void*) &jam_after_fork, &self) && self.dli_fname)
        (void) dlopen(self.dli_fname, RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE);
    pthread_atfork(NULL, NULL, jam_after_fork);
#endif
}

/* ---- version and errors ---- */

const char* jam_version(void) {
    return JAM_VERSION;
}

static _Thread_local int32_t g_last_code;
static _Thread_local char    g_last_message[256];

static void jam_succeed(void) { if (g_last_code) { g_last_code = JAM_OK; g_last_message[0] = 0; } }

jam_status jam_fail(jam_status code, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_message, sizeof g_last_message, fmt, ap);
    va_end(ap);
    g_last_code = code;
    return code;
}

const char* jam_last_error(int32_t* code) {
    if (code) *code = g_last_code;
    return g_last_message;
}

/* The default participant count for a context that names none: every online CPU. A host that knows
 * better (physical cores, a cgroup quota) passes its own count; jam has no opinion of its own. */
#ifdef _WIN32
#include <windows.h>
static int online_cpus(void) { SYSTEM_INFO si; GetSystemInfo(&si); return si.dwNumberOfProcessors > 0 ? (int) si.dwNumberOfProcessors : 1; }
#else
#include <unistd.h>
static int online_cpus(void) { long n = sysconf(_SC_NPROCESSORS_ONLN); return n > 0 ? (int) n : 1; }
#endif

/* ---- ISA detection + names ---- */

#if defined(__aarch64__)
#  if defined(__APPLE__)
#    include <sys/sysctl.h>
static int arm_feat(const char* nm) { int v=0; size_t s=sizeof v; return sysctlbyname(nm,&v,&s,NULL,0)==0 && v; }
static int arm_has_dotprod(void) { return arm_feat("hw.optional.arm.FEAT_DotProd"); }
static int arm_has_i8mm(void)    { return arm_feat("hw.optional.arm.FEAT_I8MM"); }
#  elif defined(__linux__)
#    include <sys/auxv.h>
#    include <asm/hwcap.h>
static int arm_has_dotprod(void) { return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0; }
static int arm_has_i8mm(void)    {
#    ifdef HWCAP2_I8MM
    return (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
#    else
    return 0;
#    endif
}
#  else
static int arm_has_dotprod(void) { return 0; }
static int arm_has_i8mm(void)    { return 0; }
#  endif
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
/* CPUID probe with __builtin_cpu_supports' spellings and semantics (an AVX-family answer includes
 * the OS having enabled the YMM/ZMM state). Not the builtin itself: that leans on libgcc/compiler-rt's
 * __cpu_model, which zig's compiler-rt (the linux-x86-64 release toolchain) does not provide, and a
 * direct probe makes the dispatch independent of the C runtime anyway. Re-read on every call: it
 * only runs at context creation, and no cache means nothing to race on. */
typedef struct { unsigned eax, ebx, ecx, edx; } x86_regs;
static x86_regs x86_cpuid(unsigned leaf, unsigned sub) {
    x86_regs r = {0, 0, 0, 0};
    if (leaf <= __get_cpuid_max(leaf & 0x80000000u, 0)) __cpuid_count(leaf, sub, r.eax, r.ebx, r.ecx, r.edx);
    return r;
}
static int x86_has(const char* f) {
    x86_regs l1 = x86_cpuid(1, 0), l7 = x86_cpuid(7, 0), l71 = {0, 0, 0, 0};
    if (l7.eax >= 1) l71 = x86_cpuid(7, 1);                       /* leaf 7 EAX = its max subleaf */
    unsigned long long xcr0 = 0;
    if ((l1.ecx >> 27) & 1) {                                    /* OSXSAVE: XGETBV is legal */
        unsigned lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        xcr0 = ((unsigned long long)hi << 32) | lo;
    }
    int ymm = (xcr0 & 0x06) == 0x06;                             /* XMM + YMM state */
    int zmm = ymm && (xcr0 & 0xE0) == 0xE0;                      /* + opmask, ZMM_Hi256, Hi16_ZMM */
    #define BIT(r, n) (((r) >> (n)) & 1u)
    if (!strcmp(f, "sse2"))       return BIT(l1.edx, 26);
    if (!strcmp(f, "sse3"))       return BIT(l1.ecx, 0);
    if (!strcmp(f, "ssse3"))      return BIT(l1.ecx, 9);
    if (!strcmp(f, "fma"))        return ymm && BIT(l1.ecx, 12);
    if (!strcmp(f, "f16c"))       return ymm && BIT(l1.ecx, 29);
    if (!strcmp(f, "avx2"))       return ymm && BIT(l7.ebx, 5);
    if (!strcmp(f, "avxvnni"))    return ymm && BIT(l71.eax, 4);
    if (!strcmp(f, "avx512f"))    return zmm && BIT(l7.ebx, 16);
    if (!strcmp(f, "avx512dq"))   return zmm && BIT(l7.ebx, 17);
    if (!strcmp(f, "avx512bw"))   return zmm && BIT(l7.ebx, 30);
    if (!strcmp(f, "avx512vl"))   return zmm && BIT(l7.ebx, 31);
    if (!strcmp(f, "avx512vnni")) return zmm && BIT(l7.ecx, 11);
    if (!strcmp(f, "avx512bf16")) return zmm && BIT(l71.eax, 5);
    #undef BIT
    return 0;                                                    /* unknown name: never bind on it */
}
#endif

static jam_isa detect_best(void) {
#if defined(__x86_64__) || defined(_M_X64)
    #define HAS(f) x86_has(f)
    /* Gate each level on EVERY feature its kernel TU is compiled with - never bind a kernel the CPU
     * can't run. The AVX-512 TU uses bw/dq/vl (+f16c, +vnni for Q8): Knights Landing/Mill have avx512f
     * but NOT bw/dq/vl, so they must fall through to AVX2. The AVX2/AVX-VNNI TUs use fma + f16c. */
    int avx512_core = HAS("avx512f") && HAS("avx512bw") && HAS("avx512dq") && HAS("avx512vl") && HAS("f16c");
    int avx2_core   = HAS("avx2") && HAS("fma") && HAS("f16c");
    if (avx512_core && HAS("avx512vnni")) return JAM_ISA_AVX512_VNNI;
    if (avx512_core)                      return JAM_ISA_AVX512;
    if (avx2_core && HAS("avxvnni"))                     return JAM_ISA_AVX_VNNI;  /* 256-bit VNNI, no AVX-512 */
    if (avx2_core)                                       return JAM_ISA_AVX2;
    if (HAS("ssse3"))                                    return JAM_ISA_SSSE3;  /* 128-bit maddubs sign-trick (Q8_0/Q4_0) */
    if (HAS("sse3"))                                     return JAM_ISA_SSE3;   /* 128-bit int8 floor (madd + haddps) */
    #undef HAS
    return JAM_ISA_GENERIC;
#elif defined(__aarch64__)
    if (arm_has_i8mm() && arm_has_dotprod()) return JAM_ISA_I8MM;
    if (arm_has_dotprod())                   return JAM_ISA_DOTPROD;
    return JAM_ISA_NEON;   /* NEON is baseline on aarch64 */
#else
    return JAM_ISA_GENERIC;
#endif
}

const char* jam_isa_name(int32_t isa) {
    switch (isa) {
        case JAM_ISA_AUTO:        return "auto";
        case JAM_ISA_GENERIC:     return "generic";
        case JAM_ISA_SSE3:        return "sse3";
        case JAM_ISA_SSSE3:       return "ssse3";
        case JAM_ISA_AVX2:        return "avx2";
        case JAM_ISA_AVX_VNNI:    return "avx_vnni";
        case JAM_ISA_AVX512:      return "avx512";
        case JAM_ISA_AVX512_VNNI: return "avx512_vnni";
        case JAM_ISA_NEON:        return "neon";
        case JAM_ISA_DOTPROD:     return "dotprod";
        case JAM_ISA_I8MM:        return "i8mm";
        case JAM_ISA_METAL:       return "metal";
        default:                  return "";
    }
}

/* This machine's architecture, and whether isa may cap a context on it. */
#if defined(__x86_64__) || defined(_M_X64)
#define JAM_ARCH "x86-64"
static int isa_of_this_arch(jam_isa isa) { return isa >= JAM_ISA_AUTO && isa <= JAM_ISA_AVX512_VNNI; }
#elif defined(__aarch64__)
#define JAM_ARCH "aarch64"
static int isa_of_this_arch(jam_isa isa) {
    return isa == JAM_ISA_AUTO || isa == JAM_ISA_GENERIC || (isa >= JAM_ISA_NEON && isa <= JAM_ISA_METAL);
}
#else
#define JAM_ARCH "this architecture"
static int isa_of_this_arch(jam_isa isa) { return isa == JAM_ISA_AUTO || isa == JAM_ISA_GENERIC; }
#endif

static const char* type_name(jam_dtype t) {
    switch (t) {
        case JAM_F32: return "f32";     case JAM_F16: return "f16";     case JAM_BF16: return "bf16";
        case JAM_Q4_0: return "q4_0";   case JAM_Q5_0: return "q5_0";   case JAM_Q8_0: return "q8_0";
        case JAM_Q4_K: return "q4_k";   case JAM_Q5_K: return "q5_k";   case JAM_Q6_K: return "q6_k";
        case JAM_MXFP4: return "mxfp4"; case JAM_NVFP4: return "nvfp4"; case JAM_Q1_0: return "q1_0";
        case JAM_Q2_0: return "q2_0";   case JAM_PQ2_0: return "pq2_0"; case JAM_PTQ1_0: return "ptq1_0";
        default: return "unknown";
    }
}

/* The bits of wt that hold a ggml_type value; JAM_PACKED and any later flag sit above them. A type
 * value jam has no kernel for is a valid request (EUNSUPPORTED), a bit above them a bad call (EINVAL). */
#define JAM_TYPE_MASK 0xFF

/* Elements per block of a weight type: k and ldw are whole blocks. 0 for a type jam does not know. */
static int block_of(jam_dtype t) {
    switch (t) {
        case JAM_F32: case JAM_F16: case JAM_BF16: return 1;
        case JAM_Q4_0: case JAM_Q5_0: case JAM_Q8_0: case JAM_MXFP4: return 32;
        case JAM_NVFP4: case JAM_Q2_0: return 64;
        case JAM_Q1_0: case JAM_PQ2_0: case JAM_PTQ1_0: return 128;
        case JAM_Q4_K: case JAM_Q5_K: case JAM_Q6_K: return 256;
        default: return 0;
    }
}

/* ---- diagnostics (JAM_DEBUG) ---- */

static const char* f32_kernel_name(jam_job_fn k) {
    if (k == jam_mm_f32_generic) return "generic (portable)";
#ifdef JAM_HAVE_SSE3
    if (k == jam_mm_f32_sse3)    return "sse3 (4x4 tile, rows in lanes)";
#endif
#ifdef JAM_HAVE_AVX2
    if (k == jam_mm_f32_avx2)    return "avx2 (mnpack, 8-wide)";
#endif
#ifdef JAM_HAVE_AVX512
    if (k == jam_mm_f32_avx512)  return "avx512 (mnpack, 16-wide)";
#endif
    return "?";
}

static const char* q8_kernel_name(jam_job_fn k) {
    if (!k) return "generic (dequant + float dot)";
#ifdef JAM_HAVE_SSE3
    if (k == jam_mm_q8_0_sse3)     return "sse3 (128-bit sign-extend+madd, sw fp16)";
#endif
#ifdef JAM_HAVE_SSSE3
    if (k == jam_mm_q8_0_ssse3)    return "ssse3 (128-bit maddubs sign-trick)";
#endif
#ifdef JAM_HAVE_AVX2
    if (k == jam_mm_q8_0_avx2)     return "avx2 (maddubs+madd)";
#endif
#ifdef JAM_HAVE_AVXVNNI
    if (k == jam_mm_q8_0_avxvnni)  return "avx_vnni (256-bit vpdpbusd)";
#endif
#ifdef JAM_HAVE_AVX512BW
    if (k == jam_mm_q8_0_avx512bw) return "avx512 (512-bit maddubs, no VNNI)";
#endif
#ifdef JAM_HAVE_AVX512
    if (k == jam_mm_q8_0_avx512)   return "avx512_vnni (512-bit vpdpbusd, 4x4 tile)";
#endif
#ifdef JAM_HAVE_NEON
    if (k == jam_mm_q8_0_neon)     return "neon (vmull+vpadal)";
#endif
#ifdef JAM_HAVE_DOTPROD
    if (k == jam_mm_q8_0_dotprod)  return "dotprod (sdot)";
    if (k == jam_gemv_q8_0_dotprod_4x1) return "dotprod (sdot 4x1)";
#endif
#ifdef JAM_HAVE_I8MM
    if (k == jam_mm_q8_0_i8mm_4x4) return "i8mm (smmla 4x4)";
#endif
    return "?";
}

static void debug_report(const jam_context* c, jam_isa cap) {
#if defined(__x86_64__) || defined(_M_X64)
    fprintf(stderr, "[jam] cpu=x86_64 features:");
    #define FEAT(n) do { if (x86_has(n)) fprintf(stderr, " " n); } while (0)
    FEAT("sse2"); FEAT("sse3"); FEAT("ssse3"); FEAT("avx2"); FEAT("fma"); FEAT("f16c");
    FEAT("avx512f"); FEAT("avx512bw"); FEAT("avx512dq"); FEAT("avx512vl");
    FEAT("avx512vnni"); FEAT("avxvnni"); FEAT("avx512bf16");
    #undef FEAT
    fprintf(stderr, "\n");
#elif defined(__aarch64__)
    fprintf(stderr, "[jam] cpu=aarch64 features: neon%s%s\n",
            arm_has_dotprod()?" dotprod":"", arm_has_i8mm()?" i8mm":"");
#else
    fprintf(stderr, "[jam] cpu=generic\n");
#endif
    fprintf(stderr, "[jam] cap=%s  active=%s  threads=%d  pool=%s  metal=%s\n",
            jam_isa_name(cap), jam_isa_name(c->active), c->threads, c->parallel ? "host" : "own",
            c->metal ? "yes" : "no");
    fprintf(stderr, "[jam]   F32   kernel: %s\n", f32_kernel_name(c->f32_kernel));
    fprintf(stderr, "[jam]   Q8_0  kernel: %s%s (requant A)\n",
            c->avx512_vnni ? "32x6 VNNI band (seq>=3) + " : "", q8_kernel_name(c->q8_kernel));
    if (c->q8_decode_kernel != c->q8_kernel)
        fprintf(stderr, "[jam]          decode: %s\n", q8_kernel_name(c->q8_decode_kernel));
    fprintf(stderr, "[jam]   MXFP4 kernel: %s\n",
            c->mxfp4_kernel ? "simd (FP4 decode + int8 dot, requant A)" : "generic (float)");
}

/* ---- context lifecycle ---- */

jam_context* jam_context_new(const jam_context_options* options) {
    return jam_context_new_with(options, 1);
}

jam_context* jam_context_new_with(const jam_context_options* options, int metal_resident) {
    (void) metal_resident;
    const jam_context_options o = options ? *options : (jam_context_options) {0};
    if (!isa_of_this_arch(o.max_isa)) {
        jam_fail(JAM_EINVAL, "max_isa %d is not a level of this architecture (" JAM_ARCH ")", (int) o.max_isa);
        return NULL;
    }
    if (o.threads < 0 || o.threads > JAM_MAX_THREADS) {
        jam_fail(JAM_EINVAL, "threads %d is outside 0..%d", (int) o.threads, JAM_MAX_THREADS);
        return NULL;
    }
    jam_context* c = (jam_context*) calloc(1, sizeof *c);
    if (!c) { jam_fail(JAM_ENOMEM, "out of memory for a context"); return NULL; }
    jam_isa cap = o.max_isa;
    c->parallel      = o.parallel;
    c->parallel_user = o.parallel_user;
    c->fork_gen      = atomic_load(&g_fork_gen);
    /* threads is the participant count: with a host executor, how many distinct slot values the host
     * may pass (the per-slot scratch is sized by it); without one, the size of the pool jam owns. */
    c->threads = o.threads ? o.threads : online_cpus();
    if (c->threads > JAM_MAX_THREADS) c->threads = JAM_MAX_THREADS;
    if (!c->parallel) {
        c->ipool = jam_pool_create(c->threads);
        if (!c->ipool) {
            jam_fail(JAM_ENOMEM, "cannot start a pool of %d threads", c->threads);
            free(c);
            return NULL;
        }
    }

    jam_isa detected = detect_best();
    /* METAL is a GPU backend, not a CPU ISA, so it does NOT cap the CPU ladder - the CPU kernels stay
     * resolved (fallback for dtypes Metal declines). Any other cap clamps the ladder normally. */
    jam_isa cpu = (cap != JAM_ISA_AUTO && cap != JAM_ISA_METAL && cap < detected) ? cap : detected;
#if defined(__x86_64__) || defined(_M_X64)
    /* AVX-VNNI sits below AVX-512 on the ladder but is not a subset of it: Zen 4 has every AVX-512
     * rung and no VEX vpdpbusd. A cap that lands exactly on AVX_VNNI must not name a level the CPU
     * cannot execute (the band paths key on active == AVX_VNNI), so it falls to AVX2 instead. */
    if (cpu == JAM_ISA_AVX_VNNI && !x86_has("avxvnni")) cpu = JAM_ISA_AVX2;
#endif

    /* Resolve the best CPU kernels for `cpu`, ONCE (tinyBLAS-style). The hot path then just calls
     * through the bound pointer; each kernel is a row-range worker the pool fans out automatically. */
    c->f32_kernel = jam_mm_f32_generic;
    c->q8_kernel  = NULL;   /* NULL -> generic floor */
    c->mxfp4_kernel = NULL;
    c->q4_0_kernel  = NULL;   /* K-quant ctx->kq[] is zero from calloc (NULL kernel -> float floor) */
    c->q5_0_kernel  = NULL; c->q5_0_decode_kernel = NULL;
    c->q1_0_kernel  = NULL;   /* NULL -> the float floor */
    c->q1_0_floor   = jam_mm_q1_0_f32_generic;
    c->lowbit_kernel = NULL;  /* NULL -> the float floor */
#ifdef JAM_HAVE_SSE3
    if (cpu >= JAM_ISA_SSE3) { c->q8_kernel = jam_mm_q8_0_sse3;   /* pre-AVX2 floor; higher tiers override below */
        c->mxfp4_kernel = jam_mm_mxfp4_sse3; c->q4_0_kernel = jam_mm_q4_0_sse3; c->q5_0_kernel = jam_mm_q5_0_sse3;
        c->kq[JAM_KQ_Q4K] = jam_mm_q4k_sse3;   /* K-quant int8 floor (run_quant supplies per-32 requant) */
        c->kq[JAM_KQ_Q5K] = jam_mm_q5k_sse3; c->kq[JAM_KQ_Q6K] = jam_mm_q6k_sse3;
        c->f32_kernel = jam_mm_f32_sse3;       /* dense float 4x4 tiles (AVX2 overrides) */
        c->dense_f16_kernel = jam_mm_f16_sse3; c->dense_bf16_kernel = jam_mm_bf16_sse3;
        c->q1_0_floor = jam_mm_q1_0_sse3; }
#endif
#ifdef JAM_HAVE_SSSE3
    if (cpu >= JAM_ISA_SSSE3) { c->q8_kernel = jam_mm_q8_0_ssse3;   /* maddubs sign-trick: faster Q8_0/Q4_0 (K-quants keep the SSE3 path) */
        c->q4_0_kernel = jam_mm_q4_0_ssse3; c->q5_0_kernel = jam_mm_q5_0_ssse3; }
#endif
#ifdef JAM_HAVE_AVX2
    if (cpu >= JAM_ISA_AVX2) { c->f32_kernel = jam_mm_f32_avx2;
        c->q8_kernel = jam_mm_q8_0_avx2; c->mxfp4_kernel = jam_mm_mxfp4_avx2;
        c->q4_0_kernel = jam_mm_q4_0_avx2; c->q5_0_kernel = jam_mm_q5_0_avx2;
        c->kq[JAM_KQ_Q4K] = jam_mm_q4k_avx2; c->kq[JAM_KQ_Q5K] = jam_mm_q5k_avx2;
        c->kq[JAM_KQ_Q6K] = jam_mm_q6k_avx2;
        c->nvfp4_kernel = jam_mm_nvfp4_avx2;
        c->q1_0_kernel = jam_mm_q1_0_avx2; c->lowbit_kernel = jam_mm_lowbit_avx2;
        c->dense_f16_kernel = jam_mm_f16_avx2; c->dense_bf16_kernel = jam_mm_bf16_avx2;
        c->dense_f32_kernel = jam_mm_f32d_avx2; }
#endif
#ifdef JAM_HAVE_AVXVNNI
    /* AVX-VNNI is orthogonal to the ladder: cpu>=AVX_VNNI is necessary (it respects max_isa) but NOT
     * sufficient (an AVX-512 CPU may lack AVX-VNNI), so confirm the feature explicitly here. */
    if (cpu >= JAM_ISA_AVX_VNNI && x86_has("avxvnni")) {
        c->q8_kernel = jam_mm_q8_0_avxvnni; c->mxfp4_kernel = jam_mm_mxfp4_avxvnni;
        c->q4_0_kernel = jam_mm_q4_0_avxvnni; c->q5_0_kernel = jam_mm_q5_0_avxvnni;
        c->kq[JAM_KQ_Q4K] = jam_mm_q4k_avxvnni; c->kq[JAM_KQ_Q5K] = jam_mm_q5k_avxvnni;
        c->kq[JAM_KQ_Q6K] = jam_mm_q6k_avxvnni; }
#endif
#ifdef JAM_HAVE_AVX512BW
    if (cpu >= JAM_ISA_AVX512)    { c->q8_kernel  = jam_mm_q8_0_avx512bw;  /* 512-bit maddubs, no VNNI */
                                    c->nvfp4_kernel = jam_mm_nvfp4_avx512; }
#endif
#ifdef JAM_HAVE_AVX512
    if (cpu >= JAM_ISA_AVX512) {    c->f32_kernel = jam_mm_f32_avx512;
        c->dense_f16_kernel = jam_mm_f16_avx512; c->dense_bf16_kernel = jam_mm_bf16_avx512;
        c->f32p_kernel = jam_mm_f32p_avx512; c->f32p_pack = jam_f32_pack_avx512; c->f16p_kernel = jam_mm_f16p_avx512;
        c->dense_f32_kernel = 0; /* avx512 mnpack beats the avx2 dense shape */ }
    if (cpu >= JAM_ISA_AVX512_VNNI) c->q8_kernel  = jam_mm_q8_0_avx512;    /* 512-bit VNNI (best) */
#ifdef JAM_HAVE_AVX512BF16
    /* orthogonal to the ladder (like AVX-VNNI): needs the explicit feature, not just the level */
    if (cpu >= JAM_ISA_AVX512 && x86_has("avx512bf16")) {
        c->bf16z_kernel = jam_mm_bf16_avx512bf16; c->bf16z_cvt = jam_bf16_cvt_avx512bf16;
        c->bf16zp_kernel = jam_mm_bf16p_avx512bf16; c->bf16zp_pack = jam_bf16_pack_avx512bf16; }
#endif
    c->avx512_vnni = (cpu >= JAM_ISA_AVX512_VNNI);
    if (cpu >= JAM_ISA_AVX512_VNNI) {              /* the int8 floor at full width: DECODE
                                                        (seq < JAM_VNNI_MIN_SEQ) no longer drops
                                                        to the SSE3 quarter-width kernel */
        c->kq[JAM_KQ_Q4K] = jam_mm_q4k_avx512vnni;
        c->kq[JAM_KQ_Q5K] = jam_mm_q5k_avx512vnni;
        c->kq[JAM_KQ_Q6K] = jam_mm_q6k_avx512vnni;
    }
#endif
    /* ARM: NEON/DOTPROD/I8MM are a clean superset chain (detect returns the highest fully present). */
#ifdef JAM_HAVE_NEON
    if (cpu >= JAM_ISA_NEON)  { c->q8_kernel = c->q8_decode_kernel = jam_mm_q8_0_neon;
                                c->q4_0_kernel = c->q4_0_decode_kernel = jam_mm_q4_0_neon;
                                c->q5_0_kernel = c->q5_0_decode_kernel = jam_mm_q5_0_neon;
                                c->mxfp4_kernel = jam_mm_mxfp4_neon;
                                c->kq[JAM_KQ_Q4K] = jam_mm_q4k_neon;
                                c->kq[JAM_KQ_Q5K] = jam_mm_q5k_neon; c->kq[JAM_KQ_Q6K] = jam_mm_q6k_neon;
                                c->dense_f16_kernel = jam_mm_f16_neon;
                                c->dense_bf16_kernel = jam_mm_bf16_neon;
                                c->nvfp4_kernel = jam_mm_nvfp4_neon;
                                c->q1_0_kernel = jam_mm_q1_0_neon; c->lowbit_kernel = jam_mm_lowbit_neon; }
#endif
#ifdef JAM_HAVE_DOTPROD
    if (cpu >= JAM_ISA_DOTPROD) { c->q8_kernel = jam_mm_q8_0_dotprod;   /* i8mm cores inherit these (sdot) */
        /* Q8_0 decode is bandwidth/stream-limited: its single-row loop wins. Q4_0 has enough nibble
         * decode work for the 4-row activation reuse (4x1 GEMV) to pay off. */
        c->q8_decode_kernel = jam_mm_q8_0_dotprod;
        c->q4_0_kernel = jam_mm_q4_0_dotprod; c->q4_0_decode_kernel = jam_gemv_q4_0_dotprod_4x1;
        c->q5_0_kernel = c->q5_0_decode_kernel = jam_mm_q5_0_dotprod;
        c->mxfp4_kernel = jam_mm_mxfp4_dotprod; c->mxfp4_decode_kernel = jam_gemv_mxfp4_dotprod_4x1;
        c->kq[JAM_KQ_Q4K] = jam_mm_q4k_dotprod; c->kq[JAM_KQ_Q5K] = jam_mm_q5k_dotprod; c->kq[JAM_KQ_Q6K] = jam_mm_q6k_dotprod;
        c->kq_decode[JAM_KQ_Q4K] = jam_gemv_q4k_dotprod_4x1;
        c->kq_decode[JAM_KQ_Q5K] = jam_gemv_q5k_dotprod_4x1;
        c->kq_decode[JAM_KQ_Q6K] = jam_gemv_q6k_dotprod_4x1;
        c->nvfp4_kernel = jam_mm_nvfp4_dotprod;
        c->q1_0_kernel = jam_mm_q1_0_dotprod; c->lowbit_kernel = jam_mm_lowbit_dotprod;
        c->q8_0_band8 = jam_q8_0_band8_dotprod;        c->band4[JAM_Q4_0] = jam_q4_0_band4_dotprod;
        c->band4[JAM_Q5_0] = jam_q5_0_band4_dotprod;   c->band4[JAM_MXFP4] = jam_mxfp4_band4_dotprod;
        c->band4[JAM_NVFP4] = jam_nvfp4_band4_dotprod; c->band4[JAM_Q1_0] = jam_q1_0_band4_dotprod;
        c->band4[JAM_Q4_K] = jam_q4k_band4_dotprod;    c->band4[JAM_Q5_K] = jam_q5k_band4_dotprod;
        c->band4[JAM_Q6_K] = jam_q6k_band4_dotprod; }
#endif
#ifdef JAM_HAVE_I8MM
    if (cpu >= JAM_ISA_I8MM) { c->q8_kernel = jam_mm_q8_0_i8mm_4x4;
                               c->q4_0_kernel = jam_mm_q4_0_i8mm_4x4;
                               c->q5_0_kernel = jam_mm_q5_0_i8mm_4x4;
                               c->lowbit_kernel = jam_mm_lowbit_i8mm; }   /* the bands stay SDOT's (see the .inc) */
#endif

    /* Non-ARM ladders use their normal Q8_0/Q4_0 kernels for both shapes. ARM overrides these so an
     * i8mm-capable CPU retains the measured SDOT choices for one-column decode. */
    if (!c->q8_decode_kernel) c->q8_decode_kernel = c->q8_kernel;
    if (!c->q4_0_decode_kernel) c->q4_0_decode_kernel = c->q4_0_kernel;
    if (!c->q5_0_decode_kernel) c->q5_0_decode_kernel = c->q5_0_kernel;
    if (!c->mxfp4_decode_kernel) c->mxfp4_decode_kernel = c->mxfp4_kernel;
    for (int kqi = 0; kqi < JAM_KQ_N; kqi++)
        if (!c->kq_decode[kqi]) c->kq_decode[kqi] = c->kq[kqi];

    c->active = cpu;
#ifdef JAM_HAVE_METAL
    /* GPU backend, CPU kernels stay bound as fallback. AUTO turns it on: unified memory makes every
     * call zero-copy and the n>=16 router keeps decode/small-n quantized work on the CPU SDOT/I8MM
     * kernels, so Metal only takes shapes it measured faster (M3 Pro Q4_0 2.6B: pp512 185 -> 503 t/s,
     * tg unchanged). A cap below METAL keeps the context on the CPU; a failed device or pipeline setup
     * silently does too, and so does a forked child: Apple's frameworks are unusable after fork
     * without exec (seen: a child's first Metal context crashed). */
    if ((cap == JAM_ISA_AUTO || cap == JAM_ISA_METAL) && atomic_load(&g_fork_gen) == 0) {
        c->metal = jam_metal_create(metal_resident);
        if (c->metal) c->active = JAM_ISA_METAL;
    }
#endif
    if (jam_debug) debug_report(c, cap);
    jam_succeed();
    return c;
}

void jam_context_free(jam_context* ctx) {
    if (!ctx) return;
    jam_succeed();
    /* In a forked child the pool's threads and the GPU objects stayed in the parent: leave it be. */
    if (ctx->fork_gen != atomic_load(&g_fork_gen)) return;
#ifdef JAM_HAVE_METAL
    if (ctx->metal) jam_metal_destroy(ctx->metal);
#endif
    if (ctx->ipool) jam_pool_destroy(ctx->ipool);
    free(ctx->q_aq); free(ctx->q_ad); free(ctx->q_asum);
    free(ctx->bf_x); free(ctx->f32_xp);
    free(ctx->kq_xq); free(ctx->kq_dx); free(ctx->kq_xsum);
    for (int i = 0; i < ctx->kq_repack_n; i++) { jam_aligned_free(ctx->kq_repack[i].qs); jam_aligned_free(ctx->kq_repack[i].dw); jam_aligned_free(ctx->kq_repack[i].mw); }
    free(ctx->kq_repack);
    free(ctx);
}

/* Grow the activation-requant scratch: n x k int8 + n x (k/16) scales/sums (k/16 = per-16 for Q6_K; Q4_K/Q5_K
 * use the per-32 half, the per-256 scale a smaller slice - all fit). */
static int ensure_qscratch(jam_context* c, int n, int k) {
    size_t need_aq = (size_t) n * k;
    size_t need_d  = (size_t) n * (k / 16);
    if (need_aq > c->q_aq_cap) {
        free(c->q_aq); c->q_aq = malloc(need_aq); c->q_aq_cap = c->q_aq ? need_aq : 0;
    }
    if (need_d > c->q_d_cap) {
        free(c->q_ad);   c->q_ad   = malloc(need_d * sizeof(float));
        free(c->q_asum); c->q_asum = malloc(need_d * sizeof(float));
        c->q_d_cap = (c->q_ad && c->q_asum) ? need_d : 0;
    }
    return c->q_aq && c->q_ad && c->q_asum;
}

/* The per-worker repack scratch for k: the x86 bands' blobs (a JAM_VNNI_BAND row band of kblocks
 * blocks), which also hold the ARM band's tiles (128 B + 12 floats per 4-row group per 32-block;
 * jam_band4_neon.inc asserts they fit) and the low-bit row kernels' decoded rows (jam_lowbit.h). */
static int ensure_repack(jam_context* c, int kblocks) {
    if (c->kq_repack_n < c->threads) {
        free(c->kq_repack);
        c->kq_repack = (jam_repack*) calloc((size_t) c->threads, sizeof(jam_repack));
        c->kq_repack_n = c->kq_repack ? c->threads : 0;
    }
    int ok = c->kq_repack != NULL;
    for (int i = 0; i < c->kq_repack_n; i++) {
        jam_repack* rp = &c->kq_repack[i];
        if (rp->cap_blocks < kblocks) {
            jam_aligned_free(rp->qs); jam_aligned_free(rp->dw); jam_aligned_free(rp->mw);
            /* one blob per 256 elements per 16-row group; at 696 B per 32-block it also covers the
             * 8-row bands' 512 B */
            size_t blobs = (size_t) (JAM_VNNI_BAND / 16) * ((kblocks + 7) / 8);
            rp->qs = (uint8_t*) jam_aligned_alloc(64, blobs * JAM_BAND32_BLOB);
            rp->dw = (float*)   jam_aligned_alloc(64, (size_t)(JAM_VNNI_BAND / 16) * kblocks * 2 * 16 * sizeof(float));
            rp->mw = (float*)   jam_aligned_alloc(64, (size_t)(JAM_VNNI_BAND / 16) * kblocks * 2 * 16 * sizeof(float));
            rp->cap_blocks = (rp->qs && rp->dw && rp->mw) ? kblocks : 0;
        }
        ok = ok && rp->cap_blocks >= kblocks;
    }
    return ok;
}

#if defined(JAM_HAVE_AVX2) || defined(JAM_HAVE_AVXVNNI) || defined(JAM_HAVE_AVX512)
/* The x86 bands' activation scratch: codes (seq x kblocks x 32) + per-32 scales + per-16 sums, and the
 * repack scratch. */
static int ensure_kquant(jam_context* c, int seq, int kblocks) {
    size_t need_xq = (size_t) seq * kblocks * JAM_QK;
    size_t need_dx = (size_t) seq * kblocks;
    if (need_xq > c->kq_xq_cap) { free(c->kq_xq); c->kq_xq = malloc(need_xq); c->kq_xq_cap = c->kq_xq ? need_xq : 0; }
    if (need_dx > c->kq_dx_cap) {
        free(c->kq_dx); free(c->kq_xsum);
        c->kq_dx   = malloc(need_dx * sizeof(float));
        c->kq_xsum = malloc(need_dx * 2 * sizeof(float));
        c->kq_dx_cap = (c->kq_dx && c->kq_xsum) ? need_dx : 0;
    }
    return c->kq_xq && c->kq_dx && c->kq_xsum && ensure_repack(c, kblocks);
}
#endif

jam_status jam_share(jam_context* ctx, const void* p, int64_t bytes, uint32_t flags) {
    /* Metal maps host memory in place, so it never copies and ignores JAM_SHARE_IMMUTABLE */
    if (flags & ~JAM_SHARE_IMMUTABLE) return jam_fail(JAM_EINVAL, "unknown share flags 0x%x", flags);
    if (!ctx) return jam_fail(JAM_EINVAL, "context is NULL");
    if (!p || bytes <= 0) return jam_fail(JAM_EINVAL, "nothing to share: p is %s, bytes %lld", p ? "set" : "NULL",
                                          (long long) bytes);
    if ((uint64_t) bytes > UINTPTR_MAX - (uintptr_t) p)
        return jam_fail(JAM_EINVAL, "[%p, +%llu) runs past the end of the address space", p, (unsigned long long) bytes);
    if (ctx->fork_gen != atomic_load(&g_fork_gen))
        return jam_fail(JAM_ERROR, "the context was made before fork: make a new one in this process");
#ifdef JAM_HAVE_METAL
    if (ctx->metal) {
        jam_status st = jam_metal_share(ctx->metal, p, (size_t) bytes);
        if (st == JAM_OK) jam_succeed();
        else if (st == JAM_EINVAL)
            jam_fail(st, "[%p, +%llu) overlaps a share on this context", p, (unsigned long long) bytes);
        else if (st == JAM_ENOMEM) jam_fail(st, "out of memory for the share table");
        else jam_fail(st, "the device cannot map [%p, +%llu)", p, (unsigned long long) bytes);
        return st;
    }
#endif
    return jam_fail(JAM_EUNSUPPORTED, "a %s context has no device to share with", jam_isa_name(ctx->active));
}

void jam_unshare(jam_context* ctx, const void* p) {
    if (!ctx) { jam_fail(JAM_EINVAL, "context is NULL"); return; }
    jam_succeed();
    if (!p || ctx->fork_gen != atomic_load(&g_fork_gen)) return;   /* in a child the shares are the parent's */
#ifdef JAM_HAVE_METAL
    if (ctx->metal) jam_metal_unshare(ctx->metal, p);
#endif
}

int32_t jam_context_isa(const jam_context* ctx) {
    if (!ctx) return jam_fail(JAM_EINVAL, "context is NULL");
    jam_succeed();
    return ctx->active;
}

/* A host task with a slot the context has no scratch for is refused, not run: the kernels index
 * per-slot buffers unchecked, so this guard is the one place the host's contract is enforced. */
typedef struct { jam_context* c; jam_job_fn fn; void* job; } jam_guarded;

static void guarded_task(int32_t begin, int32_t end, int32_t slot, void* task_data) {
    jam_guarded* g = (jam_guarded*) task_data;
    if ((unsigned) slot >= (unsigned) g->c->threads) { atomic_store(&g->c->bad_slot, 1); return; }
    g->fn(g->job, begin, end, slot);
}

/* run `fn` over [0,n) via the bound executor (the host's callback, the internal pool, or serially). */
static void jam_run(jam_context* c, int n, jam_job_fn fn, void* arg) {
    if (atomic_load(&c->bad_slot)) return;
    if (c->parallel) { jam_guarded g = { c, fn, arg }; c->parallel(n, guarded_task, &g, c->parallel_user); }
    else if (c->ipool)   jam_pool_parallel_for(c->ipool, n, fn, arg);
    else                 fn(arg, 0, n, 0);
}

/* jam_run over m rows in whole tiles of `tile` rows: a slice ending mid-tile would push every
 * slice's last rows through the kernel's row tail (1 row at a time, ~8x slower per row). */
typedef struct { jam_job_fn fn; void* arg; int m, tile; } jam_tiled;
static void tiled_task(void* p, int tb, int te, int tid) {
    const jam_tiled* t = (const jam_tiled*) p;
    int re = te * t->tile;
    t->fn(t->arg, tb * t->tile, re < t->m ? re : t->m, tid);
}
static void jam_run_tiles(jam_context* c, int m, int tile, jam_job_fn fn, void* arg) {
    jam_tiled t = { fn, arg, m, tile };
    jam_run(c, (m + tile - 1) / tile, tiled_task, &t);
}

/* ---- packed weights (jam.h: caller-produced layouts, JAM_PACK_ABI) ---- */

int32_t jam_pack_abi(void) { return JAM_PACK_ABI; }

/* Per-4-row-group byte size of the packed layouts (jam.h, JAM_PACK_ABI 1). */
size_t jam_pack_group_bytes(jam_dtype dt, int k) {
    size_t nb = (size_t) k / 32, sb = (size_t) k / 256;
    switch (dt) {
        case JAM_Q4_0: return nb * 80;
        case JAM_MXFP4: return nb * 68;
        case JAM_Q4_K: return nb * 72 + sb * 32;
        case JAM_Q5_K: return nb * 136 + sb * 32;
        case JAM_Q6_K: return nb * 136 + sb * 16;
        default:       return 0;
    }
}

/* The packed bytes ctx wants for a [m x k] weight of type dt, 0 = keep the canonical bytes. */
static int64_t pack_bytes(const jam_context* ctx, jam_dtype dt, int m, int k) {
    if (m <= 0 || k <= 0 || m % 4) return 0;
    if ((dt == JAM_Q4_0 || dt == JAM_MXFP4) ? (k % 32 != 0) : (k % 256 != 0)) return 0;
#ifdef JAM_HAVE_DOTPROD
    /* The packed kernels ride the 4-row dotprod GEMVs: offer the layout only where those bound. */
    switch (dt) {
        case JAM_Q4_0: if (ctx->q4_0_decode_kernel != jam_gemv_q4_0_dotprod_4x1) return 0; break;
        case JAM_MXFP4: if (ctx->mxfp4_decode_kernel != jam_gemv_mxfp4_dotprod_4x1) return 0; break;
        case JAM_Q4_K: if (ctx->kq_decode[JAM_KQ_Q4K] != jam_gemv_q4k_dotprod_4x1) return 0; break;
        case JAM_Q5_K: if (ctx->kq_decode[JAM_KQ_Q5K] != jam_gemv_q5k_dotprod_4x1) return 0; break;
        case JAM_Q6_K: if (ctx->kq_decode[JAM_KQ_Q6K] != jam_gemv_q6k_dotprod_4x1) return 0; break;
        default: return 0;
    }
    return (int64_t) (m / 4) * (int64_t) jam_pack_group_bytes(dt, k);
#else
    (void) ctx;
    return 0;
#endif
}

int64_t jam_pack_size(const jam_context* ctx, int32_t wt, int32_t m, int32_t k) {
    if (!ctx) return jam_fail(JAM_EINVAL, "context is NULL");
    jam_succeed();
    return pack_bytes(ctx, wt, m, k);
}

/* ---- the op ---- */

/* Shared quantized dispatch: every quant-weight @ F32 path is "requant activations -> int8, then the
 * SIMD matmul" (or the float floor if no SIMD kernel). Only the decode (inside `simd`) differs. The int8
 * kernels work 4 rows at a time and take a lone row through a tail path that rounds differently, so they
 * fan in whole 4-row tiles: a row's result never depends on the thread count or the host's slicing. */
static jam_status run_quant(jam_context* ctx, jam_q8_job* q, int m, jam_job_fn simd, jam_job_fn floor_) {
    if (simd) {
        if (!ensure_qscratch(ctx, q->n, q->k))                      /* the busy guard makes it ours */
            return jam_fail(JAM_ENOMEM, "out of memory for the activation scratch (%d x %d)", q->n, q->k);
        q->aq = (int8_t*) ctx->q_aq; q->ad = (float*) ctx->q_ad; q->asum = (float*) ctx->q_asum;
        if (q->n == 1) jam_q8_0_requant(q, 0, 1, 0);          /* gemv (n==1): requant the lone column inline */
        else           jam_run(ctx, q->n, jam_q8_0_requant, q);  /* phase 1: activations A -> int8 (shared) */
        jam_run_tiles(ctx, m, 4, simd, q);         /* phase 2: decode-W + int8 dot, fanned over 4-row tiles */
    } else {
        jam_run(ctx, m, floor_, q);                /* portable float floor */
    }
    return JAM_OK;
}

/* The 8x4 ARM prefill band (jam_band8_neon.inc), where `band` is one: its requant over groups of 4
 * columns, then the band over the per-worker repack scratch. 0 below JAM_VNNI_MIN_SEQ columns, where the
 * per-call repack does not amortize, and the caller's other kernels run. */
static int try_band8_neon(jam_context* ctx, jam_q8_job* q, jam_job_fn band) {
#ifdef JAM_HAVE_DOTPROD
    const int groups = (q->n + 3) / 4;
    if (!(band && q->n >= JAM_VNNI_MIN_SEQ && ensure_qscratch(ctx, 4 * groups, q->k) && ensure_repack(ctx, q->nb)))
        return 0;
    q->aq = (int8_t*) ctx->q_aq; q->ad = (float*) ctx->q_ad; q->asum = (float*) ctx->q_asum;
    q->repack = ctx->kq_repack;
    atomic_store_explicit(&q->next_tile, 0, memory_order_relaxed);
    jam_run(ctx, groups, jam_q8_0_requant_x4, q);
    jam_run(ctx, ctx->threads, band, q);   /* the tiles are claimed inside; the range is only the fan width */
    return 1;
#else
    (void) ctx; (void) q; (void) band;
    return 0;
#endif
}

/* The ARM prefill band (jam_band4_neon.inc) for weight type wt, where one is bound: the plain requant,
 * then the band over the per-worker repack scratch. Below JAM_VNNI_MIN_SEQ columns the per-call repack
 * does not amortize: 0, and the caller's row kernels run. */
static int try_band4_neon(jam_context* ctx, jam_q8_job* q, jam_dtype wt) {
    jam_job_fn band = ctx->band4[wt];
    if (!(band && q->n >= JAM_VNNI_MIN_SEQ && ensure_qscratch(ctx, q->n, q->k) && ensure_repack(ctx, q->nb)))
        return 0;
    q->aq = (int8_t*) ctx->q_aq; q->ad = (float*) ctx->q_ad; q->asum = (float*) ctx->q_asum;
    q->repack = ctx->kq_repack;
    jam_run(ctx, q->n, jam_q8_0_requant, q);
    jam_run(ctx, ctx->threads, band, q);   /* the tiles are claimed inside; the range is only the fan width */
    return 1;
}

#ifdef JAM_HAVE_AVX512
/* The AVX-512-VNNI prefill band, from min_seq columns up: phase 1 quantizes the activations (per
 * family), phase 2 runs the band over 32-row tiles. w_stride is the weight row in bytes, so it honors
 * ldw. Returns 1 if it ran (the caller returns JAM_OK), else 0 to fall through to the narrower paths. */
static int try_band32(jam_context* ctx, const void* w, int64_t w_stride, const void* a, int lda,
                      void* c, int ldc, int m, int n, int k, int min_seq, jam_job_fn quant, jam_job_fn band) {
    int kblocks = k / JAM_QK;
    if (!(ctx->avx512_vnni && n >= min_seq && ensure_kquant(ctx, n, kblocks))) return 0;
    jam_band_job job = { (const uint8_t*) w, w_stride, (const float*) a, lda,
                         ctx->kq_xq, ctx->kq_dx, ctx->kq_xsum,
                         (float*) c, ldc, m, k, n, kblocks, ctx->kq_repack, 0 };
    jam_run(ctx, n, quant, &job);
    jam_run(ctx, (m + JAM_VNNI_BAND - 1) / JAM_VNNI_BAND, band, &job);
    return 1;
}

/* the 32-block quants: block_bytes per 32 elements, activations quantized per 32 */
static int try_band32_q32(jam_context* ctx, const void* w, int ldw, const void* a, int lda, void* c, int ldc,
                          int m, int n, int k, int block_bytes, jam_job_fn band) {
    return try_band32(ctx, w, (int64_t)(ldw / JAM_QK) * block_bytes, a, lda, c, ldc, m, n, k,
                      JAM_BAND32_MIN_SEQ, jam_band32_quant32_avx512, band);
}

#endif  /* JAM_HAVE_AVX512 */

/* K-quant (256-element super-block) dispatch, shared by Q4_K/Q5_K/Q6_K - they differ only in the byte
 * size, the phase-2 band kernels, the bound int8 kernel, and the float floor. Above AVX-512-VNNI:
 * the 2-phase repack (shared quant + per-quant band). Below it, x86 with AVX2 gets the 8-row maddubs
 * band (same machinery, ymm dot ladder). Else: run_quant routes to the int8 kernel (SSE3 / ARM) or
 * the float floor. JAM_BAND/JAM_BAND8 resolve to NULL where the band symbols don't exist. */
#ifdef JAM_HAVE_AVX512
#define JAM_BAND(fn) (fn)
#else
#define JAM_BAND(fn) ((jam_job_fn) 0)
#endif
#ifdef JAM_HAVE_AVX2
#define JAM_BAND8(fn) (fn)
#else
#define JAM_BAND8(fn) ((jam_job_fn) 0)
#endif
#ifdef JAM_HAVE_AVXVNNI
#define JAM_BAND8V(fn) (fn)
#else
#define JAM_BAND8V(fn) ((jam_job_fn) 0)
#endif

#ifdef JAM_HAVE_AVX2
/* avx2 sibling of try_band32: same job + per-worker repack scratch (ensure_kquant's bound
 * covers the 4-groups-of-8 layouts byte-for-byte), phase 1 = the avx2 requant with raw per-16 sums.
 * Engages on any avx2-capable CPU that has no avx512 band: plain avx2, and the avx-vnni clients with
 * the vpdpbusd build of the same bands. Same n >= JAM_VNNI_MIN_SEQ amortization gate. */
static int try_band8_avx2(jam_context* ctx, const void* w, int64_t w_stride, const void* a, int lda,
                          void* c, int ldc, int m, int n, int k, jam_job_fn band8) {
    int kblocks = k / JAM_QK;
    if (!(band8 && ctx->active >= JAM_ISA_AVX2 && !ctx->avx512_vnni && n >= JAM_VNNI_MIN_SEQ
          && ensure_kquant(ctx, n, kblocks))) return 0;
    jam_band_job job = { (const uint8_t*) w, w_stride,
                         (const float*) a, lda, ctx->kq_xq, ctx->kq_dx, ctx->kq_xsum,
                         (float*) c, ldc, m, k, n, kblocks, ctx->kq_repack, 0 };
    jam_run(ctx, n, jam_band8_quant_avx2, &job);                                /* phase 1 (shared) */
    jam_run(ctx, (m + JAM_VNNI_BAND - 1) / JAM_VNNI_BAND, band8, &job);         /* phase 2 (per-quant) */
    return 1;
}
#endif

static jam_status dispatch_kquant(jam_context* ctx, const void* w, jam_dtype wt, int ldw, const void* a, int lda,
                                  void* c, int ldc, int m, int n, int k, size_t kbytes,
                                  jam_job_fn band, jam_job_fn band8, jam_job_fn simd,
                                  jam_job_fn floor_) {
    int kblocks = k / JAM_QK;
    (void) band; (void) band8; (void) kbytes;
#ifdef JAM_HAVE_AVX512
    if (try_band32(ctx, w, (int64_t)(ldw / JAM_QKK) * (int64_t) kbytes, a, lda, c, ldc, m, n, k,
                   JAM_VNNI_MIN_SEQ, jam_band32_quant256_avx512, band)) return JAM_OK;
#endif
#ifdef JAM_HAVE_AVX2
    if (try_band8_avx2(ctx, w, (int64_t)(ldw / JAM_QKK) * (int64_t) kbytes,
                       a, lda, c, ldc, m, n, k, band8)) return JAM_OK;
#endif
    jam_q8_job q = { .a = w, .lda = ldw, .b = a, .ldb = lda, .c = c, .ldc = ldc, .n = n, .k = k, .nb = kblocks, .m = m };
    if (try_band4_neon(ctx, &q, wt)) return JAM_OK;
    return run_quant(ctx, &q, m, simd, floor_);   /* int8 (SSE3 / ARM) or float floor */
}


#ifdef JAM_HAVE_AVXVNNI
/* 256-bit AVX-VNNI sibling of try_band32_q32: same job + per-worker repack scratch, but fed by the pure
 * (no-AVX-512) jam_q8_0_requant_256, so the whole Q8_0/Q4_0 path is AVX-512-free - the default avx_vnni
 * prefill path on client CPUs without AVX-512. */
static int try_vnni_band_256(jam_context* ctx, const void* w, int ldw, const void* a, int lda, void* c, int ldc,
                             int m, int n, int k, int block_bytes, jam_job_fn band) {
    int kblocks = k / JAM_QK;
    if (!(n >= JAM_VNNI_MIN_SEQ && ensure_kquant(ctx, n, kblocks))) return 0;
    jam_band_job job = { (const uint8_t*) w, (int64_t)(ldw / JAM_QK) * block_bytes,
                         (const float*) a, lda, ctx->kq_xq, ctx->kq_dx, ctx->kq_xsum,
                         (float*) c, ldc, m, k, n, kblocks, ctx->kq_repack, 0 };
    jam_run(ctx, n, jam_q8_0_requant_256, &job);
    jam_run(ctx, (m + JAM_VNNI_BAND - 1) / JAM_VNNI_BAND, band, &job);
    return 1;
}
#endif

/* EUNSUPPORTED with the reason: a valid request no kernel on this context serves. */
static jam_status no_kernel(const jam_context* ctx, jam_dtype wt, jam_dtype at, jam_dtype ct) {
    jam_fail(JAM_EUNSUPPORTED, "no %s kernel for %s%s weights with %s activations and %s results",
             jam_isa_name(ctx->active), type_name(wt & ~JAM_PACKED), (wt & JAM_PACKED) ? " packed" : "",
             type_name(at), type_name(ct));
    if (jam_debug) fprintf(stderr, "[jam] %s\n", g_last_message);
    return JAM_EUNSUPPORTED;
}

/* The dispatch body of jam_mm, R = W @ A^T (here c = R): runs under the context's busy guard, the call
 * already validated, so k and ldw are whole blocks of wt and a packed wt has ldw == k and m % 4 == 0. */
static jam_status jam_mm_run(jam_context* ctx,
                  const void* w, jam_dtype wt, int ldw,
                  const void* a, jam_dtype at, int lda,
                  void*       c, jam_dtype ct, int ldc,
                  int m, int n, int k)
{
#ifdef JAM_HAVE_METAL
    /* Metal routing, measured on M3 Pro (8192-row projections, GB/s and GMAC/s vs the CPU kernels):
     *  - DENSE weights: the GPU's wider DRAM path wins at every n (F16 decode 27 vs 10 GB/s).
     *  - QUANT weights, n < 16: the CPU int8 kernels win (n==1: Q4_K 61 vs 10 GB/s - the scalar GPU
     *    kernels can't amortize dequant on one column; n==8: 2-3x GMAC/s), and small n never pays
     *    the ~15 us round trip for a 32-token MMA tile it can't fill.
     *  - QUANT, n >= 16: Metal (n==32: Q8_0 448 vs 335, Q4_0 539 vs 282 GMAC/s).
     * ponytail: one constant, no size table; split per-dtype thresholds only if a profile demands. */
    const int jam_metal_ok = wt == JAM_F32 || wt == JAM_F16 || wt == JAM_BF16 || n >= 16;
    if (ctx->metal && jam_metal_ok) {
        jam_status ms = jam_metal_mm(ctx->metal, w, wt, ldw, a, at, lda, c, ct, ldc, m, n, k);
        if (ms != JAM_EUNSUPPORTED) return ms;   /* EUNSUPPORTED -> CPU kernels below */
    }
#endif

    /* ---- packed weights (wt | JAM_PACKED): caller-produced 4-row-group layouts, see jam.h.
     * Metal already had its shot above (its packed MMA for prefill); here the CPU
     * kernels read the same single copy - packed GEMVs for decode, the 4x4 group kernels for
     * prefill. A ctx that never advertised the layout (jam_pack_size == 0) has no kernel that
     * can read these bytes: EUNSUPPORTED, never a wrong result. */
    if (wt & JAM_PACKED) {
        if (at != JAM_F32 || ct != JAM_F32) return no_kernel(ctx, wt, at, ct);
#ifdef JAM_HAVE_DOTPROD
        const jam_dtype base = (jam_dtype) (wt & ~JAM_PACKED);
        jam_job_fn gemv, mmk, band;   /* band: the 8x4 one */
        switch (base) {
            /* Q4_0 stays on the sdot kernel even on i8mm CPUs: an SMMLA packed twin measured
             * SLOWER on M3 Pro at every n (183 vs 131 t/s LFM pp512) - the pair-combine shuffles
             * cost more than the doubled MAC width buys. */
            case JAM_Q4_0: gemv = jam_gemv_q4_0_packed_4x1; mmk = jam_mm_q4_0_packed_dotprod; band = jam_q4_0_packed_band8_dotprod; break;
            case JAM_MXFP4: gemv = jam_gemv_mxfp4_packed_4x1; mmk = jam_mm_mxfp4_packed_dotprod; band = jam_mxfp4_packed_band8_dotprod; break;
            case JAM_Q4_K: gemv = jam_gemv_q4k_packed_4x1;  mmk = jam_mm_q4k_packed_dotprod;  band = jam_q4k_packed_band8_dotprod; break;
            case JAM_Q5_K: gemv = jam_gemv_q5k_packed_4x1;  mmk = jam_mm_q5k_packed_dotprod;  band = jam_q5k_packed_band8_dotprod; break;
            case JAM_Q6_K: gemv = jam_gemv_q6k_packed_4x1;  mmk = jam_mm_q6k_packed_dotprod;  band = jam_q6k_packed_band8_dotprod; break;
            default: return no_kernel(ctx, wt, at, ct);
        }
        if (pack_bytes(ctx, base, m, k) == 0) return no_kernel(ctx, wt, at, ct);
        jam_q8_job q = { .a = w, .lda = k, .b = a, .ldb = lda, .c = c, .ldc = ldc, .n = n, .k = k, .nb = k / 32, .m = m };
        if (n == 1) return run_quant(ctx, &q, m, gemv, NULL);
        if (try_band8_neon(ctx, &q, band)) return JAM_OK;
        /* prefill: the shared requant fan, then the 4-row x 4-col kernel over whole row GROUPS
         * (m % 4 == 0 is part of the layout contract, enforced by jam_pack_size above). */
        if (!ensure_qscratch(ctx, n, k))
            return jam_fail(JAM_ENOMEM, "out of memory for the activation scratch (%d x %d)", n, k);
        q.aq = (int8_t*) ctx->q_aq; q.ad = (float*) ctx->q_ad; q.asum = (float*) ctx->q_asum;
        jam_run(ctx, n, jam_q8_0_requant, &q);
        jam_run(ctx, m / 4, mmk, &q);
        return JAM_OK;
#else
        return no_kernel(ctx, wt, at, ct);
#endif
    }

    /* packed-panel F32 (and F16, widened in the kernel): transpose activations once, broadcast-FMA
     * at full port rate. Worth the pack for prefill-sized n; decode (tiny n) keeps the direct tiles. */
    jam_job_fn packed = wt == JAM_F32 ? ctx->f32p_kernel : wt == JAM_F16 && k % 16 == 0 ? ctx->f16p_kernel : NULL;
    if (packed && at == JAM_F32 && ct == JAM_F32 && n >= 8) {
        int npanels = (n + 31) / 32;
        size_t need = (size_t) npanels * 32 * (size_t) k * sizeof(float);
        if (need > ctx->f32_xp_cap) {
            free(ctx->f32_xp); ctx->f32_xp = malloc(need); ctx->f32_xp_cap = ctx->f32_xp ? need : 0;
        }
        if (ctx->f32_xp) {
            jam_f32p_job job = { w, ldw, (const float*) a, lda,
                                 (float*) ctx->f32_xp, c, ldc, n, k };
            jam_run(ctx, npanels, ctx->f32p_pack, &job);
            jam_run_tiles(ctx, m, JAM_PACKED_ROWS, packed, &job);
            return JAM_OK;
        }
    }

    if (wt == JAM_F32 && at == JAM_F32 && ct == JAM_F32) {
        jam_mm_job job = { w, wt, ldw, a, at, lda, c, ct, ldc, n, k };
        jam_job_fn fastd = (ctx->dense_f32_kernel && (k % 8 == 0)) ? ctx->dense_f32_kernel : ctx->f32_kernel;
        jam_run(ctx, m, fastd, &job);   /* the pool fans the row-range kernel over m weight rows */
        return JAM_OK;
    }

    /* packed-panel BF16 (vdpbf16ps microkernel): the structure of the packed F32 path at twice
     * the MAC rate. Prefill shapes only; decode and odd-k fall through to the direct tile. */
    if (wt == JAM_BF16 && at == JAM_F32 && ct == JAM_F32 && ctx->bf16zp_kernel
            && n >= 8 && (k % 2 == 0)) {
        int npanels = (n + 31) / 32;
        size_t need = (size_t) npanels * 32 * (size_t) k * sizeof(uint16_t);
        if (need > ctx->bf_x_cap) {
            free(ctx->bf_x); ctx->bf_x = malloc(need); ctx->bf_x_cap = ctx->bf_x ? need : 0;
        }
        if (ctx->bf_x) {
            jam_bf16_job job = { (const uint16_t*) w, ldw, (const float*) a, lda,
                                 (uint16_t*) ctx->bf_x, c, ldc, n, k };
            jam_run(ctx, npanels, ctx->bf16zp_pack, &job);
            jam_run_tiles(ctx, m, JAM_PACKED_ROWS, ctx->bf16zp_kernel, &job);
            return JAM_OK;
        }
    }

    /* BF16 via native vdpbf16ps (Zen4+/CPX): convert activations to bf16 once, then the dp tile  -
     * twice the MAC rate of the convert-FMA tile below. Falls through when unavailable/misaligned. */
    if (wt == JAM_BF16 && at == JAM_F32 && ct == JAM_F32 && ctx->bf16z_kernel && (k % 32 == 0)) {
        size_t need = (size_t) n * (size_t) k * sizeof(uint16_t);
        if (need > ctx->bf_x_cap) {
            free(ctx->bf_x); ctx->bf_x = malloc(need); ctx->bf_x_cap = ctx->bf_x ? need : 0;
        }
        if (ctx->bf_x) {
            jam_bf16_job job = { (const uint16_t*) w, ldw, (const float*) a, lda,
                                 (uint16_t*) ctx->bf_x, c, ldc, n, k };
            jam_run(ctx, n, ctx->bf16z_cvt, &job);      /* phase 1: rows of A -> bf16 scratch */
            jam_run(ctx, m, ctx->bf16z_kernel, &job);   /* phase 2: weight-row range tile */
            return JAM_OK;
        }
    }

    /* F16 / BF16 DENSE weight @ F32 -> F32: the bound tile when k%16==0, else the portable floor. */
    if ((wt == JAM_F16 || wt == JAM_BF16) && at == JAM_F32 && ct == JAM_F32) {
        jam_mm_job job = { w, wt, ldw, a, at, lda, c, ct, ldc, n, k };
        jam_job_fn fast = (wt == JAM_F16) ? ctx->dense_f16_kernel : ctx->dense_bf16_kernel;
        jam_job_fn slow = (wt == JAM_F16) ? jam_mm_f16_f32_generic : jam_mm_bf16_f32_generic;
        jam_run(ctx, m, (fast && (k % 16 == 0)) ? fast : slow, &job);
        return JAM_OK;
    }

    /* NVFP4 (NVIDIA FP4) @ F32 -> F32: GGUF block_nvfp4 ({d[4] UE4M3; qs[32]}, 64-elem, interleaved, no
     * global scale). Self-contained per-block like MXFP4; activations requant per-32. */
    if (wt == JAM_NVFP4 && at == JAM_F32 && ct == JAM_F32) {
        jam_q8_job q = { .a = w, .lda = ldw, .b = a, .ldb = lda, .c = c, .ldc = ldc, .n = n, .k = k, .nb = k / 32, .m = m };
        if (try_band4_neon(ctx, &q, wt)) return JAM_OK;
        return run_quant(ctx, &q, m, ctx->nvfp4_kernel, jam_mm_nvfp4_f32_generic);
    }

    /* Q1_0 (1-bit sign) @ F32 -> F32: GGML block_q1_0 ({fp16 d; 16 sign bytes}, 128-elem; elem =
     * bit ? +d : -d). One weight block spans 4 per-32 activation requant blocks. */
    if (wt == JAM_Q1_0 && at == JAM_F32 && ct == JAM_F32) {
#ifdef JAM_HAVE_AVX512
        /* a 128-element block, so its row stride is not a per-32 block size */
        if (try_band32(ctx, w, (int64_t)(ldw / JAM_Q1_0_QK) * JAM_Q1_0_BYTES, a, lda, c, ldc, m, n, k,
                       JAM_BAND32_MIN_SEQ, jam_band32_quant32_avx512, jam_q1_0_band32_avx512)) return JAM_OK;
#endif
        jam_q8_job q = { .a = w, .lda = ldw, .b = a, .ldb = lda, .c = c, .ldc = ldc, .n = n, .k = k, .nb = k / 32, .m = m };
        if (try_band4_neon(ctx, &q, wt)) return JAM_OK;
        return run_quant(ctx, &q, m, ctx->q1_0_kernel, ctx->q1_0_floor);
    }

    /* The low-bit codes formats (jam_lowbit.h) @ F32 -> F32: Q2_0 (64-elem blocks) and the PrismML
     * fork's PQ2_0 and PTQ1_0 (128-elem). A block spans 2 or 4 per-32 activation requant blocks. */
    if ((wt == JAM_Q2_0 || wt == JAM_PQ2_0 || wt == JAM_PTQ1_0) && at == JAM_F32 && ct == JAM_F32) {
#ifdef JAM_HAVE_AVX512
        jam_job_fn band = wt == JAM_Q2_0 ? jam_q2_0_band32_avx512
                         : wt == JAM_PQ2_0 ? jam_pq2_0_band32_avx512 : jam_ptq1_0_band32_avx512;
        if (try_band32(ctx, w, (int64_t)(ldw / jam_lowbit_qk(wt)) * jam_lowbit_bytes(wt), a, lda, c, ldc,
                       m, n, k, JAM_BAND32_MIN_SEQ, jam_band32_quant32_avx512, band)) return JAM_OK;
#endif
        /* the row kernels and the floor decode each row into their worker's scratch */
        if (!ensure_repack(ctx, k / 32))
            return jam_fail(JAM_ENOMEM, "out of memory for the row scratch (k = %d)", k);
        jam_q8_job q = { .a = w, .lda = ldw, .b = a, .ldb = lda, .c = c, .ldc = ldc, .n = n, .k = k, .nb = k / 32, .m = m,
                         .repack = ctx->kq_repack, .wt = wt };
        return run_quant(ctx, &q, m, ctx->lowbit_kernel, jam_mm_lowbit_f32_generic);
    }

    /* The 32-element block quants @ F32 activation -> F32. */
    if (at == JAM_F32 && ct == JAM_F32) {
        jam_q8_job q = { .a = w, .lda = ldw, .b = a, .ldb = lda, .c = c, .ldc = ldc, .n = n, .k = k, .nb = k / 32, .m = m };
        if (wt == JAM_Q8_0) {
#ifdef JAM_HAVE_AVX512
            /* decode (n==1) matvec: inline-requant the single column, then a prefetching row-dot fan-out */
            if (ctx->avx512_vnni && n == 1 && ensure_qscratch(ctx, 1, k)) {
                q.aq = (int8_t*) ctx->q_aq; q.ad = (float*) ctx->q_ad;
                jam_q8_0_requant(&q, 0, 1, 0);                       /* requant 1 column, inline (no fan-out) */
                jam_run(ctx, m, jam_mm_q8_0_gemv_avx512, &q);
                return JAM_OK;
            }
            if (try_band32_q32(ctx, w, ldw, a, lda, c, ldc, m, n, k, JAM_Q8_0_BYTES,
                               jam_q8_0_band32_avx512)) return JAM_OK;
#endif
#ifdef JAM_HAVE_AVXVNNI
            /* no-AVX-512 client default: the 8-row ymm VNNI repack band (prefill seq>=8) */
            if (ctx->active == JAM_ISA_AVX_VNNI &&
                try_vnni_band_256(ctx, w, ldw, a, lda, c, ldc, m, n, k, JAM_Q8_0_BYTES, jam_q8_0_repack_band_avxvnni)) return JAM_OK;
#endif
#ifdef JAM_HAVE_AVX2
            /* pre-VNNI prefill (AVX2 and AVX-512 without VNNI): the 8-row sign-trick band */
            if (try_band8_avx2(ctx, w, (int64_t)(ldw / JAM_QK) * JAM_Q8_0_BYTES,
                               a, lda, c, ldc, m, n, k, jam_q8_0_band8_avx2)) return JAM_OK;
#endif
            /* No Q8_0 packed layout: measured +1.8% only - the plain SDOT stream already sits at the
             * DRAM ceiling, so the realign does not pay for its bytes. */
            if (try_band8_neon(ctx, &q, ctx->q8_0_band8)) return JAM_OK;
            jam_job_fn q8_kernel = n == 1 ? ctx->q8_decode_kernel : ctx->q8_kernel;
            return run_quant(ctx, &q, m, q8_kernel, jam_mm_q8_0_f32_generic);   /* decode / non-VNNI */
        }
        if (wt == JAM_MXFP4) {
#ifdef JAM_HAVE_AVX512
            if (try_band32_q32(ctx, w, ldw, a, lda, c, ldc, m, n, k, JAM_MXFP4_BYTES,
                               jam_mxfp4_band32_avx512)) return JAM_OK;
#endif
#ifdef JAM_HAVE_AVX2
            if (try_band8_avx2(ctx, w, (int64_t)(ldw / JAM_QK) * JAM_MXFP4_BYTES, a, lda, c, ldc, m, n, k,
                               ctx->active == JAM_ISA_AVX_VNNI ? JAM_BAND8V(jam_mxfp4_band8_avxvnni)
                                                               : jam_mxfp4_band8_avx2)) return JAM_OK;
#endif
            if (try_band4_neon(ctx, &q, wt)) return JAM_OK;
            jam_job_fn mxfp4_kernel = n == 1 ? ctx->mxfp4_decode_kernel : ctx->mxfp4_kernel;
            return run_quant(ctx, &q, m, mxfp4_kernel, jam_mm_mxfp4_f32_generic);
        }
        if (wt == JAM_Q5_0) {
#ifdef JAM_HAVE_AVX512
            if (try_band32_q32(ctx, w, ldw, a, lda, c, ldc, m, n, k, JAM_Q5_0_BYTES,
                               jam_q5_0_band32_avx512)) return JAM_OK;
#endif
#ifdef JAM_HAVE_AVXVNNI
            if (ctx->active == JAM_ISA_AVX_VNNI &&
                try_vnni_band_256(ctx, w, ldw, a, lda, c, ldc, m, n, k, JAM_Q5_0_BYTES, jam_q5_0_repack_band_avxvnni)) return JAM_OK;
#endif
#ifdef JAM_HAVE_AVX2
            if (try_band8_avx2(ctx, w, (int64_t)(ldw / JAM_QK) * JAM_Q5_0_BYTES,
                               a, lda, c, ldc, m, n, k, jam_q5_0_band8_avx2)) return JAM_OK;
#endif
            if (try_band4_neon(ctx, &q, wt)) return JAM_OK;
            jam_job_fn q5_kernel = n == 1 ? ctx->q5_0_decode_kernel : ctx->q5_0_kernel;
            return run_quant(ctx, &q, m, q5_kernel, jam_mm_q5_0_f32_generic);
        }
        if (wt == JAM_Q4_0) {
#ifdef JAM_HAVE_AVX512
            if (try_band32_q32(ctx, w, ldw, a, lda, c, ldc, m, n, k, JAM_Q4_0_BYTES,
                               jam_q4_0_band32_avx512)) return JAM_OK;
#endif
#ifdef JAM_HAVE_AVXVNNI
            if (ctx->active == JAM_ISA_AVX_VNNI &&
                try_vnni_band_256(ctx, w, ldw, a, lda, c, ldc, m, n, k, JAM_Q4_0_BYTES, jam_q4_0_repack_band_avxvnni)) return JAM_OK;
#endif
#ifdef JAM_HAVE_AVX2
            if (try_band8_avx2(ctx, w, (int64_t)(ldw / JAM_QK) * JAM_Q4_0_BYTES,
                               a, lda, c, ldc, m, n, k, jam_q4_0_band8_avx2)) return JAM_OK;
#endif
            if (try_band4_neon(ctx, &q, wt)) return JAM_OK;
            jam_job_fn q4_kernel = n == 1 ? ctx->q4_0_decode_kernel : ctx->q4_0_kernel;
            return run_quant(ctx, &q, m, q4_kernel, jam_mm_q4_0_f32_generic);
        }
    }

    /* Q4_K/Q5_K/Q6_K weight @ F32 -> F32 (256-element super-blocks): VNNI repack fast path, else int8/floor.
     * Per-quant compile-time constants are a table; the ISA-bound kernels come from ctx->kq[] (same index). */
    static const struct {
        jam_dtype dt; size_t block_bytes; jam_job_fn band; jam_job_fn band8; jam_job_fn band8v; jam_job_fn floor;
    } kquant_info[JAM_KQ_N] = {
        [JAM_KQ_Q4K] = { JAM_Q4_K, JAM_Q4K_BYTES, JAM_BAND(jam_q4k_band32_avx512), JAM_BAND8(jam_q4k_band8_avx2),
                         JAM_BAND8V(jam_q4k_band8_avxvnni), jam_mm_q4k_f32_generic },
        [JAM_KQ_Q5K] = { JAM_Q5_K, JAM_Q5K_BYTES, JAM_BAND(jam_q5k_band32_avx512), JAM_BAND8(jam_q5k_band8_avx2),
                         JAM_BAND8V(jam_q5k_band8_avxvnni), jam_mm_q5k_f32_generic },
        [JAM_KQ_Q6K] = { JAM_Q6_K, JAM_Q6K_BYTES, JAM_BAND(jam_q6k_band32_avx512), JAM_BAND8(jam_q6k_band8_avx2),
                         JAM_BAND8V(jam_q6k_band8_avxvnni), jam_mm_q6k_f32_generic },
    };
    if (at == JAM_F32 && ct == JAM_F32)
        for (int i = 0; i < JAM_KQ_N; i++)
            if (wt == kquant_info[i].dt) {
                /* an AVX-VNNI CPU takes the 8-row band built with vpdpbusd dots */
                return dispatch_kquant(ctx, w, wt, ldw, a, lda, c, ldc, m, n, k, kquant_info[i].block_bytes,
                                       kquant_info[i].band,
                                       ctx->active == JAM_ISA_AVX_VNNI ? kquant_info[i].band8v : kquant_info[i].band8,
                                       n == 1 ? ctx->kq_decode[i] : ctx->kq[i],
                                       kquant_info[i].floor);
            }

    return no_kernel(ctx, wt, at, ct);
}


jam_status jam_mm(jam_context* ctx,
                  const void* w, int32_t wt, int32_t ldw,    /* weights     [m x k] */
                  const void* a, int32_t at, int32_t lda,    /* activations [n x k] */
                  void*       r, int32_t rt, int32_t ldr,    /* result      [n x m], R[j*ldr + i] = W[i,:] . A[j,:] */
                  int32_t m, int32_t n, int32_t k)
{
    jam_succeed();   /* a path that fails without a message of its own gets the generic one below */
    if (!ctx) return jam_fail(JAM_EINVAL, "context is NULL");
    if (ctx->fork_gen != atomic_load_explicit(&g_fork_gen, memory_order_relaxed))
        return jam_fail(JAM_ERROR, "the context was made before fork: make a new one in this process");
    if (!w || !a || !r) return jam_fail(JAM_EINVAL, "%s is NULL", !w ? "w" : !a ? "a" : "r");
    if (wt & ~(JAM_PACKED | JAM_TYPE_MASK))
        return jam_fail(JAM_EINVAL, "wt 0x%x sets bits that are neither a type nor JAM_PACKED", (unsigned) wt);
    if (m <= 0 || n <= 0 || k <= 0)
        return jam_fail(JAM_EINVAL, "m, n and k must be positive (m=%d n=%d k=%d)", m, n, k);
    if (ldw < k || lda < k || ldr < m)
        return jam_fail(JAM_EINVAL, "a stride is shorter than its row (ldw=%d lda=%d k=%d, ldr=%d m=%d)",
                        ldw, lda, k, ldr, m);
    const jam_dtype base = wt & ~JAM_PACKED;
    const int block = block_of(base);
    if (block && (k % block || ldw % block))
        return jam_fail(JAM_EINVAL, "%s weights need k and ldw in whole blocks of %d (k=%d ldw=%d)",
                        type_name(base), block, k, ldw);
    if ((wt & JAM_PACKED) && (ldw != k || m % 4))
        return jam_fail(JAM_EINVAL, "packed weights need ldw == k and m %% 4 == 0 (ldw=%d k=%d m=%d)", ldw, k, m);

    /* Serial-stream guard: a context owns one pool + scratch, so only one mm may run on it at a time.
     * Uncontended (the normal single-thread-per-context case) this is a single atomic exchange. */
    if (atomic_exchange_explicit(&ctx->busy, 1, memory_order_acquire))
        return jam_fail(JAM_EBUSY, "another jam_mm is running on this context");
    atomic_store(&ctx->bad_slot, 0);
    jam_status st = jam_mm_run(ctx, w, wt, ldw, a, at, lda, r, rt, ldr, m, n, k);
    if (atomic_load(&ctx->bad_slot))   /* a host slot beyond threads: no scratch for it */
        st = jam_fail(JAM_EINVAL, "the parallel callback ran a slice on a slot >= threads (%d)", ctx->threads);
    atomic_store_explicit(&ctx->busy, 0, memory_order_release);
    if (st == JAM_OK) jam_succeed();
    else if (g_last_code != st) jam_fail(st, "jam_mm failed with status %d", st);
    return st;
}
