/*
 * prelude.c -- the C runtime of Nox.
 *
 * noxc pastes this file at the top of every generated program. It provides
 * the slice type for strings, panics and safety checks, and the formatting
 * engine behind f-strings (printing itself is written in Nox, in lib/std.nox). Everything is `static` so the
 * generated program is a single self-contained translation unit.
 */
#ifndef __USE_MINGW_ANSI_STDIO
#define __USE_MINGW_ANSI_STDIO 1
#endif
#ifndef NOX_PANIC_EXIT
#define NOX_PANIC_EXIT 134   /* overridden by noxc from backend.json */
#endif
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { uint8_t *ptr; size_t len; } nox_str;

/* A runtime f-string (`Format`): its formatting procedure, which writes
   into a `Buffer` of lib/builtin/format.nox, and the values it formats
   (`env`, on the stack of the code that built it). */
typedef struct { void (*run)(const void *env, void *b); const void *env; } nox_format;

/* extern declarations bind to the plain C symbol name, whatever the
   platform's label prefix is (e.g. '_' on some targets). */
#define NOX_XSTR(x) NOX_STR(x)
#define NOX_STR(x) #x
#ifdef __USER_LABEL_PREFIX__
#define NOX_SYM(n) NOX_XSTR(__USER_LABEL_PREFIX__) n
#else
#define NOX_SYM(n) n
#endif

/* the widest integers C has here: 128 bits on 64-bit targets, else 64 */
#if defined(__SIZEOF_INT128__)
typedef unsigned __int128 nox_umax;
typedef __int128 nox_imax;
#else
typedef unsigned long long nox_umax;
typedef long long nox_imax;
#endif

/* procedures exported with `extern f := proc ...` */
#if defined(_WIN32)
#define NOX_EXPORT __declspec(dllexport)
#elif defined(__GNUC__)
#define NOX_EXPORT __attribute__((visibility("default")))
#else
#define NOX_EXPORT
#endif

/* builtin.branch_hint: a label marked hot or cold (GCC; Clang has no
   such labels and ignores the hint) */
#if defined(__GNUC__) && !defined(__clang__)
#define NOX_HINT(label, kind) label: __attribute__((kind, unused));
#else
#define NOX_HINT(label, kind)
#endif

#if defined(__GNUC__)
#define NOX_NORETURN __attribute__((noreturn))
#define NOX_UNUSED __attribute__((unused))
#else
#define NOX_NORETURN
#define NOX_UNUSED
#endif


static NOX_NORETURN void nox_panic_str(nox_str msg, const char *loc) {
    fflush(stdout);
    fprintf(stderr, "panic: %.*s\n", (int)msg.len, (const char *)msg.ptr);
    if (loc) fprintf(stderr, "    at %s\n", loc);
    exit(NOX_PANIC_EXIT);
}

static NOX_NORETURN void nox_panic(const char *msg, const char *loc) {
    nox_str s = {(uint8_t *)msg, strlen(msg)};
    nox_panic_str(s, loc);
}

/* Crashes in debug and safe builds (noxc defines NOX_CRASH_HANDLER there,
   in programs and tests, not libraries): a stack overflow or a bad memory
   access panics like a failed check, with a message and NOX_PANIC_EXIT,
   after flushing what was printed, instead of a silent kill by the OS.
   Left out under the sanitizers, which have their own handlers. */
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define NOX_NO_CRASH_HANDLER 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define NOX_NO_CRASH_HANDLER 1
#endif
#if defined(NOX_CRASH_HANDLER) && !defined(NOX_NO_CRASH_HANDLER) && (defined(__unix__) || defined(__APPLE__))
#include <signal.h>
#include <unistd.h>
#include <sys/resource.h>
static _Thread_local uintptr_t nox_stack_top;   /* an address near the top of this thread's stack */
static size_t nox_stack_size;             /* the main thread's, and the default of the others */
static _Thread_local uintptr_t nox_guard_at, nox_guard_size;   /* the running fiber's guard page (std.stream.Evented) */
static void nox_crash_write(const char *s) {
    size_t n = strlen(s);
    while (n) { ssize_t w = write(2, s, n); if (w <= 0) break; s += w; n -= (size_t)w; }
}
static void nox_on_crash(int sig, siginfo_t *info, void *uctx) {
    (void)uctx;
    static volatile sig_atomic_t crashing;
    if (crashing) _Exit(NOX_PANIC_EXIT);  /* crashed again while reporting */
    crashing = 1;
    uintptr_t at = (uintptr_t)info->si_addr;
    /* a fault just below the stack (in its guard page) is an overflow */
    bool overflow = nox_stack_size && at < nox_stack_top && nox_stack_top - at <= nox_stack_size + 65536;
    if (at >= nox_guard_at && at - nox_guard_at < nox_guard_size) overflow = true;   /* a fiber's */
    if (overflow) {
        nox_crash_write("panic: stack overflow\n");
    } else {
        char msg[80];
        snprintf(msg, sizeof msg, "panic: %s at address 0x%llx\n",
                 sig == SIGBUS ? "bus error" : "segmentation fault", (unsigned long long)at);
        nox_crash_write(msg);
    }
    exit(NOX_PANIC_EXIT);                 /* as a panic: runs atexit, which flushes print's buffer */
}
/* the handler runs on a stack of its own, one per thread, so that it
   works after an overflow (std.thread sets it up for the threads it starts,
   through nox_rt_thread_start) */
static NOX_UNUSED void nox_crash_thread_init(void *stack_top) {
    static _Thread_local char alt[65536];
    nox_stack_top = (uintptr_t)stack_top;
    stack_t ss = {0};
    ss.ss_sp = alt;
    ss.ss_size = sizeof alt;
    sigaltstack(&ss, NULL);
}
static void nox_crash_init(void *stack_top) {
    struct rlimit rl;
    if (getrlimit(RLIMIT_STACK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) nox_stack_size = (size_t)rl.rlim_cur;
    nox_crash_thread_init(stack_top);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = nox_on_crash;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
}
#elif defined(NOX_CRASH_HANDLER) && !defined(NOX_NO_CRASH_HANDLER) && defined(_WIN32)
/* the few Win32 declarations needed, without <windows.h> and its macros
   (`small`, `near`, `min`...), which would clash with generated names */
typedef struct nox_w32_record {
    uint32_t code, flags;
    struct nox_w32_record *next;
    void *address;
    uint32_t count;
    uintptr_t info[15];
} nox_w32_record;
typedef struct { nox_w32_record *record; void *context; } nox_w32_pointers;
typedef long (__attribute__((stdcall)) *nox_w32_filter)(nox_w32_pointers *);
extern nox_w32_filter __attribute__((stdcall)) nox_w32_set_filter(nox_w32_filter) __asm__(NOX_SYM("SetUnhandledExceptionFilter"));
extern int __attribute__((stdcall)) nox_w32_stack_guarantee(unsigned long *) __asm__(NOX_SYM("SetThreadStackGuarantee"));
#define NOX_W32_STACK_OVERFLOW 0xC00000FDu
#define NOX_W32_ACCESS_VIOLATION 0xC0000005u
static long __attribute__((stdcall)) nox_on_crash(nox_w32_pointers *e) {
    static volatile long crashing;
    uint32_t code = e->record->code;
    if (code != NOX_W32_STACK_OVERFLOW && code != NOX_W32_ACCESS_VIOLATION) return 0;  /* EXCEPTION_CONTINUE_SEARCH */
    if (__atomic_exchange_n(&crashing, 1, __ATOMIC_SEQ_CST)) _Exit(NOX_PANIC_EXIT);
    if (code == NOX_W32_STACK_OVERFLOW) {
        fputs("panic: stack overflow\n", stderr);
    } else {
        fprintf(stderr, "panic: segmentation fault at address 0x%llx\n", (unsigned long long)e->record->info[1]);
    }
    fflush(stderr);
    exit(NOX_PANIC_EXIT);                 /* as a panic: runs atexit, which flushes print's buffer */
}
static NOX_UNUSED void nox_crash_thread_init(void *stack_top) {
    (void)stack_top;
    unsigned long reserve = 65536;        /* room for the handler after an overflow */
    nox_w32_stack_guarantee(&reserve);
}
static void nox_crash_init(void *stack_top) {
    nox_crash_thread_init(stack_top);
    nox_w32_set_filter(nox_on_crash);
}
#else
static NOX_UNUSED void nox_crash_thread_init(void *stack_top) { (void)stack_top; }
static NOX_UNUSED void nox_crash_init(void *stack_top) { (void)stack_top; }
#endif
/* std.stream.Evented, switching fibers: the guard page below the stack
   that runs next (none: 0), for the crash handler */
#if defined(__GNUC__) && !defined(_WIN32)
__attribute__((weak))
#endif
void nox_rt_fiber_guard(void *at, size_t size) {
#if defined(NOX_CRASH_HANDLER) && !defined(NOX_NO_CRASH_HANDLER) && (defined(__unix__) || defined(__APPLE__))
    nox_guard_at = (uintptr_t)at;
    nox_guard_size = size;
#else
    (void)at; (void)size;
#endif
}

/* called first by every thread std.thread starts (an `extern` there):
   the crash handler's stack for that thread */
/* std.panic while it prints a panic (the printing failed): stops at once,
   without flushing or atexit procedures, which may be what failed */
#if defined(__GNUC__) && !defined(_WIN32)
__attribute__((weak))
#endif
NOX_NORETURN void nox_rt_panic_again(void) {
    fputs("panic: another panic while printing one\n", stderr);
    _Exit(NOX_PANIC_EXIT);
}

#if defined(__GNUC__) && !defined(_WIN32)
__attribute__((weak))
#endif
void nox_rt_thread_start(void) {
    char here;
    nox_crash_thread_init(&here);
}

/* std.heap.DebugAllocator: memory the program may not touch (freed, held
   back), may write but not read yet (just allocated: undefined), or may
   use again (defined). Told to AddressSanitizer when it watches the
   program, and to Valgrind's memcheck in debug and safe builds when its
   header is installed; nothing otherwise. */
#if defined(__SANITIZE_ADDRESS__)
#define NOX_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define NOX_ASAN 1
#endif
#endif
#if defined(NOX_ASAN)
void __asan_poison_memory_region(void const volatile *addr, size_t size);
void __asan_unpoison_memory_region(void const volatile *addr, size_t size);
#elif defined(NOX_CHECKED) && defined(__has_include)
#if __has_include(<valgrind/memcheck.h>)
#include <valgrind/memcheck.h>
#define NOX_VALGRIND 1
#endif
#endif
#if defined(__GNUC__) && !defined(_WIN32)
__attribute__((weak))
#endif
void nox_rt_mark_freed(void *p, size_t n) {
#if defined(NOX_ASAN)
    __asan_poison_memory_region(p, n);
#elif defined(NOX_VALGRIND)
    (void)VALGRIND_MAKE_MEM_NOACCESS(p, n);
#else
    (void)p; (void)n;
#endif
}
#if defined(__GNUC__) && !defined(_WIN32)
__attribute__((weak))
#endif
void nox_rt_mark_undefined(void *p, size_t n) {
#if defined(NOX_ASAN)
    __asan_unpoison_memory_region(p, n);
#elif defined(NOX_VALGRIND)
    (void)VALGRIND_MAKE_MEM_UNDEFINED(p, n);
#else
    (void)p; (void)n;
#endif
}
#if defined(__GNUC__) && !defined(_WIN32)
__attribute__((weak))
#endif
void nox_rt_mark_defined(void *p, size_t n) {
#if defined(NOX_ASAN)
    __asan_unpoison_memory_region(p, n);
#elif defined(NOX_VALGRIND)
    (void)VALGRIND_MAKE_MEM_DEFINED(p, n);
#else
    (void)p; (void)n;
#endif
}

/* whether [a, a+an) and [b, b+bn) share a byte (noalias checks) */
static NOX_UNUSED bool nox_overlaps(const void *a, size_t an, const void *b, size_t bn) {
    uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return an && bn && x < y + bn && y < x + an;
}

static NOX_UNUSED size_t nox_check_index(size_t i, size_t len, const char *loc) {
    if (i >= len) {
        char msg[96];
        snprintf(msg, sizeof msg, "index out of bounds: index %zu, length %zu", i, len);
        nox_panic(msg, loc);
    }
    return i;
}

static NOX_UNUSED void nox_check_slice(size_t lo, size_t hi, size_t len, const char *loc) {
    if (lo > hi || hi > len) {
        char msg[128];
        snprintf(msg, sizeof msg, "slice bounds out of range: [%zu..%zu] with length %zu", lo, hi, len);
        nox_panic(msg, loc);
    }
}

static NOX_UNUSED void nox_check_vec_len(size_t len, size_t want, const char *loc) {
    if (len != want) {
        char msg[96];
        snprintf(msg, sizeof msg, "slice of length %zu for a vector of %zu items", len, want);
        nox_panic(msg, loc);
    }
}

/* A pointer to a zero-sized type (`*struct { }`, `*()`): no bits, like
   what it points to (Zig's rule). Reading through one reads nothing; the
   compiler uses nox_zst as the address where C needs one. */
typedef struct { } nox_zptr;
static NOX_UNUSED _Alignas(16) char nox_zst[1];

/* Error return trace (debug and safe builds): where an error was returned,
   then each `try` that passed it on. An error handled without `try` drops
   what its call recorded. */
#define NOX_TRACE_MAX 32
static const char *nox_trace[NOX_TRACE_MAX];
static size_t nox_trace_len;

static NOX_UNUSED void nox_trace_push(const char *loc) {
    if (nox_trace_len < NOX_TRACE_MAX) nox_trace[nox_trace_len] = loc;
    nox_trace_len++;
}

static NOX_UNUSED void nox_trace_print(void) {
    if (nox_trace_len == 0) return;
    fprintf(stderr, "error return trace:\n");
    size_t n = nox_trace_len < NOX_TRACE_MAX ? nox_trace_len : NOX_TRACE_MAX;
    for (size_t i = 0; i < n; i++) fprintf(stderr, "    at %s\n", nox_trace[i] ? nox_trace[i] : "?");
    if (nox_trace_len > n) fprintf(stderr, "    ... and %zu more\n", nox_trace_len - n);
}

static NOX_UNUSED void *nox_xalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) nox_panic("out of memory", NULL);
    return p;
}

static NOX_UNUSED bool nox_str_eq(nox_str a, nox_str b) {
    return a.len == b.len && (a.len == 0 || memcmp(a.ptr, b.ptr, a.len) == 0);
}
