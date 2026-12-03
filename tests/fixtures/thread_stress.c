/* Thread-safety stress test for a CUDA driver interposer (C or Rust build).
 *
 * Loads the interposer given on the command line and runs THREADS threads
 * that each repeat: allocate, write a thread-unique pattern, read it back,
 * free; create/record/destroy an event; create/destroy a stream. In a
 * single thread none of these calls can fail (at most THREADS allocations,
 * streams and events are live at once, far below the table sizes), so any
 * failure or wrong read-back is a race.
 *
 * Build: clang -O2 thread_stress.c -o thread_stress.exe        (Windows)
 *        gcc -O2 thread_stress.c -o thread_stress -ldl -pthread (Linux)
 * Run:   thread_stress <interposer.dll|.so> [threads] [iterations]
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
typedef HMODULE lib_t;
#define LOAD(p) LoadLibraryA(p)
#define SYM(l, n) ((void *)GetProcAddress(l, n))
#else
#include <dlfcn.h>
#include <pthread.h>
typedef void *lib_t;
#define LOAD(p) dlopen(p, RTLD_NOW | RTLD_LOCAL)
#define SYM(l, n) dlsym(l, n)
#endif

typedef int (*init_fn)(unsigned);
typedef int (*alloc_fn)(uint64_t *, size_t);
typedef int (*free_fn)(uint64_t);
typedef int (*htod_fn)(uint64_t, const void *, size_t);
typedef int (*dtoh_fn)(void *, uint64_t, size_t);
typedef int (*screate_fn)(void **, unsigned);
typedef int (*sdestroy_fn)(void *);
typedef int (*ecreate_fn)(void **, unsigned);
typedef int (*erecord_fn)(void *, void *);
typedef int (*edestroy_fn)(void *);

static alloc_fn p_alloc;
static free_fn p_free;
static htod_fn p_htod;
static dtoh_fn p_dtoh;
static screate_fn p_screate;
static sdestroy_fn p_sdestroy;
static ecreate_fn p_ecreate;
static erecord_fn p_erecord;
static edestroy_fn p_edestroy;
static int g_iters = 20000;

typedef struct {
    int id;
    long failures;      /* any call that returned non-zero */
    long bad_readback;  /* read back someone else's bytes */
} worker_t;

#define BUF 64

static void run_worker(worker_t *w) {
    unsigned char out[BUF], in[BUF];
    for (int it = 0; it < g_iters; ++it) {
        uint64_t d = 0;
        memset(out, (w->id * 37 + it) & 0xFF, BUF);
        if (p_alloc(&d, BUF) != 0) { w->failures++; continue; }
        if (p_htod(d, out, BUF) != 0) w->failures++;
        memset(in, 0, BUF);
        if (p_dtoh(in, d, BUF) != 0) w->failures++;
        else if (memcmp(in, out, BUF) != 0) w->bad_readback++;
        if (p_free(d) != 0) w->failures++;

        void *ev = NULL, *st = NULL;
        if (p_ecreate(&ev, 0) != 0) w->failures++;
        else {
            if (p_erecord(ev, NULL) != 0) w->failures++;
            if (p_edestroy(ev) != 0) w->failures++;
        }
        if (p_screate(&st, 0) != 0) w->failures++;
        else if (p_sdestroy(st) != 0) w->failures++;
    }
}

#ifdef _WIN32
static DWORD WINAPI thread_main(LPVOID arg) { run_worker((worker_t *)arg); return 0; }
#else
static void *thread_main(void *arg) { run_worker((worker_t *)arg); return NULL; }
#endif

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <interposer> [threads] [iterations]\n", argv[0]);
        return 2;
    }
    int threads = argc > 2 ? atoi(argv[2]) : 8;
    if (argc > 3) g_iters = atoi(argv[3]);
    if (threads < 1 || threads > 64) threads = 8;
    lib_t lib = LOAD(argv[1]);
    if (!lib) { fprintf(stderr, "cannot load %s\n", argv[1]); return 2; }
    init_fn p_init = (init_fn)SYM(lib, "cuInit");
    p_alloc = (alloc_fn)SYM(lib, "cuMemAlloc_v2");
    p_free = (free_fn)SYM(lib, "cuMemFree_v2");
    p_htod = (htod_fn)SYM(lib, "cuMemcpyHtoD_v2");
    p_dtoh = (dtoh_fn)SYM(lib, "cuMemcpyDtoH_v2");
    p_screate = (screate_fn)SYM(lib, "cuStreamCreate");
    p_sdestroy = (sdestroy_fn)SYM(lib, "cuStreamDestroy_v2");
    p_ecreate = (ecreate_fn)SYM(lib, "cuEventCreate");
    p_erecord = (erecord_fn)SYM(lib, "cuEventRecord");
    p_edestroy = (edestroy_fn)SYM(lib, "cuEventDestroy_v2");
    if (!p_init || !p_alloc || !p_free || !p_htod || !p_dtoh || !p_screate || !p_sdestroy ||
        !p_ecreate || !p_erecord || !p_edestroy) {
        fprintf(stderr, "missing export\n");
        return 2;
    }
    p_init(0);

    worker_t w[64];
#ifdef _WIN32
    HANDLE h[64];
    for (int i = 0; i < threads; ++i) {
        w[i] = (worker_t){i, 0, 0};
        h[i] = CreateThread(NULL, 0, thread_main, &w[i], 0, NULL);
    }
    WaitForMultipleObjects((DWORD)threads, h, TRUE, INFINITE);
#else
    pthread_t h[64];
    for (int i = 0; i < threads; ++i) {
        w[i] = (worker_t){i, 0, 0};
        pthread_create(&h[i], NULL, thread_main, &w[i]);
    }
    for (int i = 0; i < threads; ++i) pthread_join(h[i], NULL);
#endif
    long fails = 0, bad = 0;
    for (int i = 0; i < threads; ++i) { fails += w[i].failures; bad += w[i].bad_readback; }
    printf("threads=%d iterations=%d failed_calls=%ld bad_readbacks=%ld\n", threads, g_iters, fails, bad);
    return (fails || bad) ? 1 : 0;
}
