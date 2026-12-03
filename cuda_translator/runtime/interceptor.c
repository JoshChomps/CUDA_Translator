/**
 * CUDA Driver API Interceptor Library (nvcuda.dll / libcuda.so drop-in replacement).
 * Intercepts application calls to CUDA Driver API and redirects them to the CUDA_Translator engine.
 * Hardened with recursive cuGetProcAddress_v2 routing and re-entrancy depth guards.
 */

#define _GNU_SOURCE
#include "include/cuda.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define EXPORT_API CUDAAPI
#else
#include <dlfcn.h>
#include <pthread.h>
#include <time.h>
#define EXPORT_API CUDAAPI
#endif

// Re-entrancy depth guard to prevent interposer recursion loops
#if defined(_MSC_VER)
static __declspec(thread) int g_reentrancy_depth = 0;
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
static _Thread_local int g_reentrancy_depth = 0;
#elif defined(__GNUC__) || defined(__clang__)
static __thread int g_reentrancy_depth = 0;
#else
static int g_reentrancy_depth = 0;
#endif

// Downstream real driver handle (optional pass-through or translation redirect)
static void* g_downstream_handle = NULL;
static int g_initialized = 0;

#define MAX_TRACKED_ALLOCS 1024
#define MAX_TRACKED_STREAMS 256
#define MAX_TRACKED_EVENTS 256
#define MAX_TRACKED_CTXS 64
#define MAX_VMM_PHYS 128
#define MAX_VMM_RES 64
#define MAX_VMM_MAPS 16
#define MAX_GRAPHS 64
#define MAX_GRAPH_EXECS 64
#define VMM_GRANULARITY 65536ULL
#define STREAM_MAGIC 0x5354524Du
#define EVENT_MAGIC 0x45564E54u
#define CTX_MAGIC 0x43545831u
#define PRIMARY_CTX_HANDLE ((uintptr_t)0x1000C000ULL)
#define CTX_HANDLE_BASE ((uintptr_t)0x1000C001ULL)
#define GRAPH_MAGIC 0x47525048u
#define EXEC_MAGIC 0x47455845u

typedef struct {
    CUdeviceptr base;
    size_t requested_bytes;
    size_t aligned_bytes;
    int in_use;
    int is_host;
    int is_managed;
} TrackedAlloc;

struct CUctx_st {
    uint32_t magic;
    int in_use;
    int dev;
    unsigned int flags;
};

struct CUstream_st {
    uint32_t magic;
    int in_use;
    unsigned int flags;
    uint64_t id;
};

struct CUevent_st {
    uint32_t magic;
    int in_use;
    int recorded;
    unsigned int flags;
    uint64_t timestamp_ns;
};

typedef struct {
    int in_use;
    int user_released;
    int refcount;
    size_t size;
    uint8_t *backing;
} VmmPhysAlloc;

typedef struct {
    int in_use;
    CUdeviceptr va_start;
    size_t size;
    int handle_idx;
    size_t phys_offset;
    unsigned int access_flags;
} VmmMapping;

typedef struct {
    int in_use;
    CUdeviceptr va_base;
    size_t size;
    VmmMapping maps[MAX_VMM_MAPS];
} VmmReservation;

struct CUgraph_st {
    uint32_t magic;
    int in_use;
    unsigned int flags;
    int node_count;
};

struct CUgraphExec_st {
    uint32_t magic;
    int in_use;
    int node_count;
};

static TrackedAlloc g_alloc_table[MAX_TRACKED_ALLOCS];
static struct CUstream_st g_stream_table[MAX_TRACKED_STREAMS];
static int g_stream_capturing[MAX_TRACKED_STREAMS];
static CUgraph g_stream_capture_graph[MAX_TRACKED_STREAMS];
static struct CUevent_st g_event_table[MAX_TRACKED_EVENTS];
static struct CUctx_st g_ctx_table[MAX_TRACKED_CTXS];
static CUcontext g_ctx_stack[MAX_TRACKED_CTXS];
static int g_ctx_stack_top = 0;
static struct CUctx_st g_primary_ctx;
static int g_primary_ctx_refcount = 0;
static unsigned int g_primary_ctx_flags = 0;
static VmmPhysAlloc g_vmm_phys[MAX_VMM_PHYS];
static VmmReservation g_vmm_res[MAX_VMM_RES];
static struct CUgraph_st g_graph_table[MAX_GRAPHS];
static struct CUgraphExec_st g_exec_table[MAX_GRAPH_EXECS];
static uint64_t g_next_stream_id = 1;

// One lock serializes every call that reads or writes the tables below, so the
// interposer is safe to call from several host threads (as CUDA allows).
#ifdef _WIN32
static SRWLOCK g_state_lock = SRWLOCK_INIT;
#define STATE_LOCK() AcquireSRWLockExclusive(&g_state_lock)
#define STATE_UNLOCK() ReleaseSRWLockExclusive(&g_state_lock)
#else
static pthread_mutex_t g_state_lock = PTHREAD_MUTEX_INITIALIZER;
#define STATE_LOCK() pthread_mutex_lock(&g_state_lock)
#define STATE_UNLOCK() pthread_mutex_unlock(&g_state_lock)
#endif

static uint64_t monotonic_time_ns(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, counter;
    if (QueryPerformanceFrequency(&freq) && QueryPerformanceCounter(&counter) && freq.QuadPart > 0) {
        return (uint64_t)(((double)counter.QuadPart * 1000000000.0) / (double)freq.QuadPart);
    }
    return (uint64_t)GetTickCount64() * 1000000ULL;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
    }
    return 0ULL;
#endif
}

static struct CUstream_st* validate_stream(CUstream hStream, int allow_default) {
    if (!hStream) {
        return allow_default ? (struct CUstream_st*)(uintptr_t)1 : NULL;
    }
    uintptr_t ptr = (uintptr_t)hStream;
    uintptr_t lo = (uintptr_t)&g_stream_table[0];
    uintptr_t hi = (uintptr_t)&g_stream_table[MAX_TRACKED_STREAMS];
    if (ptr < lo || ptr >= hi) return NULL;
    if ((ptr - lo) % sizeof(struct CUstream_st) != 0) return NULL;
    if (hStream->magic != STREAM_MAGIC || !hStream->in_use) return NULL;
    return hStream;
}

static struct CUevent_st* validate_event(CUevent hEvent) {
    if (!hEvent) return NULL;
    uintptr_t ptr = (uintptr_t)hEvent;
    uintptr_t lo = (uintptr_t)&g_event_table[0];
    uintptr_t hi = (uintptr_t)&g_event_table[MAX_TRACKED_EVENTS];
    if (ptr < lo || ptr >= hi) return NULL;
    if ((ptr - lo) % sizeof(struct CUevent_st) != 0) return NULL;
    if (hEvent->magic != EVENT_MAGIC || !hEvent->in_use) return NULL;
    return hEvent;
}

static TrackedAlloc* find_tracked_alloc(CUdeviceptr dptr, size_t *out_offset) {
    if (!dptr) return NULL;
    for (int i = 0; i < MAX_TRACKED_ALLOCS; ++i) {
        if (g_alloc_table[i].in_use) {
            CUdeviceptr base = g_alloc_table[i].base;
            size_t size = g_alloc_table[i].requested_bytes;
            if (dptr >= base && (size_t)(dptr - base) < size) {
                if (out_offset) *out_offset = (size_t)(dptr - base);
                return &g_alloc_table[i];
            }
        }
    }
    return NULL;
}

static TrackedAlloc* find_exact_alloc(CUdeviceptr base) {
    if (!base) return NULL;
    for (int i = 0; i < MAX_TRACKED_ALLOCS; ++i) {
        if (g_alloc_table[i].in_use && g_alloc_table[i].base == base) {
            return &g_alloc_table[i];
        }
    }
    return NULL;
}

static VmmReservation* find_vmm_res(CUdeviceptr addr) {
    if (!addr) return NULL;
    for (int i = 0; i < MAX_VMM_RES; ++i) {
        if (g_vmm_res[i].in_use) {
            CUdeviceptr lo = g_vmm_res[i].va_base;
            if (addr >= lo && (size_t)(addr - lo) < g_vmm_res[i].size) {
                return &g_vmm_res[i];
            }
        }
    }
    return NULL;
}

static int vmm_validate_range(CUdeviceptr addr, size_t byte_count, int need_write) {
    VmmReservation *res = find_vmm_res(addr);
    if (!res) return 0;
    if ((size_t)(addr - res->va_base) > res->size || byte_count > (res->size - (size_t)(addr - res->va_base))) {
        return 0;
    }
    size_t cur_off = 0;
    while (cur_off < byte_count) {
        CUdeviceptr cur = addr + cur_off;
        VmmMapping *found = NULL;
        for (int i = 0; i < MAX_VMM_MAPS; ++i) {
            VmmMapping *m = &res->maps[i];
            if (m->in_use && cur >= m->va_start && (size_t)(cur - m->va_start) < m->size) {
                found = m;
                break;
            }
        }
        if (!found) return 0;
        if (need_write && found->access_flags != CU_MEM_ACCESS_FLAGS_PROT_READWRITE) return 0;
        if (!need_write && found->access_flags < CU_MEM_ACCESS_FLAGS_PROT_READ) return 0;
        if (found->handle_idx < 0 || found->handle_idx >= MAX_VMM_PHYS || !g_vmm_phys[found->handle_idx].in_use) return 0;
        size_t avail = found->size - (size_t)(cur - found->va_start);
        size_t step = (byte_count - cur_off) < avail ? (byte_count - cur_off) : avail;
        cur_off += step;
    }
    return 1;
}

static CUresult vmm_write_from_host(CUdeviceptr addr, const void *srcHost, size_t byte_count) {
    if (!vmm_validate_range(addr, byte_count, 1)) return CUDA_ERROR_ILLEGAL_ADDRESS;
    VmmReservation *res = find_vmm_res(addr);
    const uint8_t *src = (const uint8_t *)srcHost;
    size_t cur_off = 0;
    while (cur_off < byte_count) {
        CUdeviceptr cur = addr + cur_off;
        for (int i = 0; i < MAX_VMM_MAPS; ++i) {
            VmmMapping *m = &res->maps[i];
            if (m->in_use && cur >= m->va_start && (size_t)(cur - m->va_start) < m->size) {
                size_t in_map = (size_t)(cur - m->va_start);
                size_t avail = m->size - in_map;
                size_t step = (byte_count - cur_off) < avail ? (byte_count - cur_off) : avail;
                memcpy(g_vmm_phys[m->handle_idx].backing + m->phys_offset + in_map, src + cur_off, step);
                cur_off += step;
                break;
            }
        }
    }
    return CUDA_SUCCESS;
}

static CUresult vmm_read_to_host(void *dstHost, CUdeviceptr addr, size_t byte_count) {
    if (!vmm_validate_range(addr, byte_count, 0)) return CUDA_ERROR_ILLEGAL_ADDRESS;
    VmmReservation *res = find_vmm_res(addr);
    uint8_t *dst = (uint8_t *)dstHost;
    size_t cur_off = 0;
    while (cur_off < byte_count) {
        CUdeviceptr cur = addr + cur_off;
        for (int i = 0; i < MAX_VMM_MAPS; ++i) {
            VmmMapping *m = &res->maps[i];
            if (m->in_use && cur >= m->va_start && (size_t)(cur - m->va_start) < m->size) {
                size_t in_map = (size_t)(cur - m->va_start);
                size_t avail = m->size - in_map;
                size_t step = (byte_count - cur_off) < avail ? (byte_count - cur_off) : avail;
                memcpy(dst + cur_off, g_vmm_phys[m->handle_idx].backing + m->phys_offset + in_map, step);
                cur_off += step;
                break;
            }
        }
    }
    return CUDA_SUCCESS;
}

static int ctx_slot_of(CUcontext ctx) {
    if (!ctx) return -1;
    uintptr_t p = (uintptr_t)ctx;
    if (p == PRIMARY_CTX_HANDLE) {
        return (g_primary_ctx.magic == CTX_MAGIC && g_primary_ctx.in_use) ? -2 : -1;
    }
    if (p < CTX_HANDLE_BASE || p >= CTX_HANDLE_BASE + MAX_TRACKED_CTXS) return -1;
    int idx = (int)(p - CTX_HANDLE_BASE);
    if (g_ctx_table[idx].magic == CTX_MAGIC && g_ctx_table[idx].in_use) return idx;
    return -1;
}

static int validate_ctx_ptr(CUcontext ctx) {
    return ctx_slot_of(ctx) != -1;
}

static void* load_downstream_symbol(const char* name) {
#ifdef _WIN32
    if (!g_downstream_handle) {
        g_downstream_handle = LoadLibraryA("nvcuda_real.dll");
    }
    if (g_downstream_handle) {
        return (void*)GetProcAddress((HMODULE)g_downstream_handle, name);
    }
#else
    if (!g_downstream_handle) {
        g_downstream_handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    }
    if (g_downstream_handle) {
        return dlsym(g_downstream_handle, name);
    }
#endif
    return NULL;
}

// ==============================================================================
// Driver API Implementations
// ==============================================================================

static CUresult cuInit_unlocked(unsigned int Flags) {
    if (Flags != 0) return CUDA_ERROR_INVALID_VALUE;
    if (g_reentrancy_depth++ == 0 && !g_initialized) {
        printf("[CUDA_Translator] Intercepted cuInit(Flags=%u)\n", Flags);
    }
    g_initialized = 1;
    g_reentrancy_depth--;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuInit(unsigned int Flags) {
    STATE_LOCK();
    CUresult r = cuInit_unlocked(Flags);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuDriverGetVersion(int *driverVersion) {
    if (!driverVersion) return CUDA_ERROR_INVALID_VALUE;
    *driverVersion = 12040;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuDeviceGetCount(int *count) {
    if (!count) return CUDA_ERROR_INVALID_VALUE;
    *count = 1;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    if (!device) return CUDA_ERROR_INVALID_VALUE;
    if (ordinal != 0) return CUDA_ERROR_INVALID_DEVICE;
    *device = ordinal;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
    (void)dev;
    if (!name || len <= 0) return CUDA_ERROR_INVALID_VALUE;
    const char *dev_name = "CUDA_Translator Virtualized Accelerator (Vulkan/ROCm)";
    strncpy(name, dev_name, (size_t)(len - 1));
    name[len - 1] = '\0';
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuDeviceTotalMem(size_t *bytes, CUdevice dev) {
    if (!bytes) return CUDA_ERROR_INVALID_VALUE;
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    *bytes = (size_t)8ULL * 1024ULL * 1024ULL * 1024ULL;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
    return cuDeviceTotalMem(bytes, dev);
}

EXPORT_API CUresult cuDeviceGetAttribute(int *pi, int attrib, CUdevice dev) {
    (void)dev;
    if (!pi) return CUDA_ERROR_INVALID_VALUE;
    switch (attrib) {
        case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:
            *pi = 64;
            return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID:
            *pi = 0x2204; // Emulated device identifier
            return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_WARP_SIZE:
            *pi = 32;
            return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR:
            *pi = 1536;
            return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:
            *pi = 8;
            return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR:
            *pi = 0;
            return CUDA_SUCCESS;
        default:
            *pi = 0;
            return CUDA_SUCCESS;
    }
}

EXPORT_API CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    STATE_LOCK();
    if (g_primary_ctx_refcount == 0) {
        g_primary_ctx.magic = CTX_MAGIC;
        g_primary_ctx.in_use = 1;
        g_primary_ctx.dev = dev;
        g_primary_ctx.flags = g_primary_ctx_flags;
    }
    g_primary_ctx_refcount++;
    CUcontext h = (CUcontext)PRIMARY_CTX_HANDLE;
    if (g_ctx_stack_top < MAX_TRACKED_CTXS &&
        (g_ctx_stack_top == 0 || g_ctx_stack[g_ctx_stack_top - 1] != h)) {
        g_ctx_stack[g_ctx_stack_top++] = h;
    }
    *pctx = h;
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuDevicePrimaryCtxRelease(CUdevice dev) {
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    STATE_LOCK();
    if (g_primary_ctx_refcount > 0) {
        g_primary_ctx_refcount--;
        if (g_primary_ctx_refcount == 0) {
            g_primary_ctx.in_use = 0;
            g_primary_ctx.magic = 0;
            CUcontext h = (CUcontext)PRIMARY_CTX_HANDLE;
            int w = 0;
            for (int i = 0; i < g_ctx_stack_top; ++i) {
                if (g_ctx_stack[i] != h) g_ctx_stack[w++] = g_ctx_stack[i];
            }
            g_ctx_stack_top = w;
        }
    }
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuDevicePrimaryCtxRelease_v2(CUdevice dev) {
    return cuDevicePrimaryCtxRelease(dev);
}

EXPORT_API CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags, int *active) {
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    STATE_LOCK();
    if (flags) *flags = g_primary_ctx_flags;
    if (active) *active = (g_primary_ctx_refcount > 0) ? 1 : 0;
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuCtxCreate(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    STATE_LOCK();
    CUcontext created = NULL;
    for (int i = 0; i < MAX_TRACKED_CTXS; ++i) {
        if (!g_ctx_table[i].in_use) {
            g_ctx_table[i].magic = CTX_MAGIC;
            g_ctx_table[i].in_use = 1;
            g_ctx_table[i].dev = dev;
            g_ctx_table[i].flags = flags;
            created = (CUcontext)(CTX_HANDLE_BASE + (uintptr_t)i);
            break;
        }
    }
    if (!created) {
        STATE_UNLOCK();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    if (g_ctx_stack_top < MAX_TRACKED_CTXS) {
        g_ctx_stack[g_ctx_stack_top++] = created;
    }
    *pctx = created;
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    return cuCtxCreate(pctx, flags, dev);
}

EXPORT_API CUresult cuCtxDestroy(CUcontext ctx) {
    if (!ctx) return CUDA_ERROR_INVALID_VALUE;
    STATE_LOCK();
    int slot = ctx_slot_of(ctx);
    if (slot < 0) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    g_ctx_table[slot].in_use = 0;
    g_ctx_table[slot].magic = 0;
    int w = 0;
    for (int i = 0; i < g_ctx_stack_top; ++i) {
        if (g_ctx_stack[i] != ctx) g_ctx_stack[w++] = g_ctx_stack[i];
    }
    g_ctx_stack_top = w;
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuCtxDestroy_v2(CUcontext ctx) {
    return cuCtxDestroy(ctx);
}

EXPORT_API CUresult cuCtxPushCurrent(CUcontext ctx) {
    STATE_LOCK();
    if (!validate_ctx_ptr(ctx) || g_ctx_stack_top >= MAX_TRACKED_CTXS) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    g_ctx_stack[g_ctx_stack_top++] = ctx;
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuCtxPushCurrent_v2(CUcontext ctx) {
    return cuCtxPushCurrent(ctx);
}

EXPORT_API CUresult cuCtxPopCurrent(CUcontext *pctx) {
    STATE_LOCK();
    if (g_ctx_stack_top <= 0) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    CUcontext popped = g_ctx_stack[--g_ctx_stack_top];
    if (pctx) *pctx = popped;
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuCtxPopCurrent_v2(CUcontext *pctx) {
    return cuCtxPopCurrent(pctx);
}

EXPORT_API CUresult cuCtxSetCurrent(CUcontext ctx) {
    STATE_LOCK();
    if (!ctx) {
        if (g_ctx_stack_top > 0) g_ctx_stack_top--;
        STATE_UNLOCK();
        return CUDA_SUCCESS;
    }
    if (!validate_ctx_ptr(ctx)) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    if (g_ctx_stack_top > 0) {
        g_ctx_stack[g_ctx_stack_top - 1] = ctx;
    } else {
        g_ctx_stack[g_ctx_stack_top++] = ctx;
    }
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuCtxGetCurrent(CUcontext *pctx) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    STATE_LOCK();
    *pctx = (g_ctx_stack_top > 0) ? g_ctx_stack[g_ctx_stack_top - 1] : NULL;
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuCtxGetStreamPriorityRange(int *leastPriority, int *greatestPriority) {
    if (leastPriority) *leastPriority = 0;
    if (greatestPriority) *greatestPriority = -2;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuCtxSynchronize(void) {
    return CUDA_SUCCESS;
}

static CUresult cuMemAlloc_unlocked(CUdeviceptr *dptr, size_t bytesize) {
    if (!dptr || bytesize == 0 || bytesize > (SIZE_MAX - 255)) return CUDA_ERROR_INVALID_VALUE;

    TrackedAlloc *slot = NULL;
    for (int i = 0; i < MAX_TRACKED_ALLOCS; ++i) {
        if (!g_alloc_table[i].in_use) {
            slot = &g_alloc_table[i];
            break;
        }
    }
    if (!slot) return CUDA_ERROR_OUT_OF_MEMORY;

    // 256-byte aligned allocation
    size_t aligned_size = (bytesize + 255) & ~((size_t)255);
    void *ptr = malloc(aligned_size);
    if (!ptr) return CUDA_ERROR_OUT_OF_MEMORY;
    memset(ptr, 0, aligned_size);
    *dptr = (CUdeviceptr)(uintptr_t)ptr;
    slot->base = *dptr;
    slot->requested_bytes = bytesize;
    slot->aligned_bytes = aligned_size;
    slot->in_use = 1;
    slot->is_host = 0;
    slot->is_managed = 0;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuMemAlloc(CUdeviceptr *dptr, size_t bytesize) {
    STATE_LOCK();
    CUresult r = cuMemAlloc_unlocked(dptr, bytesize);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) {
    return cuMemAlloc(dptr, bytesize);
}

EXPORT_API CUresult cuMemAllocHost(void **pp, size_t bytesize) {
    if (!pp) return CUDA_ERROR_INVALID_VALUE;
    CUdeviceptr dptr = 0;
    STATE_LOCK();
    CUresult r = cuMemAlloc_unlocked(&dptr, bytesize);
    if (r == CUDA_SUCCESS) {
        TrackedAlloc *e = find_exact_alloc(dptr);
        if (e) e->is_host = 1;
        *pp = (void*)(uintptr_t)dptr;
    }
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuMemAllocHost_v2(void **pp, size_t bytesize) {
    return cuMemAllocHost(pp, bytesize);
}

EXPORT_API CUresult cuMemAllocManaged(CUdeviceptr *dptr, size_t bytesize, unsigned int flags) {
    (void)flags;
    STATE_LOCK();
    CUresult r = cuMemAlloc_unlocked(dptr, bytesize);
    if (r == CUDA_SUCCESS) {
        TrackedAlloc *e = find_exact_alloc(*dptr);
        if (e) e->is_managed = 1;
    }
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuMemAllocAsync(CUdeviceptr *dptr, size_t bytesize, CUstream hStream) {
    STATE_LOCK();
    if (!validate_stream(hStream, 1)) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUresult r = cuMemAlloc_unlocked(dptr, bytesize);
    STATE_UNLOCK();
    return r;
}

static CUresult cuMemFree_unlocked(CUdeviceptr dptr) {
    TrackedAlloc *entry = find_exact_alloc(dptr);
    if (!entry) return CUDA_ERROR_INVALID_VALUE;
    entry->in_use = 0;
    entry->base = 0;
    entry->requested_bytes = 0;
    entry->aligned_bytes = 0;
    entry->is_host = 0;
    entry->is_managed = 0;
    free((void*)(uintptr_t)dptr);
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuMemFree(CUdeviceptr dptr) {
    STATE_LOCK();
    CUresult r = cuMemFree_unlocked(dptr);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuMemFree_v2(CUdeviceptr dptr) {
    return cuMemFree(dptr);
}

EXPORT_API CUresult cuMemFreeHost(void *p) {
    STATE_LOCK();
    TrackedAlloc *entry = find_exact_alloc((CUdeviceptr)(uintptr_t)p);
    if (!entry || !entry->is_host) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUresult r = cuMemFree_unlocked((CUdeviceptr)(uintptr_t)p);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuMemFreeAsync(CUdeviceptr dptr, CUstream hStream) {
    STATE_LOCK();
    if (!validate_stream(hStream, 1)) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUresult r = cuMemFree_unlocked(dptr);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuMemGetInfo(size_t *free_bytes, size_t *total_bytes) {
    const size_t total = (size_t)8ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t used = 0;
    STATE_LOCK();
    for (int i = 0; i < MAX_TRACKED_ALLOCS; ++i) {
        if (g_alloc_table[i].in_use) used += g_alloc_table[i].requested_bytes;
    }
    for (int i = 0; i < MAX_VMM_PHYS; ++i) {
        if (g_vmm_phys[i].in_use) used += g_vmm_phys[i].size;
    }
    STATE_UNLOCK();
    if (total_bytes) *total_bytes = total;
    if (free_bytes) *free_bytes = (used < total) ? (total - used) : 0;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuMemGetInfo_v2(size_t *free_bytes, size_t *total_bytes) {
    return cuMemGetInfo(free_bytes, total_bytes);
}

EXPORT_API CUresult cuMemGetAddressRange(CUdeviceptr *pbase, size_t *psize, CUdeviceptr dptr) {
    STATE_LOCK();
    TrackedAlloc *entry = find_tracked_alloc(dptr, NULL);
    if (entry) {
        if (pbase) *pbase = entry->base;
        if (psize) *psize = entry->requested_bytes;
        STATE_UNLOCK();
        return CUDA_SUCCESS;
    }
    VmmReservation *res = find_vmm_res(dptr);
    if (res) {
        if (pbase) *pbase = res->va_base;
        if (psize) *psize = res->size;
        STATE_UNLOCK();
        return CUDA_SUCCESS;
    }
    STATE_UNLOCK();
    return CUDA_ERROR_NOT_FOUND;
}

EXPORT_API CUresult cuMemGetAddressRange_v2(CUdeviceptr *pbase, size_t *psize, CUdeviceptr dptr) {
    return cuMemGetAddressRange(pbase, psize, dptr);
}

EXPORT_API CUresult cuPointerGetAttribute(void *data, int attribute, CUdeviceptr ptr) {
    if (!data || !ptr) return CUDA_ERROR_INVALID_VALUE;
    STATE_LOCK();
    TrackedAlloc *entry = find_tracked_alloc(ptr, NULL);
    VmmReservation *res = entry ? NULL : find_vmm_res(ptr);
    if (!entry && !res) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (attribute == 2) {  // CU_POINTER_ATTRIBUTE_MEMORY_TYPE
        *(unsigned int *)data = (entry && entry->is_host) ? 1u : 2u;
    } else if (attribute == 3) {  // CU_POINTER_ATTRIBUTE_DEVICE_POINTER
        *(CUdeviceptr *)data = ptr;
    } else if (attribute == 4) {  // CU_POINTER_ATTRIBUTE_HOST_POINTER
        *(void **)data = (entry && entry->is_host) ? (void*)(uintptr_t)ptr : NULL;
    } else if (attribute == 6) {  // CU_POINTER_ATTRIBUTE_IS_MANAGED
        *(unsigned int *)data = (entry && entry->is_managed) ? 1u : 0u;
    } else {
        *(unsigned int *)data = 0u;
    }
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

static CUresult cuMemcpyHtoD_unlocked(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount) {
    if (!dstDevice || !srcHost) return CUDA_ERROR_INVALID_VALUE;
    size_t offset = 0;
    TrackedAlloc *entry = find_tracked_alloc(dstDevice, &offset);
    if (entry) {
        if (ByteCount > (entry->requested_bytes - offset)) return CUDA_ERROR_INVALID_VALUE;
        if (ByteCount > 0) memcpy((void*)(uintptr_t)dstDevice, srcHost, ByteCount);
        return CUDA_SUCCESS;
    }
    if (find_vmm_res(dstDevice)) {
        return vmm_write_from_host(dstDevice, srcHost, ByteCount);
    }
    return CUDA_ERROR_INVALID_VALUE;
}

EXPORT_API CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount) {
    STATE_LOCK();
    CUresult r = cuMemcpyHtoD_unlocked(dstDevice, srcHost, ByteCount);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount) {
    return cuMemcpyHtoD(dstDevice, srcHost, ByteCount);
}

static CUresult cuMemcpyDtoH_unlocked(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    if (!dstHost || !srcDevice) return CUDA_ERROR_INVALID_VALUE;
    size_t offset = 0;
    TrackedAlloc *entry = find_tracked_alloc(srcDevice, &offset);
    if (entry) {
        if (ByteCount > (entry->requested_bytes - offset)) return CUDA_ERROR_INVALID_VALUE;
        if (ByteCount > 0) memcpy(dstHost, (void*)(uintptr_t)srcDevice, ByteCount);
        return CUDA_SUCCESS;
    }
    if (find_vmm_res(srcDevice)) {
        return vmm_read_to_host(dstHost, srcDevice, ByteCount);
    }
    return CUDA_ERROR_INVALID_VALUE;
}

EXPORT_API CUresult cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    STATE_LOCK();
    CUresult r = cuMemcpyDtoH_unlocked(dstHost, srcDevice, ByteCount);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoH(dstHost, srcDevice, ByteCount);
}

static CUresult cuMemcpyHtoDAsync_unlocked(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount, CUstream hStream) {
    if (!validate_stream(hStream, 1)) return CUDA_ERROR_INVALID_VALUE;
    return cuMemcpyHtoD_unlocked(dstDevice, srcHost, ByteCount);
}

EXPORT_API CUresult cuMemcpyHtoDAsync(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount, CUstream hStream) {
    STATE_LOCK();
    CUresult r = cuMemcpyHtoDAsync_unlocked(dstDevice, srcHost, ByteCount, hStream);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount, CUstream hStream) {
    return cuMemcpyHtoDAsync(dstDevice, srcHost, ByteCount, hStream);
}

static CUresult cuMemcpyDtoHAsync_unlocked(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    if (!validate_stream(hStream, 1)) return CUDA_ERROR_INVALID_VALUE;
    return cuMemcpyDtoH_unlocked(dstHost, srcDevice, ByteCount);
}

EXPORT_API CUresult cuMemcpyDtoHAsync(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    STATE_LOCK();
    CUresult r = cuMemcpyDtoHAsync_unlocked(dstHost, srcDevice, ByteCount, hStream);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuMemcpyDtoHAsync_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    return cuMemcpyDtoHAsync(dstHost, srcDevice, ByteCount, hStream);
}

static CUresult cuMemcpyDtoD_unlocked(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    if (!dstDevice || !srcDevice) return CUDA_ERROR_INVALID_VALUE;
    size_t dst_off = 0, src_off = 0;
    TrackedAlloc *dst_entry = find_tracked_alloc(dstDevice, &dst_off);
    TrackedAlloc *src_entry = find_tracked_alloc(srcDevice, &src_off);
    if (!dst_entry || !src_entry) return CUDA_ERROR_INVALID_VALUE;
    if (ByteCount > (dst_entry->requested_bytes - dst_off) ||
        ByteCount > (src_entry->requested_bytes - src_off)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (ByteCount > 0) {
        memmove((void*)(uintptr_t)dstDevice, (const void*)(uintptr_t)srcDevice, ByteCount);
    }
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    STATE_LOCK();
    CUresult r = cuMemcpyDtoD_unlocked(dstDevice, srcDevice, ByteCount);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoD(dstDevice, srcDevice, ByteCount);
}

static CUresult cuMemcpyDtoDAsync_unlocked(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    if (!validate_stream(hStream, 1)) return CUDA_ERROR_INVALID_VALUE;
    return cuMemcpyDtoD_unlocked(dstDevice, srcDevice, ByteCount);
}

EXPORT_API CUresult cuMemcpyDtoDAsync(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    STATE_LOCK();
    CUresult r = cuMemcpyDtoDAsync_unlocked(dstDevice, srcDevice, ByteCount, hStream);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    return cuMemcpyDtoDAsync(dstDevice, srcDevice, ByteCount, hStream);
}

static CUresult cuMemsetD32_unlocked(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
    if (!dstDevice || N > (SIZE_MAX / 4)) return CUDA_ERROR_INVALID_VALUE;
    size_t byte_count = N * 4;
    size_t offset = 0;
    TrackedAlloc *entry = find_tracked_alloc(dstDevice, &offset);
    if (entry) {
        if (byte_count > (entry->requested_bytes - offset)) return CUDA_ERROR_INVALID_VALUE;
        unsigned int *ptr = (unsigned int*)(uintptr_t)dstDevice;
        for (size_t i = 0; i < N; ++i) ptr[i] = ui;
        return CUDA_SUCCESS;
    }
    if (find_vmm_res(dstDevice)) {
        if (!vmm_validate_range(dstDevice, byte_count, 1)) return CUDA_ERROR_ILLEGAL_ADDRESS;
        for (size_t i = 0; i < N; ++i) {
            CUresult w = vmm_write_from_host(dstDevice + i * 4, &ui, 4);
            if (w != CUDA_SUCCESS) return w;
        }
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

EXPORT_API CUresult cuMemsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
    STATE_LOCK();
    CUresult r = cuMemsetD32_unlocked(dstDevice, ui, N);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
    return cuMemsetD32(dstDevice, ui, N);
}

EXPORT_API CUresult cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream) {
    STATE_LOCK();
    if (!validate_stream(hStream, 1)) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUresult r = cuMemsetD32_unlocked(dstDevice, ui, N);
    STATE_UNLOCK();
    return r;
}

static CUresult cuMemsetD16_unlocked(CUdeviceptr dstDevice, unsigned short us, size_t N) {
    if (!dstDevice || N > (SIZE_MAX / 2)) return CUDA_ERROR_INVALID_VALUE;
    size_t byte_count = N * 2;
    size_t offset = 0;
    TrackedAlloc *entry = find_tracked_alloc(dstDevice, &offset);
    if (entry) {
        if (byte_count > (entry->requested_bytes - offset)) return CUDA_ERROR_INVALID_VALUE;
        unsigned short *ptr = (unsigned short*)(uintptr_t)dstDevice;
        for (size_t i = 0; i < N; ++i) ptr[i] = us;
        return CUDA_SUCCESS;
    }
    if (find_vmm_res(dstDevice)) {
        if (!vmm_validate_range(dstDevice, byte_count, 1)) return CUDA_ERROR_ILLEGAL_ADDRESS;
        for (size_t i = 0; i < N; ++i) {
            CUresult w = vmm_write_from_host(dstDevice + i * 2, &us, 2);
            if (w != CUDA_SUCCESS) return w;
        }
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

EXPORT_API CUresult cuMemsetD16(CUdeviceptr dstDevice, unsigned short us, size_t N) {
    STATE_LOCK();
    CUresult r = cuMemsetD16_unlocked(dstDevice, us, N);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuMemsetD16_v2(CUdeviceptr dstDevice, unsigned short us, size_t N) {
    return cuMemsetD16(dstDevice, us, N);
}

static CUresult cuMemsetD8_unlocked(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    if (!dstDevice) return CUDA_ERROR_INVALID_VALUE;
    size_t offset = 0;
    TrackedAlloc *entry = find_tracked_alloc(dstDevice, &offset);
    if (entry) {
        if (N > (entry->requested_bytes - offset)) return CUDA_ERROR_INVALID_VALUE;
        if (N > 0) memset((void*)(uintptr_t)dstDevice, (int)uc, N);
        return CUDA_SUCCESS;
    }
    if (find_vmm_res(dstDevice)) {
        if (!vmm_validate_range(dstDevice, N, 1)) return CUDA_ERROR_ILLEGAL_ADDRESS;
        for (size_t i = 0; i < N; ++i) {
            CUresult w = vmm_write_from_host(dstDevice + i, &uc, 1);
            if (w != CUDA_SUCCESS) return w;
        }
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

EXPORT_API CUresult cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    STATE_LOCK();
    CUresult r = cuMemsetD8_unlocked(dstDevice, uc, N);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    return cuMemsetD8(dstDevice, uc, N);
}

// Virtual Memory Management (VMM)
EXPORT_API CUresult cuMemGetAllocationGranularity(size_t *granularity, const void *prop, int option) {
    (void)prop; (void)option;
    if (!granularity) return CUDA_ERROR_INVALID_VALUE;
    *granularity = (size_t)VMM_GRANULARITY;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuMemAddressReserve(CUdeviceptr *ptr, size_t size, size_t alignment, CUdeviceptr addr, unsigned long long flags) {
    (void)alignment; (void)addr; (void)flags;
    if (!ptr || size == 0 || (size % VMM_GRANULARITY) != 0) return CUDA_ERROR_INVALID_VALUE;
    STATE_LOCK();
    for (int i = 0; i < MAX_VMM_RES; ++i) {
        if (!g_vmm_res[i].in_use) {
            g_vmm_res[i].in_use = 1;
            g_vmm_res[i].va_base = (CUdeviceptr)(0x900000000000ULL + (uint64_t)i * 0x10000000ULL);
            g_vmm_res[i].size = size;
            memset(g_vmm_res[i].maps, 0, sizeof(g_vmm_res[i].maps));
            *ptr = g_vmm_res[i].va_base;
            STATE_UNLOCK();
            return CUDA_SUCCESS;
        }
    }
    STATE_UNLOCK();
    return CUDA_ERROR_OUT_OF_MEMORY;
}

EXPORT_API CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) {
    STATE_LOCK();
    VmmReservation *res = find_vmm_res(ptr);
    if (!res || res->va_base != ptr || res->size != size) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    for (int i = 0; i < MAX_VMM_MAPS; ++i) {
        if (res->maps[i].in_use) {
            STATE_UNLOCK();
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    res->in_use = 0;
    res->va_base = 0;
    res->size = 0;
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuMemCreate(CUmemGenericAllocationHandle *handle, size_t size, const void *prop, unsigned long long flags) {
    (void)prop; (void)flags;
    if (!handle || size == 0 || (size % VMM_GRANULARITY) != 0) return CUDA_ERROR_INVALID_VALUE;
    STATE_LOCK();
    for (int i = 0; i < MAX_VMM_PHYS; ++i) {
        if (!g_vmm_phys[i].in_use) {
            uint8_t *buf = (uint8_t *)calloc(1, size);
            if (!buf) {
                STATE_UNLOCK();
                return CUDA_ERROR_OUT_OF_MEMORY;
            }
            g_vmm_phys[i].in_use = 1;
            g_vmm_phys[i].user_released = 0;
            g_vmm_phys[i].refcount = 1;
            g_vmm_phys[i].size = size;
            g_vmm_phys[i].backing = buf;
            *handle = (CUmemGenericAllocationHandle)(i + 1);
            STATE_UNLOCK();
            return CUDA_SUCCESS;
        }
    }
    STATE_UNLOCK();
    return CUDA_ERROR_OUT_OF_MEMORY;
}

EXPORT_API CUresult cuMemRelease(CUmemGenericAllocationHandle handle) {
    STATE_LOCK();
    if (handle == 0 || handle > MAX_VMM_PHYS) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_HANDLE;
    }
    int idx = (int)(handle - 1);
    if (!g_vmm_phys[idx].in_use || g_vmm_phys[idx].user_released) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_HANDLE;
    }
    g_vmm_phys[idx].user_released = 1;
    g_vmm_phys[idx].refcount--;
    if (g_vmm_phys[idx].refcount <= 0) {
        free(g_vmm_phys[idx].backing);
        g_vmm_phys[idx].backing = NULL;
        g_vmm_phys[idx].in_use = 0;
    }
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle, unsigned long long flags) {
    (void)flags;
    if (size == 0 || (size % VMM_GRANULARITY) != 0 || (ptr % VMM_GRANULARITY) != 0) return CUDA_ERROR_INVALID_VALUE;
    STATE_LOCK();
    VmmReservation *res = find_vmm_res(ptr);
    if (!res || handle == 0 || handle > MAX_VMM_PHYS) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    int hidx = (int)(handle - 1);
    if (!g_vmm_phys[hidx].in_use || offset > g_vmm_phys[hidx].size || size > (g_vmm_phys[hidx].size - offset)) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    if ((size_t)(ptr - res->va_base) > res->size || size > (res->size - (size_t)(ptr - res->va_base))) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    int slot = -1;
    for (int i = 0; i < MAX_VMM_MAPS; ++i) {
        if (res->maps[i].in_use) {
            CUdeviceptr s = res->maps[i].va_start;
            CUdeviceptr e = s + res->maps[i].size;
            if (!(ptr + size <= s || ptr >= e)) {
                STATE_UNLOCK();
                return CUDA_ERROR_INVALID_VALUE;
            }
        } else if (slot < 0) {
            slot = i;
        }
    }
    if (slot < 0) {
        STATE_UNLOCK();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    res->maps[slot].in_use = 1;
    res->maps[slot].va_start = ptr;
    res->maps[slot].size = size;
    res->maps[slot].handle_idx = hidx;
    res->maps[slot].phys_offset = offset;
    res->maps[slot].access_flags = CU_MEM_ACCESS_FLAGS_PROT_NONE;
    g_vmm_phys[hidx].refcount++;
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
    STATE_LOCK();
    VmmReservation *res = find_vmm_res(ptr);
    if (!res || size == 0) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    int removed = 0;
    for (int i = 0; i < MAX_VMM_MAPS; ++i) {
        if (res->maps[i].in_use && res->maps[i].va_start >= ptr &&
            (res->maps[i].va_start + res->maps[i].size) <= (ptr + size)) {
            int hidx = res->maps[i].handle_idx;
            res->maps[i].in_use = 0;
            removed++;
            if (hidx >= 0 && hidx < MAX_VMM_PHYS && g_vmm_phys[hidx].in_use) {
                g_vmm_phys[hidx].refcount--;
                if (g_vmm_phys[hidx].refcount <= 0 && g_vmm_phys[hidx].user_released) {
                    free(g_vmm_phys[hidx].backing);
                    g_vmm_phys[hidx].backing = NULL;
                    g_vmm_phys[hidx].in_use = 0;
                }
            }
        }
    }
    STATE_UNLOCK();
    return removed > 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

EXPORT_API CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc *desc, size_t count) {
    if (!desc || count == 0 || size == 0) return CUDA_ERROR_INVALID_VALUE;
    CUmemAccess_flags flags = desc[0].flags;
    STATE_LOCK();
    VmmReservation *res = find_vmm_res(ptr);
    if (!res || (size_t)(ptr - res->va_base) > res->size || size > (res->size - (size_t)(ptr - res->va_base))) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    int touched = 0;
    for (int i = 0; i < MAX_VMM_MAPS; ++i) {
        if (res->maps[i].in_use) {
            CUdeviceptr s = res->maps[i].va_start;
            CUdeviceptr e = s + res->maps[i].size;
            if (!(ptr + size <= s || ptr >= e)) {
                res->maps[i].access_flags = (unsigned int)flags;
                touched++;
            }
        }
    }
    STATE_UNLOCK();
    return touched > 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

EXPORT_API CUresult cuMemGetAccess(unsigned long long *flags, const CUmemLocation *location, CUdeviceptr ptr) {
    (void)location;
    if (!flags) return CUDA_ERROR_INVALID_VALUE;
    STATE_LOCK();
    VmmReservation *res = find_vmm_res(ptr);
    if (!res) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    for (int i = 0; i < MAX_VMM_MAPS; ++i) {
        if (res->maps[i].in_use && ptr >= res->maps[i].va_start &&
            (size_t)(ptr - res->maps[i].va_start) < res->maps[i].size) {
            *flags = (unsigned long long)res->maps[i].access_flags;
            STATE_UNLOCK();
            return CUDA_SUCCESS;
        }
    }
    STATE_UNLOCK();
    return CUDA_ERROR_INVALID_VALUE;
}

static CUresult cuStreamCreate_unlocked(CUstream *phStream, unsigned int Flags) {
    if (!phStream) return CUDA_ERROR_INVALID_VALUE;
    for (int i = 0; i < MAX_TRACKED_STREAMS; ++i) {
        if (!g_stream_table[i].in_use) {
            g_stream_table[i].magic = STREAM_MAGIC;
            g_stream_table[i].in_use = 1;
            g_stream_table[i].flags = Flags;
            g_stream_table[i].id = g_next_stream_id++;
            g_stream_capturing[i] = 0;
            g_stream_capture_graph[i] = NULL;
            *phStream = &g_stream_table[i];
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_OUT_OF_MEMORY;
}

EXPORT_API CUresult cuStreamCreate(CUstream *phStream, unsigned int Flags) {
    STATE_LOCK();
    CUresult r = cuStreamCreate_unlocked(phStream, Flags);
    STATE_UNLOCK();
    return r;
}

static CUresult cuStreamSynchronize_unlocked(CUstream hStream) {
    if (!validate_stream(hStream, 1)) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuStreamSynchronize(CUstream hStream) {
    STATE_LOCK();
    CUresult r = cuStreamSynchronize_unlocked(hStream);
    STATE_UNLOCK();
    return r;
}

static CUresult cuStreamWaitEvent_unlocked(CUstream hStream, CUevent hEvent, unsigned int Flags) {
    (void)Flags;
    if (!validate_stream(hStream, 1) || !validate_event(hEvent)) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags) {
    STATE_LOCK();
    CUresult r = cuStreamWaitEvent_unlocked(hStream, hEvent, Flags);
    STATE_UNLOCK();
    return r;
}

static CUresult cuStreamDestroy_unlocked(CUstream hStream) {
    struct CUstream_st *s = validate_stream(hStream, 0);
    if (!s) return CUDA_ERROR_INVALID_VALUE;
    int idx = (int)(s - &g_stream_table[0]);
    g_stream_capturing[idx] = 0;
    g_stream_capture_graph[idx] = NULL;
    s->in_use = 0;
    s->magic = 0;
    s->id = 0;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuStreamDestroy(CUstream hStream) {
    STATE_LOCK();
    CUresult r = cuStreamDestroy_unlocked(hStream);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuStreamDestroy_v2(CUstream hStream) {
    return cuStreamDestroy(hStream);
}

static CUresult cuEventCreate_unlocked(CUevent *phEvent, unsigned int Flags) {
    if (!phEvent) return CUDA_ERROR_INVALID_VALUE;
    for (int i = 0; i < MAX_TRACKED_EVENTS; ++i) {
        if (!g_event_table[i].in_use) {
            g_event_table[i].magic = EVENT_MAGIC;
            g_event_table[i].in_use = 1;
            g_event_table[i].recorded = 0;
            g_event_table[i].flags = Flags;
            g_event_table[i].timestamp_ns = 0;
            *phEvent = &g_event_table[i];
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_OUT_OF_MEMORY;
}

EXPORT_API CUresult cuEventCreate(CUevent *phEvent, unsigned int Flags) {
    STATE_LOCK();
    CUresult r = cuEventCreate_unlocked(phEvent, Flags);
    STATE_UNLOCK();
    return r;
}

static CUresult cuEventRecord_unlocked(CUevent hEvent, CUstream hStream) {
    struct CUevent_st *e = validate_event(hEvent);
    if (!e || !validate_stream(hStream, 1)) return CUDA_ERROR_INVALID_VALUE;
    e->timestamp_ns = monotonic_time_ns();
    e->recorded = 1;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {
    STATE_LOCK();
    CUresult r = cuEventRecord_unlocked(hEvent, hStream);
    STATE_UNLOCK();
    return r;
}

static CUresult cuEventSynchronize_unlocked(CUevent hEvent) {
    if (!validate_event(hEvent)) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuEventSynchronize(CUevent hEvent) {
    STATE_LOCK();
    CUresult r = cuEventSynchronize_unlocked(hEvent);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuEventQuery(CUevent hEvent) {
    STATE_LOCK();
    int valid = (validate_event(hEvent) != NULL);
    STATE_UNLOCK();
    return valid ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

EXPORT_API CUresult cuLaunchHostFunc(CUstream hStream, CUhostFn fn, void *userData) {
    STATE_LOCK();
    if (!validate_stream(hStream, 1) || !fn) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    STATE_UNLOCK();
    fn(userData);
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuStreamWriteValue32(CUstream stream, CUdeviceptr addr, unsigned int value, unsigned int flags) {
    (void)flags;
    STATE_LOCK();
    if (!validate_stream(stream, 1)) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUresult r = cuMemcpyHtoD_unlocked(addr, &value, sizeof(value));
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuStreamWriteValue32_v2(CUstream stream, CUdeviceptr addr, unsigned int value, unsigned int flags) {
    return cuStreamWriteValue32(stream, addr, value, flags);
}

EXPORT_API CUresult cuStreamWaitValue32(CUstream stream, CUdeviceptr addr, unsigned int value, unsigned int flags) {
    unsigned int cur = 0;
    STATE_LOCK();
    if (!validate_stream(stream, 1)) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUresult r = cuMemcpyDtoH_unlocked(&cur, addr, sizeof(cur));
    STATE_UNLOCK();
    if (r != CUDA_SUCCESS) return r;
    unsigned int mode = flags & 0xFu;
    int ok = (mode == 0 && cur >= value) || (mode == 1 && cur == value) ||
             (mode == 2 && (cur & value) != 0u) || (mode == 3 && (~cur & value) != 0u);
    return ok ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
}

EXPORT_API CUresult cuStreamWaitValue32_v2(CUstream stream, CUdeviceptr addr, unsigned int value, unsigned int flags) {
    return cuStreamWaitValue32(stream, addr, value, flags);
}

EXPORT_API CUresult cuGraphCreate(CUgraph *phGraph, unsigned int flags) {
    if (!phGraph) return CUDA_ERROR_INVALID_VALUE;
    STATE_LOCK();
    for (int i = 0; i < MAX_GRAPHS; ++i) {
        if (!g_graph_table[i].in_use) {
            g_graph_table[i].magic = GRAPH_MAGIC;
            g_graph_table[i].in_use = 1;
            g_graph_table[i].flags = flags;
            g_graph_table[i].node_count = 0;
            *phGraph = &g_graph_table[i];
            STATE_UNLOCK();
            return CUDA_SUCCESS;
        }
    }
    STATE_UNLOCK();
    return CUDA_ERROR_OUT_OF_MEMORY;
}

EXPORT_API CUresult cuGraphDestroy(CUgraph hGraph) {
    STATE_LOCK();
    if (!hGraph || hGraph->magic != GRAPH_MAGIC || !hGraph->in_use) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_HANDLE;
    }
    hGraph->in_use = 0;
    hGraph->magic = 0;
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuGraphInstantiateWithFlags(CUgraphExec *phGraphExec, CUgraph hGraph, unsigned long long flags) {
    (void)flags;
    if (!phGraphExec) return CUDA_ERROR_INVALID_VALUE;
    STATE_LOCK();
    if (!hGraph || hGraph->magic != GRAPH_MAGIC || !hGraph->in_use) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_HANDLE;
    }
    for (int i = 0; i < MAX_GRAPH_EXECS; ++i) {
        if (!g_exec_table[i].in_use) {
            g_exec_table[i].magic = EXEC_MAGIC;
            g_exec_table[i].in_use = 1;
            g_exec_table[i].node_count = hGraph->node_count;
            *phGraphExec = &g_exec_table[i];
            STATE_UNLOCK();
            return CUDA_SUCCESS;
        }
    }
    STATE_UNLOCK();
    return CUDA_ERROR_OUT_OF_MEMORY;
}

EXPORT_API CUresult cuGraphInstantiate(CUgraphExec *phGraphExec, CUgraph hGraph, unsigned long long flags) {
    return cuGraphInstantiateWithFlags(phGraphExec, hGraph, flags);
}

EXPORT_API CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
    STATE_LOCK();
    if (!hGraphExec || hGraphExec->magic != EXEC_MAGIC || !hGraphExec->in_use) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_HANDLE;
    }
    if (!validate_stream(hStream, 1)) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuGraphExecDestroy(CUgraphExec hGraphExec) {
    STATE_LOCK();
    if (!hGraphExec || hGraphExec->magic != EXEC_MAGIC || !hGraphExec->in_use) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_HANDLE;
    }
    hGraphExec->in_use = 0;
    hGraphExec->magic = 0;
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuStreamBeginCapture(CUstream hStream, int mode) {
    (void)mode;
    STATE_LOCK();
    struct CUstream_st *s = validate_stream(hStream, 0);
    if (!s) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    int idx = (int)(s - &g_stream_table[0]);
    if (g_stream_capturing[idx]) {
        STATE_UNLOCK();
        return CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    }
    STATE_UNLOCK();
    CUgraph g = NULL;
    CUresult r = cuGraphCreate(&g, 0);
    if (r != CUDA_SUCCESS) return r;
    STATE_LOCK();
    g_stream_capturing[idx] = 1;
    g_stream_capture_graph[idx] = g;
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuStreamBeginCapture_v2(CUstream hStream, int mode) {
    return cuStreamBeginCapture(hStream, mode);
}

EXPORT_API CUresult cuStreamIsCapturing(CUstream hStream, int *captureStatus) {
    if (!captureStatus) return CUDA_ERROR_INVALID_VALUE;
    STATE_LOCK();
    struct CUstream_st *s = validate_stream(hStream, 1);
    if (!s) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (s == (struct CUstream_st*)(uintptr_t)1) {
        *captureStatus = 0;
    } else {
        int idx = (int)(s - &g_stream_table[0]);
        *captureStatus = g_stream_capturing[idx] ? 1 : 0;
    }
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuStreamEndCapture(CUstream hStream, CUgraph *phGraph) {
    if (!phGraph) return CUDA_ERROR_INVALID_VALUE;
    STATE_LOCK();
    struct CUstream_st *s = validate_stream(hStream, 0);
    if (!s) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    int idx = (int)(s - &g_stream_table[0]);
    if (!g_stream_capturing[idx] || !g_stream_capture_graph[idx]) {
        STATE_UNLOCK();
        return CUDA_ERROR_INVALID_VALUE;
    }
    *phGraph = g_stream_capture_graph[idx];
    g_stream_capturing[idx] = 0;
    g_stream_capture_graph[idx] = NULL;
    STATE_UNLOCK();
    return CUDA_SUCCESS;
}

static CUresult cuEventElapsedTime_unlocked(float *pMilliseconds, CUevent hStart, CUevent hEnd) {
    struct CUevent_st *s = validate_event(hStart);
    struct CUevent_st *e = validate_event(hEnd);
    if (!pMilliseconds || !s || !e || !s->recorded || !e->recorded) return CUDA_ERROR_INVALID_VALUE;
    // Signed: an end event recorded before the start gives a negative time, as
    // the real driver reports, instead of wrapping around.
    *pMilliseconds = (float)((double)(int64_t)(e->timestamp_ns - s->timestamp_ns) / 1000000.0);
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuEventElapsedTime(float *pMilliseconds, CUevent hStart, CUevent hEnd) {
    STATE_LOCK();
    CUresult r = cuEventElapsedTime_unlocked(pMilliseconds, hStart, hEnd);
    STATE_UNLOCK();
    return r;
}

static CUresult cuEventDestroy_unlocked(CUevent hEvent) {
    struct CUevent_st *e = validate_event(hEvent);
    if (!e) return CUDA_ERROR_INVALID_VALUE;
    e->in_use = 0;
    e->recorded = 0;
    e->magic = 0;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuEventDestroy(CUevent hEvent) {
    STATE_LOCK();
    CUresult r = cuEventDestroy_unlocked(hEvent);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuEventDestroy_v2(CUevent hEvent) {
    return cuEventDestroy(hEvent);
}

EXPORT_API CUresult cuModuleLoadData(CUmodule *module, const void *image) {
    if (!module || !image) return CUDA_ERROR_INVALID_VALUE;
    *module = (CUmodule)(uintptr_t)0x2000A001;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuModuleLoadDataEx(CUmodule *module, const void *image, unsigned int numOptions,
                                      void **options, void **optionValues) {
    (void)numOptions;
    (void)options;
    (void)optionValues;
    return cuModuleLoadData(module, image);
}

EXPORT_API CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name) {
    (void)hmod;
    if (!hfunc || !name) return CUDA_ERROR_INVALID_VALUE;
    *hfunc = (CUfunction)(uintptr_t)0x3000F001;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuModuleGetGlobal(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name) {
    (void)hmod;
    if (!dptr || !name) return CUDA_ERROR_INVALID_VALUE;
    if (bytes) *bytes = 0;
    *dptr = (CUdeviceptr)0;
    return CUDA_ERROR_NOT_FOUND;
}

EXPORT_API CUresult cuModuleGetGlobal_v2(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name) {
    return cuModuleGetGlobal(dptr, bytes, hmod, name);
}

// Module handles here are fixed stand-ins (see cuModuleLoadData), so there is
// nothing to free; NULL gets CUDA_ERROR_INVALID_HANDLE, as from the real driver.
EXPORT_API CUresult cuModuleUnload(CUmodule hmod) {
    if (!hmod) return CUDA_ERROR_INVALID_HANDLE;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuFuncGetAttribute(int *pi, int attrib, CUfunction hfunc) {
    if (!pi || !hfunc) return CUDA_ERROR_INVALID_VALUE;
    if (attrib == 0) *pi = 1024;
    else if (attrib == 4) *pi = 32;
    else *pi = 0;
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize) {
    if (!numBlocks || !func || blockSize <= 0 || blockSize > 1024) return CUDA_ERROR_INVALID_VALUE;
    int by_threads = 2048 / blockSize;
    int by_smem = (dynamicSMemSize > 0) ? (int)(49152 / dynamicSMemSize) : 32;
    int m = by_threads < by_smem ? by_threads : by_smem;
    if (m < 1) m = 1;
    if (m > 32) m = 32;
    *numBlocks = m;
    return CUDA_SUCCESS;
}

static CUresult cuLaunchKernel_unlocked(CUfunction f,
                                   unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                   unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                   unsigned int sharedMemBytes, CUstream hStream,
                                   void **kernelParams, void **extra) {
    (void)sharedMemBytes;
    (void)kernelParams; (void)extra;
    if (!f || !validate_stream(hStream, 1) ||
        gridDimX == 0 || gridDimY == 0 || gridDimZ == 0 ||
        blockDimX == 0 || blockDimY == 0 || blockDimZ == 0 ||
        ((uint64_t)blockDimX * (uint64_t)blockDimY * (uint64_t)blockDimZ > 1024ULL)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}

EXPORT_API CUresult cuLaunchKernel(CUfunction f,
                                   unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                   unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                   unsigned int sharedMemBytes, CUstream hStream,
                                   void **kernelParams, void **extra) {
    STATE_LOCK();
    CUresult r = cuLaunchKernel_unlocked(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams, extra);
    STATE_UNLOCK();
    return r;
}

// ==============================================================================
// Symbol Resolution Interposition (cuGetProcAddress / cuGetProcAddress_v2)
// ==============================================================================

static CUresult cuGetProcAddress_unlocked(const char *symbol, void **pfn, int cudaVersion, uint64_t flags) {
    (void)cudaVersion;
    (void)flags;
    if (!symbol || !pfn) return CUDA_ERROR_INVALID_VALUE;

    if (strcmp(symbol, "cuInit") == 0) { *pfn = (void*)&cuInit; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuDriverGetVersion") == 0) { *pfn = (void*)&cuDriverGetVersion; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuDeviceGetCount") == 0) { *pfn = (void*)&cuDeviceGetCount; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuDeviceGet") == 0) { *pfn = (void*)&cuDeviceGet; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuDeviceGetName") == 0) { *pfn = (void*)&cuDeviceGetName; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuDeviceTotalMem") == 0) { *pfn = (void*)&cuDeviceTotalMem; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuDeviceTotalMem_v2") == 0) { *pfn = (void*)&cuDeviceTotalMem_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuDeviceGetAttribute") == 0) { *pfn = (void*)&cuDeviceGetAttribute; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuDevicePrimaryCtxRetain") == 0) { *pfn = (void*)&cuDevicePrimaryCtxRetain; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuDevicePrimaryCtxRelease") == 0) { *pfn = (void*)&cuDevicePrimaryCtxRelease; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuDevicePrimaryCtxRelease_v2") == 0) { *pfn = (void*)&cuDevicePrimaryCtxRelease_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuDevicePrimaryCtxGetState") == 0) { *pfn = (void*)&cuDevicePrimaryCtxGetState; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuCtxCreate") == 0) { *pfn = (void*)&cuCtxCreate; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuCtxCreate_v2") == 0) { *pfn = (void*)&cuCtxCreate_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuCtxDestroy") == 0) { *pfn = (void*)&cuCtxDestroy; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuCtxDestroy_v2") == 0) { *pfn = (void*)&cuCtxDestroy_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuCtxPushCurrent") == 0) { *pfn = (void*)&cuCtxPushCurrent; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuCtxPushCurrent_v2") == 0) { *pfn = (void*)&cuCtxPushCurrent_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuCtxPopCurrent") == 0) { *pfn = (void*)&cuCtxPopCurrent; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuCtxPopCurrent_v2") == 0) { *pfn = (void*)&cuCtxPopCurrent_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuCtxSetCurrent") == 0) { *pfn = (void*)&cuCtxSetCurrent; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuCtxGetCurrent") == 0) { *pfn = (void*)&cuCtxGetCurrent; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuCtxGetStreamPriorityRange") == 0) { *pfn = (void*)&cuCtxGetStreamPriorityRange; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuCtxSynchronize") == 0) { *pfn = (void*)&cuCtxSynchronize; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemAlloc") == 0) { *pfn = (void*)&cuMemAlloc; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemAlloc_v2") == 0) { *pfn = (void*)&cuMemAlloc_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemAllocHost") == 0) { *pfn = (void*)&cuMemAllocHost; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemAllocHost_v2") == 0) { *pfn = (void*)&cuMemAllocHost_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemFreeHost") == 0) { *pfn = (void*)&cuMemFreeHost; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemAllocManaged") == 0) { *pfn = (void*)&cuMemAllocManaged; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemAllocAsync") == 0) { *pfn = (void*)&cuMemAllocAsync; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemFreeAsync") == 0) { *pfn = (void*)&cuMemFreeAsync; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemFree") == 0) { *pfn = (void*)&cuMemFree; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemFree_v2") == 0) { *pfn = (void*)&cuMemFree_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemGetInfo") == 0) { *pfn = (void*)&cuMemGetInfo; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemGetInfo_v2") == 0) { *pfn = (void*)&cuMemGetInfo_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemGetAddressRange") == 0) { *pfn = (void*)&cuMemGetAddressRange; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemGetAddressRange_v2") == 0) { *pfn = (void*)&cuMemGetAddressRange_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuPointerGetAttribute") == 0) { *pfn = (void*)&cuPointerGetAttribute; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemcpyHtoD") == 0) { *pfn = (void*)&cuMemcpyHtoD; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemcpyHtoD_v2") == 0) { *pfn = (void*)&cuMemcpyHtoD_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemcpyHtoDAsync") == 0) { *pfn = (void*)&cuMemcpyHtoDAsync; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemcpyHtoDAsync_v2") == 0) { *pfn = (void*)&cuMemcpyHtoDAsync_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemcpyDtoH") == 0) { *pfn = (void*)&cuMemcpyDtoH; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemcpyDtoH_v2") == 0) { *pfn = (void*)&cuMemcpyDtoH_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemcpyDtoHAsync") == 0) { *pfn = (void*)&cuMemcpyDtoHAsync; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemcpyDtoHAsync_v2") == 0) { *pfn = (void*)&cuMemcpyDtoHAsync_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemcpyDtoD") == 0) { *pfn = (void*)&cuMemcpyDtoD; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemcpyDtoD_v2") == 0) { *pfn = (void*)&cuMemcpyDtoD_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemcpyDtoDAsync") == 0) { *pfn = (void*)&cuMemcpyDtoDAsync; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemcpyDtoDAsync_v2") == 0) { *pfn = (void*)&cuMemcpyDtoDAsync_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemsetD32") == 0) { *pfn = (void*)&cuMemsetD32; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemsetD32_v2") == 0) { *pfn = (void*)&cuMemsetD32_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemsetD32Async") == 0) { *pfn = (void*)&cuMemsetD32Async; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemsetD16") == 0) { *pfn = (void*)&cuMemsetD16; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemsetD16_v2") == 0) { *pfn = (void*)&cuMemsetD16_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemsetD8") == 0) { *pfn = (void*)&cuMemsetD8; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemsetD8_v2") == 0) { *pfn = (void*)&cuMemsetD8_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemGetAllocationGranularity") == 0) { *pfn = (void*)&cuMemGetAllocationGranularity; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemAddressReserve") == 0) { *pfn = (void*)&cuMemAddressReserve; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemAddressFree") == 0) { *pfn = (void*)&cuMemAddressFree; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemCreate") == 0) { *pfn = (void*)&cuMemCreate; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemRelease") == 0) { *pfn = (void*)&cuMemRelease; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemMap") == 0) { *pfn = (void*)&cuMemMap; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemUnmap") == 0) { *pfn = (void*)&cuMemUnmap; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemSetAccess") == 0) { *pfn = (void*)&cuMemSetAccess; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuMemGetAccess") == 0) { *pfn = (void*)&cuMemGetAccess; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuStreamCreate") == 0) { *pfn = (void*)&cuStreamCreate; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuStreamSynchronize") == 0) { *pfn = (void*)&cuStreamSynchronize; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuStreamWaitEvent") == 0) { *pfn = (void*)&cuStreamWaitEvent; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuStreamDestroy") == 0) { *pfn = (void*)&cuStreamDestroy; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuStreamDestroy_v2") == 0) { *pfn = (void*)&cuStreamDestroy_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuStreamWriteValue32") == 0) { *pfn = (void*)&cuStreamWriteValue32; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuStreamWriteValue32_v2") == 0) { *pfn = (void*)&cuStreamWriteValue32_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuStreamWaitValue32") == 0) { *pfn = (void*)&cuStreamWaitValue32; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuStreamWaitValue32_v2") == 0) { *pfn = (void*)&cuStreamWaitValue32_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuLaunchHostFunc") == 0) { *pfn = (void*)&cuLaunchHostFunc; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuEventCreate") == 0) { *pfn = (void*)&cuEventCreate; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuEventRecord") == 0) { *pfn = (void*)&cuEventRecord; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuEventSynchronize") == 0) { *pfn = (void*)&cuEventSynchronize; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuEventQuery") == 0) { *pfn = (void*)&cuEventQuery; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuEventElapsedTime") == 0) { *pfn = (void*)&cuEventElapsedTime; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuEventDestroy") == 0) { *pfn = (void*)&cuEventDestroy; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuEventDestroy_v2") == 0) { *pfn = (void*)&cuEventDestroy_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuStreamBeginCapture") == 0) { *pfn = (void*)&cuStreamBeginCapture; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuStreamBeginCapture_v2") == 0) { *pfn = (void*)&cuStreamBeginCapture_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuStreamIsCapturing") == 0) { *pfn = (void*)&cuStreamIsCapturing; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuStreamEndCapture") == 0) { *pfn = (void*)&cuStreamEndCapture; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuGraphCreate") == 0) { *pfn = (void*)&cuGraphCreate; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuGraphDestroy") == 0) { *pfn = (void*)&cuGraphDestroy; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuGraphInstantiate") == 0) { *pfn = (void*)&cuGraphInstantiate; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuGraphInstantiateWithFlags") == 0) { *pfn = (void*)&cuGraphInstantiateWithFlags; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuGraphLaunch") == 0) { *pfn = (void*)&cuGraphLaunch; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuGraphExecDestroy") == 0) { *pfn = (void*)&cuGraphExecDestroy; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuModuleLoadData") == 0) { *pfn = (void*)&cuModuleLoadData; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuModuleLoadDataEx") == 0) { *pfn = (void*)&cuModuleLoadDataEx; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuModuleGetFunction") == 0) { *pfn = (void*)&cuModuleGetFunction; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuModuleGetGlobal") == 0) { *pfn = (void*)&cuModuleGetGlobal; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuModuleGetGlobal_v2") == 0) { *pfn = (void*)&cuModuleGetGlobal_v2; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuModuleUnload") == 0) { *pfn = (void*)&cuModuleUnload; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuFuncGetAttribute") == 0) { *pfn = (void*)&cuFuncGetAttribute; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuOccupancyMaxActiveBlocksPerMultiprocessor") == 0) { *pfn = (void*)&cuOccupancyMaxActiveBlocksPerMultiprocessor; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuLaunchKernel") == 0) { *pfn = (void*)&cuLaunchKernel; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuGetProcAddress") == 0) { *pfn = (void*)&cuGetProcAddress; return CUDA_SUCCESS; }
    if (strcmp(symbol, "cuGetProcAddress_v2") == 0) { *pfn = (void*)&cuGetProcAddress_v2; return CUDA_SUCCESS; }

    // Fall back to downstream driver lookup if available
    void* downstream_sym = load_downstream_symbol(symbol);
    if (downstream_sym) {
        *pfn = downstream_sym;
        return CUDA_SUCCESS;
    }

    *pfn = NULL;
    return CUDA_ERROR_NOT_FOUND;
}

EXPORT_API CUresult cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags) {
    STATE_LOCK();
    CUresult r = cuGetProcAddress_unlocked(symbol, pfn, cudaVersion, flags);
    STATE_UNLOCK();
    return r;
}

EXPORT_API CUresult cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, void *symbolStatus) {
    CUresult res = cuGetProcAddress(symbol, pfn, cudaVersion, flags);
    if (symbolStatus != NULL) {
        *(int*)symbolStatus = (res == CUDA_SUCCESS) ? 1 : 0;
    }
    return res;
}
