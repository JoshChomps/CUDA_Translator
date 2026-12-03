//! CUDA Driver API interposer: a Rust port of `cuda_translator/runtime/interceptor.c`,
//! built as a C ABI `cdylib` (`cuda_translator_interposer.dll` / `.so`).
//!
//! Device queries, contexts, memory, streams, events and `cuGetProcAddress`
//! reproduce `interceptor.c` call for call: the same return codes and
//! validation, host memory standing in for device memory, a 1024-entry
//! allocation table, 256-entry stream and event tables, and
//! `cuGetProcAddress` falling back to `nvcuda_real.dll` / `libcuda.so.1`.
//!
//! Module loading and launches are **new behaviour**. `interceptor.c` returns
//! fixed fake handles there. This crate instead runs the image through the Rust
//! compiler with the semantics of `driver_api.py`:
//! - `cuModuleLoadData` unpacks, parses and runs the passes, and returns
//!   `CUDA_ERROR_INVALID_IMAGE` for bad images, including those where the Python
//!   would raise an exception, since an exception cannot cross the C ABI;
//! - `cuModuleGetFunction` / `cuModuleGetGlobal` look up real kernels and
//!   `.const` globals;
//! - `cuLaunchKernel` generates target code through the QMD cache. It does not
//!   execute anything: the host simulator stays in Python, and there is no GPU
//!   dispatch.
//!
//! The target is read from `CUDA_TRANSLATOR_TARGET` (`vulkan` default, `hip`,
//! `tpu`). `ctLastTargetCode` (not a CUDA symbol) returns the last generated code.
//!
//! The image passed to `cuModuleLoadData` has no length, so it is inferred:
//! - a fatbin is `hdr_size + fat_size` bytes;
//! - an ELF image extends to the end of its section headers and sections;
//! - anything else is a NUL-terminated string.
//!
//! In each case the length is capped at 16 MiB + 1.
//!
//! Safety: every exported function takes raw pointers with the CUDA Driver API
//! contract (valid for the access the call implies, or NULL where the API
//! allows it). Unlike the C original, all state is behind one mutex.

#![allow(clippy::missing_safety_doc)]

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use cuda_translator::frontend::fatbin::{FATBIN_MAGIC, MAX_CONTAINER_BYTES};
use cuda_translator::runtime::driver::{compile_image, cu, module_globals, Image, QmdCache};
use cuda_translator::transform::inliner::FunctionInliner;
use cuda_translator::{ir::module::Module, Target};

pub type CUresult = c_int;
pub type CUdeviceptr = usize;

const MAX_TRACKED_ALLOCS: usize = 1024;
const MAX_TRACKED_STREAMS: usize = 256;
const MAX_TRACKED_EVENTS: usize = 256;
const MAX_TRACKED_CTXS: usize = 64;
/// `sizeof(struct CUstream_st)` == `sizeof(struct CUevent_st)` == 24 in the C original;
/// handles are valid only at multiples of it, so pointer arithmetic on handles
/// validates exactly as it does there.
const HANDLE_STRIDE: usize = 24;
/// ELF section type with no file data (e.g. `.bss`, `.nv.shared.*`).
const SHT_NOBITS: u32 = 8;
const CTX_HANDLE: usize = 0x1000_C001;

const ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
const ATTR_PCI_DEVICE_ID: c_int = 34;
const ATTR_WARP_SIZE: c_int = 10;
const ATTR_MAX_THREADS_PER_MULTIPROCESSOR: c_int = 39;
const ATTR_CC_MAJOR: c_int = 75;
const ATTR_CC_MINOR: c_int = 76;

/// Address space for stream / event handles: a handle is valid only if it
/// points into this table at a slot boundary (the C original's check).
static STREAM_HANDLES: [u8; MAX_TRACKED_STREAMS * HANDLE_STRIDE] =
    [0; MAX_TRACKED_STREAMS * HANDLE_STRIDE];
static EVENT_HANDLES: [u8; MAX_TRACKED_EVENTS * HANDLE_STRIDE] =
    [0; MAX_TRACKED_EVENTS * HANDLE_STRIDE];

#[derive(Clone, Copy)]
struct Alloc {
    base: usize,
    requested: usize,
    layout: Layout,
}

#[derive(Clone, Copy, Default)]
struct StreamSlot {
    in_use: bool,
    _flags: c_uint,
    _id: u64,
}

#[derive(Clone, Copy, Default)]
struct EventSlot {
    in_use: bool,
    recorded: bool,
    _flags: c_uint,
    timestamp_ns: u64,
}

struct ModuleRec {
    module: Module,
    globals: Vec<(String, CUdeviceptr, usize)>,
}

struct FuncRec {
    module: usize,
    kernel: usize,
    /// False once its module is unloaded. The record is kept, so the handle
    /// (its address, also the QMD cache key) is never reused.
    live: bool,
}

struct State {
    initialized: bool,
    allocs: Vec<Option<Alloc>>,
    streams: [StreamSlot; MAX_TRACKED_STREAMS],
    events: [EventSlot; MAX_TRACKED_EVENTS],
    ctxs: [bool; MAX_TRACKED_CTXS],
    ctx_stack: Vec<usize>,
    next_stream_id: u64,
    target: Option<Target>,
    inliner: FunctionInliner,
    // Boxed on purpose: a CUmodule / CUfunction handle is the record's address,
    // which must stay put when the Vec reallocates.
    #[allow(clippy::vec_box)]
    modules: Vec<Box<ModuleRec>>,
    #[allow(clippy::vec_box)]
    functions: Vec<Box<FuncRec>>,
    qmd: QmdCache<usize>,
    last_target_code: Option<String>,
}

fn state() -> MutexGuard<'static, State> {
    static S: OnceLock<Mutex<State>> = OnceLock::new();
    S.get_or_init(|| {
        Mutex::new(State {
            initialized: false,
            allocs: vec![None; MAX_TRACKED_ALLOCS],
            streams: [StreamSlot::default(); MAX_TRACKED_STREAMS],
            events: [EventSlot::default(); MAX_TRACKED_EVENTS],
            ctxs: [false; MAX_TRACKED_CTXS],
            ctx_stack: Vec::new(),
            next_stream_id: 1,
            target: None,
            inliner: FunctionInliner::default(),
            modules: Vec::new(),
            functions: Vec::new(),
            qmd: QmdCache::default(),
            last_target_code: None,
        })
    })
    .lock()
    .unwrap_or_else(|p| p.into_inner())
}

fn monotonic_ns() -> u64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

fn slot_of(table: &[u8], h: *const c_void) -> Option<usize> {
    let p = h as usize;
    let lo = table.as_ptr() as usize;
    if p < lo || p >= lo + table.len() || !(p - lo).is_multiple_of(HANDLE_STRIDE) {
        return None;
    }
    Some((p - lo) / HANDLE_STRIDE)
}

impl State {
    /// `validate_stream(h, allow_default)`: Some(None) is the default stream.
    fn stream(&self, h: *const c_void, allow_default: bool) -> Option<Option<usize>> {
        if h.is_null() {
            return if allow_default { Some(None) } else { None };
        }
        let i = slot_of(&STREAM_HANDLES, h)?;
        self.streams[i].in_use.then_some(Some(i))
    }
    fn event(&self, h: *const c_void) -> Option<usize> {
        if h.is_null() {
            return None;
        }
        let i = slot_of(&EVENT_HANDLES, h)?;
        self.events[i].in_use.then_some(i)
    }
    /// `find_tracked_alloc(dptr)`: (slot, offset).
    fn tracked(&self, dptr: CUdeviceptr) -> Option<(Alloc, usize)> {
        if dptr == 0 {
            return None;
        }
        self.allocs
            .iter()
            .flatten()
            .find(|a| dptr >= a.base && dptr - a.base < a.requested)
            .map(|a| (*a, dptr - a.base))
    }
    fn free(&mut self, dptr: CUdeviceptr) -> CUresult {
        if dptr == 0 {
            return cu::ERROR_INVALID_VALUE;
        }
        let Some(slot) = self
            .allocs
            .iter()
            .position(|a| a.is_some_and(|a| a.base == dptr))
        else {
            return cu::ERROR_INVALID_VALUE;
        };
        let a = self.allocs[slot].take().expect("slot in use");
        // SAFETY: base/layout come from alloc_zeroed in State::alloc.
        unsafe { dealloc(a.base as *mut u8, a.layout) };
        cu::SUCCESS
    }
    fn alloc(&mut self, bytesize: usize) -> Result<CUdeviceptr, CUresult> {
        if bytesize == 0 || bytesize > usize::MAX - 255 {
            return Err(cu::ERROR_INVALID_VALUE);
        }
        let slot = self
            .allocs
            .iter()
            .position(Option::is_none)
            .ok_or(cu::ERROR_OUT_OF_MEMORY)?;
        let aligned = (bytesize + 255) & !255usize;
        let layout = Layout::from_size_align(aligned, 16).map_err(|_| cu::ERROR_OUT_OF_MEMORY)?;
        // SAFETY: layout has a non-zero size.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(cu::ERROR_OUT_OF_MEMORY);
        }
        self.allocs[slot] = Some(Alloc {
            base: ptr as usize,
            requested: bytesize,
            layout,
        });
        Ok(ptr as usize)
    }
    fn target(&mut self) -> Target {
        *self.target.get_or_insert_with(|| {
            match std::env::var("CUDA_TRANSLATOR_TARGET").as_deref() {
                Ok("hip") => Target::Hip,
                Ok("tpu") => Target::Tpu,
                _ => Target::Vulkan,
            }
        })
    }
    fn module(&self, h: *const c_void) -> Option<&ModuleRec> {
        self.modules
            .iter()
            .find(|m| std::ptr::eq(&***m, h as *const ModuleRec))
            .map(|b| &**b)
    }
    fn function(&self, h: *const c_void) -> Option<&FuncRec> {
        self.functions
            .iter()
            .find(|f| std::ptr::eq(&***f, h as *const FuncRec))
            .map(|b| &**b)
    }
}

// ---------------------------------------------------------------- initialization and devices

#[no_mangle]
pub extern "C" fn cuInit(flags: c_uint) -> CUresult {
    if flags != 0 {
        return cu::ERROR_INVALID_VALUE;
    }
    let mut s = state();
    if !s.initialized {
        // Same bytes as the C original's printf: a bare "\n" (measured, also on Windows).
        use std::io::Write;
        let line = format!("[CUDA_Translator] Intercepted cuInit(Flags={flags})\n");
        let _ = std::io::stdout().write_all(line.as_bytes());
        let _ = std::io::stdout().flush();
    }
    s.initialized = true;
    cu::SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn cuDeviceGetCount(count: *mut c_int) -> CUresult {
    if count.is_null() {
        return cu::ERROR_INVALID_VALUE;
    }
    *count = 1;
    cu::SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn cuDeviceGet(device: *mut c_int, ordinal: c_int) -> CUresult {
    if device.is_null() {
        return cu::ERROR_INVALID_VALUE;
    }
    if ordinal != 0 {
        return cu::ERROR_INVALID_DEVICE;
    }
    *device = ordinal;
    cu::SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn cuDeviceGetName(name: *mut c_char, len: c_int, _dev: c_int) -> CUresult {
    if name.is_null() || len <= 0 {
        return cu::ERROR_INVALID_VALUE;
    }
    let dev_name = b"CUDA_Translator Virtualized Accelerator (Vulkan/ROCm)";
    let n = (len - 1) as usize;
    // strncpy(name, dev_name, len - 1): copy, then pad with NULs up to n.
    for i in 0..n {
        *name.add(i) = if i < dev_name.len() {
            dev_name[i] as c_char
        } else {
            0
        };
    }
    *name.add(n) = 0;
    cu::SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn cuDeviceGetAttribute(
    pi: *mut c_int,
    attrib: c_int,
    _dev: c_int,
) -> CUresult {
    if pi.is_null() {
        return cu::ERROR_INVALID_VALUE;
    }
    *pi = match attrib {
        ATTR_MULTIPROCESSOR_COUNT => 64,
        ATTR_PCI_DEVICE_ID => 0x2204,
        ATTR_WARP_SIZE => 32,
        ATTR_MAX_THREADS_PER_MULTIPROCESSOR => 1536,
        ATTR_CC_MAJOR => 8,
        ATTR_CC_MINOR => 0,
        _ => 0,
    };
    cu::SUCCESS
}

// ---------------------------------------------------------------- contexts

#[no_mangle]
pub unsafe extern "C" fn cuCtxCreate(
    pctx: *mut *mut c_void,
    _flags: c_uint,
    dev: c_int,
) -> CUresult {
    if pctx.is_null() {
        return cu::ERROR_INVALID_VALUE;
    }
    if dev != 0 {
        return cu::ERROR_INVALID_DEVICE;
    }
    let mut s = state();
    let Some(idx) = s.ctxs.iter().position(|&used| !used) else {
        return cu::ERROR_OUT_OF_MEMORY;
    };
    s.ctxs[idx] = true;
    let h = CTX_HANDLE + idx;
    s.ctx_stack.push(h);
    *pctx = h as *mut c_void;
    cu::SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn cuCtxCreate_v2(
    pctx: *mut *mut c_void,
    flags: c_uint,
    dev: c_int,
) -> CUresult {
    cuCtxCreate(pctx, flags, dev)
}

#[no_mangle]
pub extern "C" fn cuCtxDestroy(ctx: *mut c_void) -> CUresult {
    if ctx.is_null() {
        return cu::ERROR_INVALID_VALUE;
    }
    let h = ctx as usize;
    if !(CTX_HANDLE..CTX_HANDLE + MAX_TRACKED_CTXS).contains(&h) {
        return cu::ERROR_INVALID_CONTEXT;
    }
    let idx = h - CTX_HANDLE;
    let mut s = state();
    if !s.ctxs[idx] {
        return cu::ERROR_INVALID_CONTEXT;
    }
    s.ctxs[idx] = false;
    s.ctx_stack.retain(|&c| c != h);
    cu::SUCCESS
}

#[no_mangle]
pub extern "C" fn cuCtxDestroy_v2(ctx: *mut c_void) -> CUresult {
    cuCtxDestroy(ctx)
}

#[no_mangle]
pub unsafe extern "C" fn cuCtxGetCurrent(pctx: *mut *mut c_void) -> CUresult {
    if pctx.is_null() {
        return cu::ERROR_INVALID_VALUE;
    }
    let s = state();
    let cur = s.ctx_stack.last().copied().unwrap_or(0);
    *pctx = cur as *mut c_void;
    cu::SUCCESS
}

#[no_mangle]
pub extern "C" fn cuCtxSynchronize() -> CUresult {
    cu::SUCCESS
}

// ---------------------------------------------------------------- memory

#[no_mangle]
pub unsafe extern "C" fn cuMemAlloc(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult {
    if dptr.is_null() || bytesize == 0 || bytesize > usize::MAX - 255 {
        return cu::ERROR_INVALID_VALUE;
    }
    match state().alloc(bytesize) {
        Ok(p) => {
            *dptr = p;
            cu::SUCCESS
        }
        Err(e) => e,
    }
}

#[no_mangle]
pub unsafe extern "C" fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult {
    cuMemAlloc(dptr, bytesize)
}

#[no_mangle]
pub extern "C" fn cuMemFree(dptr: CUdeviceptr) -> CUresult {
    state().free(dptr)
}

#[no_mangle]
pub extern "C" fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult {
    cuMemFree(dptr)
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyHtoD(dst: CUdeviceptr, src: *const c_void, n: usize) -> CUresult {
    if dst == 0 || src.is_null() {
        return cu::ERROR_INVALID_VALUE;
    }
    match state().tracked(dst) {
        Some((a, off)) if n <= a.requested - off => {
            if n > 0 {
                std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n);
            }
            cu::SUCCESS
        }
        _ => cu::ERROR_INVALID_VALUE,
    }
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyHtoD_v2(
    dst: CUdeviceptr,
    src: *const c_void,
    n: usize,
) -> CUresult {
    cuMemcpyHtoD(dst, src, n)
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoH(dst: *mut c_void, src: CUdeviceptr, n: usize) -> CUresult {
    if dst.is_null() || src == 0 {
        return cu::ERROR_INVALID_VALUE;
    }
    match state().tracked(src) {
        Some((a, off)) if n <= a.requested - off => {
            if n > 0 {
                std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n);
            }
            cu::SUCCESS
        }
        _ => cu::ERROR_INVALID_VALUE,
    }
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoH_v2(dst: *mut c_void, src: CUdeviceptr, n: usize) -> CUresult {
    cuMemcpyDtoH(dst, src, n)
}

fn stream_ok(h: *const c_void) -> bool {
    state().stream(h, true).is_some()
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyHtoDAsync(
    dst: CUdeviceptr,
    src: *const c_void,
    n: usize,
    h: *mut c_void,
) -> CUresult {
    if !stream_ok(h) {
        return cu::ERROR_INVALID_VALUE;
    }
    cuMemcpyHtoD(dst, src, n)
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyHtoDAsync_v2(
    dst: CUdeviceptr,
    src: *const c_void,
    n: usize,
    h: *mut c_void,
) -> CUresult {
    cuMemcpyHtoDAsync(dst, src, n, h)
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoHAsync(
    dst: *mut c_void,
    src: CUdeviceptr,
    n: usize,
    h: *mut c_void,
) -> CUresult {
    if !stream_ok(h) {
        return cu::ERROR_INVALID_VALUE;
    }
    cuMemcpyDtoH(dst, src, n)
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoHAsync_v2(
    dst: *mut c_void,
    src: CUdeviceptr,
    n: usize,
    h: *mut c_void,
) -> CUresult {
    cuMemcpyDtoHAsync(dst, src, n, h)
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoD(dst: CUdeviceptr, src: CUdeviceptr, n: usize) -> CUresult {
    if dst == 0 || src == 0 {
        return cu::ERROR_INVALID_VALUE;
    }
    let s = state();
    let (Some((da, doff)), Some((sa, soff))) = (s.tracked(dst), s.tracked(src)) else {
        return cu::ERROR_INVALID_VALUE;
    };
    if n > da.requested - doff || n > sa.requested - soff {
        return cu::ERROR_INVALID_VALUE;
    }
    if n > 0 {
        std::ptr::copy(src as *const u8, dst as *mut u8, n);
    }
    cu::SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoD_v2(dst: CUdeviceptr, src: CUdeviceptr, n: usize) -> CUresult {
    cuMemcpyDtoD(dst, src, n)
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoDAsync(
    dst: CUdeviceptr,
    src: CUdeviceptr,
    n: usize,
    h: *mut c_void,
) -> CUresult {
    if !stream_ok(h) {
        return cu::ERROR_INVALID_VALUE;
    }
    cuMemcpyDtoD(dst, src, n)
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoDAsync_v2(
    dst: CUdeviceptr,
    src: CUdeviceptr,
    n: usize,
    h: *mut c_void,
) -> CUresult {
    cuMemcpyDtoDAsync(dst, src, n, h)
}

#[no_mangle]
pub unsafe extern "C" fn cuMemsetD32(dst: CUdeviceptr, ui: c_uint, n: usize) -> CUresult {
    if dst == 0 || n > usize::MAX / 4 {
        return cu::ERROR_INVALID_VALUE;
    }
    match state().tracked(dst) {
        Some((a, off)) if n * 4 <= a.requested - off => {
            let p = dst as *mut u32;
            for i in 0..n {
                p.add(i).write_unaligned(ui);
            }
            cu::SUCCESS
        }
        _ => cu::ERROR_INVALID_VALUE,
    }
}

#[no_mangle]
pub unsafe extern "C" fn cuMemsetD32_v2(dst: CUdeviceptr, ui: c_uint, n: usize) -> CUresult {
    cuMemsetD32(dst, ui, n)
}

#[no_mangle]
pub unsafe extern "C" fn cuMemsetD8(dst: CUdeviceptr, uc: u8, n: usize) -> CUresult {
    if dst == 0 {
        return cu::ERROR_INVALID_VALUE;
    }
    match state().tracked(dst) {
        Some((a, off)) if n <= a.requested - off => {
            if n > 0 {
                std::ptr::write_bytes(dst as *mut u8, uc, n);
            }
            cu::SUCCESS
        }
        _ => cu::ERROR_INVALID_VALUE,
    }
}

#[no_mangle]
pub unsafe extern "C" fn cuMemsetD8_v2(dst: CUdeviceptr, uc: u8, n: usize) -> CUresult {
    cuMemsetD8(dst, uc, n)
}

// ---------------------------------------------------------------- streams and events

#[no_mangle]
pub unsafe extern "C" fn cuStreamCreate(ph: *mut *mut c_void, flags: c_uint) -> CUresult {
    if ph.is_null() {
        return cu::ERROR_INVALID_VALUE;
    }
    let mut s = state();
    let Some(i) = s.streams.iter().position(|x| !x.in_use) else {
        return cu::ERROR_OUT_OF_MEMORY;
    };
    let id = s.next_stream_id;
    s.next_stream_id += 1;
    s.streams[i] = StreamSlot {
        in_use: true,
        _flags: flags,
        _id: id,
    };
    *ph = STREAM_HANDLES.as_ptr().add(i * HANDLE_STRIDE) as *mut c_void;
    cu::SUCCESS
}

#[no_mangle]
pub extern "C" fn cuStreamSynchronize(h: *mut c_void) -> CUresult {
    if stream_ok(h) {
        cu::SUCCESS
    } else {
        cu::ERROR_INVALID_VALUE
    }
}

#[no_mangle]
pub extern "C" fn cuStreamWaitEvent(h: *mut c_void, ev: *mut c_void, _flags: c_uint) -> CUresult {
    let s = state();
    if s.stream(h, true).is_none() || s.event(ev).is_none() {
        return cu::ERROR_INVALID_VALUE;
    }
    cu::SUCCESS
}

#[no_mangle]
pub extern "C" fn cuStreamDestroy(h: *mut c_void) -> CUresult {
    let mut s = state();
    match s.stream(h, false) {
        Some(Some(i)) => {
            s.streams[i] = StreamSlot::default();
            cu::SUCCESS
        }
        _ => cu::ERROR_INVALID_VALUE,
    }
}

#[no_mangle]
pub extern "C" fn cuStreamDestroy_v2(h: *mut c_void) -> CUresult {
    cuStreamDestroy(h)
}

#[no_mangle]
pub unsafe extern "C" fn cuEventCreate(ph: *mut *mut c_void, flags: c_uint) -> CUresult {
    if ph.is_null() {
        return cu::ERROR_INVALID_VALUE;
    }
    let mut s = state();
    let Some(i) = s.events.iter().position(|x| !x.in_use) else {
        return cu::ERROR_OUT_OF_MEMORY;
    };
    s.events[i] = EventSlot {
        in_use: true,
        recorded: false,
        _flags: flags,
        timestamp_ns: 0,
    };
    *ph = EVENT_HANDLES.as_ptr().add(i * HANDLE_STRIDE) as *mut c_void;
    cu::SUCCESS
}

#[no_mangle]
pub extern "C" fn cuEventRecord(ev: *mut c_void, h: *mut c_void) -> CUresult {
    let mut s = state();
    let (Some(i), Some(_)) = (s.event(ev), s.stream(h, true)) else {
        return cu::ERROR_INVALID_VALUE;
    };
    s.events[i].timestamp_ns = monotonic_ns();
    s.events[i].recorded = true;
    cu::SUCCESS
}

#[no_mangle]
pub extern "C" fn cuEventSynchronize(ev: *mut c_void) -> CUresult {
    if state().event(ev).is_some() {
        cu::SUCCESS
    } else {
        cu::ERROR_INVALID_VALUE
    }
}

#[no_mangle]
pub unsafe extern "C" fn cuEventElapsedTime(
    ms: *mut f32,
    start: *mut c_void,
    end: *mut c_void,
) -> CUresult {
    let s = state();
    let (Some(a), Some(b)) = (s.event(start), s.event(end)) else {
        return cu::ERROR_INVALID_VALUE;
    };
    if ms.is_null() || !s.events[a].recorded || !s.events[b].recorded {
        return cu::ERROR_INVALID_VALUE;
    }
    // Signed: an end event recorded before the start gives a negative time, as
    // the real driver reports, instead of wrapping around.
    *ms = (s.events[b]
        .timestamp_ns
        .wrapping_sub(s.events[a].timestamp_ns) as i64 as f64
        / 1_000_000.0) as f32;
    cu::SUCCESS
}

#[no_mangle]
pub extern "C" fn cuEventDestroy(ev: *mut c_void) -> CUresult {
    let mut s = state();
    match s.event(ev) {
        Some(i) => {
            s.events[i] = EventSlot::default();
            cu::SUCCESS
        }
        None => cu::ERROR_INVALID_VALUE,
    }
}

#[no_mangle]
pub extern "C" fn cuEventDestroy_v2(ev: *mut c_void) -> CUresult {
    cuEventDestroy(ev)
}

// ---------------------------------------------------------------- modules and launches (new behaviour)

/// Read the image behind a `cuModuleLoadData` pointer (see the crate docs).
///
/// # Safety
/// `image` must point to a fatbin, an ELF image or a NUL-terminated string, readable
/// for the length that format's own header implies.
pub unsafe fn image_bytes(image: *const u8) -> Vec<u8> {
    let cap = MAX_CONTAINER_BYTES + 1;
    let at = |i: usize| *image.add(i);
    let mut head = Vec::new();
    while head.len() < 4 && at(head.len()) != 0 {
        head.push(at(head.len()));
    }
    let read = |n: usize| std::slice::from_raw_parts(image, n.min(cap)).to_vec();
    if head.len() == 4 && u32::from_le_bytes([head[0], head[1], head[2], head[3]]) == FATBIN_MAGIC {
        let h = read(16);
        let hdr = u16::from_le_bytes([h[6], h[7]]) as u128;
        let fat = u64::from_le_bytes(h[8..16].try_into().expect("8 bytes")) as u128;
        return read((hdr + fat).max(16).min(cap as u128) as usize);
    }
    if head == b"\x7fELF" {
        // The image runs to the end of whichever comes last: the section header
        // table, the program header table (ptxas puts it at the very end of a
        // cubin), a section's file data (NOBITS sections take no file space),
        // or a segment's file data.
        let u16_at = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]) as u128;
        let u32_at = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().expect("4"));
        let u64_at =
            |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().expect("8")) as u128;
        let h = read(64);
        let (phoff, shoff) = (u64_at(&h, 32), u64_at(&h, 40));
        let (phent, phnum) = (u16_at(&h, 54), u16_at(&h, 56));
        let (shent, shnum) = (u16_at(&h, 58), u16_at(&h, 60));
        let sh_end = shoff + shent * shnum;
        let ph_end = phoff + phent * phnum;
        let mut end = 64u128;
        if shoff > 0 {
            end = end.max(sh_end);
        }
        if phoff > 0 {
            end = end.max(ph_end);
        }
        if shoff > 0 && shent >= 64 && sh_end <= cap as u128 {
            let all = read(sh_end as usize);
            for i in 0..shnum {
                let o = (shoff + i * shent) as usize;
                if u32_at(&all, o + 4) != SHT_NOBITS {
                    end = end.max(u64_at(&all, o + 24) + u64_at(&all, o + 32));
                }
            }
        }
        if phoff > 0 && phent >= 56 && ph_end <= cap as u128 {
            let all = read(ph_end as usize);
            for i in 0..phnum {
                let o = (phoff + i * phent) as usize;
                end = end.max(u64_at(&all, o + 8) + u64_at(&all, o + 32));
            }
        }
        return read(end.min(cap as u128) as usize);
    }
    let mut n = 0;
    while n < cap && at(n) != 0 {
        n += 1;
    }
    read(n)
}

#[no_mangle]
pub unsafe extern "C" fn cuModuleLoadData(
    module: *mut *mut c_void,
    image: *const c_void,
) -> CUresult {
    if module.is_null() || image.is_null() {
        return cu::ERROR_INVALID_VALUE;
    }
    let bytes = image_bytes(image as *const u8);
    let mut s = state();
    let target = s.target();
    let compiled = compile_image(Image::Bytes(&bytes), target, &mut s.inliner);
    let m = match compiled {
        Ok(Ok(m)) => m,
        Ok(Err(code)) => return code,
        Err(_python_would_raise) => return cu::ERROR_INVALID_IMAGE,
    };
    let mut globals = Vec::new();
    for (name, total, init) in module_globals(&m) {
        if let Ok(d) = s.alloc(total) {
            if let Some(init) = init.filter(|b| !b.is_empty()) {
                let n = init.len().min(total);
                std::ptr::copy_nonoverlapping(init.as_ptr(), d as *mut u8, n);
            }
            globals.retain(|(g, _, _): &(String, usize, usize)| *g != name);
            globals.push((name, d, total));
        }
    }
    let rec = Box::new(ModuleRec { module: m, globals });
    *module = &*rec as *const ModuleRec as *mut c_void;
    s.modules.push(rec);
    cu::SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn cuModuleLoadDataEx(
    module: *mut *mut c_void,
    image: *const c_void,
    _num_options: c_uint,
    _options: *mut *mut c_void,
    _option_values: *mut *mut c_void,
) -> CUresult {
    cuModuleLoadData(module, image)
}

#[no_mangle]
pub unsafe extern "C" fn cuModuleGetFunction(
    hfunc: *mut *mut c_void,
    hmod: *mut c_void,
    name: *const c_char,
) -> CUresult {
    if hfunc.is_null() || name.is_null() {
        return cu::ERROR_INVALID_VALUE;
    }
    let name = CStr::from_ptr(name).to_string_lossy().into_owned();
    let mut s = state();
    let Some(m) = s.module(hmod) else {
        return cu::ERROR_INVALID_IMAGE;
    };
    let Some(k) = m.module.kernels.iter().position(|k| k.name == name) else {
        return cu::ERROR_NOT_FOUND;
    };
    let mkey = m as *const ModuleRec as usize;
    // One handle per kernel, so repeated lookups hit the same QMD cache entries.
    if let Some(f) = s
        .functions
        .iter()
        .find(|f| f.live && f.module == mkey && f.kernel == k)
    {
        *hfunc = &**f as *const FuncRec as *mut c_void;
        return cu::SUCCESS;
    }
    let f = Box::new(FuncRec {
        module: mkey,
        kernel: k,
        live: true,
    });
    *hfunc = &*f as *const FuncRec as *mut c_void;
    s.functions.push(f);
    cu::SUCCESS
}

/// Unloads a module issued by `cuModuleLoadData`: frees its `.const` globals,
/// and its function handles stop working (`CUDA_ERROR_INVALID_HANDLE`, as the
/// Python driver returns). A handle this DLL did not issue, or NULL, gets
/// `CUDA_ERROR_INVALID_HANDLE` too, as the real driver returns for NULL.
#[no_mangle]
pub extern "C" fn cuModuleUnload(hmod: *mut c_void) -> CUresult {
    let mut s = state();
    let Some(pos) = s
        .modules
        .iter()
        .position(|m| std::ptr::eq(&**m, hmod as *const ModuleRec))
    else {
        return cu::ERROR_INVALID_HANDLE;
    };
    let rec = s.modules.remove(pos);
    let mkey = &*rec as *const ModuleRec as usize;
    for f in s.functions.iter_mut().filter(|f| f.module == mkey) {
        f.live = false;
    }
    for (_, d, _) in &rec.globals {
        s.free(*d);
    }
    cu::SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn cuModuleGetGlobal(
    dptr: *mut CUdeviceptr,
    bytes: *mut usize,
    hmod: *mut c_void,
    name: *const c_char,
) -> CUresult {
    if dptr.is_null() || name.is_null() {
        return cu::ERROR_INVALID_VALUE;
    }
    if !bytes.is_null() {
        *bytes = 0;
    }
    *dptr = 0;
    let name = CStr::from_ptr(name).to_string_lossy().into_owned();
    let s = state();
    let Some(m) = s.module(hmod) else {
        return cu::ERROR_INVALID_IMAGE;
    };
    match m.globals.iter().find(|(g, _, _)| *g == name) {
        Some((_, d, n)) => {
            *dptr = *d;
            if !bytes.is_null() {
                *bytes = *n;
            }
            cu::SUCCESS
        }
        None => cu::ERROR_NOT_FOUND,
    }
}

#[no_mangle]
pub unsafe extern "C" fn cuModuleGetGlobal_v2(
    dptr: *mut CUdeviceptr,
    bytes: *mut usize,
    hmod: *mut c_void,
    name: *const c_char,
) -> CUresult {
    cuModuleGetGlobal(dptr, bytes, hmod, name)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cuLaunchKernel(
    f: *mut c_void,
    grid_x: c_uint,
    grid_y: c_uint,
    grid_z: c_uint,
    block_x: c_uint,
    block_y: c_uint,
    block_z: c_uint,
    _shared_mem_bytes: c_uint,
    h: *mut c_void,
    _kernel_params: *mut *mut c_void,
    _extra: *mut *mut c_void,
) -> CUresult {
    let mut s = state();
    if f.is_null() {
        return cu::ERROR_INVALID_VALUE;
    }
    // As in the Python driver, a function of an unloaded module is checked first.
    if s.function(f).is_some_and(|func| !func.live) {
        return cu::ERROR_INVALID_HANDLE;
    }
    if s.stream(h, true).is_none()
        || [grid_x, grid_y, grid_z, block_x, block_y, block_z].contains(&0)
        || block_x as u64 * block_y as u64 * block_z as u64 > 1024
    {
        return cu::ERROR_INVALID_VALUE;
    }
    let Some(func) = s.function(f) else {
        return cu::ERROR_INVALID_VALUE;
    };
    let (mkey, kidx) = (func.module, func.kernel);
    let target = s.target();
    let State { modules, qmd, .. } = &mut *s;
    let rec = modules
        .iter()
        .find(|m| &***m as *const ModuleRec as usize == mkey)
        .expect("function refers to a loaded module");
    let kernel = &rec.module.kernels[kidx];
    let grid = [grid_x as i128, grid_y as i128, grid_z as i128];
    let block = [block_x as i128, block_y as i128, block_z as i128];
    let code = qmd
        .launch(f as usize, kernel, target, block, grid)
        .target_code
        .clone();
    s.last_target_code = Some(code);
    cu::SUCCESS
}

/// Not a CUDA symbol: copy the code generated by the last `cuLaunchKernel` into
/// `buf` (NUL-terminated, truncated to `cap - 1` bytes) and return its full length.
#[no_mangle]
pub unsafe extern "C" fn ctLastTargetCode(buf: *mut c_char, cap: usize) -> usize {
    let s = state();
    let Some(code) = &s.last_target_code else {
        return 0;
    };
    if !buf.is_null() && cap > 0 {
        let n = code.len().min(cap - 1);
        std::ptr::copy_nonoverlapping(code.as_ptr(), buf as *mut u8, n);
        *buf.add(n) = 0;
    }
    code.len()
}

// ---------------------------------------------------------------- cuGetProcAddress

#[cfg(windows)]
fn downstream_symbol(name: &CStr) -> *mut c_void {
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    static HANDLE: OnceLock<usize> = OnceLock::new();
    // SAFETY: plain Win32 calls with NUL-terminated names.
    let h = *HANDLE.get_or_init(|| unsafe { LoadLibraryA(c"nvcuda_real.dll".as_ptr()) } as usize);
    if h == 0 {
        return std::ptr::null_mut();
    }
    unsafe { GetProcAddress(h as *mut c_void, name.as_ptr()) }
}

#[cfg(not(windows))]
fn downstream_symbol(name: &CStr) -> *mut c_void {
    extern "C" {
        fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    const RTLD_LAZY: c_int = 1;
    static HANDLE: OnceLock<usize> = OnceLock::new();
    // SAFETY: plain libdl calls with NUL-terminated names.
    let h = *HANDLE.get_or_init(|| unsafe { dlopen(c"libcuda.so.1".as_ptr(), RTLD_LAZY) } as usize);
    if h == 0 {
        return std::ptr::null_mut();
    }
    unsafe { dlsym(h as *mut c_void, name.as_ptr()) }
}

fn proc_table(name: &[u8]) -> Option<*mut c_void> {
    macro_rules! table {
        ($($f:ident),* $(,)?) => {
            match name {
                $(n if n == stringify!($f).as_bytes() => Some($f as *mut c_void),)*
                _ => None,
            }
        };
    }
    table!(
        cuInit,
        cuDeviceGetCount,
        cuDeviceGet,
        cuDeviceGetName,
        cuDeviceGetAttribute,
        cuCtxCreate,
        cuCtxCreate_v2,
        cuCtxDestroy,
        cuCtxDestroy_v2,
        cuCtxGetCurrent,
        cuCtxSynchronize,
        cuMemAlloc,
        cuMemAlloc_v2,
        cuMemFree,
        cuMemFree_v2,
        cuMemcpyHtoD,
        cuMemcpyHtoD_v2,
        cuMemcpyHtoDAsync,
        cuMemcpyHtoDAsync_v2,
        cuMemcpyDtoH,
        cuMemcpyDtoH_v2,
        cuMemcpyDtoHAsync,
        cuMemcpyDtoHAsync_v2,
        cuMemcpyDtoD,
        cuMemcpyDtoD_v2,
        cuMemcpyDtoDAsync,
        cuMemcpyDtoDAsync_v2,
        cuMemsetD32,
        cuMemsetD32_v2,
        cuMemsetD8,
        cuMemsetD8_v2,
        cuStreamCreate,
        cuStreamSynchronize,
        cuStreamWaitEvent,
        cuStreamDestroy,
        cuStreamDestroy_v2,
        cuEventCreate,
        cuEventRecord,
        cuEventSynchronize,
        cuEventElapsedTime,
        cuEventDestroy,
        cuEventDestroy_v2,
        cuModuleLoadData,
        cuModuleLoadDataEx,
        cuModuleGetFunction,
        cuModuleGetGlobal,
        cuModuleGetGlobal_v2,
        cuModuleUnload,
        cuLaunchKernel,
        cuGetProcAddress,
        cuGetProcAddress_v2,
    )
}

#[no_mangle]
pub unsafe extern "C" fn cuGetProcAddress(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    _cuda_version: c_int,
    _flags: u64,
) -> CUresult {
    if symbol.is_null() || pfn.is_null() {
        return cu::ERROR_INVALID_VALUE;
    }
    let name = CStr::from_ptr(symbol);
    if let Some(p) = proc_table(name.to_bytes()) {
        *pfn = p;
        return cu::SUCCESS;
    }
    let d = downstream_symbol(name);
    if !d.is_null() {
        *pfn = d;
        return cu::SUCCESS;
    }
    *pfn = std::ptr::null_mut();
    cu::ERROR_NOT_FOUND
}

#[no_mangle]
pub unsafe extern "C" fn cuGetProcAddress_v2(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    cuda_version: c_int,
    flags: u64,
    symbol_status: *mut c_void,
) -> CUresult {
    let r = cuGetProcAddress(symbol, pfn, cuda_version, flags);
    if !symbol_status.is_null() {
        *(symbol_status as *mut c_int) = (r == cu::SUCCESS) as c_int;
    }
    r
}
