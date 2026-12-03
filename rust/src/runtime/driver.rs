//! Port of `cuda_translator/runtime/driver_api.py` (`CUDADriverRuntime`).
//!
//! Virtual device memory, streams with deferred operation queues, events,
//! module loading (unpack -> parse -> passes), `.const` globals and the QMD
//! launch cache with target-code generation, with the Python's return codes and
//! ordering. Not ported: `execute_host_sim=True` launches, which run the Python
//! host simulator (`host_runner.py`); the simulator stays in Python.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

use indexmap::IndexMap;

use crate::backend::{hip, tpu, vulkan};
use crate::frontend::{fatbin, lexer, parser::Parser};
use crate::ir::module::{Kernel, Module};
use crate::py::{PyErr, PyResult, FATBIN_SECURITY_ERROR, PTX_PARSER_ERROR};
use crate::transform::{inliner::FunctionInliner, optimizer, simple};
use crate::Target;

/// `CUResult` values.
pub mod cu {
    pub const SUCCESS: i32 = 0;
    pub const ERROR_INVALID_VALUE: i32 = 1;
    pub const ERROR_OUT_OF_MEMORY: i32 = 2;
    pub const ERROR_NOT_INITIALIZED: i32 = 3;
    pub const ERROR_INVALID_DEVICE: i32 = 101;
    pub const ERROR_INVALID_IMAGE: i32 = 200;
    pub const ERROR_INVALID_CONTEXT: i32 = 201;
    pub const ERROR_INVALID_PTX: i32 = 218;
    pub const ERROR_INVALID_HANDLE: i32 = 400;
    pub const ERROR_NOT_FOUND: i32 = 500;
}

/// What `cuModuleLoadData` was given: a `str` or a bytes-like object.
pub enum Image<'a> {
    Text(&'a str),
    Bytes(&'a [u8]),
}

pub type Dim3 = [i128; 3];
/// A kernel handle: (module id, index in `module.kernels`) -- Python uses the object.
pub type KernelRef = (u64, usize);
pub type HostBuf = Rc<RefCell<Vec<u8>>>;
type DevBuf = Rc<RefCell<Vec<u8>>>;

/// Exceptions `cuModuleLoadData` catches: `FatbinSecurityError, SyntaxError,
/// ValueError, UnicodeDecodeError` (the first and last are `ValueError`s).
/// `except (FatbinSecurityError, SyntaxError, ValueError, UnicodeDecodeError)`
/// around `unpack_ptx_source`.
fn caught_by_unpack(e: &PyErr) -> bool {
    matches!(
        e.kind.as_str(),
        "ValueError" | "UnicodeDecodeError" | "SyntaxError"
    ) || e.kind == FATBIN_SECURITY_ERROR
}

/// `except (PTXParserError, SyntaxError, ValueError, OverflowError)` around
/// parsing and the translation passes (UnicodeDecodeError is a ValueError).
fn caught_by_compile(e: &PyErr) -> bool {
    matches!(
        e.kind.as_str(),
        "ValueError" | "UnicodeDecodeError" | "SyntaxError" | "OverflowError"
    ) || e.kind == PTX_PARSER_ERROR
}

/// The compile half of `cuModuleLoadData`, shared with the C ABI interposer.
/// `Ok(Ok(module))` on success, `Ok(Err(code))` for a rejected image, `Err` for
/// an exception the Python lets propagate.
pub fn compile_image(
    image: Image<'_>,
    target: Target,
    inliner: &mut FunctionInliner,
) -> PyResult<Result<Module, i32>> {
    let unpacked = match image {
        Image::Text(t) if t.len() > fatbin::MAX_CONTAINER_BYTES => Err(PyErr::fatbin(format!(
            "Input PTX exceeds MAX_CONTAINER_BYTES ({})",
            fatbin::MAX_CONTAINER_BYTES
        ))),
        Image::Text(t) => Ok(t.to_string()),
        Image::Bytes(b) => fatbin::unpack_ptx_source(b),
    };
    let text = match unpacked {
        Ok(t) => t,
        Err(e) if caught_by_unpack(&e) => return Ok(Err(cu::ERROR_INVALID_IMAGE)),
        Err(e) => return Err(e),
    };
    let compiled = (|| -> PyResult<Option<Module>> {
        let mut module = Parser::new(lexer::tokenize(&text)).parse_module("cuda_module")?;
        if module.kernels.is_empty() && !text.contains(".version") {
            return Ok(None);
        }
        inliner.run_on_module(&mut module)?;
        simple::warp_to_wavefront(&mut module, if target == Target::Hip { 64 } else { 32 });
        simple::lds_normalize(&mut module);
        simple::matrix_accelerate(&mut module);
        optimizer::run_execution_optimizer_with(&mut module, false)?;
        Ok(Some(module))
    })();
    match compiled {
        Ok(Some(module)) => Ok(Ok(module)),
        Ok(None) => Ok(Err(cu::ERROR_INVALID_IMAGE)),
        // Like the real driver: text it recognises as PTX (it has `.version`)
        // but cannot compile is CUDA_ERROR_INVALID_PTX; anything else is not
        // an image it can load at all.
        Err(e) if caught_by_compile(&e) => Ok(Err(if text.contains(".version") {
            cu::ERROR_INVALID_PTX
        } else {
            cu::ERROR_INVALID_IMAGE
        })),
        Err(e) => Err(e),
    }
}

/// `.const` and `.global` globals `cuModuleLoadData` allocates: (name, byte size, initializer).
pub fn module_globals(module: &Module) -> Vec<(String, usize, Option<Vec<u8>>)> {
    let mut const_data = module.const_data.clone();
    let mut global_data = module.global_data.clone();
    for k in &module.kernels {
        for (n, v) in &k.const_data {
            const_data.entry(n.clone()).or_insert_with(|| v.clone());
        }
        for (n, v) in &k.global_data {
            global_data.entry(n.clone()).or_insert_with(|| v.clone());
        }
    }
    let mut seen: IndexMap<String, (usize, Option<Vec<u8>>)> = IndexMap::new();
    let mut push_alloc = |name: &str, count: i128, bw: i128, init: Option<&Vec<u8>>| {
        if !seen.contains_key(name) {
            let elem = std::cmp::max(1, bw.div_euclid(8));
            let total = std::cmp::max(1, std::cmp::max(1, count) * elem) as usize;
            seen.insert(name.to_string(), (total, init.cloned()));
        }
    };
    for ca in &module.const_allocs {
        push_alloc(
            &ca.name,
            ca.count,
            ca.element_type.bitwidth_or(32),
            const_data.get(&ca.name),
        );
    }
    for k in &module.kernels {
        for ca in &k.const_allocs {
            push_alloc(
                &ca.name,
                ca.count,
                ca.element_type.bitwidth_or(32),
                const_data.get(&ca.name),
            );
        }
    }
    for ga in &module.global_allocs {
        push_alloc(
            &ga.name,
            ga.count,
            ga.element_type.bitwidth_or(32),
            global_data.get(&ga.name),
        );
    }
    for k in &module.kernels {
        for ga in &k.global_allocs {
            push_alloc(
                &ga.name,
                ga.count,
                ga.element_type.bitwidth_or(32),
                global_data.get(&ga.name),
            );
        }
    }
    seen.into_iter()
        .map(|(name, (total, init))| (name, total, init))
        .collect()
}

/// `QMDDescriptor`.
#[derive(Debug, Clone, PartialEq)]
pub struct Qmd {
    pub kernel_name: String,
    pub block_dim: Dim3,
    pub grid_dim: Option<Dim3>,
    pub shared_mem_bytes: i128,
    pub register_count: usize,
    pub target_code: String,
}

/// The QMD launch cache (`qmd_cache`, FIFO-evicted at 512 entries).
pub struct QmdCache<K> {
    pub entries: IndexMap<(K, String, Dim3, Option<Dim3>), Qmd>,
    pub hits: u64,
}

impl<K: std::hash::Hash + Eq + Clone> Default for QmdCache<K> {
    fn default() -> Self {
        QmdCache {
            entries: IndexMap::new(),
            hits: 0,
        }
    }
}

impl<K: std::hash::Hash + Eq + Clone> QmdCache<K> {
    /// Look up or generate the target code for one launch.
    pub fn launch(
        &mut self,
        key: K,
        kernel: &Kernel,
        target: Target,
        block: Dim3,
        grid: Dim3,
    ) -> &Qmd {
        let grid_key = if target == Target::Tpu {
            Some(grid)
        } else {
            None
        };
        let full = (key, kernel.name.clone(), block, grid_key);
        if self.entries.contains_key(&full) {
            self.hits += 1;
            return &self.entries[&full];
        }
        let single = Module {
            kernels: vec![kernel.clone()],
            ..Module::new("dispatch")
        };
        let target_code = match target {
            Target::Vulkan => vulkan::generate_with(&single, block),
            Target::Tpu => tpu::generate_with(&single, block, grid),
            Target::Hip => hip::generate(&single),
        };
        let shared: i128 = kernel
            .shared_allocs
            .iter()
            .map(|a| std::cmp::max(1, a.element_type.bitwidth_or(32).div_euclid(8)) * a.count)
            .sum();
        let qmd = Qmd {
            kernel_name: kernel.name.clone(),
            block_dim: block,
            grid_dim: grid_key,
            shared_mem_bytes: shared,
            register_count: kernel.registers.len(),
            target_code,
        };
        if self.entries.len() >= 512 {
            self.entries.shift_remove_index(0);
        }
        self.entries.insert(full.clone(), qmd);
        &self.entries[&full]
    }
}

struct Allocation {
    size: usize,
    buf: DevBuf,
}

enum Op {
    Write {
        buf: DevBuf,
        offset: usize,
        data: Vec<u8>,
    },
    ReadToHost {
        buf: DevBuf,
        offset: usize,
        count: usize,
        dst: HostBuf,
    },
    DevToDev {
        dst: DevBuf,
        doff: usize,
        src: DevBuf,
        soff: usize,
        count: usize,
    },
    MarkEvent(u64),
    WaitEvent {
        src_stream: u64,
        target_seq: u64,
    },
}

struct Stream {
    queue: Vec<(u64, Op)>,
}

#[derive(Default)]
struct Event {
    recorded: bool,
    completed: bool,
    stream_id: u64,
    record_seq: u64,
    timestamp_ns: u128,
}

/// `CUDADriverRuntime(target_backend)`.
pub struct Driver {
    pub target: Target,
    pub initialized: bool,
    next_dptr: u64,
    allocations: IndexMap<u64, Allocation>,
    pub modules: IndexMap<u64, Module>,
    next_module_id: u64,
    module_globals: IndexMap<u64, IndexMap<String, (u64, usize)>>,
    streams: IndexMap<u64, Stream>,
    next_stream_id: u64,
    events: IndexMap<u64, Event>,
    next_event_id: u64,
    next_op_seq: u64,
    pub last_target_code: Option<String>,
    pub qmd: QmdCache<KernelRef>,
    inliner: FunctionInliner,
    clock: Instant,
}

/// `stream == 0 or stream is None`.
fn is_default(stream: Option<u64>) -> bool {
    matches!(stream, None | Some(0))
}

impl Driver {
    pub fn new(target: Target) -> Self {
        Driver {
            target,
            initialized: false,
            next_dptr: 0x1000_0000,
            allocations: IndexMap::new(),
            modules: IndexMap::new(),
            next_module_id: 1,
            module_globals: IndexMap::new(),
            streams: IndexMap::new(),
            next_stream_id: 0x40001,
            events: IndexMap::new(),
            next_event_id: 0x50001,
            next_op_seq: 1,
            last_target_code: None,
            qmd: QmdCache::default(),
            inliner: FunctionInliner::default(),
            clock: Instant::now(),
        }
    }

    fn now_ns(&self) -> u128 {
        self.clock.elapsed().as_nanos()
    }

    pub fn cu_init(&mut self, _flags: i64) -> i32 {
        self.initialized = true;
        cu::SUCCESS
    }

    pub fn cu_device_get_count(&self) -> (i32, i64) {
        if !self.initialized {
            return (cu::ERROR_NOT_INITIALIZED, 0);
        }
        (cu::SUCCESS, 1)
    }

    pub fn cu_mem_alloc(&mut self, size: i128) -> (i32, u64) {
        if !self.initialized {
            return (cu::ERROR_NOT_INITIALIZED, 0);
        }
        if size <= 0 {
            return (cu::ERROR_INVALID_VALUE, 0);
        }
        let dptr = self.next_dptr;
        self.next_dptr += ((size + 255) & !255) as u64;
        self.allocations.insert(
            dptr,
            Allocation {
                size: size as usize,
                buf: Rc::new(RefCell::new(vec![0; size as usize])),
            },
        );
        (cu::SUCCESS, dptr)
    }

    pub fn cu_mem_free(&mut self, dptr: u64) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        if self.allocations.shift_remove(&dptr).is_some() {
            return cu::SUCCESS;
        }
        cu::ERROR_INVALID_VALUE
    }

    /// `_resolve_allocation`: (buffer, size, offset).
    fn resolve(&self, dptr: u64) -> Option<(DevBuf, usize, usize)> {
        if let Some(a) = self.allocations.get(&dptr) {
            return Some((a.buf.clone(), a.size, 0));
        }
        for (base, a) in &self.allocations {
            if *base <= dptr && (dptr as u128) < *base as u128 + a.size as u128 {
                return Some((a.buf.clone(), a.size, (dptr - base) as usize));
            }
        }
        None
    }

    pub fn cu_memcpy_htod(&mut self, dst: u64, src: &[u8]) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        let Some((buf, size, off)) = self.resolve(dst) else {
            return cu::ERROR_INVALID_VALUE;
        };
        if off + src.len() > size {
            return cu::ERROR_INVALID_VALUE;
        }
        buf.borrow_mut()[off..off + src.len()].copy_from_slice(src);
        cu::SUCCESS
    }

    pub fn cu_memcpy_dtoh(&mut self, dst: &HostBuf, src: u64) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        let Some((buf, size, off)) = self.resolve(src) else {
            return cu::ERROR_INVALID_VALUE;
        };
        let count = dst.borrow().len();
        if off + count > size {
            return cu::ERROR_INVALID_VALUE;
        }
        let data = buf.borrow()[off..off + count].to_vec();
        *dst.borrow_mut() = data;
        cu::SUCCESS
    }

    fn run_op(&mut self, op: Op) {
        match op {
            Op::Write { buf, offset, data } => {
                buf.borrow_mut()[offset..offset + data.len()].copy_from_slice(&data)
            }
            Op::ReadToHost {
                buf,
                offset,
                count,
                dst,
            } => {
                let data = buf.borrow()[offset..offset + count].to_vec();
                dst.borrow_mut()[..count].copy_from_slice(&data);
            }
            Op::DevToDev {
                dst,
                doff,
                src,
                soff,
                count,
            } => {
                let data = src.borrow()[soff..soff + count].to_vec();
                dst.borrow_mut()[doff..doff + count].copy_from_slice(&data);
            }
            Op::MarkEvent(eid) => {
                let ts = self.now_ns();
                if let Some(ev) = self.events.get_mut(&eid) {
                    ev.timestamp_ns = ts;
                    ev.completed = true;
                }
            }
            Op::WaitEvent {
                src_stream,
                target_seq,
            } => {
                if self.streams.contains_key(&src_stream) {
                    self.flush(Some(src_stream), Some(target_seq));
                }
            }
        }
    }

    /// `_enqueue_on_stream`: run now on the default stream, else queue.
    fn enqueue(&mut self, stream: Option<u64>, op: Op) -> i32 {
        if is_default(stream) {
            self.run_op(op);
            return cu::SUCCESS;
        }
        let sid = stream.expect("non-default");
        if !self.streams.contains_key(&sid) {
            return cu::ERROR_INVALID_VALUE;
        }
        let seq = self.next_op_seq;
        self.next_op_seq += 1;
        self.streams
            .get_mut(&sid)
            .expect("checked")
            .queue
            .push((seq, op));
        cu::SUCCESS
    }

    /// `_flush_stream(stream, up_to_seq)`.
    fn flush(&mut self, stream: Option<u64>, up_to: Option<u64>) -> i32 {
        if is_default(stream) {
            return cu::SUCCESS;
        }
        let sid = stream.expect("non-default");
        if !self.streams.contains_key(&sid) {
            return cu::ERROR_INVALID_VALUE;
        }
        // Pop before running: an op may flush other streams (or this one) re-entrantly.
        while let Some(st) = self.streams.get_mut(&sid) {
            let Some((seq, _)) = st.queue.first() else {
                break;
            };
            if up_to.is_some_and(|u| *seq > u) {
                break;
            }
            let (_, op) = st.queue.remove(0);
            self.run_op(op);
        }
        cu::SUCCESS
    }

    pub fn cu_ctx_synchronize(&mut self) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        let ids: Vec<u64> = self.streams.keys().copied().collect();
        for sid in ids {
            self.flush(Some(sid), None);
        }
        cu::SUCCESS
    }

    pub fn cu_stream_create(&mut self, _flags: i64) -> (i32, u64) {
        if !self.initialized {
            return (cu::ERROR_NOT_INITIALIZED, 0);
        }
        let sid = self.next_stream_id;
        self.next_stream_id += 1;
        self.streams.insert(sid, Stream { queue: Vec::new() });
        (cu::SUCCESS, sid)
    }

    pub fn cu_stream_synchronize(&mut self, stream: Option<u64>) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        self.flush(stream, None)
    }

    pub fn cu_stream_wait_event(&mut self, stream: Option<u64>, event: u64) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        if !is_default(stream) && !self.streams.contains_key(&stream.expect("non-default")) {
            return cu::ERROR_INVALID_VALUE;
        }
        let Some(ev) = self.events.get(&event) else {
            return cu::ERROR_INVALID_VALUE;
        };
        let (src, target) = (ev.stream_id, ev.record_seq);
        if is_default(stream) {
            if self.streams.contains_key(&src) {
                self.flush(Some(src), Some(target));
            }
            return cu::SUCCESS;
        }
        self.enqueue(
            stream,
            Op::WaitEvent {
                src_stream: src,
                target_seq: target,
            },
        )
    }

    pub fn cu_stream_destroy(&mut self, stream: Option<u64>) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        if is_default(stream)
            || self
                .streams
                .shift_remove(&stream.expect("non-default"))
                .is_none()
        {
            return cu::ERROR_INVALID_VALUE;
        }
        cu::SUCCESS
    }

    pub fn cu_event_create(&mut self, _flags: i64) -> (i32, u64) {
        if !self.initialized {
            return (cu::ERROR_NOT_INITIALIZED, 0);
        }
        let eid = self.next_event_id;
        self.next_event_id += 1;
        self.events.insert(eid, Event::default());
        (cu::SUCCESS, eid)
    }

    pub fn cu_event_record(&mut self, event: u64, stream: Option<u64>) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        if !self.events.contains_key(&event) {
            return cu::ERROR_INVALID_VALUE;
        }
        if !is_default(stream) && !self.streams.contains_key(&stream.expect("non-default")) {
            return cu::ERROR_INVALID_VALUE;
        }
        let now = self.now_ns();
        let ev = self.events.get_mut(&event).expect("checked");
        ev.recorded = true;
        ev.stream_id = stream.unwrap_or(0);
        if is_default(stream) {
            ev.completed = true;
            ev.record_seq = 0;
            ev.timestamp_ns = now;
            return cu::SUCCESS;
        }
        ev.completed = false;
        let seq = self.next_op_seq;
        self.next_op_seq += 1;
        ev.record_seq = seq;
        self.streams
            .get_mut(&stream.expect("non-default"))
            .expect("checked")
            .queue
            .push((seq, Op::MarkEvent(event)));
        cu::SUCCESS
    }

    pub fn cu_event_synchronize(&mut self, event: u64) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        let Some(ev) = self.events.get(&event) else {
            return cu::ERROR_INVALID_VALUE;
        };
        if self.streams.contains_key(&ev.stream_id) && !ev.completed {
            let (s, q) = (ev.stream_id, ev.record_seq);
            self.flush(Some(s), Some(q));
        }
        cu::SUCCESS
    }

    pub fn cu_event_elapsed_time(&self, start: u64, end: u64) -> (i32, f64) {
        if !self.initialized {
            return (cu::ERROR_NOT_INITIALIZED, 0.0);
        }
        match (self.events.get(&start), self.events.get(&end)) {
            (Some(s), Some(e)) if s.recorded && e.recorded => (
                cu::SUCCESS,
                (e.timestamp_ns as f64 - s.timestamp_ns as f64) / 1_000_000.0,
            ),
            _ => (cu::ERROR_INVALID_VALUE, 0.0),
        }
    }

    pub fn cu_event_destroy(&mut self, event: u64) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        if self.events.shift_remove(&event).is_none() {
            return cu::ERROR_INVALID_VALUE;
        }
        cu::SUCCESS
    }

    /// CUDA argument order `(dst, src, ByteCount, hStream)`: the count
    /// defaults to the whole host buffer, the stream to the default stream.
    fn async_args(
        len: usize,
        byte_count: Option<i128>,
        stream: Option<u64>,
    ) -> (Option<u64>, i128) {
        (Some(stream.unwrap_or(0)), byte_count.unwrap_or(len as i128))
    }

    pub fn cu_memcpy_htod_async(
        &mut self,
        dst: u64,
        src: &[u8],
        byte_count: Option<i128>,
        stream: Option<u64>,
    ) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        let (actual, count) = Self::async_args(src.len(), byte_count, stream);
        if count < 0 || count > src.len() as i128 {
            return cu::ERROR_INVALID_VALUE;
        }
        let count = count as usize;
        let Some((buf, size, off)) = self.resolve(dst) else {
            return cu::ERROR_INVALID_VALUE;
        };
        if off + count > size {
            return cu::ERROR_INVALID_VALUE;
        }
        self.enqueue(
            actual,
            Op::Write {
                buf,
                offset: off,
                data: src[..count].to_vec(),
            },
        )
    }

    pub fn cu_memcpy_dtoh_async(
        &mut self,
        dst: &HostBuf,
        src: u64,
        byte_count: Option<i128>,
        stream: Option<u64>,
    ) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        let len = dst.borrow().len();
        let (actual, count) = Self::async_args(len, byte_count, stream);
        if count < 0 || count > len as i128 {
            return cu::ERROR_INVALID_VALUE;
        }
        let count = count as usize;
        let Some((buf, size, off)) = self.resolve(src) else {
            return cu::ERROR_INVALID_VALUE;
        };
        if off + count > size {
            return cu::ERROR_INVALID_VALUE;
        }
        self.enqueue(
            actual,
            Op::ReadToHost {
                buf,
                offset: off,
                count,
                dst: dst.clone(),
            },
        )
    }

    fn dtod_prepare(&self, dst: u64, src: u64, count: i128) -> Result<Op, i32> {
        if count < 0 {
            return Err(cu::ERROR_INVALID_VALUE);
        }
        let (Some((dbuf, dsize, doff)), Some((sbuf, ssize, soff))) =
            (self.resolve(dst), self.resolve(src))
        else {
            return Err(cu::ERROR_INVALID_VALUE);
        };
        let n = count as usize;
        if doff + n > dsize || soff + n > ssize {
            return Err(cu::ERROR_INVALID_VALUE);
        }
        Ok(Op::DevToDev {
            dst: dbuf,
            doff,
            src: sbuf,
            soff,
            count: n,
        })
    }

    pub fn cu_memcpy_dtod(&mut self, dst: u64, src: u64, count: i128) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        match self.dtod_prepare(dst, src, count) {
            Ok(op) => {
                self.run_op(op);
                cu::SUCCESS
            }
            Err(c) => c,
        }
    }

    pub fn cu_memcpy_dtod_async(
        &mut self,
        dst: u64,
        src: u64,
        count: i128,
        stream: Option<u64>,
    ) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        match self.dtod_prepare(dst, src, count) {
            Ok(op) => self.enqueue(stream, op),
            Err(c) => c,
        }
    }

    fn memset(&mut self, dst: u64, pattern: &[u8], count: i128, stream: Option<u64>) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        if count < 0 {
            return cu::ERROR_INVALID_VALUE;
        }
        let Some((buf, size, off)) = self.resolve(dst) else {
            return cu::ERROR_INVALID_VALUE;
        };
        let byte_len = count as usize * pattern.len();
        if off + byte_len > size {
            return cu::ERROR_INVALID_VALUE;
        }
        self.enqueue(
            stream,
            Op::Write {
                buf,
                offset: off,
                data: pattern.repeat(count as usize),
            },
        )
    }

    pub fn cu_memset_d32(
        &mut self,
        dst: u64,
        value: i128,
        count: i128,
        stream: Option<u64>,
    ) -> i32 {
        self.memset(
            dst,
            &((value & 0xFFFF_FFFF) as u32).to_le_bytes(),
            count,
            stream,
        )
    }

    pub fn cu_memset_d8(&mut self, dst: u64, value: i128, count: i128, stream: Option<u64>) -> i32 {
        self.memset(dst, &[(value & 0xFF) as u8], count, stream)
    }

    /// `cuModuleLoadData(image)` -> (code, module id); `Err` where Python raises.
    pub fn cu_module_load_data(&mut self, image: Image<'_>) -> PyResult<(i32, Option<u64>)> {
        if !self.initialized {
            return Ok((cu::ERROR_NOT_INITIALIZED, None));
        }
        let module = match compile_image(image, self.target, &mut self.inliner)? {
            Ok(m) => m,
            Err(code) => return Ok((code, None)),
        };
        let mid = self.next_module_id;
        self.next_module_id += 1;
        let globals = module_globals(&module);
        self.modules.insert(mid, module);
        let mut gmap = IndexMap::new();
        for (name, total, init) in globals {
            let (err, dptr) = self.cu_mem_alloc(total as i128);
            if err == cu::SUCCESS {
                if let Some(init) = init.filter(|b| !b.is_empty()) {
                    let n = init.len().min(total);
                    self.allocations[&dptr].buf.borrow_mut()[..n].copy_from_slice(&init[..n]);
                }
                gmap.insert(name, (dptr, total));
            }
        }
        self.module_globals.insert(mid, gmap);
        Ok((cu::SUCCESS, Some(mid)))
    }

    pub fn cu_module_get_global(&self, module: u64, name: &str) -> (i32, u64, usize) {
        if !self.initialized {
            return (cu::ERROR_NOT_INITIALIZED, 0, 0);
        }
        if !self.modules.contains_key(&module) {
            return (cu::ERROR_INVALID_IMAGE, 0, 0);
        }
        match self.module_globals.get(&module).and_then(|g| g.get(name)) {
            Some(&(d, s)) => (cu::SUCCESS, d, s),
            None => (cu::ERROR_NOT_FOUND, 0, 0),
        }
    }

    /// `cuModuleUnload`: frees the module's `.const` globals; its functions can no
    /// longer be launched.
    pub fn cu_module_unload(&mut self, module: u64) -> i32 {
        if !self.initialized {
            return cu::ERROR_NOT_INITIALIZED;
        }
        if self.modules.shift_remove(&module).is_none() {
            return cu::ERROR_INVALID_HANDLE;
        }
        for (dptr, _size) in self
            .module_globals
            .shift_remove(&module)
            .unwrap_or_default()
            .into_values()
        {
            self.cu_mem_free(dptr);
        }
        cu::SUCCESS
    }

    pub fn cu_module_get_function(&self, module: u64, name: &str) -> (i32, Option<KernelRef>) {
        if !self.initialized {
            return (cu::ERROR_NOT_INITIALIZED, None);
        }
        let Some(m) = self.modules.get(&module) else {
            return (cu::ERROR_INVALID_IMAGE, None);
        };
        match m.kernels.iter().position(|k| k.name == name) {
            Some(i) => (cu::SUCCESS, Some((module, i))),
            None => (cu::ERROR_NOT_FOUND, None),
        }
    }

    /// `cuLaunchKernel(kernel, grid, block, args, execute_host_sim=False, stream)`.
    pub fn cu_launch_kernel(
        &mut self,
        kernel: Option<KernelRef>,
        grid: Dim3,
        block: Dim3,
        execute_host_sim: bool,
        stream: Option<u64>,
    ) -> PyResult<i32> {
        if !self.initialized {
            return Ok(cu::ERROR_NOT_INITIALIZED);
        }
        let Some(kref) = kernel else {
            return Ok(cu::ERROR_INVALID_VALUE);
        };
        if !self.modules.contains_key(&kref.0) {
            // A function of a module that has been unloaded.
            return Ok(cu::ERROR_INVALID_HANDLE);
        }
        if !is_default(stream) && !self.streams.contains_key(&stream.expect("non-default")) {
            return Ok(cu::ERROR_INVALID_VALUE);
        }
        if grid.iter().any(|d| *d <= 0) || block.iter().any(|d| *d <= 0) {
            return Ok(cu::ERROR_INVALID_VALUE);
        }
        if block[0] * block[1] * block[2] > 1024 {
            return Ok(cu::ERROR_INVALID_VALUE);
        }
        let kernel = &self.modules[&kref.0].kernels[kref.1];
        let code = self
            .qmd
            .launch(kref, kernel, self.target, block, grid)
            .target_code
            .clone();
        self.last_target_code = Some(code);
        if execute_host_sim {
            return Err(PyErr::new("NotImplementedError", "execute_host_sim needs the Python host simulator (host_runner.py), which is not ported"));
        }
        Ok(cu::SUCCESS)
    }
}

/// Observable driver state, for the differential harness.
#[derive(Debug)]
pub struct StateDump {
    /// (dptr, size, contents)
    pub allocations: Vec<(u64, usize, Vec<u8>)>,
    /// (stream id, queued op count)
    pub streams: Vec<(u64, usize)>,
    /// (event id, recorded, completed, stream id, record seq)
    pub events: Vec<(u64, bool, bool, u64, u64)>,
    pub modules: usize,
    pub qmd_entries: usize,
    pub qmd_hits: u64,
    /// (kernel name, block, grid, shared bytes, registers) per cached launch, in cache order
    pub qmd: Vec<(String, Dim3, Option<Dim3>, i128, usize)>,
}

impl Driver {
    pub fn dump(&self) -> StateDump {
        StateDump {
            allocations: self
                .allocations
                .iter()
                .map(|(d, a)| (*d, a.size, a.buf.borrow().clone()))
                .collect(),
            streams: self
                .streams
                .iter()
                .map(|(s, st)| (*s, st.queue.len()))
                .collect(),
            events: self
                .events
                .iter()
                .map(|(id, e)| (*id, e.recorded, e.completed, e.stream_id, e.record_seq))
                .collect(),
            modules: self.modules.len(),
            qmd_entries: self.qmd.entries.len(),
            qmd_hits: self.qmd.hits,
            qmd: self
                .qmd
                .entries
                .values()
                .map(|q| {
                    (
                        q.kernel_name.clone(),
                        q.block_dim,
                        q.grid_dim,
                        q.shared_mem_bytes,
                        q.register_count,
                    )
                })
                .collect(),
        }
    }
}
