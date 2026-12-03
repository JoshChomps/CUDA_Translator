"""Host-Side Execution & Parity Verification Engine for Neutral GPU IR & PTX.

Adapted from the Kinesis deterministic host simulation harness (cuda_host_shim.h
and ptx_bf162_emu.c). Executes GPU kernels directly on the host CPU with
per-thread virtual register files, cooperative warp shuffling, and bit-exact
PTX mathematical intrinsics (including lop3.b32 8-bit truth tables).
"""

from __future__ import annotations
import struct
import math
from typing import Dict, List, Any, Optional, Tuple, Set
from cuda_translator.ir.module import Kernel, Module
from cuda_translator.ir.instructions import (
    Instruction, LoadInst, StoreInst, BinaryOpInst, UnaryOpInst,
    FusedMultiplyAddInst, VectorFmaInst, Lop3Inst, CompareInst, ConvertInst, SelectInst, AtomicOpInst,
    BranchInst, BarrierInst, SubgroupShuffleInst, SubgroupBallotInst, SubgroupReduceInst,
    Dp4aInst, PrmtInst, BfeInst, BfiInst, AsyncCopyInst, AsyncWaitInst,
    CooperativeMatrixLoadInst, CooperativeMatrixStoreInst, CooperativeMatrixMulAddInst, ReturnInst
)
from cuda_translator.ir.types import (
    AddressSpace, BaseType, VectorType,
    F16, F32, F64, BF16, E4M3, E5M2, S8, S16, S32, S64, U8, U16, U32, U64, B8, B16, B32, B64,
    BF16X2, E4M3X2, E5M2X2, F16X2, PRED
)


def ptx_lop3_b32(a: int, b: int, c: int, lut: int) -> int:
    """Bit-exact emulation of NVIDIA PTX lop3.b32 instruction.
    Evaluates arbitrary 3-input Boolean truth table specified by immLut (0x00..0xFF).
    Direct port of Kinesis ptx_lop3_b32 in sim_harness/ptx_bf162_emu.c.
    """
    result = 0
    a = a & 0xFFFFFFFF
    b = b & 0xFFFFFFFF
    c = c & 0xFFFFFFFF
    lut = lut & 0xFF

    for i in range(8):
        if (lut >> i) & 1:
            term_a = a if (i & 4) else (~a & 0xFFFFFFFF)
            term_b = b if (i & 2) else (~b & 0xFFFFFFFF)
            term_c = c if (i & 1) else (~c & 0xFFFFFFFF)
            result |= (term_a & term_b & term_c)
    return result & 0xFFFFFFFF


def _bf16_to_f32(bits16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits16 & 0xFFFF) << 16))[0]


def _f32_to_bf16_rne(val: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0  # quiet NaN
    if (bits & 0x7F800000) == 0x7F800000:
        return (bits >> 16) & 0xFFFF  # +/- Inf
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding_bias) >> 16) & 0xFFFF


def ptx_fma_bf16x2(a: int, b: int, c: int) -> int:
    """Bit-exact emulation of NVIDIA PTX fma.rn.bf16x2 instruction.
    Unpacks two bfloat16 lanes from 32-bit registers (lo=[15:0], hi=[31:16]),
    computes FMA in float32, and rounds back to bf16 with round-to-nearest-even.
    """
    a_lo = _bf16_to_f32(a & 0xFFFF)
    a_hi = struct.unpack("<f", struct.pack("<I", a & 0xFFFF0000))[0]
    b_lo = _bf16_to_f32(b & 0xFFFF)
    b_hi = struct.unpack("<f", struct.pack("<I", b & 0xFFFF0000))[0]
    c_lo = _bf16_to_f32(c & 0xFFFF)
    c_hi = struct.unpack("<f", struct.pack("<I", c & 0xFFFF0000))[0]

    res_lo = a_lo * b_lo + c_lo
    res_hi = a_hi * b_hi + c_hi

    bf16_lo = _f32_to_bf16_rne(res_lo)
    bf16_hi = _f32_to_bf16_rne(res_hi)
    return ((bf16_hi << 16) | bf16_lo) & 0xFFFFFFFF


def _e4m3_to_f32(bits8: int) -> float:
    """Decode NVIDIA/OCP FP8 E4M3FN byte to float (bias=7, no Inf, 0x7F/0xFF=NaN)."""
    b = bits8 & 0xFF
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    if exp == 0xF and mant == 0x7:
        return math.nan
    if exp == 0:
        return sign * (mant / 8.0) * math.ldexp(1.0, -6)
    return sign * (1.0 + mant / 8.0) * math.ldexp(1.0, exp - 7)


def _e5m2_to_f32(bits8: int) -> float:
    """Decode FP8 E5M2 byte to float (bias=15, IEEE-style Inf/NaN)."""
    b = bits8 & 0xFF
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 2) & 0x1F
    mant = b & 0x3
    if exp == 0x1F:
        if mant == 0:
            return sign * math.inf
        return math.nan
    if exp == 0:
        return sign * (mant / 4.0) * math.ldexp(1.0, -14)
    return sign * (1.0 + mant / 4.0) * math.ldexp(1.0, exp - 15)


def _quantize_fp8_nearest(val: float, decode_fn: Any, max_code: int, inf_code: Optional[int] = None) -> int:
    """Exact nearest-even rounding against valid finite FP8 table."""
    f = float(val)
    if math.isnan(f):
        return 0x7F
    sign_bit = 0x80 if math.copysign(1.0, f) < 0 else 0
    mag = abs(f)
    if math.isinf(f):
        return sign_bit | (inf_code if inf_code is not None else max_code)
    best_code = 0
    best_err = math.inf
    for code in range(max_code + 1):
        cand = abs(decode_fn(code))
        err = abs(mag - cand)
        # Round-to-nearest-even tie-break prefers even LSB (code & 1 == 0)
        if err < best_err or (err == best_err and (code & 1) == 0):
            best_err = err
            best_code = code
    return sign_bit | best_code


def _f32_to_e4m3_rne(val: float) -> int:
    """Encode float to NVIDIA/OCP FP8 E4M3FN byte with satfinite clamping."""
    return _quantize_fp8_nearest(val, _e4m3_to_f32, max_code=0x7E, inf_code=0x7E)


def _f32_to_e5m2_rne(val: float, satfinite: bool = True) -> int:
    """Encode float to FP8 E5M2 byte with optional saturation."""
    inf_code = 0x7B if satfinite else 0x7C
    return _quantize_fp8_nearest(val, _e5m2_to_f32, max_code=0x7B, inf_code=inf_code)


class HostThreadState:
    """Virtual execution state and register file for a single GPU thread."""
    def __init__(self, tid_x: int, tid_y: int, tid_z: int,
                 ctaid_x: int, ctaid_y: int, ctaid_z: int,
                 ntid_x: int, ntid_y: int, ntid_z: int,
                 nctaid_x: int = 1, nctaid_y: int = 1, nctaid_z: int = 1) -> None:
        self.tid_x = tid_x
        self.tid_y = tid_y
        self.tid_z = tid_z
        self.ctaid_x = ctaid_x
        self.ctaid_y = ctaid_y
        self.ctaid_z = ctaid_z
        self.ntid_x = ntid_x
        self.ntid_y = ntid_y
        self.ntid_z = ntid_z
        self.nctaid_x = nctaid_x
        self.nctaid_y = nctaid_y
        self.nctaid_z = nctaid_z

        # Precomputed fast execution indices for high-throughput host simulation
        self.local_tid = (tid_z * ntid_y + tid_y) * ntid_x + tid_x
        self.block_idx = (ctaid_z * nctaid_y + ctaid_y) * nctaid_x + ctaid_x
        self.block_size = ntid_x * ntid_y * ntid_z
        self.total_thread_idx = self.block_idx * self.block_size + self.local_tid

        self.regs: Dict[str, Any] = {}
        self.predicates: Dict[str, bool] = {}
        self.computed_regs: Set[str] = set()
        self.pc_block: str = "entry"
        self.pc_inst: int = 0
        self.waiting_barrier: bool = False
        self.pending_warp_inst: Optional[Instruction] = None
        self.halted: bool = False
        self.local_mem: Dict[str, bytearray] = {}
        self.local_addr_ranges: List[Tuple[int, int, str, bytearray]] = []
        self.async_staged: List[Tuple[bytearray, int, bytearray, int, int]] = []
        self.async_groups: List[List[Tuple[bytearray, int, bytearray, int, int]]] = []

        # Initialize standard PTX coordinate registers
        self.regs["%tid.x"] = tid_x
        self.regs["%tid.y"] = tid_y
        self.regs["%tid.z"] = tid_z
        self.regs["%ctaid.x"] = ctaid_x
        self.regs["%ctaid.y"] = ctaid_y
        self.regs["%ctaid.z"] = ctaid_z
        self.regs["%ntid.x"] = ntid_x
        self.regs["%ntid.y"] = ntid_y
        self.regs["%ntid.z"] = ntid_z
        self.regs["%nctaid.x"] = nctaid_x
        self.regs["%nctaid.y"] = nctaid_y
        self.regs["%nctaid.z"] = nctaid_z


class HostKernelRunner:
    """Cooperative host-side execution harness for testing Neutral GPU IR kernels."""

    def __init__(self, kernel: Kernel, max_steps: int = 100000, enforce_watchdog: bool = False) -> None:
        self.kernel = kernel
        self.max_steps = max_steps
        self.enforce_watchdog = enforce_watchdog
        self._block_index_map: Dict[str, int] = {
            b.label: i for i, b in enumerate(self.kernel.blocks)
        }

    def execute(self, grid_dim: Tuple[int, int, int], block_dim: Tuple[int, int, int],
                args: Dict[str, Any], memory_buffers: Dict[int, bytearray],
                shared_mem_bytes: int = 0) -> None:
        """Execute kernel across full grid dimension using cooperative host threading."""
        local_buffers = dict(memory_buffers)
        self._global_sym_addrs: Dict[str, int] = {}
        global_data_map = getattr(self.kernel, "global_data", {}) or {}
        next_gmem_addr = 0x40000000
        for galloc in getattr(self.kernel, "global_allocs", []):
            if galloc.name in args and isinstance(args[galloc.name], int):
                self._global_sym_addrs[galloc.name] = args[galloc.name]
            else:
                elem_bytes = max(1, getattr(galloc.element_type, "bitwidth", 32) // 8)
                total_bytes = max(1, max(1, galloc.count) * elem_bytes)
                gbuf = bytearray(total_bytes)
                init_b = global_data_map.get(galloc.name)
                if init_b:
                    copy_len = min(len(init_b), len(gbuf))
                    gbuf[:copy_len] = init_b[:copy_len]
                while any(b <= next_gmem_addr < b + len(arr) for b, arr in local_buffers.items()):
                    next_gmem_addr += 0x100000
                local_buffers[next_gmem_addr] = gbuf
                self._global_sym_addrs[galloc.name] = next_gmem_addr
                next_gmem_addr += 0x100000

        self._buffer_cache = [(base, base + len(buf), buf) for base, buf in local_buffers.items()]
        g_x, g_y, g_z = grid_dim
        b_x, b_y, b_z = block_dim

        for cz in range(g_z):
            for cy in range(g_y):
                for cx in range(g_x):
                    self._execute_cta(
                        cx, cy, cz, b_x, b_y, b_z, g_x, g_y, g_z,
                        args, local_buffers, shared_mem_bytes=shared_mem_bytes
                    )

    def _execute_cta(self, ctaid_x: int, ctaid_y: int, ctaid_z: int,
                     b_x: int, b_y: int, b_z: int,
                     g_x: int, g_y: int, g_z: int,
                     args: Dict[str, Any], memory_buffers: Dict[int, bytearray],
                     shared_mem_bytes: int = 0) -> None:
        """Execute a single CTA (Thread Block) with shared memory and warp intrinsics."""
        threads: List[HostThreadState] = []
        first_block_label = self.kernel.blocks[0].label if self.kernel.blocks else "entry"
        global_sym_addrs = getattr(self, "_global_sym_addrs", {})

        for tz in range(b_z):
            for ty in range(b_y):
                for tx in range(b_x):
                    t = HostThreadState(tx, ty, tz, ctaid_x, ctaid_y, ctaid_z, b_x, b_y, b_z, g_x, g_y, g_z)
                    t.pc_block = first_block_label
                    for p in self.kernel.params:
                        if p.name in args:
                            t.regs[p.name] = args[p.name]
                    for gname, gaddr in global_sym_addrs.items():
                        t.regs[gname] = gaddr
                    threads.append(t)

        # Allocate shared memory for CTA
        shared_mem: Dict[str, bytearray] = {}
        shared_alloc_counts: Dict[str, int] = {}
        shared_addr_ranges: List[Tuple[int, int, str, bytearray]] = []
        next_smem_addr = 0x70000000
        for alloc in self.kernel.shared_allocs:
            elem_bytes = max(1, getattr(alloc.element_type, "bitwidth", 32) // 8)
            is_dyn = getattr(alloc, "is_dynamic", False) or alloc.count == 0
            alloc_bytes = max(1, shared_mem_bytes if shared_mem_bytes > 0 else 4096) if is_dyn else max(1, alloc.count * elem_bytes)
            buf = bytearray(alloc_bytes)
            shared_mem[alloc.name] = buf
            shared_alloc_counts[alloc.name] = max(1, len(buf) // elem_bytes) if is_dyn else alloc.count
            while any(b <= next_smem_addr < b + len(arr) for b, arr in memory_buffers.items()):
                next_smem_addr += 0x100000
            shared_addr_ranges.append((next_smem_addr, next_smem_addr + len(buf), alloc.name, buf))
            for t in threads:
                t.regs[alloc.name] = next_smem_addr
            next_smem_addr += 0x100000

        # Allocate constant memory for module/kernel globals (.const)
        const_mem: Dict[str, bytearray] = {}
        const_addr_ranges: List[Tuple[int, int, str, bytearray]] = []
        const_data_map = getattr(self.kernel, "const_data", {}) or {}
        next_cmem_addr = 0x50000000
        for calloc in getattr(self.kernel, "const_allocs", []):
            elem_bytes = max(1, getattr(calloc.element_type, "bitwidth", 32) // 8)
            total_bytes = max(1, calloc.count * elem_bytes)
            cbuf = bytearray(total_bytes)
            init_b = const_data_map.get(calloc.name)
            if init_b:
                copy_len = min(len(init_b), len(cbuf))
                cbuf[:copy_len] = init_b[:copy_len]
            const_mem[calloc.name] = cbuf
            while any(b <= next_cmem_addr < b + len(arr) for b, arr in memory_buffers.items()):
                next_cmem_addr += 0x100000
            const_addr_ranges.append((next_cmem_addr, next_cmem_addr + len(cbuf), calloc.name, cbuf))
            for t in threads:
                if calloc.name in args and isinstance(args[calloc.name], int):
                    t.regs[calloc.name] = args[calloc.name]
                else:
                    t.regs[calloc.name] = next_cmem_addr
            next_cmem_addr += 0x100000

        # Allocate thread-private stack (.local) isolated per thread
        local_allocs = getattr(self.kernel, "local_allocs", [])
        if local_allocs:
            for t_idx, t in enumerate(threads):
                next_lmem_addr = 0x60000000 + t_idx * 0x10000
                for lalloc in local_allocs:
                    elem_bytes = max(1, getattr(lalloc.element_type, "bitwidth", 32) // 8)
                    lbuf = bytearray(max(1, lalloc.count * elem_bytes))
                    t.local_mem[lalloc.name] = lbuf
                    t.local_addr_ranges.append((next_lmem_addr, next_lmem_addr + len(lbuf), lalloc.name, lbuf))
                    t.regs[lalloc.name] = next_lmem_addr
                    next_lmem_addr += max(0x100, len(lbuf) + 16)

        mbarrier_state: Dict[Tuple[int, int], Tuple[int, int]] = {}

        # Run blocks until all threads halt or return
        active = True
        step = 0

        while active:
            active_threads = [t for t in threads if not t.halted]
            if not active_threads:
                break
            if step >= self.max_steps:
                if self.enforce_watchdog:
                    raise RuntimeError(
                        f"HostKernelRunner watchdog terminated kernel '{self.kernel.name}' "
                        f"after exceeding max_steps={self.max_steps}"
                    )
                break
            step += 1

            # If all active non-halted threads are waiting at a barrier or warp sync, unblock them together
            if all(t.waiting_barrier for t in active_threads):
                self._unblock_waiting_threads(active_threads, threads)

            any_running = False
            for t in threads:
                if t.halted or t.waiting_barrier:
                    continue
                any_running = True
                self._step_thread(
                    t, threads, shared_mem, memory_buffers,
                    shared_alloc_counts, shared_addr_ranges,
                    const_mem, const_addr_ranges, mbarrier_state
                )

            if not any_running:
                if any(t.waiting_barrier for t in active_threads):
                    self._unblock_waiting_threads(active_threads, threads)
                else:
                    break

    def _unblock_waiting_threads(self, active_threads: List[HostThreadState],
                                 all_threads: List[HostThreadState]) -> None:
        """Resolve lockstep warp-synchronous operations from snapshots and release waiting threads."""
        has_warp_ops = any(t.pending_warp_inst is not None for t in active_threads)
        if has_warp_ops:
            reg_snaps = [dict(t.regs) for t in all_threads]
            pred_snaps = [dict(t.predicates) for t in all_threads]

            for t in active_threads:
                inst = t.pending_warp_inst
                if inst is None:
                    continue
                if isinstance(inst, SubgroupShuffleInst):
                    width = max(1, int(getattr(inst, "width", 32) or 32))
                    lane_id = t.local_tid % width
                    delta = int(self._resolve_val_from_regs(str(inst.delta_or_lane), reg_snaps[t.local_tid]))
                    mode = getattr(inst, "mode", "bfly")
                    if mode in ("bfly", "xor"):
                        target_lane = lane_id ^ delta
                    elif mode == "up":
                        target_lane = lane_id - delta if lane_id - delta >= 0 else lane_id
                    elif mode == "down":
                        target_lane = lane_id + delta if lane_id + delta < width else lane_id
                    elif mode == "idx":
                        target_lane = delta & (width - 1) if (width & (width - 1)) == 0 else (delta % width)
                    else:
                        target_lane = lane_id ^ delta

                    warp_base = (t.local_tid // width) * width
                    target_idx = warp_base + target_lane
                    if 0 <= target_idx < len(reg_snaps) and 0 <= target_lane < width:
                        t.regs[inst.dest] = self._resolve_val_from_regs(inst.src, reg_snaps[target_idx])
                    else:
                        t.regs[inst.dest] = self._resolve_val_from_regs(inst.src, reg_snaps[t.local_tid])

                elif isinstance(inst, SubgroupBallotInst):
                    width = max(1, int(getattr(inst, "width", 32) or 32))
                    warp_base = (t.local_tid // width) * width
                    mode = getattr(inst, "mode", "ballot")
                    lane_preds: List[bool] = []
                    ballot = 0
                    for lane in range(width):
                        t_idx = warp_base + lane
                        if t_idx < len(pred_snaps) and not all_threads[t_idx].halted:
                            pval = self._get_pred(pred_snaps[t_idx], inst.pred)
                            lane_preds.append(pval)
                            if pval:
                                ballot |= (1 << lane)
                    if mode == "all":
                        res_b = all(lane_preds) if lane_preds else False
                        t.predicates[inst.dest] = res_b
                        t.regs[inst.dest] = 1 if res_b else 0
                    elif mode == "any":
                        res_b = any(lane_preds)
                        t.predicates[inst.dest] = res_b
                        t.regs[inst.dest] = 1 if res_b else 0
                    elif mode == "uni":
                        res_b = len(set(lane_preds)) <= 1
                        t.predicates[inst.dest] = res_b
                        t.regs[inst.dest] = 1 if res_b else 0
                    else:
                        t.regs[inst.dest] = ballot

                elif isinstance(inst, SubgroupReduceInst):
                    width = max(1, int(getattr(inst, "width", 32) or 32))
                    warp_base = (t.local_tid // width) * width
                    dtype = getattr(inst, "data_type", S32)
                    bits = getattr(dtype, "bitwidth", 32) or 32
                    is_float = getattr(dtype, "is_float", False)
                    is_signed = getattr(dtype, "is_signed", False)
                    vals: List[Any] = []
                    for lane in range(width):
                        t_idx = warp_base + lane
                        if t_idx < len(reg_snaps) and not all_threads[t_idx].halted:
                            raw = self._resolve_val_from_regs(inst.src, reg_snaps[t_idx])
                            if is_float:
                                vals.append(float(raw))
                            elif is_signed:
                                vals.append(self._to_sint(raw, bits))
                            else:
                                vals.append(self._to_bits(raw, bits))
                    if not vals:
                        acc: Any = 0.0 if is_float else 0
                    else:
                        acc = vals[0]
                        for v in vals[1:]:
                            if inst.op == "add":
                                acc = acc + v
                            elif inst.op == "min":
                                acc = min(acc, v)
                            elif inst.op == "max":
                                acc = max(acc, v)
                            elif inst.op == "and":
                                acc = int(acc) & int(v)
                            elif inst.op == "or":
                                acc = int(acc) | int(v)
                            elif inst.op == "xor":
                                acc = int(acc) ^ int(v)
                        if not is_float:
                            acc = self._wrap_int(int(acc), dtype)
                    t.regs[inst.dest] = acc

                t.pending_warp_inst = None

        for t in active_threads:
            t.waiting_barrier = False

    def _step_thread(self, thread: HostThreadState, all_threads: List[HostThreadState],
                     shared_mem: Dict[str, bytearray], memory_buffers: Dict[int, bytearray],
                     shared_alloc_counts: Optional[Dict[str, int]] = None,
                     shared_addr_ranges: Optional[List[Tuple[int, int, str, bytearray]]] = None,
                     const_mem: Optional[Dict[str, bytearray]] = None,
                     const_addr_ranges: Optional[List[Tuple[int, int, str, bytearray]]] = None,
                     mbarrier_state: Optional[Dict[Tuple[int, int], Tuple[int, int]]] = None) -> None:
        """Advance thread through current basic block."""
        shared_alloc_counts = shared_alloc_counts or {}
        shared_addr_ranges = shared_addr_ranges or []
        const_mem = const_mem or {}
        const_addr_ranges = const_addr_ranges or []
        if mbarrier_state is None:
            mbarrier_state = {}
        block = self.kernel.get_or_create_block(thread.pc_block)

        while thread.pc_inst < len(block.instructions):
            inst = block.instructions[thread.pc_inst]
            thread.pc_inst += 1

            # Check instruction predicate
            if inst.predicate:
                pred_val = self._get_pred(thread.predicates, inst.predicate)
                if inst.pred_negated and pred_val:
                    continue
                elif not inst.pred_negated and not pred_val:
                    continue

            if isinstance(inst, ReturnInst):
                thread.halted = True
                return

            elif isinstance(inst, BranchInst):
                thread.pc_block = inst.target
                thread.pc_inst = 0
                return

            elif isinstance(inst, BarrierInst):
                thread.waiting_barrier = True
                return

            elif isinstance(inst, LoadInst):
                local_tid = thread.local_tid
                total_thread_idx = thread.total_thread_idx
                clean_ptr = inst.ptr.strip("[] \t")
                _, elem_size, _ = self._get_struct_fmt(inst.data_type)
                load_dtype = inst.data_type.element_type if (
                    isinstance(inst.data_type, VectorType) and inst.data_type not in (BF16X2, F16X2, E4M3X2, E5M2X2)
                ) else inst.data_type

                dest_raw = inst.dest.strip()
                if dest_raw.startswith("{") and dest_raw.endswith("}"):
                    regs = [r.strip() for r in dest_raw[1:-1].split(",") if r.strip()]
                    vec_count = len(regs)
                    if inst.space == AddressSpace.SHARED:
                        smem_res = self._resolve_shared(
                            clean_ptr, thread, shared_mem, shared_alloc_counts, shared_addr_ranges
                        )
                        if smem_res is not None:
                            smem, smem_base, count, is_computed = smem_res
                            base_elem = 0 if (count <= 1 or is_computed) else (local_tid * vec_count * elem_size)
                            for i, r in enumerate(regs):
                                offset = smem_base + inst.offset + base_elem + i * elem_size
                                thread.regs[r] = self._read_typed(smem, offset, load_dtype)
                                thread.computed_regs.discard(r)
                    elif inst.space == AddressSpace.LOCAL:
                        lmem_res = self._resolve_local(clean_ptr, thread)
                        if lmem_res is not None:
                            lmem, lmem_base = lmem_res
                            for i, r in enumerate(regs):
                                offset = lmem_base + inst.offset + i * elem_size
                                thread.regs[r] = self._read_typed(lmem, offset, load_dtype)
                                thread.computed_regs.discard(r)
                    elif inst.space == AddressSpace.CONSTANT:
                        cmem_res = self._resolve_const(clean_ptr, thread, const_mem, const_addr_ranges, memory_buffers)
                        if cmem_res is not None:
                            cmem, cmem_base = cmem_res
                            for i, r in enumerate(regs):
                                offset = cmem_base + inst.offset + i * elem_size
                                thread.regs[r] = self._read_typed(cmem, offset, load_dtype)
                                thread.computed_regs.discard(r)
                    else:  # GLOBAL
                        base_addr = thread.regs.get(clean_ptr, 0)
                        is_computed = clean_ptr in thread.computed_regs
                        for i, r in enumerate(regs):
                            if is_computed:
                                total_addr = base_addr + inst.offset + i * elem_size
                            else:
                                total_addr = base_addr + inst.offset + (total_thread_idx * vec_count + i) * elem_size
                            buf = self._find_buffer(total_addr, memory_buffers)
                            if buf:
                                buf_arr, rel_offset = buf
                                thread.regs[r] = self._read_typed(buf_arr, rel_offset, load_dtype)
                                thread.computed_regs.discard(r)
                else:
                    if inst.space == AddressSpace.PARAM:
                        thread.regs[inst.dest] = thread.regs.get(clean_ptr, 0)
                        thread.computed_regs.discard(inst.dest)
                    elif inst.space == AddressSpace.SHARED:
                        smem_res = self._resolve_shared(
                            clean_ptr, thread, shared_mem, shared_alloc_counts, shared_addr_ranges
                        )
                        if smem_res is not None:
                            smem, smem_base, count, is_computed = smem_res
                            stride_off = 0 if (count <= 1 or is_computed) else (local_tid * elem_size)
                            offset = smem_base + inst.offset + stride_off
                            thread.regs[inst.dest] = self._read_typed(smem, offset, load_dtype)
                            thread.computed_regs.discard(inst.dest)
                    elif inst.space == AddressSpace.LOCAL:
                        lmem_res = self._resolve_local(clean_ptr, thread)
                        if lmem_res is not None:
                            lmem, lmem_base = lmem_res
                            thread.regs[inst.dest] = self._read_typed(lmem, lmem_base + inst.offset, load_dtype)
                            thread.computed_regs.discard(inst.dest)
                    elif inst.space == AddressSpace.CONSTANT:
                        cmem_res = self._resolve_const(clean_ptr, thread, const_mem, const_addr_ranges, memory_buffers)
                        if cmem_res is not None:
                            cmem, cmem_base = cmem_res
                            thread.regs[inst.dest] = self._read_typed(cmem, cmem_base + inst.offset, load_dtype)
                            thread.computed_regs.discard(inst.dest)
                    else:  # GLOBAL
                        base_addr = thread.regs.get(clean_ptr, 0)
                        is_computed = clean_ptr in thread.computed_regs or clean_ptr in getattr(self, "_global_sym_addrs", {})
                        if is_computed:
                            total_addr = base_addr + inst.offset
                        else:
                            total_addr = base_addr + inst.offset + total_thread_idx * elem_size
                        buf = self._find_buffer(total_addr, memory_buffers)
                        if buf:
                            buf_arr, rel_offset = buf
                            thread.regs[inst.dest] = self._read_typed(buf_arr, rel_offset, load_dtype)
                            thread.computed_regs.discard(inst.dest)

            elif isinstance(inst, StoreInst):
                local_tid = thread.local_tid
                total_thread_idx = thread.total_thread_idx
                clean_ptr = inst.ptr.strip("[] \t")
                _, elem_size, _ = self._get_struct_fmt(inst.data_type)
                store_dtype = inst.data_type.element_type if (
                    isinstance(inst.data_type, VectorType) and inst.data_type not in (BF16X2, F16X2, E4M3X2, E5M2X2)
                ) else inst.data_type

                src_raw = inst.src.strip()
                if src_raw.startswith("{") and src_raw.endswith("}"):
                    regs = [r.strip() for r in src_raw[1:-1].split(",") if r.strip()]
                    vec_count = len(regs)
                    if inst.space == AddressSpace.SHARED:
                        smem_res = self._resolve_shared(
                            clean_ptr, thread, shared_mem, shared_alloc_counts, shared_addr_ranges
                        )
                        if smem_res is not None:
                            smem, smem_base, count, is_computed = smem_res
                            base_elem = 0 if (count <= 1 or is_computed) else (local_tid * vec_count * elem_size)
                            for i, r in enumerate(regs):
                                val = self._resolve_val(r, thread)
                                offset = smem_base + inst.offset + base_elem + i * elem_size
                                self._write_typed(smem, offset, val, store_dtype)
                    elif inst.space == AddressSpace.LOCAL:
                        lmem_res = self._resolve_local(clean_ptr, thread)
                        if lmem_res is not None:
                            lmem, lmem_base = lmem_res
                            for i, r in enumerate(regs):
                                val = self._resolve_val(r, thread)
                                offset = lmem_base + inst.offset + i * elem_size
                                self._write_typed(lmem, offset, val, store_dtype)
                    else:  # GLOBAL
                        base_addr = thread.regs.get(clean_ptr, 0)
                        is_computed = clean_ptr in thread.computed_regs
                        for i, r in enumerate(regs):
                            val = self._resolve_val(r, thread)
                            if is_computed:
                                total_addr = base_addr + inst.offset + i * elem_size
                            else:
                                total_addr = base_addr + inst.offset + (total_thread_idx * vec_count + i) * elem_size
                            buf = self._find_buffer(total_addr, memory_buffers)
                            if buf:
                                buf_arr, rel_offset = buf
                                self._write_typed(buf_arr, rel_offset, val, store_dtype)
                else:
                    val = self._resolve_val(inst.src, thread)
                    if inst.space == AddressSpace.PARAM:
                        # `st.param [param0], %r` writes a call-sequence parameter register.
                        thread.regs[clean_ptr] = val
                        if inst.src.strip() in thread.computed_regs:
                            thread.computed_regs.add(clean_ptr)
                        else:
                            thread.computed_regs.discard(clean_ptr)
                    elif inst.space == AddressSpace.SHARED:
                        smem_res = self._resolve_shared(
                            clean_ptr, thread, shared_mem, shared_alloc_counts, shared_addr_ranges
                        )
                        if smem_res is not None:
                            smem, smem_base, count, is_computed = smem_res
                            stride_off = 0 if (count <= 1 or is_computed) else (local_tid * elem_size)
                            offset = smem_base + inst.offset + stride_off
                            self._write_typed(smem, offset, val, store_dtype)
                    elif inst.space == AddressSpace.LOCAL:
                        lmem_res = self._resolve_local(clean_ptr, thread)
                        if lmem_res is not None:
                            lmem, lmem_base = lmem_res
                            self._write_typed(lmem, lmem_base + inst.offset, val, store_dtype)
                    else:  # GLOBAL
                        base_addr = thread.regs.get(clean_ptr, 0)
                        is_computed = clean_ptr in thread.computed_regs or clean_ptr in getattr(self, "_global_sym_addrs", {})
                        if is_computed:
                            total_addr = base_addr + inst.offset
                        else:
                            total_addr = base_addr + inst.offset + total_thread_idx * elem_size
                        buf = self._find_buffer(total_addr, memory_buffers)
                        if buf:
                            buf_arr, rel_offset = buf
                            self._write_typed(buf_arr, rel_offset, val, store_dtype)

            elif isinstance(inst, BinaryOpInst):
                dtype = getattr(inst, "data_type", None)
                s1 = self._float_operand(inst.src1, self._resolve_val(inst.src1, thread), dtype)
                s2 = self._float_operand(inst.src2, self._resolve_val(inst.src2, thread), dtype)
                bits = getattr(dtype, "bitwidth", 32) or 32
                val_mask = (1 << bits) - 1
                shift_mask = 63 if bits == 64 else 31
                is_int = getattr(dtype, "is_integer", False)
                is_signed = getattr(dtype, "is_signed", False)

                if inst.op == "add":
                    thread.regs[inst.dest] = s1 + s2
                elif inst.op == "sub":
                    thread.regs[inst.dest] = s1 - s2
                elif inst.op == "mul":
                    if getattr(inst, "is_wide", False) and is_int:
                        a = self._to_sint(s1, bits) if is_signed else self._to_bits(s1, bits)
                        b = self._to_sint(s2, bits) if is_signed else self._to_bits(s2, bits)
                        prod = a * b
                        wide_bits = min(64, bits * 2)
                        wide_mask = (1 << wide_bits) - 1
                        if is_signed:
                            res = prod & wide_mask
                            if res & (1 << (wide_bits - 1)):
                                res -= (1 << wide_bits)
                            thread.regs[inst.dest] = res
                        else:
                            thread.regs[inst.dest] = prod & wide_mask
                    else:
                        thread.regs[inst.dest] = s1 * s2
                elif inst.op == "div":
                    if s2 == 0:
                        thread.regs[inst.dest] = 0
                    elif is_int:
                        a = self._to_sint(s1, bits) if is_signed else self._to_bits(s1, bits)
                        b = self._to_sint(s2, bits) if is_signed else self._to_bits(s2, bits)
                        if b == 0:
                            thread.regs[inst.dest] = 0
                        else:
                            q = (abs(a) // abs(b)) * (-1 if (a < 0) ^ (b < 0) else 1)
                            thread.regs[inst.dest] = self._wrap_int(q, dtype) if is_signed else (q & val_mask)
                    else:
                        thread.regs[inst.dest] = s1 / s2
                elif inst.op == "rem":
                    if s2 == 0:
                        thread.regs[inst.dest] = 0
                    elif is_int:
                        a = self._to_sint(s1, bits) if is_signed else self._to_bits(s1, bits)
                        b = self._to_sint(s2, bits) if is_signed else self._to_bits(s2, bits)
                        if b == 0:
                            thread.regs[inst.dest] = 0
                        else:
                            q = (abs(a) // abs(b)) * (-1 if (a < 0) ^ (b < 0) else 1)
                            r = a - q * b
                            thread.regs[inst.dest] = self._wrap_int(r, dtype) if is_signed else (r & val_mask)
                    else:
                        thread.regs[inst.dest] = s1 % s2
                elif inst.op == "min":
                    thread.regs[inst.dest] = min(s1, s2)
                elif inst.op == "max":
                    thread.regs[inst.dest] = max(s1, s2)
                elif inst.op == "and":
                    thread.regs[inst.dest] = (self._to_bits(s1, bits) & self._to_bits(s2, bits)) & val_mask
                elif inst.op == "or":
                    thread.regs[inst.dest] = (self._to_bits(s1, bits) | self._to_bits(s2, bits)) & val_mask
                elif inst.op == "xor":
                    thread.regs[inst.dest] = (self._to_bits(s1, bits) ^ self._to_bits(s2, bits)) & val_mask
                elif inst.op == "shl":
                    thread.regs[inst.dest] = (self._to_bits(s1, bits) << (int(s2) & shift_mask)) & val_mask
                elif inst.op == "shr":
                    sh = int(s2) & shift_mask
                    if is_signed:
                        res = self._to_sint(s1, bits) >> sh
                        thread.regs[inst.dest] = self._wrap_int(res, dtype)
                    else:
                        thread.regs[inst.dest] = (self._to_bits(s1, bits) >> sh) & val_mask
                thread.computed_regs.add(inst.dest)

            elif isinstance(inst, UnaryOpInst):
                dtype = getattr(inst, "data_type", None)
                s = self._float_operand(inst.src, self._resolve_val(inst.src, thread), dtype)
                bits = getattr(dtype, "bitwidth", 32) or 32
                val_mask = (1 << bits) - 1
                if inst.op == "neg":
                    thread.regs[inst.dest] = -s
                elif inst.op == "not":
                    thread.regs[inst.dest] = (~self._to_bits(s, bits)) & val_mask
                elif inst.op == "abs":
                    thread.regs[inst.dest] = abs(s)
                elif inst.op == "sqrt":
                    thread.regs[inst.dest] = math.sqrt(s) if s >= 0 else 0.0
                elif inst.op == "rsqrt":
                    thread.regs[inst.dest] = (1.0 / math.sqrt(s)) if s > 0 else 0.0
                elif inst.op == "rcp":
                    thread.regs[inst.dest] = (1.0 / s) if s != 0 else 0.0
                elif inst.op == "sin":
                    thread.regs[inst.dest] = math.sin(s)
                elif inst.op == "cos":
                    thread.regs[inst.dest] = math.cos(s)
                elif inst.op == "ex2":
                    thread.regs[inst.dest] = math.pow(2.0, s)
                elif inst.op == "lg2":
                    thread.regs[inst.dest] = math.log2(s) if s > 0 else 0.0
                elif inst.op == "popc":
                    thread.regs[inst.dest] = self._to_bits(s, bits).bit_count()
                elif inst.op == "clz":
                    x = self._to_bits(s, bits)
                    thread.regs[inst.dest] = bits if x == 0 else (bits - x.bit_length())
                elif inst.op == "brev":
                    x = self._to_bits(s, bits)
                    thread.regs[inst.dest] = int(f"{x:0{bits}b}"[::-1], 2)
                thread.computed_regs.discard(inst.dest)

            elif isinstance(inst, Dp4aInst):
                a_bits = self._to_bits(self._resolve_val(inst.src_a, thread), 32)
                b_bits = self._to_bits(self._resolve_val(inst.src_b, thread), 32)
                c_raw = self._resolve_val(inst.src_c, thread)
                a_signed = bool(getattr(inst.a_type, "is_signed", True))
                b_signed = bool(getattr(inst.b_type, "is_signed", True))
                res_signed = a_signed or b_signed
                acc = self._to_sint(c_raw, 32) if res_signed else self._to_bits(c_raw, 32)
                for lane in range(4):
                    ba = (a_bits >> (8 * lane)) & 0xFF
                    bb = (b_bits >> (8 * lane)) & 0xFF
                    if a_signed and (ba & 0x80):
                        ba -= 256
                    if b_signed and (bb & 0x80):
                        bb -= 256
                    acc += ba * bb
                thread.regs[inst.dest] = self._to_sint(acc, 32) if res_signed else (acc & 0xFFFFFFFF)
                thread.computed_regs.discard(inst.dest)

            elif isinstance(inst, PrmtInst):
                a_bits = self._to_bits(self._resolve_val(inst.src_a, thread), 32)
                b_bits = self._to_bits(self._resolve_val(inst.src_b, thread), 32)
                sel = self._to_bits(self._resolve_val(inst.selector, thread), 32)
                packed64 = ((b_bits & 0xFFFFFFFF) << 32) | (a_bits & 0xFFFFFFFF)
                src_bytes = [(packed64 >> (8 * k)) & 0xFF for k in range(8)]
                mode = getattr(inst, "mode", "default")
                if mode == "f4e":
                    idx0 = sel & 0x3
                    indices = [idx0 + k for k in range(4)]
                    out_bytes = [src_bytes[i & 0x7] for i in indices]
                elif mode == "b4e":
                    idx0 = (sel & 0x3) + 3
                    out_bytes = [src_bytes[(idx0 - k) & 0x7] for k in range(4)]
                elif mode == "rc8":
                    val = src_bytes[sel & 0x3]
                    out_bytes = [val, val, val, val]
                elif mode == "ecl":
                    bound = sel & 0x3
                    out_bytes = [src_bytes[min(k, bound)] for k in range(4)]
                elif mode == "ecr":
                    bound = sel & 0x3
                    out_bytes = [src_bytes[max(k, bound)] for k in range(4)]
                elif mode == "rc16":
                    p = (sel & 0x1) * 2
                    out_bytes = [src_bytes[p], src_bytes[p + 1], src_bytes[p], src_bytes[p + 1]]
                else:
                    out_bytes = []
                    for lane in range(4):
                        nib = (sel >> (4 * lane)) & 0xF
                        byte_v = src_bytes[nib & 0x7]
                        if nib & 0x8:
                            byte_v = 0xFF if (byte_v & 0x80) else 0x00
                        out_bytes.append(byte_v)
                out_val = sum((out_bytes[k] & 0xFF) << (8 * k) for k in range(4))
                thread.regs[inst.dest] = out_val & 0xFFFFFFFF
                thread.computed_regs.discard(inst.dest)

            elif isinstance(inst, BfeInst):
                dtype = getattr(inst, "data_type", U32)
                bits = getattr(dtype, "bitwidth", 32) or 32
                val = self._to_bits(self._resolve_val(inst.src, thread), bits)
                pos = self._to_bits(self._resolve_val(inst.bit_pos, thread), 32) & 0xFF
                length = self._to_bits(self._resolve_val(inst.bit_len, thread), 32) & 0xFF
                is_signed = bool(getattr(dtype, "is_signed", False))
                if length == 0:
                    res = 0
                else:
                    sbit = (bits - 1) if pos >= bits else min(bits - 1, pos + length - 1)
                    if pos >= bits:
                        extracted = 0
                        eff_len = 0
                    else:
                        eff_len = min(length, bits - pos)
                        extracted = (val >> pos) & ((1 << eff_len) - 1)
                    if is_signed:
                        sign = (val >> sbit) & 1
                        if sign:
                            if eff_len < bits:
                                upper_mask = ((1 << (bits - eff_len)) - 1) << eff_len
                                extracted |= upper_mask
                        res = self._to_sint(extracted, bits)
                    else:
                        res = extracted & ((1 << bits) - 1)
                thread.regs[inst.dest] = res
                thread.computed_regs.discard(inst.dest)

            elif isinstance(inst, BfiInst):
                dtype = getattr(inst, "data_type", B32)
                bits = getattr(dtype, "bitwidth", 32) or 32
                mask_all = (1 << bits) - 1
                ins = self._to_bits(self._resolve_val(inst.src_insert, thread), bits)
                base = self._to_bits(self._resolve_val(inst.src_base, thread), bits)
                pos = self._to_bits(self._resolve_val(inst.bit_pos, thread), 32) & 0xFF
                length = self._to_bits(self._resolve_val(inst.bit_len, thread), 32) & 0xFF
                if length == 0 or pos >= bits:
                    res = base
                else:
                    eff_len = min(length, bits - pos)
                    field_mask = ((1 << eff_len) - 1) << pos
                    res = (base & ~field_mask) | ((ins << pos) & field_mask)
                thread.regs[inst.dest] = res & mask_all
                thread.computed_regs.discard(inst.dest)

            elif isinstance(inst, SelectInst):
                c = self._get_pred(thread.predicates, inst.cond)
                s1 = self._resolve_val(inst.src1, thread)
                s2 = self._resolve_val(inst.src2, thread)
                thread.regs[inst.dest] = s1 if c else s2
                chosen = inst.src1 if c else inst.src2
                if chosen in thread.computed_regs:
                    thread.computed_regs.add(inst.dest)
                else:
                    thread.computed_regs.discard(inst.dest)

            elif isinstance(inst, AtomicOpInst):
                clean_ptr = inst.ptr.strip("[] \t")
                val = self._resolve_val(inst.src, thread)
                dtype = getattr(inst, "data_type", F32)
                offset_val = getattr(inst, "offset", 0)
                if inst.space == AddressSpace.SHARED:
                    smem_res = self._resolve_shared(
                        clean_ptr, thread, shared_mem, shared_alloc_counts, shared_addr_ranges
                    )
                    if smem_res is not None:
                        smem, smem_base, _, _ = smem_res
                        offset = smem_base + offset_val
                        cur_val = self._read_typed(smem, offset, dtype)
                        thread.regs[inst.dest] = cur_val
                        new_val = self._apply_atomic_op(inst.op, cur_val, val, inst, thread, dtype)
                        self._write_typed(smem, offset, new_val, dtype)
                        thread.computed_regs.discard(inst.dest)
                else:
                    base_addr = thread.regs.get(clean_ptr, 0)
                    total_addr = base_addr + offset_val
                    buf = self._find_buffer(total_addr, memory_buffers)
                    if buf:
                        buf_arr, rel_offset = buf
                        cur_val = self._read_typed(buf_arr, rel_offset, dtype)
                        thread.regs[inst.dest] = cur_val
                        new_val = self._apply_atomic_op(inst.op, cur_val, val, inst, thread, dtype)
                        self._write_typed(buf_arr, rel_offset, new_val, dtype)
                        thread.computed_regs.discard(inst.dest)

            elif isinstance(inst, FusedMultiplyAddInst):
                sa = self._float_operand(inst.src_a, self._resolve_val(inst.src_a, thread), inst.data_type)
                sb = self._float_operand(inst.src_b, self._resolve_val(inst.src_b, thread), inst.data_type)
                sc = self._float_operand(inst.src_c, self._resolve_val(inst.src_c, thread), inst.data_type)
                res = (sa * sb) + sc
                if getattr(inst.data_type, "is_integer", False):
                    res = self._wrap_int(int(res), inst.data_type)
                thread.regs[inst.dest] = res
                thread.computed_regs.add(inst.dest)

            elif isinstance(inst, VectorFmaInst):
                sa = self._resolve_val(inst.src_a, thread)
                sb = self._resolve_val(inst.src_b, thread)
                sc = self._resolve_val(inst.src_c, thread)
                if isinstance(sa, int) and isinstance(sb, int) and isinstance(sc, int):
                    if getattr(inst, "data_type", None) == F16X2:
                        a_lo, a_hi = struct.unpack("<ee", struct.pack("<I", sa & 0xFFFFFFFF))
                        b_lo, b_hi = struct.unpack("<ee", struct.pack("<I", sb & 0xFFFFFFFF))
                        c_lo, c_hi = struct.unpack("<ee", struct.pack("<I", sc & 0xFFFFFFFF))
                        r_lo = float(a_lo) * float(b_lo) + float(c_lo)
                        r_hi = float(a_hi) * float(b_hi) + float(c_hi)
                        thread.regs[inst.dest] = struct.unpack("<I", struct.pack("<ee", r_lo, r_hi))[0]
                    else:
                        thread.regs[inst.dest] = ptx_fma_bf16x2(sa, sb, sc)
                else:
                    thread.regs[inst.dest] = (sa * sb) + sc
                thread.computed_regs.discard(inst.dest)

            elif isinstance(inst, Lop3Inst):
                s1 = self._to_bits(self._resolve_val(inst.src1, thread), 32)
                s2 = self._to_bits(self._resolve_val(inst.src2, thread), 32)
                s3 = self._to_bits(self._resolve_val(inst.src3, thread), 32)
                thread.regs[inst.dest] = ptx_lop3_b32(s1, s2, s3, inst.lut)
                thread.computed_regs.discard(inst.dest)

            elif isinstance(inst, CompareInst):
                cond = inst.cond
                dtype = getattr(inst, "data_type", None)
                s1 = self._float_operand(inst.src1, self._resolve_val(inst.src1, thread), dtype)
                s2 = self._float_operand(inst.src2, self._resolve_val(inst.src2, thread), dtype)
                bits = getattr(dtype, "bitwidth", 32) or 32
                is_float = getattr(dtype, "is_float", False) or (
                    cond not in ("lo", "ls", "hi", "hs") and (isinstance(s1, float) or isinstance(s2, float))
                )

                if cond in ("lo", "ls", "hi", "hs") or (
                    not is_float and dtype is not None and not getattr(dtype, "is_signed", False)
                ):
                    s1 = self._to_bits(s1, bits)
                    s2 = self._to_bits(s2, bits)
                elif not is_float and getattr(dtype, "is_signed", False):
                    s1 = self._to_sint(s1, bits)
                    s2 = self._to_sint(s2, bits)

                res = False
                if is_float:
                    f1, f2 = float(s1), float(s2)
                    has_nan = math.isnan(f1) or math.isnan(f2)
                    if cond == "eq": res = (not has_nan) and (f1 == f2)
                    elif cond == "equ": res = has_nan or (f1 == f2)
                    elif cond == "ne": res = (not has_nan) and (f1 != f2)
                    elif cond == "neu": res = has_nan or (f1 != f2)
                    elif cond == "lt": res = (not has_nan) and (f1 < f2)
                    elif cond == "ltu": res = has_nan or (f1 < f2)
                    elif cond == "le": res = (not has_nan) and (f1 <= f2)
                    elif cond == "leu": res = has_nan or (f1 <= f2)
                    elif cond == "gt": res = (not has_nan) and (f1 > f2)
                    elif cond == "gtu": res = has_nan or (f1 > f2)
                    elif cond == "ge": res = (not has_nan) and (f1 >= f2)
                    elif cond == "geu": res = has_nan or (f1 >= f2)
                    elif cond == "num": res = not has_nan
                    elif cond == "nan": res = has_nan
                else:
                    if cond in ("eq", "equ"): res = (s1 == s2)
                    elif cond in ("ne", "neu"): res = (s1 != s2)
                    elif cond in ("lt", "ltu", "lo"): res = (s1 < s2)
                    elif cond in ("le", "leu", "ls"): res = (s1 <= s2)
                    elif cond in ("gt", "gtu", "hi"): res = (s1 > s2)
                    elif cond in ("ge", "geu", "hs"): res = (s1 >= s2)
                thread.predicates[inst.dest] = res

            elif isinstance(inst, ConvertInst):
                from_t = getattr(inst, "from_type", None)
                val = self._resolve_val(inst.src, thread)
                if from_t != getattr(inst, "to_type", None):
                    val = self._float_operand(inst.src, val, from_t)
                to_t = getattr(inst, "to_type", None)
                if to_t is not None and from_t != to_t:
                    to_is_float = getattr(to_t, "is_float", False)
                    to_is_int = getattr(to_t, "is_integer", False)
                    from_is_float = getattr(from_t, "is_float", False)
                    from_is_int = getattr(from_t, "is_integer", False)
                    if to_t == F16:
                        val = struct.unpack("<H", struct.pack("<e", float(val)))[0]
                    elif to_t == BF16:
                        val = _f32_to_bf16_rne(float(val))
                    elif to_t == E4M3:
                        val = _f32_to_e4m3_rne(float(val))
                    elif to_t == E5M2:
                        val = _f32_to_e5m2_rne(float(val))
                    elif to_t == E4M3X2 and from_t == F16X2:
                        lo_f, hi_f = struct.unpack("<ee", struct.pack("<I", int(val) & 0xFFFFFFFF))
                        val = (_f32_to_e4m3_rne(lo_f) | (_f32_to_e4m3_rne(hi_f) << 8)) & 0xFFFF
                    elif to_t == E5M2X2 and from_t == F16X2:
                        lo_f, hi_f = struct.unpack("<ee", struct.pack("<I", int(val) & 0xFFFFFFFF))
                        val = (_f32_to_e5m2_rne(lo_f) | (_f32_to_e5m2_rne(hi_f) << 8)) & 0xFFFF
                    elif from_t == E4M3X2 and to_t == F16X2:
                        bits16 = int(val) & 0xFFFF
                        lo_f = _e4m3_to_f32(bits16 & 0xFF)
                        hi_f = _e4m3_to_f32((bits16 >> 8) & 0xFF)
                        val = struct.unpack("<I", struct.pack("<ee", lo_f, hi_f))[0]
                    elif from_t == E5M2X2 and to_t == F16X2:
                        bits16 = int(val) & 0xFFFF
                        lo_f = _e5m2_to_f32(bits16 & 0xFF)
                        hi_f = _e5m2_to_f32((bits16 >> 8) & 0xFF)
                        val = struct.unpack("<I", struct.pack("<ee", lo_f, hi_f))[0]
                    elif from_t == F16 and to_is_float:
                        val = float(val) if isinstance(val, float) else float(struct.unpack("<e", struct.pack("<H", int(val) & 0xFFFF))[0])
                    elif from_t == E4M3 and to_is_float:
                        val = float(val) if isinstance(val, float) else _e4m3_to_f32(int(val))
                    elif from_t == E5M2 and to_is_float:
                        val = float(val) if isinstance(val, float) else _e5m2_to_f32(int(val))
                    elif from_t == BF16 and to_is_float:
                        val = float(val) if isinstance(val, float) else _bf16_to_f32(int(val))
                    elif to_is_float and not from_is_float:
                        if from_is_int:
                            fbits = getattr(from_t, "bitwidth", 32) or 32
                            ival = self._to_sint(val, fbits) if getattr(from_t, "is_signed", False) else self._to_bits(val, fbits)
                            val = float(ival)
                        else:
                            val = float(val)
                    elif to_is_int and not to_is_float:
                        val = self._wrap_int(int(float(val) if isinstance(val, float) else int(val)), to_t)
                    elif to_is_float:
                        val = float(val)
                thread.regs[inst.dest] = val
                if inst.src in thread.computed_regs:
                    thread.computed_regs.add(inst.dest)
                else:
                    thread.computed_regs.discard(inst.dest)

            elif isinstance(inst, (SubgroupShuffleInst, SubgroupBallotInst, SubgroupReduceInst)):
                # Pause thread so all active lanes read pre-shuffle/pre-ballot/pre-reduce values in lockstep
                thread.pending_warp_inst = inst
                thread.waiting_barrier = True
                return

            elif isinstance(inst, AsyncCopyInst):
                dst_clean = inst.dst_shared.strip("[] \t")
                src_clean = inst.src_global.strip("[] \t")
                smem_res = self._resolve_shared(
                    dst_clean, thread, shared_mem, shared_alloc_counts, shared_addr_ranges
                )
                src_base = thread.regs.get(src_clean, 0)
                if not isinstance(src_base, int):
                    src_base = 0
                src_addr = src_base + inst.src_offset
                gbuf_res = self._find_buffer(src_addr, memory_buffers)
                if smem_res is not None and gbuf_res is not None:
                    smem_arr, smem_base, count, is_computed = smem_res
                    nbytes = max(1, int(inst.bytes_count))
                    stride_off = 0 if (count <= 1 or is_computed) else (thread.local_tid * nbytes)
                    dst_off = smem_base + inst.dst_offset + stride_off
                    gbuf_arr, g_rel = gbuf_res
                    thread.async_staged.append((smem_arr, dst_off, gbuf_arr, g_rel, nbytes))

            elif isinstance(inst, AsyncWaitInst):
                kind = inst.kind
                if kind == "commit_group":
                    thread.async_groups.append(list(thread.async_staged))
                    thread.async_staged.clear()
                elif kind in {"wait_group", "wait_all"}:
                    if thread.async_staged:
                        thread.async_groups.append(list(thread.async_staged))
                        thread.async_staged.clear()
                    keep = 0 if kind == "wait_all" else max(0, int(inst.count))
                    while len(thread.async_groups) > keep:
                        batch = thread.async_groups.pop(0)
                        for smem_arr, dst_off, gbuf_arr, g_rel, nbytes in batch:
                            if 0 <= dst_off and dst_off + nbytes <= len(smem_arr) and 0 <= g_rel and g_rel + nbytes <= len(gbuf_arr):
                                smem_arr[dst_off:dst_off + nbytes] = gbuf_arr[g_rel:g_rel + nbytes]
                elif kind == "mbarrier_init":
                    mkey = self._resolve_mbarrier_key(inst.target, inst.target_offset, thread, shared_mem, shared_addr_ranges)
                    mbarrier_state[mkey] = (max(1, int(inst.count)), 0)
                elif kind == "mbarrier_arrive":
                    if thread.async_staged:
                        thread.async_groups.append(list(thread.async_staged))
                        thread.async_staged.clear()
                    while thread.async_groups:
                        batch = thread.async_groups.pop(0)
                        for smem_arr, dst_off, gbuf_arr, g_rel, nbytes in batch:
                            if 0 <= dst_off and dst_off + nbytes <= len(smem_arr) and 0 <= g_rel and g_rel + nbytes <= len(gbuf_arr):
                                smem_arr[dst_off:dst_off + nbytes] = gbuf_arr[g_rel:g_rel + nbytes]
                    mkey = self._resolve_mbarrier_key(inst.target, inst.target_offset, thread, shared_mem, shared_addr_ranges)
                    expected, arrivals = mbarrier_state.get(mkey, (1, 0))
                    arrivals += 1
                    mbarrier_state[mkey] = (expected, arrivals)
                    if inst.dest:
                        thread.regs[inst.dest] = arrivals
                elif kind == "mbarrier_test_wait":
                    mkey = self._resolve_mbarrier_key(inst.target, inst.target_offset, thread, shared_mem, shared_addr_ranges)
                    expected, arrivals = mbarrier_state.get(mkey, (1, 0))
                    ready = arrivals >= expected
                    if inst.dest:
                        thread.predicates[inst.dest] = ready
                        thread.regs[inst.dest] = 1 if ready else 0

            elif isinstance(inst, CooperativeMatrixLoadInst):
                # Host emulation of matrix tile load (respects global & shared buffers, layout, and shape)
                clean_ptr = inst.ptr.strip("[] \t")
                base_addr = thread.regs.get(clean_ptr, 0)
                rows = getattr(inst, "rows", 16) or 16
                cols = getattr(inst, "cols", 16) or 16
                layout = getattr(inst, "layout", "row_major")
                tile = [[0.0 for _ in range(cols)] for _ in range(rows)]
                buf = None
                if clean_ptr in shared_mem:
                    buf = (shared_mem[clean_ptr], 0)
                elif isinstance(base_addr, int):
                    for s_start, s_end, _s_name, s_buf in shared_addr_ranges:
                        if s_start <= base_addr < s_end:
                            buf = (s_buf, base_addr - s_start)
                            break
                if buf is None and isinstance(base_addr, int):
                    buf = self._find_buffer(base_addr, memory_buffers)
                if buf:
                    buf_arr, rel_offset = buf
                    elem_dt = getattr(inst, "element_type", F32) or F32
                    use_16bit = (
                        elem_dt in (F16, BF16)
                        and rel_offset + rows * cols * 4 > len(buf_arr)
                        and rel_offset + rows * cols * 2 <= len(buf_arr)
                    )
                    elem_bytes = 2 if use_16bit else 4
                    stride = int(inst.stride) * elem_bytes
                    for r in range(rows):
                        for c in range(cols):
                            idx = rel_offset + ((c * stride + r * elem_bytes) if layout == "col_major" else (r * stride + c * elem_bytes))
                            if idx + elem_bytes <= len(buf_arr):
                                if use_16bit:
                                    if elem_dt == BF16:
                                        tile[r][c] = _bf16_to_f32(struct.unpack_from("<H", buf_arr, idx)[0])
                                    else:
                                        tile[r][c] = float(struct.unpack_from("<e", buf_arr, idx)[0])
                                else:
                                    tile[r][c] = struct.unpack_from("<f", buf_arr, idx)[0]
                thread.regs[inst.dest_frag] = tile

            elif isinstance(inst, CooperativeMatrixMulAddInst):
                # Host emulation of matrix multiply-accumulate: D = A * B + C
                mat_a = thread.regs.get(inst.frag_a, [[0.0] * 16 for _ in range(16)])
                mat_b = thread.regs.get(inst.frag_b, [[0.0] * 16 for _ in range(16)])
                mat_c = thread.regs.get(inst.frag_c, [[0.0] * 16 for _ in range(16)])
                rows_m = len(mat_a)
                k_dim = len(mat_a[0]) if rows_m else 0
                cols_n = len(mat_b[0]) if mat_b else 0
                mat_d = [[0.0] * cols_n for _ in range(rows_m)]
                for i in range(rows_m):
                    for j in range(cols_n):
                        sum_val = mat_c[i][j] if i < len(mat_c) and j < len(mat_c[i]) else 0.0
                        for k in range(k_dim):
                            sum_val += mat_a[i][k] * mat_b[k][j]
                        mat_d[i][j] = sum_val
                thread.regs[inst.dest_frag] = mat_d

            elif isinstance(inst, CooperativeMatrixStoreInst):
                # Host emulation of matrix tile store (respects global & shared buffers, layout, and shape)
                mat_src = thread.regs.get(inst.src_frag, [[0.0] * 16 for _ in range(16)])
                rows = len(mat_src)
                cols = len(mat_src[0]) if rows else 0
                layout = getattr(inst, "layout", "row_major")
                clean_ptr = inst.ptr.strip("[] \t")
                base_addr = thread.regs.get(clean_ptr, 0)
                buf = None
                if clean_ptr in shared_mem:
                    buf = (shared_mem[clean_ptr], 0)
                elif isinstance(base_addr, int):
                    for s_start, s_end, _s_name, s_buf in shared_addr_ranges:
                        if s_start <= base_addr < s_end:
                            buf = (s_buf, base_addr - s_start)
                            break
                if buf is None and isinstance(base_addr, int):
                    buf = self._find_buffer(base_addr, memory_buffers)
                if buf:
                    buf_arr, rel_offset = buf
                    elem_dt = getattr(inst, "element_type", F32) or F32
                    use_16bit = (
                        elem_dt in (F16, BF16)
                        and rel_offset + rows * cols * 4 > len(buf_arr)
                        and rel_offset + rows * cols * 2 <= len(buf_arr)
                    )
                    elem_bytes = 2 if use_16bit else 4
                    stride = int(inst.stride) * elem_bytes
                    for r in range(rows):
                        for c in range(cols):
                            idx = rel_offset + ((c * stride + r * elem_bytes) if layout == "col_major" else (r * stride + c * elem_bytes))
                            if idx + elem_bytes <= len(buf_arr):
                                if use_16bit:
                                    if elem_dt == BF16:
                                        struct.pack_into("<H", buf_arr, idx, _f32_to_bf16_rne(float(mat_src[r][c])))
                                    else:
                                        struct.pack_into("<e", buf_arr, idx, float(mat_src[r][c]))
                                else:
                                    struct.pack_into("<f", buf_arr, idx, float(mat_src[r][c]))

        # O(1) lookup for next block in sequential flow
        if len(self._block_index_map) != len(self.kernel.blocks):
            self._block_index_map = {b.label: i for i, b in enumerate(self.kernel.blocks)}
        curr_idx = self._block_index_map.get(thread.pc_block, -1)

        if curr_idx != -1 and curr_idx + 1 < len(self.kernel.blocks):
            thread.pc_block = self.kernel.blocks[curr_idx + 1].label
            thread.pc_inst = 0
        else:
            thread.halted = True

    def _get_pred(self, pred_map: Dict[str, bool], pred_name: str) -> bool:
        if pred_name in pred_map:
            return pred_map[pred_name]
        stripped = pred_name.lstrip("%")
        if stripped in pred_map:
            return pred_map[stripped]
        prefixed = f"%{stripped}"
        if prefixed in pred_map:
            return pred_map[prefixed]
        return False

    def _get_struct_fmt(self, dtype: Any) -> Tuple[str, int, str]:
        if dtype in (BF16X2, F16X2):
            return ("<I", 4, "uint")
        if dtype in (E4M3X2, E5M2X2):
            return ("<H", 2, "uint")
        if isinstance(dtype, VectorType):
            dtype = dtype.element_type
        if dtype == F32:
            return ("<f", 4, "float")
        if dtype == F64:
            return ("<d", 8, "float")
        if dtype == F16:
            return ("<e", 2, "float")
        if dtype == BF16:
            return ("<H", 2, "bf16")
        if dtype == E4M3:
            return ("<B", 1, "e4m3")
        if dtype == E5M2:
            return ("<B", 1, "e5m2")
        if dtype == S8:
            return ("<b", 1, "sint")
        if dtype in (U8, B8, PRED):
            return ("<B", 1, "uint")
        if dtype == S16:
            return ("<h", 2, "sint")
        if dtype in (U16, B16):
            return ("<H", 2, "uint")
        if dtype == S32:
            return ("<i", 4, "sint")
        if dtype in (U32, B32):
            return ("<I", 4, "uint")
        if dtype == S64:
            return ("<q", 8, "sint")
        if dtype in (U64, B64):
            return ("<Q", 8, "uint")
        return ("<f", 4, "float")

    def _to_bits(self, val: Any, bits: int = 32) -> int:
        mask = (1 << bits) - 1
        if isinstance(val, int):
            return val & mask
        if isinstance(val, float):
            if bits == 64:
                return struct.unpack("<Q", struct.pack("<d", val))[0]
            return struct.unpack("<I", struct.pack("<f", val))[0] & mask
        return int(val) & mask

    def _to_sint(self, val: Any, bits: int = 32) -> int:
        raw = self._to_bits(val, bits)
        if raw & (1 << (bits - 1)):
            return raw - (1 << bits)
        return raw

    def _wrap_int(self, val: int, dtype: Any) -> int:
        bits = getattr(dtype, "bitwidth", 32) or 32
        mask = (1 << bits) - 1
        res = int(val) & mask
        if getattr(dtype, "is_signed", False) and (res & (1 << (bits - 1))):
            res -= (1 << bits)
        return res

    def _read_typed(self, buf: bytearray, offset: int, dtype: Any) -> Any:
        fmt, size, kind = self._get_struct_fmt(dtype)
        if offset < 0 or offset + size > len(buf):
            return 0
        val = struct.unpack_from(fmt, buf, offset)[0]
        if kind == "bf16":
            return _bf16_to_f32(val)
        if kind == "e4m3":
            return _e4m3_to_f32(val)
        if kind == "e5m2":
            return _e5m2_to_f32(val)
        return val

    def _write_typed(self, buf: bytearray, offset: int, val: Any, dtype: Any) -> None:
        fmt, size, kind = self._get_struct_fmt(dtype)
        if offset < 0 or offset + size > len(buf):
            return
        if kind == "float":
            struct.pack_into(fmt, buf, offset, float(val))
        elif kind == "bf16":
            bits16 = _f32_to_bf16_rne(val) if isinstance(val, float) else (int(val) & 0xFFFF)
            struct.pack_into("<H", buf, offset, bits16)
        elif kind == "e4m3":
            bits8 = _f32_to_e4m3_rne(val) if isinstance(val, float) else (int(val) & 0xFF)
            struct.pack_into("<B", buf, offset, bits8)
        elif kind == "e5m2":
            bits8 = _f32_to_e5m2_rne(val) if isinstance(val, float) else (int(val) & 0xFF)
            struct.pack_into("<B", buf, offset, bits8)
        elif kind == "sint":
            bits = size * 8
            struct.pack_into(fmt, buf, offset, self._to_sint(val, bits))
        else:
            bits = size * 8
            struct.pack_into(fmt, buf, offset, self._to_bits(val, bits))

    def _resolve_shared(
        self,
        clean_ptr: str,
        thread: HostThreadState,
        shared_mem: Dict[str, bytearray],
        shared_alloc_counts: Dict[str, int],
        shared_addr_ranges: List[Tuple[int, int, str, bytearray]],
    ) -> Optional[Tuple[bytearray, int, int, bool]]:
        if clean_ptr in shared_mem:
            smem = shared_mem[clean_ptr]
            count = shared_alloc_counts.get(clean_ptr, max(1, len(smem) // 4))
            return (smem, 0, count, clean_ptr in thread.computed_regs)
        base_addr = thread.regs.get(clean_ptr, None)
        if isinstance(base_addr, int):
            for s_start, s_end, s_name, s_buf in shared_addr_ranges:
                if s_start <= base_addr < s_end:
                    count = shared_alloc_counts.get(s_name, max(1, len(s_buf) // 4))
                    return (s_buf, base_addr - s_start, count, clean_ptr in thread.computed_regs)
        return None

    def _resolve_local(self, clean_ptr: str, thread: HostThreadState) -> Optional[Tuple[bytearray, int]]:
        if clean_ptr in thread.local_mem:
            return (thread.local_mem[clean_ptr], 0)
        base_addr = thread.regs.get(clean_ptr, None)
        if isinstance(base_addr, int):
            for l_start, l_end, _l_name, l_buf in thread.local_addr_ranges:
                if l_start <= base_addr < l_end:
                    return (l_buf, base_addr - l_start)
        return None

    def _resolve_const(
        self,
        clean_ptr: str,
        thread: HostThreadState,
        const_mem: Dict[str, bytearray],
        const_addr_ranges: List[Tuple[int, int, str, bytearray]],
        memory_buffers: Dict[int, bytearray],
    ) -> Optional[Tuple[bytearray, int]]:
        base_addr = thread.regs.get(clean_ptr, None)
        if isinstance(base_addr, int):
            buf = self._find_buffer(base_addr, memory_buffers)
            if buf is not None:
                return buf
            for c_start, c_end, _c_name, c_buf in const_addr_ranges:
                if c_start <= base_addr < c_end:
                    return (c_buf, base_addr - c_start)
        if clean_ptr in const_mem:
            return (const_mem[clean_ptr], 0)
        return None

    def _resolve_mbarrier_key(
        self,
        target: str,
        target_offset: int,
        thread: HostThreadState,
        shared_mem: Dict[str, bytearray],
        shared_addr_ranges: List[Tuple[int, int, str, bytearray]],
    ) -> Tuple[int, int]:
        clean = target.strip("[] \t")
        if clean in shared_mem:
            return (id(shared_mem[clean]), target_offset)
        base_addr = thread.regs.get(clean, 0)
        if isinstance(base_addr, int):
            for s_start, s_end, _s_name, s_buf in shared_addr_ranges:
                if s_start <= base_addr < s_end:
                    return (id(s_buf), (base_addr - s_start) + target_offset)
        return (hash(clean), target_offset)

    def _apply_atomic_op(
        self, op: str, cur_val: Any, val: Any, inst: AtomicOpInst,
        thread: HostThreadState, dtype: Any
    ) -> Any:
        bits = getattr(dtype, "bitwidth", 32) or 32
        is_float = getattr(dtype, "is_float", False)
        if op == "add":
            res = cur_val + val
        elif op == "sub":
            res = cur_val - val
        elif op == "min":
            res = min(cur_val, val)
        elif op == "max":
            res = max(cur_val, val)
        elif op == "and":
            res = self._to_bits(cur_val, bits) & self._to_bits(val, bits)
        elif op == "or":
            res = self._to_bits(cur_val, bits) | self._to_bits(val, bits)
        elif op == "xor":
            res = self._to_bits(cur_val, bits) ^ self._to_bits(val, bits)
        elif op == "exch":
            res = val
        elif op == "cas":
            cmp_operand = getattr(inst, "src_compare", None) or getattr(inst, "cmp", None) or getattr(inst, "src2", None)
            cmp_val = self._resolve_val(cmp_operand, thread) if cmp_operand is not None else 0
            res = val if cur_val == cmp_val else cur_val
        else:
            res = val

        if not is_float and getattr(dtype, "is_integer", False):
            return self._wrap_int(int(res), dtype)
        return res

    def _float_operand(self, operand: str, val: Any, dtype: Any) -> Any:
        """A float instruction reading a register declared with a non-float type
        of the same width sees its bits as a float (clang keeps floats in .b32
        registers). Registers declared as floats keep their value semantics."""
        if not getattr(dtype, "is_float", False) or not isinstance(val, int) or isinstance(val, bool):
            return val
        bits = getattr(dtype, "bitwidth", 32)
        rt = self.kernel.registers.get(operand.strip()) if isinstance(operand, str) else None
        if bits not in (32, 64) or rt is None or getattr(rt, "is_float", False) or getattr(rt, "bitwidth", 0) != bits:
            return val
        if bits == 32:
            return struct.unpack("<f", struct.pack("<I", val & 0xFFFFFFFF))[0]
        return struct.unpack("<d", struct.pack("<Q", val & 0xFFFFFFFFFFFFFFFF))[0]

    def _resolve_val(self, operand: str, thread: HostThreadState) -> Any:
        """Resolve operand name (register or literal) to concrete value."""
        return self._resolve_val_from_regs(operand, thread.regs)

    def _resolve_val_from_regs(self, operand: str, regs: Dict[str, Any]) -> Any:
        """Resolve operand name (register or literal) against a register map."""
        if operand in regs:
            return regs[operand]
        # PTX Hex Float Literals (0fXXXXXXXX or 0dXXXXXXXXXXXXXXXX)
        if (operand.startswith("0f") or operand.startswith("0F")) and len(operand) == 10:
            try:
                return struct.unpack(">f", bytes.fromhex(operand[2:]))[0]
            except Exception:
                pass
        if (operand.startswith("0d") or operand.startswith("0D")) and len(operand) == 18:
            try:
                return struct.unpack(">d", bytes.fromhex(operand[2:]))[0]
            except Exception:
                pass
        clean = operand.rstrip("uUlL")
        try:
            low = clean.lower()
            if low.startswith("0x"):
                return int(clean, 16)
            if low.startswith("0b"):
                return int(clean, 2)
            if "." in clean or "e" in low:
                return float(clean)
            return int(clean)
        except ValueError:
            return 0

    def _find_buffer(self, addr: int, memory_buffers: Dict[int, bytearray]) -> Optional[Tuple[bytearray, int]]:
        """Map linear physical address to (buffer, relative_offset)."""
        for base_addr, end_addr, buf in getattr(self, "_buffer_cache", []):
            if base_addr <= addr < end_addr:
                return buf, addr - base_addr
        for base_addr, buf in memory_buffers.items():
            if base_addr <= addr < base_addr + len(buf):
                return buf, addr - base_addr
        return None
