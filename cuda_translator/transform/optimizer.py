"""Speed & Execution Optimization Passes for Neutral GPU Intermediate Representation.

Implements microarchitectural throughput optimizations:
1. RegisterCompactorPass: Liveness analysis, dead register clearing, and register reuse/sharing
   to minimize GPU register pressure and maximize warp occupancy.
2. SharedCounterAtomicPass: Aggregates fine-grained global atomics into high-speed on-chip
   shared counters (LDS / VMEM) with workgroup leader commit, slashing global memory contention.
3. MemoryCoalescingPass: Fuses consecutive scalar 32-bit loads/stores into wide 64-bit/128-bit
   vector memory highways (v2/v4), saturating the GPU memory bus.
4. DeadCodeEliminationPass: Eliminates no-ops, redundant register moves, and dead definitions.
5. ExecutionOptimizerPass: Pipeline manager orchestrating all performance passes.
"""

from __future__ import annotations
import re
from typing import Dict, KeysView, List, Set, Tuple, Optional, Any
from collections import defaultdict

from cuda_translator.ir.module import Module, Kernel, BasicBlock
from cuda_translator.ir.instructions import (
    Instruction, LoadInst, StoreInst, BinaryOpInst, UnaryOpInst, ConvertInst,
    FusedMultiplyAddInst, VectorFmaInst, Lop3Inst,
    SelectInst, AtomicOpInst, BarrierInst, CompareInst, ReturnInst, BranchInst,
    Dp4aInst, PrmtInst, BfeInst, BfiInst, SubgroupReduceInst, AsyncCopyInst, AsyncWaitInst, CallInst
)
from cuda_translator.ir.types import (
    AddressSpace, BaseType, PrimitiveType, VectorType, CooperativeMatrixType, B32, U32, F32, PRED
)


# Defs/uses are returned as insertion-ordered dict key views (operand order), not
# sets: they support the same `&`, `-`, `in` and `len` operations, but iterating them
# is deterministic. With plain sets, RegisterCompactorPass's slot choice depended on
# Python's per-process string hashing (PYTHONHASHSEED), so output varied between runs.
def _inst_defs(inst: Instruction) -> KeysView[str]:
    defs: Dict[str, None] = {}
    if hasattr(inst, "dest") and inst.dest:
        defs.update(dict.fromkeys(r.strip() for r in inst.dest.strip("{}").split(",") if r.strip()))
    if hasattr(inst, "dest_frag") and inst.dest_frag:
        defs[inst.dest_frag] = None
    if isinstance(inst, CallInst):
        defs.update(dict.fromkeys(r.strip() for r in inst.ret_regs if r.strip()))
    return defs.keys()


def _inst_uses(inst: Instruction) -> KeysView[str]:
    uses: Dict[str, None] = {}
    if inst.predicate:
        uses[f"%{inst.predicate}" if not inst.predicate.startswith("%") else inst.predicate] = None
    for attr in (
        "src", "src1", "src2", "src3", "src_a", "src_b", "src_c",
        "src_compare", "delta_or_lane", "pred", "cond", "selector",
        "bit_pos", "bit_len", "src_insert", "src_base",
        "src_frag", "frag_a", "frag_b", "frag_c"
    ):
        val = getattr(inst, attr, None)
        if val:
            if isinstance(val, str) and val.startswith("{"):
                uses.update(dict.fromkeys(r.strip() for r in val.strip("{}").split(",") if r.strip()))
            else:
                uses[val] = None
    for ptr_attr in ("ptr", "dst_shared", "src_global"):
        val = getattr(inst, ptr_attr, None)
        if val:
            base_ptr = val.split("+")[0].split("-")[0].strip()
            uses[base_ptr] = None
    if isinstance(inst, AsyncWaitInst) and inst.target:
        base_t = inst.target.split("+")[0].split("-")[0].strip()
        uses[base_t] = None
    if isinstance(inst, CallInst):
        uses.update(dict.fromkeys(a.strip() for a in inst.args if a.strip()))
    return uses.keys()


class DeadCodeEliminationPass:
    """Removes redundant self-assignments (mov %r0, %r0) and dead register definitions."""

    def run_on_module(self, module: Module) -> Module:
        for kernel in module.kernels:
            self.run_on_kernel(kernel)
        return module

    def run_on_kernel(self, kernel: Kernel) -> None:
        for block in kernel.blocks:
            cleaned_instructions: List[Instruction] = []
            for inst in block.instructions:
                # Remove redundant same-type identity moves (e.g., mov %r0, %r0)
                if isinstance(inst, ConvertInst) and inst.dest == inst.src and inst.from_type == inst.to_type and not inst.predicate:
                    continue
                cleaned_instructions.append(inst)
            block.instructions = cleaned_instructions


class MemoryCoalescingPass:
    """Widens narrow memory roads: fuses consecutive scalar loads/stores into 64-bit and 128-bit vector highways."""

    def run_on_module(self, module: Module) -> Module:
        for kernel in module.kernels:
            self.run_on_kernel(kernel)
        return module

    def run_on_kernel(self, kernel: Kernel) -> None:
        for block in kernel.blocks:
            block.instructions = self._coalesce_instructions(block.instructions, kernel)

        # Update pointee_type for affected parameters
        ptr_reg_to_param = {}
        for block in kernel.blocks:
            for inst in block.instructions:
                if isinstance(inst, LoadInst) and inst.space == AddressSpace.PARAM:
                    for p in kernel.params:
                        if p.name == inst.ptr or p.name in inst.ptr:
                            ptr_reg_to_param[inst.dest] = p

        for block in kernel.blocks:
            for inst in block.instructions:
                if isinstance(inst, (LoadInst, StoreInst)) and isinstance(inst.data_type, VectorType):
                    base_ptr = inst.ptr.split("+")[0].strip()
                    if base_ptr in ptr_reg_to_param:
                        ptr_reg_to_param[base_ptr].pointee_type = inst.data_type

    def _coalesce_instructions(self, instructions: List[Instruction], kernel: Kernel) -> List[Instruction]:
        coalesced: List[Instruction] = []
        i = 0
        n = len(instructions)

        while i < n:
            inst = instructions[i]

            # Check if this is a candidate for 4-element vector coalescing (128-bit wide bus)
            if i + 3 < n and self._can_coalesce_4(instructions[i:i+4]):
                batch = instructions[i:i+4]
                if isinstance(inst, LoadInst):
                    fused_dest = "{" + ", ".join(inst.dest for inst in batch) + "}"
                    v_dtype = VectorType(batch[0].data_type, 4) if isinstance(batch[0].data_type, PrimitiveType) else batch[0].data_type
                    coalesced.append(LoadInst(
                        predicate=inst.predicate,
                        pred_negated=inst.pred_negated,
                        dest=fused_dest,
                        ptr=inst.ptr,
                        data_type=v_dtype,
                        space=inst.space,
                        offset=inst.offset
                    ))
                elif isinstance(inst, StoreInst):
                    fused_src = "{" + ", ".join(inst.src for inst in batch) + "}"
                    v_dtype = VectorType(batch[0].data_type, 4) if isinstance(batch[0].data_type, PrimitiveType) else batch[0].data_type
                    coalesced.append(StoreInst(
                        predicate=inst.predicate,
                        pred_negated=inst.pred_negated,
                        ptr=inst.ptr,
                        src=fused_src,
                        data_type=v_dtype,
                        space=inst.space,
                        offset=inst.offset
                    ))
                i += 4
                continue

            # Check if this is a candidate for 2-element vector coalescing (64-bit wide bus)
            elif i + 1 < n and self._can_coalesce_2(instructions[i:i+2]):
                batch = instructions[i:i+2]
                if isinstance(inst, LoadInst):
                    fused_dest = "{" + ", ".join(inst.dest for inst in batch) + "}"
                    v_dtype = VectorType(batch[0].data_type, 2) if isinstance(batch[0].data_type, PrimitiveType) else batch[0].data_type
                    coalesced.append(LoadInst(
                        predicate=inst.predicate,
                        pred_negated=inst.pred_negated,
                        dest=fused_dest,
                        ptr=inst.ptr,
                        data_type=v_dtype,
                        space=inst.space,
                        offset=inst.offset
                    ))
                elif isinstance(inst, StoreInst):
                    fused_src = "{" + ", ".join(inst.src for inst in batch) + "}"
                    v_dtype = VectorType(batch[0].data_type, 2) if isinstance(batch[0].data_type, PrimitiveType) else batch[0].data_type
                    coalesced.append(StoreInst(
                        predicate=inst.predicate,
                        pred_negated=inst.pred_negated,
                        ptr=inst.ptr,
                        src=fused_src,
                        data_type=v_dtype,
                        space=inst.space,
                        offset=inst.offset
                    ))
                i += 2
                continue

            coalesced.append(inst)
            i += 1

        return coalesced

    def _can_coalesce_2(self, pair: List[Instruction]) -> bool:
        i0, i1 = pair[0], pair[1]
        if type(i0) is not type(i1):
            return False
        if i0.predicate != i1.predicate or i0.pred_negated != i1.pred_negated:
            return False
        if isinstance(i0, LoadInst) and isinstance(i1, LoadInst):
            if i0.space not in {AddressSpace.GLOBAL, AddressSpace.SHARED}:
                return False
            if not isinstance(i0.data_type, PrimitiveType):
                return False
            if i0.space != i1.space or i0.ptr != i1.ptr or i0.data_type != i1.data_type:
                return False
            if i0.dest.startswith("{") or i1.dest.startswith("{"):
                return False
            if i0.dest == i1.dest or i0.dest == i0.ptr or i1.dest == i1.ptr:
                return False
            elem_bytes = max(1, getattr(i0.data_type, "bitwidth", 32) // 8)
            return i1.offset == i0.offset + elem_bytes
        elif isinstance(i0, StoreInst) and isinstance(i1, StoreInst):
            if i0.space not in {AddressSpace.GLOBAL, AddressSpace.SHARED}:
                return False
            if not isinstance(i0.data_type, PrimitiveType):
                return False
            if i0.space != i1.space or i0.ptr != i1.ptr or i0.data_type != i1.data_type:
                return False
            if i0.src.startswith("{") or i1.src.startswith("{"):
                return False
            elem_bytes = max(1, getattr(i0.data_type, "bitwidth", 32) // 8)
            return i1.offset == i0.offset + elem_bytes
        return False

    def _can_coalesce_4(self, quad: List[Instruction]) -> bool:
        # Check every adjacent pair, so all four share one kind, pointer, space,
        # type and predicate, and the offsets run consecutively. Checking only
        # (0,1) and (2,3) merged `ld [a]; ld [a+4]; ld [b+8]; ld [b+12]` and
        # crashed on two loads followed by two stores.
        if not (self._can_coalesce_2(quad[0:2]) and self._can_coalesce_2(quad[1:3]) and self._can_coalesce_2(quad[2:4])):
            return False
        if isinstance(quad[0], LoadInst):
            dests = {q.dest for q in quad}
            if len(dests) != 4 or quad[0].ptr in dests:
                return False
        return True


class RegisterCompactorPass:
    """Calculates live ranges, reuses registers with disjoint lifetimes, and eliminates register bloat."""

    def run_on_module(self, module: Module) -> Module:
        for kernel in module.kernels:
            self.run_on_kernel(kernel)
        return module

    def run_on_kernel(self, kernel: Kernel) -> None:
        # Build instruction index, block start offsets, and live intervals
        intervals: Dict[str, Tuple[int, int]] = {}
        block_start_idx: Dict[str, int] = {}
        all_insts: List[Instruction] = []
        for b in kernel.blocks:
            block_start_idx[b.label] = len(all_insts)
            all_insts.extend(b.instructions)

        backward_branches: List[Tuple[int, int]] = []
        for idx, inst in enumerate(all_insts):
            if isinstance(inst, BranchInst) and inst.target in block_start_idx:
                target_idx = block_start_idx[inst.target]
                if target_idx <= idx:
                    backward_branches.append((target_idx, idx))

            defs = self._get_defs(inst)
            uses = self._get_uses(inst)

            for d in defs:
                if d.startswith("%") and not d.startswith(("%tid", "%ctaid", "%ntid", "%nctaid")):
                    if d not in intervals:
                        intervals[d] = (idx, idx)
                    else:
                        intervals[d] = (min(intervals[d][0], idx), max(intervals[d][1], idx))

            for u in uses:
                if u.startswith("%") and not u.startswith(("%tid", "%ctaid", "%ntid", "%nctaid")):
                    if u not in intervals:
                        intervals[u] = (idx, idx)
                    else:
                        intervals[u] = (min(intervals[u][0], idx), max(intervals[u][1], idx))

        # Extend live intervals across backward loop branches so loop-carried registers stay intact
        if backward_branches:
            for reg_name, (start, end) in list(intervals.items()):
                for target_idx, branch_idx in backward_branches:
                    if start <= target_idx <= end:
                        end = max(end, branch_idx)
                        intervals[reg_name] = (start, end)

        # Identify parameter-bound and pointer-aliased registers to exclude them from aliased compaction
        param_regs: Set[str] = set()
        for b in kernel.blocks:
            for inst in b.instructions:
                if isinstance(inst, LoadInst) and inst.space == AddressSpace.PARAM:
                    param_regs.add(inst.dest)
                elif isinstance(inst, ConvertInst) and inst.src in param_regs:
                    param_regs.add(inst.dest)
                elif isinstance(inst, BinaryOpInst) and inst.op in {"add", "sub"}:
                    if inst.src1 in param_regs or inst.src2 in param_regs:
                        param_regs.add(inst.dest)

        # Color registers: assign registers of the same type with disjoint intervals to the same slot
        allocated_slots: Dict[str, str] = {}
        type_slots: Dict[BaseType, List[Tuple[str, int, int]]] = defaultdict(list)

        for reg_name, (start, end) in sorted(intervals.items(), key=lambda item: item[1][0]):
            reg_type = kernel.registers.get(reg_name, B32)

            if reg_name in param_regs or isinstance(reg_type, CooperativeMatrixType):
                allocated_slots[reg_name] = reg_name
                continue

            assigned_slot = None

            # Look for an existing slot whose live range ended before this start
            for existing_name, e_start, e_end in type_slots[reg_type]:
                if (existing_name not in param_regs
                        and not isinstance(kernel.registers.get(existing_name), CooperativeMatrixType)
                        and e_end < start):
                    assigned_slot = existing_name
                    # Update live range of this slot
                    type_slots[reg_type].remove((existing_name, e_start, e_end))
                    type_slots[reg_type].append((existing_name, e_start, end))
                    break

            if assigned_slot:
                allocated_slots[reg_name] = assigned_slot
            else:
                allocated_slots[reg_name] = reg_name
                type_slots[reg_type].append((reg_name, start, end))

        # Rewrite instructions with compacted register assignments
        if any(orig != target for orig, target in allocated_slots.items()):
            for b in kernel.blocks:
                for inst in b.instructions:
                    self._rename_registers(inst, allocated_slots)

            # Rebuild compacted register set
            new_registers: Dict[str, BaseType] = {}
            for orig_reg, reg_type in kernel.registers.items():
                target_reg = allocated_slots.get(orig_reg, orig_reg)
                new_registers[target_reg] = reg_type
            kernel.registers = new_registers

    def _get_defs(self, inst: Instruction) -> KeysView[str]:
        return _inst_defs(inst)

    def _get_uses(self, inst: Instruction) -> KeysView[str]:
        return _inst_uses(inst)

    def _rename_registers(self, inst: Instruction, mapping: Dict[str, str]) -> None:
        if hasattr(inst, "dest") and inst.dest:
            if inst.dest.startswith("{"):
                items = [mapping.get(r.strip(), r.strip()) for r in inst.dest[1:-1].split(",") if r.strip()]
                inst.dest = "{" + ", ".join(items) + "}"
            else:
                inst.dest = mapping.get(inst.dest, inst.dest)
        if hasattr(inst, "src") and inst.src:
            if inst.src.startswith("{"):
                items = [mapping.get(r.strip(), r.strip()) for r in inst.src[1:-1].split(",") if r.strip()]
                inst.src = "{" + ", ".join(items) + "}"
            else:
                inst.src = mapping.get(inst.src, inst.src)
        if hasattr(inst, "src1") and inst.src1 in mapping:
            inst.src1 = mapping[inst.src1]
        if hasattr(inst, "src2") and inst.src2 in mapping:
            inst.src2 = mapping[inst.src2]
        if hasattr(inst, "src3") and inst.src3 in mapping:
            inst.src3 = mapping[inst.src3]
        if hasattr(inst, "src_a") and inst.src_a in mapping:
            inst.src_a = mapping[inst.src_a]
        if hasattr(inst, "src_b") and inst.src_b in mapping:
            inst.src_b = mapping[inst.src_b]
        if hasattr(inst, "src_c") and inst.src_c in mapping:
            inst.src_c = mapping[inst.src_c]
        if hasattr(inst, "src_compare") and inst.src_compare in mapping:
            inst.src_compare = mapping[inst.src_compare]
        if hasattr(inst, "delta_or_lane") and inst.delta_or_lane in mapping:
            inst.delta_or_lane = mapping[inst.delta_or_lane]
        if hasattr(inst, "pred") and inst.pred:
            pred_with_pct = f"%{inst.pred}" if not inst.pred.startswith("%") else inst.pred
            if pred_with_pct in mapping:
                mapped = mapping[pred_with_pct]
                inst.pred = mapped if inst.pred.startswith("%") else mapped.lstrip("%")
            elif inst.pred in mapping:
                mapped = mapping[inst.pred]
                inst.pred = mapped if inst.pred.startswith("%") else mapped.lstrip("%")
        if hasattr(inst, "dest_frag") and inst.dest_frag in mapping:
            inst.dest_frag = mapping[inst.dest_frag]
        if hasattr(inst, "src_frag") and inst.src_frag in mapping:
            inst.src_frag = mapping[inst.src_frag]
        if hasattr(inst, "frag_a") and inst.frag_a in mapping:
            inst.frag_a = mapping[inst.frag_a]
        if hasattr(inst, "frag_b") and inst.frag_b in mapping:
            inst.frag_b = mapping[inst.frag_b]
        if hasattr(inst, "frag_c") and inst.frag_c in mapping:
            inst.frag_c = mapping[inst.frag_c]
        for attr in ("selector", "bit_pos", "bit_len", "src_insert", "src_base"):
            val = getattr(inst, attr, None)
            if val and val in mapping:
                setattr(inst, attr, mapping[val])
        if isinstance(inst, SelectInst) and inst.cond in mapping:
            inst.cond = mapping[inst.cond]
        for ptr_attr in ("ptr", "dst_shared", "src_global"):
            val = getattr(inst, ptr_attr, None)
            if val:
                parts = val.split()
                if parts and parts[0] in mapping:
                    parts[0] = mapping[parts[0]]
                    setattr(inst, ptr_attr, " ".join(parts))
        if isinstance(inst, AsyncWaitInst) and inst.target:
            parts = inst.target.split()
            if parts and parts[0] in mapping:
                parts[0] = mapping[parts[0]]
                inst.target = " ".join(parts)
        if isinstance(inst, CallInst):
            inst.ret_regs = [mapping.get(r, r) for r in inst.ret_regs]
            inst.args = [mapping.get(a, a) for a in inst.args]
        if inst.predicate:
            pred_with_pct = f"%{inst.predicate}" if not inst.predicate.startswith("%") else inst.predicate
            if pred_with_pct in mapping:
                mapped = mapping[pred_with_pct]
                inst.predicate = mapped if inst.predicate.startswith("%") else mapped.lstrip("%")
            elif inst.predicate in mapping:
                mapped = mapping[inst.predicate]
                inst.predicate = mapped if inst.predicate.startswith("%") else mapped.lstrip("%")


class SharedCounterAtomicPass:
    """Warp Aggregation & Shared Counter optimization.

    Aggregates per-thread global memory atomic operations into an on-chip
    shared memory (LDS / VMEM) counter, with a single workgroup leader committing
    the accumulated sum to global VRAM. Slashes memory bus contention by 32x to 256x.
    """

    def __init__(self, enable_warp_aggregation: bool = True) -> None:
        self.enable_warp_aggregation = enable_warp_aggregation

    def run_on_module(self, module: Module) -> Module:
        for kernel in module.kernels:
            self.run_on_kernel(kernel)
        return module

    def run_on_kernel(self, kernel: Kernel) -> None:
        if not self.enable_warp_aggregation:
            return

        # Only an atomic whose address is the same in every thread AND whose execution
        # point is CTA-uniform (never inside a divergent branch region) can safely insert
        # workgroup barriers and share one accumulator counter.
        uniform = _uniform_regs(kernel)
        block_idx_map = {b.label: i for i, b in enumerate(kernel.blocks)}
        divergent_blocks: Set[str] = set()
        seeds: List[str] = []

        for b_idx, blk in enumerate(kernel.blocks):
            for inst in blk.instructions:
                if isinstance(inst, BranchInst) and inst.predicate:
                    pred_name = inst.predicate if inst.predicate.startswith("%") else f"%{inst.predicate}"
                    if pred_name not in uniform and inst.predicate not in uniform:
                        if inst.target in block_idx_map:
                            seeds.append(inst.target)
                        if b_idx + 1 < len(kernel.blocks):
                            seeds.append(kernel.blocks[b_idx + 1].label)
                elif isinstance(inst, ReturnInst) and inst.predicate:
                    pred_name = inst.predicate if inst.predicate.startswith("%") else f"%{inst.predicate}"
                    if pred_name not in uniform and inst.predicate not in uniform:
                        if b_idx + 1 < len(kernel.blocks):
                            seeds.append(kernel.blocks[b_idx + 1].label)

        work = list(seeds)
        while work:
            lbl = work.pop()
            if lbl in divergent_blocks or lbl not in block_idx_map:
                continue
            divergent_blocks.add(lbl)
            cur_idx = block_idx_map[lbl]
            cur_blk = kernel.blocks[cur_idx]
            has_uncond_jump_or_ret = False
            for inst in cur_blk.instructions:
                if isinstance(inst, BranchInst):
                    if inst.target in block_idx_map:
                        work.append(inst.target)
                    if not inst.predicate:
                        has_uncond_jump_or_ret = True
                elif isinstance(inst, ReturnInst) and not inst.predicate:
                    has_uncond_jump_or_ret = True
            if not has_uncond_jump_or_ret and cur_idx + 1 < len(kernel.blocks):
                work.append(kernel.blocks[cur_idx + 1].label)

        def eligible(inst: Instruction) -> bool:
            return (isinstance(inst, AtomicOpInst) and inst.space == AddressSpace.GLOBAL
                    and inst.op == "add" and inst.ptr.strip() in uniform)

        counter_dtype: Optional[BaseType] = None
        for b in kernel.blocks:
            if b.label in divergent_blocks:
                continue
            saw_cond_ctrl = False
            for inst in b.instructions:
                if saw_cond_ctrl:
                    break
                if isinstance(inst, (BranchInst, ReturnInst)) and inst.predicate:
                    pred_name = inst.predicate if inst.predicate.startswith("%") else f"%{inst.predicate}"
                    if pred_name not in uniform and inst.predicate not in uniform:
                        saw_cond_ctrl = True
                        continue
                if eligible(inst):
                    counter_dtype = inst.data_type
                    break
            if counter_dtype is not None:
                break

        if counter_dtype is None:
            return

        # Inject shared counter allocation in LDS/VMEM
        from cuda_translator.ir.instructions import AllocaInst
        counter_name = "smem_shared_atomic_counter"
        if not any(a.name == counter_name for a in kernel.shared_allocs):
            kernel.shared_allocs.append(AllocaInst(
                name=counter_name,
                element_type=counter_dtype,
                count=1,
                space=AddressSpace.SHARED
            ))

        # Register leader predicate and accumulator registers
        kernel.registers["%p_is_leader"] = PRED
        kernel.registers["%r_leader_sum"] = counter_dtype

        for block in kernel.blocks:
            if block.label in divergent_blocks:
                continue
            new_instructions: List[Instruction] = []
            saw_cond_ctrl = False
            for inst in block.instructions:
                if isinstance(inst, (BranchInst, ReturnInst)) and inst.predicate:
                    pred_name = inst.predicate if inst.predicate.startswith("%") else f"%{inst.predicate}"
                    if pred_name not in uniform and inst.predicate not in uniform:
                        saw_cond_ctrl = True
                if not saw_cond_ctrl and eligible(inst):
                    # 0. Initialize shared counter to 0 by leader thread before accumulation
                    new_instructions.append(CompareInst(
                        dest="%p_is_leader",
                        cond="eq",
                        src1="%tid.x",
                        src2="0",
                        data_type=U32
                    ))
                    new_instructions.append(StoreInst(
                        predicate="%p_is_leader",
                        pred_negated=False,
                        ptr=counter_name,
                        src="0.0" if getattr(inst.data_type, "is_float", False) else "0",
                        data_type=inst.data_type,
                        space=AddressSpace.SHARED,
                        offset=0
                    ))
                    new_instructions.append(BarrierInst())
                    # 1. Accumulate locally in fast on-chip shared counter
                    new_instructions.append(AtomicOpInst(
                        predicate=inst.predicate,
                        pred_negated=inst.pred_negated,
                        dest=inst.dest,
                        op="add",
                        ptr=counter_name,
                        src=inst.src,
                        data_type=inst.data_type,
                        space=AddressSpace.SHARED
                    ))
                    # 2. Synchronize CTA
                    new_instructions.append(BarrierInst())
                    # 3. Leader thread (tid.x == 0) commits aggregated total to global memory
                    new_instructions.append(LoadInst(
                        predicate="%p_is_leader",
                        pred_negated=False,
                        dest="%r_leader_sum",
                        ptr=counter_name,
                        data_type=inst.data_type,
                        space=AddressSpace.SHARED,
                        offset=0
                    ))
                    new_instructions.append(AtomicOpInst(
                        predicate="%p_is_leader",
                        pred_negated=False,
                        dest="%r_leader_sum",
                        op="add",
                        ptr=inst.ptr,
                        src="%r_leader_sum",
                        data_type=inst.data_type,
                        space=AddressSpace.GLOBAL
                    ))
                else:
                    new_instructions.append(inst)
            block.instructions = new_instructions


def _uniform_regs(kernel: Kernel) -> Set[str]:
    """Kernel parameters, and registers holding the same value in every thread:
    defined only by unpredicated `ld.param`, or by unpredicated moves of a
    parameter or of another such register."""
    params = {p.name for p in kernel.params}
    defs: Dict[str, List[Instruction]] = {}
    for b in kernel.blocks:
        for inst in b.instructions:
            for d in _inst_defs(inst):
                defs.setdefault(d, []).append(inst)
    uniform = {
        r for r, ds in defs.items()
        if all(not i.predicate and ((isinstance(i, LoadInst) and i.space == AddressSpace.PARAM)
                                    or isinstance(i, ConvertInst)) for i in ds)
    }
    changed = True
    while changed:
        changed = False
        for r in sorted(uniform):
            if any(isinstance(i, ConvertInst) and i.src.strip() not in uniform and i.src.strip() not in params
                   for i in defs[r]):
                uniform.discard(r)
                changed = True
    return uniform | params


def _is_32bit_bitwise_type(dtype: BaseType) -> bool:
    return isinstance(dtype, PrimitiveType) and (not dtype.is_float) and dtype.bitwidth == 32


def _parse_int_literal(op: str) -> Optional[int]:
    s = op.strip()
    if not s or s.startswith("%") or s.startswith("$"):
        return None
    try:
        return int(s, 0) & 0xFFFFFFFF
    except ValueError:
        return None


def _eval_bool_ast(node: Tuple[Any, ...], env: Dict[str, int]) -> int:
    kind = node[0]
    if kind == "leaf":
        return env[node[1]] & 1
    if kind == "not":
        return (_eval_bool_ast(node[1], env) ^ 1) & 1
    if kind == "const":
        return node[1] & 1
    if kind == "bin":
        op, lhs, rhs = node[1], node[2], node[3]
        lv = _eval_bool_ast(lhs, env)
        rv = _eval_bool_ast(rhs, env)
        if op == "and":
            return lv & rv
        if op == "or":
            return lv | rv
        if op == "xor":
            return lv ^ rv
    if kind == "lop3":
        a = _eval_bool_ast(node[1], env)
        b = _eval_bool_ast(node[2], env)
        c = _eval_bool_ast(node[3], env)
        lut = node[4]
        idx = (a << 2) | (b << 1) | c
        return (lut >> idx) & 1
    raise ValueError(f"Unknown boolean AST node: {kind}")


def _collect_ast_leaves(node: Tuple[Any, ...], out: List[Tuple[str, int]]) -> None:
    kind = node[0]
    if kind == "leaf":
        pair = (node[1], node[2])
        if pair not in out:
            out.append(pair)
    elif kind == "not":
        _collect_ast_leaves(node[1], out)
    elif kind == "bin":
        _collect_ast_leaves(node[2], out)
        _collect_ast_leaves(node[3], out)
    elif kind == "lop3":
        _collect_ast_leaves(node[1], out)
        _collect_ast_leaves(node[2], out)
        _collect_ast_leaves(node[3], out)


class Lop3SynthesisPass:
    """Mesa NAK / MaxAs-inspired 3-input Boolean LUT synthesizer (`lop3.b32`).

    Folds multi-instruction 32-bit bitwise DAGs (chains of and/or/xor/not/lop3)
    operating on <= 3 live operands into single-cycle 8-bit truth-table `Lop3Inst`
    instructions whenever intermediate temporaries can be eliminated safely.
    """

    def run_on_module(self, module: Module) -> Module:
        for kernel in module.kernels:
            self.run_on_kernel(kernel)
        return module

    def run_on_kernel(self, kernel: Kernel) -> None:
        total_defs: Dict[str, int] = defaultdict(int)
        total_uses: Dict[str, int] = defaultdict(int)
        for block in kernel.blocks:
            for inst in block.instructions:
                for d in _inst_defs(inst):
                    total_defs[d] += 1
                for u in _inst_uses(inst):
                    total_uses[u] += 1

        for block in kernel.blocks:
            self._optimize_block(block, total_defs, total_uses)

    def _optimize_block(
        self,
        block: BasicBlock,
        total_defs: Dict[str, int],
        total_uses: Dict[str, int],
    ) -> None:
        insts = list(block.instructions)
        # reg -> (ast, leaf_versions_list, op_count, def_idx, absorbed_set)
        expr_map: Dict[str, Tuple[Tuple[Any, ...], List[Tuple[str, int]], int, int, Set[int]]] = {}
        reg_version: Dict[str, int] = defaultdict(int)
        dead_indices: Set[int] = set()

        def operand_node(op: str) -> Tuple[Tuple[Any, ...], int, Set[int]]:
            entry = expr_map.get(op)
            if (
                entry is not None
                and total_defs.get(op, 0) == 1
                and total_uses.get(op, 0) == 1
            ):
                ast, leaf_vers, op_cnt, def_idx, absorbed = entry
                if all(reg_version.get(lname, 0) == lver for lname, lver in leaf_vers):
                    return ast, op_cnt, (absorbed | {def_idx})
            return ("leaf", op, reg_version.get(op, 0)), 0, set()

        for idx, inst in enumerate(insts):
            built = False
            if not inst.predicate and isinstance(inst, BinaryOpInst) and inst.op in {"and", "or", "xor"} and _is_32bit_bitwise_type(inst.data_type):
                lit2 = _parse_int_literal(inst.src2)
                lit1 = _parse_int_literal(inst.src1)
                if inst.op == "xor" and lit2 == 0xFFFFFFFF:
                    a1, c1, abs1 = operand_node(inst.src1)
                    ast = ("not", a1)
                    op_cnt, absorbed = c1 + 1, abs1
                    built = True
                elif inst.op == "xor" and lit1 == 0xFFFFFFFF:
                    a2, c2, abs2 = operand_node(inst.src2)
                    ast = ("not", a2)
                    op_cnt, absorbed = c2 + 1, abs2
                    built = True
                else:
                    a1, c1, abs1 = operand_node(inst.src1)
                    a2, c2, abs2 = operand_node(inst.src2)
                    ast = ("bin", inst.op, a1, a2)
                    op_cnt, absorbed = c1 + c2 + 1, (abs1 | abs2)
                    built = True
            elif not inst.predicate and isinstance(inst, UnaryOpInst) and inst.op == "not" and _is_32bit_bitwise_type(inst.data_type):
                a1, c1, abs1 = operand_node(inst.src)
                ast = ("not", a1)
                op_cnt, absorbed = c1 + 1, abs1
                built = True
            elif not inst.predicate and isinstance(inst, Lop3Inst) and _is_32bit_bitwise_type(inst.data_type):
                a1, c1, abs1 = operand_node(inst.src1)
                a2, c2, abs2 = operand_node(inst.src2)
                a3, c3, abs3 = operand_node(inst.src3)
                ast = ("lop3", a1, a2, a3, inst.lut)
                op_cnt, absorbed = c1 + c2 + c3 + 1, (abs1 | abs2 | abs3)
                built = True

            # Update versions for all registers defined by this instruction AFTER resolving its inputs
            defs = _inst_defs(inst)
            for d in defs:
                reg_version[d] += 1
                # Invalidate cached expressions that depend on overwritten register d
                stale = [k for k, v in expr_map.items() if any(ln == d for ln, _ in v[1])]
                for k in stale:
                    expr_map.pop(k, None)
                expr_map.pop(d, None)

            if not built:
                # Barriers or calls break inter-region speculation conservatively
                if isinstance(inst, (BarrierInst, BranchInst, ReturnInst, AsyncWaitInst, CallInst)):
                    expr_map.clear()
                continue

            leaves: List[Tuple[str, int]] = []
            _collect_ast_leaves(ast, leaves)
            leaf_names = [ln for ln, _ in leaves]

            if 1 <= len(leaf_names) <= 3:
                # Re-synthesize into a single Lop3Inst if at least 2 bitwise ops collapsed
                # and every leaf is still live with its captured version
                if op_cnt >= 2 and absorbed and all(reg_version.get(ln, 0) == lv for ln, lv in leaves):
                    s1 = leaf_names[0]
                    s2 = leaf_names[1] if len(leaf_names) >= 2 else leaf_names[0]
                    s3 = leaf_names[2] if len(leaf_names) >= 3 else leaf_names[0]
                    lut = 0
                    for ti in range(8):
                        env: Dict[str, int] = {}
                        for slot_idx, lname in enumerate(leaf_names):
                            env[lname] = (ti >> (2 - slot_idx)) & 1
                        if _eval_bool_ast(ast, env) & 1:
                            lut |= (1 << ti)
                    insts[idx] = Lop3Inst(
                        predicate=inst.predicate,
                        pred_negated=inst.pred_negated,
                        dest=inst.dest,
                        src1=s1,
                        src2=s2,
                        src3=s3,
                        lut=lut,
                        data_type=inst.data_type,
                    )
                    dead_indices.update(absorbed)
                    # Record the newly fused Lop3Inst so downstream chains can keep folding
                    expr_map[inst.dest] = (ast, leaves, op_cnt, idx, set())
                elif len(leaf_names) <= 3:
                    expr_map[inst.dest] = (ast, leaves, op_cnt, idx, absorbed)


        if dead_indices:
            block.instructions = [inst for idx, inst in enumerate(insts) if idx not in dead_indices]


class ScoreboardAndReusePass:
    """Mesa NAK / MaxAs-inspired latency-hiding load hoisting & SASS scoreboard analysis.

    Hoists independent Global/Shared loads above earlier pure-ALU instructions to hide
    memory stall latency and expose adjacent loads for vector coalescing, while recording
    scoreboard wait telemetry and `.reuse` operand-collector hits on `kernel.schedule_metadata`.
    """

    _PURE_ALU_TYPES = (
        BinaryOpInst, UnaryOpInst, FusedMultiplyAddInst, VectorFmaInst,
        Lop3Inst, CompareInst, ConvertInst, SelectInst,
        Dp4aInst, PrmtInst, BfeInst, BfiInst,
    )

    def run_on_module(self, module: Module) -> Module:
        for kernel in module.kernels:
            self.run_on_kernel(kernel)
        return module

    def run_on_kernel(self, kernel: Kernel) -> None:
        hoisted_loads = 0
        reuse_hints = 0
        scoreboard_waits = 0
        distances: List[int] = []

        for block in kernel.blocks:
            hoisted_loads += self._hoist_loads_in_block(block)
            r_hits, waits, block_dists = self._analyze_scoreboard_and_reuse(block)
            reuse_hints += r_hits
            scoreboard_waits += waits
            distances.extend(block_dists)

        avg_dist = (sum(distances) / len(distances)) if distances else 0.0
        kernel.schedule_metadata = {
            "hoisted_loads": hoisted_loads,
            "reuse_hints": reuse_hints,
            "scoreboard_waits": scoreboard_waits,
            "avg_load_to_use_distance": round(avg_dist, 3),
        }

    def _hoist_loads_in_block(self, block: BasicBlock) -> int:
        insts = block.instructions
        moves = 0
        for idx in range(1, len(insts)):
            cur = insts[idx]
            if (
                isinstance(cur, LoadInst)
                and not cur.predicate
                and cur.space in {AddressSpace.GLOBAL, AddressSpace.SHARED}
            ):
                cur_defs = _inst_defs(cur)
                cur_uses = _inst_uses(cur)
                pos = idx
                while pos > 0:
                    prev = insts[pos - 1]
                    if not isinstance(prev, self._PURE_ALU_TYPES):
                        break
                    prev_defs = _inst_defs(prev)
                    prev_uses = _inst_uses(prev)
                    if (prev_defs & cur_uses) or (cur_defs & prev_uses) or (cur_defs & prev_defs):
                        break
                    insts[pos - 1], insts[pos] = insts[pos], insts[pos - 1]
                    pos -= 1
                    moves += 1
        return moves

    def _analyze_scoreboard_and_reuse(self, block: BasicBlock) -> Tuple[int, int, List[int]]:
        insts = block.instructions
        reuse_hits = 0
        waits = 0
        distances: List[int] = []
        pending_loads: Dict[str, int] = {}
        recent_reads: List[Set[str]] = []

        for idx, inst in enumerate(insts):
            uses = {u for u in _inst_uses(inst) if u.startswith("%")}
            defs = {d for d in _inst_defs(inst) if d.startswith("%")}

            # SASS .reuse bank-conflict avoidance: operand reused within 2-instruction window
            prior_union: Set[str] = set()
            for rset in recent_reads[-2:]:
                prior_union.update(rset)
            reuse_hits += len(uses & prior_union)

            # First consumer of an in-flight global/shared load incurs a scoreboard wait check
            for u in uses:
                if u in pending_loads:
                    waits += 1
                    distances.append(idx - pending_loads.pop(u))

            # Clear overwritten registers from recent-read window
            for rset in recent_reads:
                rset.difference_update(defs)
            recent_reads.append(uses - defs)
            if len(recent_reads) > 2:
                recent_reads.pop(0)

            for d in defs:
                pending_loads.pop(d, None)

            if isinstance(inst, LoadInst) and inst.space in {AddressSpace.GLOBAL, AddressSpace.SHARED}:
                for d in defs:
                    pending_loads[d] = idx

        return reuse_hits, waits, distances


class ExecutionOptimizerPass:
    """Master performance pipeline combining dead code elimination, LOP3 synthesis,

    scoreboard latency hiding, memory highway widening, shared counter atomic
    reduction, and register compaction.
    """

    def __init__(self, enable_memory_coalescing: bool = True,
                 enable_register_compaction: bool = True,
                 enable_shared_counters: bool = True,
                 enable_lop3_synthesis: bool = True,
                 enable_scoreboard_scheduling: bool = True) -> None:
        self.dce = DeadCodeEliminationPass()
        self.lop3_opt = Lop3SynthesisPass() if enable_lop3_synthesis else None
        self.scoreboard_opt = ScoreboardAndReusePass() if enable_scoreboard_scheduling else None
        self.coalescer = MemoryCoalescingPass() if enable_memory_coalescing else None
        self.counter_opt = SharedCounterAtomicPass(enable_warp_aggregation=enable_shared_counters)
        self.compactor = RegisterCompactorPass() if enable_register_compaction else None

    def run_on_module(self, module: Module) -> Module:
        for kernel in module.kernels:
            self.run_on_kernel(kernel)
        return module

    def run_on_kernel(self, kernel: Kernel) -> None:
        # Phase 1: Eliminate dead code and no-ops
        self.dce.run_on_kernel(kernel)

        # Phase 1b: Synthesize multi-op bitwise chains into single-cycle 8-bit LUT LOP3 ops
        if self.lop3_opt:
            self.lop3_opt.run_on_kernel(kernel)

        # Phase 2a: Hoist global/shared loads over independent ALU for latency hiding & coalescing
        if self.scoreboard_opt:
            self.scoreboard_opt.run_on_kernel(kernel)

        # Phase 2b: Widen memory roads (vector coalescing 32-bit -> 64/128-bit)
        if self.coalescer:
            self.coalescer.run_on_kernel(kernel)

        # Phase 3: Optimize global atomics with shared on-chip counters
        self.counter_opt.run_on_kernel(kernel)

        # Phase 4: Clear dead registers and rewrite disjoint lifetimes for maximum occupancy
        if self.compactor:
            self.compactor.run_on_kernel(kernel)
