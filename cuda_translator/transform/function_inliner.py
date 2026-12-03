"""Device Subroutine Inlining Pass (Module-level PTX .func flattening).

Inlines calls (`CallInst`) targeting `.func` subroutines defined in the same
`Module` into caller `Kernel` basic blocks before optimization and backend
code generation, supporting both `.reg` and `.param` calling conventions,
single-block linear splicing, multi-block control-flow cloning, and recursion
guarding.
"""

from __future__ import annotations
import copy
from typing import Dict, List, Optional, Set, Tuple
from cuda_translator.ir.module import Module, Kernel, DeviceFunction, BasicBlock
from cuda_translator.ir.types import AddressSpace, BaseType, B32
from cuda_translator.ir.instructions import (
    Instruction, AllocaInst, LoadInst, StoreInst, ConvertInst, BranchInst,
    ReturnInst, CallInst, SelectInst, AsyncCopyInst, AsyncWaitInst
)


class FunctionInlinerPass:
    """Inlines device `.func` calls into kernel bodies with cycle detection."""

    def __init__(self, max_inline_depth: int = 16, max_inline_sites: int = 4096) -> None:
        # max_inline_depth bounds call nesting (f calls g calls h ...);
        # max_inline_sites bounds the total number of inlined calls per kernel.
        self.max_inline_depth = max_inline_depth
        self.max_inline_sites = max_inline_sites
        self._inline_counter = 0

    def run_on_module(self, module: Module) -> Module:
        """Inline all resolvable `.func` calls across every kernel in `module`."""
        if not module.functions:
            return module

        for kernel in module.kernels:
            self._inline_kernel(kernel, module.functions)
        return module

    def _inline_kernel(self, kernel: Kernel, functions: Dict[str, DeviceFunction]) -> None:
        sites = 0
        while True:
            site = _first_call_site(kernel, functions)
            if site is None:
                return
            b_idx, i_idx, inst = site
            # The call chain holds the functions this call is nested in, so its
            # size is the nesting depth (recursion is rejected, so no repeats).
            active_stack = getattr(inst, "_call_chain", set())
            if inst.callee in active_stack:
                raise ValueError(f"Recursive device function call cycle detected for '{inst.callee}'")
            if len(active_stack) >= self.max_inline_depth:
                raise ValueError(f"Device function inlining exceeded max depth ({self.max_inline_depth}) at '{inst.callee}'")
            if sites >= self.max_inline_sites:
                raise ValueError(f"Device function inlining exceeded {self.max_inline_sites} call sites at '{inst.callee}'")
            new_stack = set(active_stack) | {inst.callee}
            self._inline_call_site(kernel, b_idx, i_idx, inst, functions[inst.callee], new_stack)
            sites += 1

    def _next_prefix(self) -> int:
        self._inline_counter += 1
        return self._inline_counter

    def _inline_call_site(
        self,
        kernel: Kernel,
        block_idx: int,
        inst_idx: int,
        call: CallInst,
        callee: DeviceFunction,
        call_chain: Set[str],
    ) -> None:
        cid = self._next_prefix()
        reg_prefix = f"%__inl{cid}_"
        lbl_prefix = f"$L__inl{cid}_"
        sym_prefix = f"__inl{cid}_"

        # 1. Build register and symbol remapping tables
        reg_map: Dict[str, str] = {}
        for rname, rtype in callee.registers.items():
            clean = rname.lstrip("%$")
            mapped = f"{reg_prefix}{clean}"
            reg_map[rname] = mapped
            kernel.registers[mapped] = rtype

        alloc_map: Dict[str, str] = {}
        for alloc in callee.shared_allocs:
            new_name = f"{sym_prefix}{alloc.name}"
            alloc_map[alloc.name] = new_name
            kernel.shared_allocs.append(AllocaInst(
                name=new_name, element_type=alloc.element_type,
                count=alloc.count, space=AddressSpace.SHARED,
            ))
        for alloc in callee.local_allocs:
            new_name = f"{sym_prefix}{alloc.name}"
            alloc_map[alloc.name] = new_name
            kernel.local_allocs.append(AllocaInst(
                name=new_name, element_type=alloc.element_type,
                count=alloc.count, space=AddressSpace.LOCAL,
            ))

        # 2. Prepare parameter input setup & return value collection bindings
        entry_setup: List[Instruction] = []
        param_arg_map: Dict[str, str] = {}
        for param, arg_val in zip(callee.params, call.args):
            if param.name.startswith(("%", "$")):
                dest_reg = reg_map.get(param.name, f"{reg_prefix}{param.name.lstrip('%$')}")
                kernel.registers.setdefault(dest_reg, param.data_type)
                reg_map[param.name] = dest_reg
                entry_setup.append(ConvertInst(
                    dest=dest_reg, src=arg_val,
                    from_type=param.data_type, to_type=param.data_type,
                ))
            else:
                param_arg_map[param.name] = arg_val

        ret_param_map: Dict[str, Tuple[str, BaseType]] = {}
        reg_ret_bindings: List[Tuple[str, str, BaseType]] = []
        for rparam, rdest in zip(callee.ret_params, call.ret_regs):
            if rparam.name.startswith(("%", "$")):
                src_reg = reg_map.get(rparam.name, f"{reg_prefix}{rparam.name.lstrip('%$')}")
                kernel.registers.setdefault(src_reg, rparam.data_type)
                reg_map[rparam.name] = src_reg
                reg_ret_bindings.append((rdest, src_reg, rparam.data_type))
            else:
                ret_param_map[rparam.name] = (rdest, rparam.data_type)

        # Ensure any unmapped %/$ registers referenced inside callee also get unique names
        for b in callee.blocks:
            for orig_inst in b.instructions:
                for tok in _collect_regs(orig_inst):
                    if tok not in reg_map and not tok.startswith(("%tid", "%ctaid", "%ntid", "%nctaid", "%laneid")):
                        mapped = f"{reg_prefix}{tok.lstrip('%$')}"
                        reg_map[tok] = mapped
                        kernel.registers.setdefault(mapped, B32)

        def emit_ret_epilogue(pred: Optional[str], pred_neg: bool) -> List[Instruction]:
            epilogue: List[Instruction] = []
            for rdest, src_reg, rtype in reg_ret_bindings:
                epilogue.append(ConvertInst(
                    predicate=pred, pred_negated=pred_neg,
                    dest=rdest, src=src_reg, from_type=rtype, to_type=rtype,
                ))
            return epilogue

        # Check whether simple linear splicing applies (single block, unpredicated call,
        # at most one terminal ReturnInst at the very end)
        is_single_block = len(callee.blocks) == 1 and not call.is_predicated()
        single_insts = callee.blocks[0].instructions if callee.blocks else []
        ret_positions = [k for k, ins in enumerate(single_insts) if isinstance(ins, ReturnInst)]
        is_linear = (
            is_single_block
            and not any(isinstance(ins, BranchInst) for ins in single_insts)
            and (not ret_positions or (len(ret_positions) == 1 and ret_positions[0] == len(single_insts) - 1 and not single_insts[-1].is_predicated()))
        )

        caller_block = kernel.blocks[block_idx]

        def clone_and_lower(orig_inst: Instruction) -> List[Instruction]:
            c_inst = copy.deepcopy(orig_inst)
            if isinstance(c_inst, LoadInst) and c_inst.space == AddressSpace.PARAM:
                base_p = c_inst.ptr.split("+")[0].split("-")[0].strip()
                if base_p in param_arg_map:
                    c_inst_dest = reg_map.get(c_inst.dest, c_inst.dest)
                    pred_m = reg_map.get(c_inst.predicate, c_inst.predicate) if c_inst.predicate else None
                    return [ConvertInst(
                        predicate=pred_m, pred_negated=c_inst.pred_negated,
                        dest=c_inst_dest, src=param_arg_map[base_p],
                        from_type=c_inst.data_type, to_type=c_inst.data_type,
                    )]
            if isinstance(c_inst, StoreInst) and c_inst.space == AddressSpace.PARAM:
                base_p = c_inst.ptr.split("+")[0].split("-")[0].strip()
                if base_p in ret_param_map:
                    rdest, rtype = ret_param_map[base_p]
                    src_m = reg_map.get(c_inst.src, c_inst.src)
                    pred_m = reg_map.get(c_inst.predicate, c_inst.predicate) if c_inst.predicate else None
                    return [ConvertInst(
                        predicate=pred_m, pred_negated=c_inst.pred_negated,
                        dest=rdest, src=src_m,
                        from_type=rtype, to_type=rtype,
                    )]
            _remap_inst(c_inst, reg_map, alloc_map, label_map=None)
            if isinstance(c_inst, CallInst):
                setattr(c_inst, "_call_chain", set(call_chain))
            return [c_inst]

        if is_linear:
            inlined: List[Instruction] = list(entry_setup)
            for orig_inst in single_insts:
                if isinstance(orig_inst, ReturnInst):
                    inlined.extend(emit_ret_epilogue(None, False))
                    continue
                inlined.extend(clone_and_lower(orig_inst))
            if not ret_positions:
                inlined.extend(emit_ret_epilogue(None, False))
            caller_block.instructions = (
                caller_block.instructions[:inst_idx]
                + inlined
                + caller_block.instructions[inst_idx + 1:]
            )
            return

        # General multi-block / predicated-call control-flow lowering
        cont_label = f"{lbl_prefix}cont"
        label_map: Dict[str, str] = {b.label: f"{lbl_prefix}{b.label}" for b in callee.blocks}
        inl_entry_label = label_map[callee.blocks[0].label] if callee.blocks else cont_label

        pre_insts = caller_block.instructions[:inst_idx]
        post_insts = caller_block.instructions[inst_idx + 1:]
        caller_block.instructions = list(pre_insts)
        if call.is_predicated():
            # Skip the inlined body when the call's guard is false. Backends and
            # the simulator guard on `predicate`, so it must be set here.
            caller_block.add_instruction(BranchInst(
                predicate=call.predicate,
                target=cont_label,
                condition=call.predicate,
                pred_negated=not call.pred_negated,
            ))
        caller_block.add_instruction(BranchInst(target=inl_entry_label, condition=None))

        inlined_blocks: List[BasicBlock] = []
        for b_pos, cb in enumerate(callee.blocks):
            nb = BasicBlock(label=label_map[cb.label])
            if b_pos == 0:
                nb.instructions.extend(entry_setup)
            for orig_inst in cb.instructions:
                if isinstance(orig_inst, ReturnInst):
                    ret_pred = reg_map.get(orig_inst.predicate, orig_inst.predicate) if orig_inst.predicate else None
                    nb.instructions.extend(emit_ret_epilogue(ret_pred, orig_inst.pred_negated))
                    nb.add_instruction(BranchInst(
                        predicate=ret_pred, pred_negated=orig_inst.pred_negated,
                        target=cont_label, condition=ret_pred,
                    ))
                    continue
                lowered = clone_and_lower(orig_inst)
                for linst in lowered:
                    if isinstance(linst, BranchInst) and linst.target in label_map:
                        linst.target = label_map[linst.target]
                nb.instructions.extend(lowered)
            # Fallthrough out of last callee block joins cont_label
            if b_pos == len(callee.blocks) - 1 and (not nb.instructions or not isinstance(nb.instructions[-1], BranchInst)):
                nb.instructions.extend(emit_ret_epilogue(None, False))
                nb.add_instruction(BranchInst(target=cont_label, condition=None))
            inlined_blocks.append(nb)

        cont_block = BasicBlock(label=cont_label, instructions=list(post_insts))
        kernel.blocks = (
            kernel.blocks[:block_idx + 1]
            + inlined_blocks
            + [cont_block]
            + kernel.blocks[block_idx + 1:]
        )


def _first_call_site(
    kernel: Kernel, functions: Dict[str, DeviceFunction]
) -> Optional[Tuple[int, int, CallInst]]:
    for b_idx, block in enumerate(kernel.blocks):
        for i_idx, inst in enumerate(block.instructions):
            if isinstance(inst, CallInst) and inst.callee in functions:
                return b_idx, i_idx, inst
    return None


def _pointer_attrs(inst: Instruction) -> Tuple[str, ...]:
    # A branch target is a block label, renamed through the label map, not a register.
    if isinstance(inst, BranchInst):
        return ("ptr", "dst_shared", "src_global")
    return ("ptr", "dst_shared", "src_global", "target")


def _collect_regs(inst: Instruction) -> List[str]:
    regs: List[str] = []
    for attr in (
        "dest", "src", "src1", "src2", "src3", "src_a", "src_b", "src_c",
        "src_compare", "delta_or_lane", "pred", "cond", "selector", "bit_pos",
        "bit_len", "src_insert", "src_base", "dest_frag", "src_frag", "frag_a",
        "frag_b", "frag_c", "predicate",
    ):
        val = getattr(inst, attr, None)
        if not val or not isinstance(val, str):
            continue
        if val.startswith("{") and val.endswith("}"):
            for item in val[1:-1].split(","):
                s = item.strip()
                if s.startswith(("%", "$")):
                    regs.append(s)
        elif val.startswith(("%", "$")):
            regs.append(val)
    for ptr_attr in _pointer_attrs(inst):
        val = getattr(inst, ptr_attr, None)
        if val and isinstance(val, str):
            head = val.split("+")[0].split("-")[0].strip()
            if head.startswith(("%", "$")):
                regs.append(head)
    if isinstance(inst, CallInst):
        for r in inst.ret_regs + inst.args:
            if r.startswith(("%", "$")):
                regs.append(r)
    return regs


def _remap_token(tok: str, reg_map: Dict[str, str], alloc_map: Dict[str, str]) -> str:
    if tok in reg_map:
        return reg_map[tok]
    if tok in alloc_map:
        return alloc_map[tok]
    return tok


def _remap_inst(
    inst: Instruction,
    reg_map: Dict[str, str],
    alloc_map: Dict[str, str],
    label_map: Optional[Dict[str, str]],
) -> None:
    for attr in (
        "dest", "src", "src1", "src2", "src3", "src_a", "src_b", "src_c",
        "src_compare", "delta_or_lane", "pred", "cond", "selector", "bit_pos",
        "bit_len", "src_insert", "src_base", "dest_frag", "src_frag", "frag_a",
        "frag_b", "frag_c",
    ):
        val = getattr(inst, attr, None)
        if not val or not isinstance(val, str):
            continue
        if val.startswith("{") and val.endswith("}"):
            items = [_remap_token(x.strip(), reg_map, alloc_map) for x in val[1:-1].split(",") if x.strip()]
            setattr(inst, attr, "{" + ", ".join(items) + "}")
        else:
            setattr(inst, attr, _remap_token(val, reg_map, alloc_map))

    if inst.predicate:
        pred_key = f"%{inst.predicate}" if not inst.predicate.startswith("%") else inst.predicate
        if pred_key in reg_map:
            mapped = reg_map[pred_key]
            inst.predicate = mapped if inst.predicate.startswith("%") else mapped.lstrip("%")
        elif inst.predicate in reg_map:
            mapped = reg_map[inst.predicate]
            inst.predicate = mapped if inst.predicate.startswith("%") else mapped.lstrip("%")

    for ptr_attr in _pointer_attrs(inst):
        val = getattr(inst, ptr_attr, None)
        if val and isinstance(val, str):
            parts = val.split()
            if parts:
                parts[0] = _remap_token(parts[0], reg_map, alloc_map)
                setattr(inst, ptr_attr, " ".join(parts))

    if isinstance(inst, BranchInst) and label_map and inst.target in label_map:
        inst.target = label_map[inst.target]
    if isinstance(inst, CallInst):
        inst.ret_regs = [_remap_token(r, reg_map, alloc_map) for r in inst.ret_regs]
        inst.args = [_remap_token(a, reg_map, alloc_map) for a in inst.args]
