"""Instruction set definitions for the Neutral GPU Intermediate Representation."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, Any
from cuda_translator.ir.types import BaseType, AddressSpace, B32, PRED, F16, F32, S8, S32, U32


@dataclass
class Instruction:
    """Base class for all neutral GPU IR instructions."""
    predicate: Optional[str] = None
    pred_negated: bool = False

    def is_predicated(self) -> bool:
        return self.predicate is not None


@dataclass
class AllocaInst(Instruction):
    """Memory allocation in Shared (LDS), Global, Constant, or Local (Stack) address space."""
    name: str = ""
    element_type: BaseType = B32
    count: int = 1
    space: AddressSpace = AddressSpace.SHARED
    is_dynamic: bool = False


@dataclass
class LoadInst(Instruction):
    """Load from memory into a virtual register."""
    dest: str = ""
    ptr: str = ""
    data_type: BaseType = B32
    space: AddressSpace = AddressSpace.GLOBAL
    offset: int = 0


@dataclass
class StoreInst(Instruction):
    """Store from a virtual register into memory."""
    ptr: str = ""
    src: str = ""
    data_type: BaseType = B32
    space: AddressSpace = AddressSpace.GLOBAL
    offset: int = 0


@dataclass
class BinaryOpInst(Instruction):
    """Binary arithmetic, logical, or bitwise operation."""
    dest: str = ""
    op: str = "add"  # add, sub, mul, div, rem, and, or, xor, shl, shr
    src1: str = ""
    src2: str = ""
    data_type: BaseType = B32
    is_wide: bool = False


@dataclass
class UnaryOpInst(Instruction):
    """Unary operation (negation, absolute value, sqrt)."""
    dest: str = ""
    op: str = "neg"  # neg, not, abs, sqrt, rsqrt
    src: str = ""
    data_type: BaseType = B32


@dataclass
class FusedMultiplyAddInst(Instruction):
    """Fused multiply-add: dest = (a * b) + c."""
    dest: str = ""
    src_a: str = ""
    src_b: str = ""
    src_c: str = ""
    data_type: BaseType = B32


@dataclass
class VectorFmaInst(Instruction):
    """Packed vector fused multiply-add (e.g. fma.rn.bf16x2, fma.rn.f16x2)."""
    dest: str = ""
    src_a: str = ""
    src_b: str = ""
    src_c: str = ""
    data_type: BaseType = B32


@dataclass
class Lop3Inst(Instruction):
    """Three-input arbitrary bitwise logic operation with 8-bit truth table LUT.
    Evaluates: dest = f(src1, src2, src3; immLut)
    Common LUTs:
      0xEA: (a & b) | c
      0xAE: (b & c) | (a & (b | c))
    """
    dest: str = ""
    src1: str = ""
    src2: str = ""
    src3: str = ""
    lut: int = 0  # 8-bit immediate truth table (0x00 to 0xFF)
    data_type: BaseType = B32


@dataclass
class CompareInst(Instruction):
    """Comparison generating a 1-bit predicate."""
    dest: str = ""  # predicate register (e.g., %p1)
    cond: str = "eq"  # eq, ne, lt, le, gt, ge
    src1: str = ""
    src2: str = ""
    data_type: BaseType = B32


@dataclass
class ConvertInst(Instruction):
    """Type conversion / casting between bitwidths and formats."""
    dest: str = ""
    src: str = ""
    from_type: BaseType = B32
    to_type: BaseType = B32


@dataclass
class SelectInst(Instruction):
    """Conditional select: dest = pred ? src1 : src2 (PTX selp)."""
    dest: str = ""
    src1: str = ""
    src2: str = ""
    cond: str = ""
    data_type: BaseType = B32


@dataclass
class AtomicOpInst(Instruction):
    """Atomic read-modify-write operation on Global or Shared memory."""
    dest: str = ""
    op: str = "add"  # add, sub, exch, cas, min, max, and, or, xor
    ptr: str = ""
    src: str = ""
    src_compare: str = ""  # for cas (compare-and-swap)
    data_type: BaseType = B32
    space: AddressSpace = AddressSpace.GLOBAL


@dataclass
class BranchInst(Instruction):
    """Control flow branch (conditional or unconditional)."""
    target: str = ""  # BasicBlock label
    condition: Optional[str] = None


@dataclass
class BarrierInst(Instruction):
    """Workgroup / block synchronization barrier."""
    kind: str = "workgroup"  # workgroup, memory_fence


@dataclass
class SubgroupShuffleInst(Instruction):
    """Intra-warp / intra-subgroup register exchange intrinsic."""
    dest: str = ""
    src: str = ""
    delta_or_lane: str = ""
    width: int = 32
    mode: str = "bfly"  # bfly (butterfly/xor), down, up, idx


@dataclass
class SubgroupBallotInst(Instruction):
    """Subgroup active thread ballot or vote (ballot, all, any, uni)."""
    dest: str = ""
    pred: str = ""
    width: int = 32
    mode: str = "ballot"


@dataclass
class Dp4aInst(Instruction):
    """4-element 8-bit integer dot product accumulate: d = a.b + c."""
    dest: str = ""
    src_a: str = ""
    src_b: str = ""
    src_c: str = ""
    a_type: BaseType = S8
    b_type: BaseType = S8


@dataclass
class PrmtInst(Instruction):
    """Byte-level permutation across two 32-bit registers."""
    dest: str = ""
    src_a: str = ""
    src_b: str = ""
    selector: str = ""
    mode: str = "default"  # default, f4e, b4e, rc8, ecl, ecr, rc16


@dataclass
class BfeInst(Instruction):
    """Bit-field extract."""
    dest: str = ""
    src: str = ""
    bit_pos: str = ""
    bit_len: str = ""
    data_type: BaseType = U32


@dataclass
class BfiInst(Instruction):
    """Bit-field insert."""
    dest: str = ""
    src_insert: str = ""
    src_base: str = ""
    bit_pos: str = ""
    bit_len: str = ""
    data_type: BaseType = B32


@dataclass
class SubgroupReduceInst(Instruction):
    """Intra-warp / intra-subgroup reduction intrinsic."""
    dest: str = ""
    src: str = ""
    op: str = "add"  # add, min, max, and, or, xor
    data_type: BaseType = S32
    width: int = 32


@dataclass
class AsyncCopyInst(Instruction):
    """Asynchronous global-to-shared DMA copy (cp.async)."""
    dst_shared: str = ""
    src_global: str = ""
    bytes_count: int = 16
    dst_offset: int = 0
    src_offset: int = 0


@dataclass
class AsyncWaitInst(Instruction):
    """Wait on pending async copies or memory barriers."""
    kind: str = "wait_group"  # commit_group, wait_group, wait_all, mbarrier_init, mbarrier_arrive, mbarrier_test_wait
    target: str = ""
    count: int = 0
    dest: str = ""
    pred: str = ""
    target_offset: int = 0


@dataclass
class CallInst(Instruction):
    """Call to a device subroutine (.func)."""
    callee: str = ""
    ret_regs: List[str] = field(default_factory=list)
    args: List[str] = field(default_factory=list)
    is_uniform: bool = False


@dataclass
class CooperativeMatrixLoadInst(Instruction):
    """Load matrix tile into cooperative matrix fragment."""
    dest_frag: str = ""
    ptr: str = ""
    stride: str = ""
    layout: str = "row_major"  # row_major, col_major
    role: str = "matrix_a"     # matrix_a, matrix_b, accumulator
    element_type: BaseType = F16
    rows: int = 16
    cols: int = 16


@dataclass
class CooperativeMatrixStoreInst(Instruction):
    """Store cooperative matrix fragment into memory."""
    ptr: str = ""
    src_frag: str = ""
    stride: str = ""
    layout: str = "row_major"
    element_type: BaseType = F32
    rows: int = 16
    cols: int = 16


@dataclass
class CooperativeMatrixMulAddInst(Instruction):
    """Matrix Multiply-Accumulate: D = A * B + C."""
    dest_frag: str = ""
    frag_a: str = ""
    frag_b: str = ""
    frag_c: str = ""


@dataclass
class ReturnInst(Instruction):
    """Return from kernel execution."""
    pass
