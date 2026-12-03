"""Module and Kernel structures for the Neutral GPU Intermediate Representation."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from cuda_translator.ir.types import BaseType, AddressSpace, B32
from cuda_translator.ir.instructions import Instruction, AllocaInst


@dataclass
class KernelParam:
    """Kernel launch argument parameter."""
    name: str
    data_type: BaseType
    is_pointer: bool = False
    pointee_type: Optional[BaseType] = None
    space: AddressSpace = AddressSpace.GLOBAL

    def __str__(self) -> str:
        elem = self.pointee_type if (self.is_pointer and self.pointee_type) else self.data_type
        ptr_suffix = "*" if self.is_pointer else ""
        return f"{elem}{ptr_suffix} {self.name}"


@dataclass
class BasicBlock:
    """Basic block of linear instructions terminated by a branch or return."""
    label: str
    instructions: List[Instruction] = field(default_factory=list)

    def add_instruction(self, inst: Instruction) -> None:
        self.instructions.append(inst)


@dataclass
class DeviceFunction:
    """Device subroutine (.func) representation before inlining."""
    name: str
    ret_params: List[KernelParam] = field(default_factory=list)
    params: List[KernelParam] = field(default_factory=list)
    blocks: List[BasicBlock] = field(default_factory=list)
    shared_allocs: List[AllocaInst] = field(default_factory=list)
    local_allocs: List[AllocaInst] = field(default_factory=list)
    registers: Dict[str, BaseType] = field(default_factory=dict)

    def get_or_create_block(self, label: str) -> BasicBlock:
        if not hasattr(self, "_block_map") or len(self._block_map) != len(self.blocks):
            self._block_map = {b.label: b for b in self.blocks}
        if label in self._block_map:
            return self._block_map[label]
        new_block = BasicBlock(label=label)
        self.blocks.append(new_block)
        self._block_map[label] = new_block
        return new_block


@dataclass
class Kernel:
    """GPU Compute Kernel function representation."""
    name: str
    params: List[KernelParam] = field(default_factory=list)
    blocks: List[BasicBlock] = field(default_factory=list)
    shared_allocs: List[AllocaInst] = field(default_factory=list)
    local_allocs: List[AllocaInst] = field(default_factory=list)
    const_allocs: List[AllocaInst] = field(default_factory=list)
    const_data: Dict[str, bytes] = field(default_factory=dict)
    global_allocs: List[AllocaInst] = field(default_factory=list)
    global_data: Dict[str, bytes] = field(default_factory=dict)
    registers: Dict[str, BaseType] = field(default_factory=dict)
    workgroup_size: Optional[tuple[int, int, int]] = None
    wavefront_size: int = 32
    masked_half_wavefront: bool = False
    dual_warp_coalesced: bool = False
    schedule_metadata: Dict[str, Any] = field(default_factory=dict)

    def get_or_create_block(self, label: str) -> BasicBlock:
        if not hasattr(self, "_block_map") or len(self._block_map) != len(self.blocks):
            self._block_map = {b.label: b for b in self.blocks}
        if label in self._block_map:
            return self._block_map[label]
        new_block = BasicBlock(label=label)
        self.blocks.append(new_block)
        self._block_map[label] = new_block
        return new_block


@dataclass
class Module:
    """Translation unit containing GPU kernels and global definitions."""
    name: str
    kernels: List[Kernel] = field(default_factory=list)
    functions: Dict[str, DeviceFunction] = field(default_factory=dict)
    shared_allocs: List[AllocaInst] = field(default_factory=list)
    const_allocs: List[AllocaInst] = field(default_factory=list)
    const_data: Dict[str, bytes] = field(default_factory=dict)
    global_allocs: List[AllocaInst] = field(default_factory=list)
    global_data: Dict[str, bytes] = field(default_factory=dict)

    def add_kernel(self, kernel: Kernel) -> None:
        for sa in self.shared_allocs:
            if not any(existing.name == sa.name for existing in kernel.shared_allocs):
                kernel.shared_allocs.append(sa)
        for ca in self.const_allocs:
            if not any(existing.name == ca.name for existing in kernel.const_allocs):
                kernel.const_allocs.append(ca)
        for k, v in self.const_data.items():
            kernel.const_data.setdefault(k, v)
        for ga in self.global_allocs:
            if not any(existing.name == ga.name for existing in kernel.global_allocs):
                kernel.global_allocs.append(ga)
        for k, v in self.global_data.items():
            kernel.global_data.setdefault(k, v)
        self.kernels.append(kernel)

    def add_function(self, func: DeviceFunction) -> None:
        self.functions[func.name] = func
