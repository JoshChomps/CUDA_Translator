"""Matrix Acceleration Routing Pass.

Abstracts vendor-specific matrix multiplication primitives, recognizing
CUDA WMMA Tensor Core instructions and routing them to target hardware units
(such as AMD CDNA MFMA, AMD RDNA WMMA, or Vulkan Cooperative Matrix).
"""

from __future__ import annotations
from cuda_translator.ir.module import Module, Kernel
from cuda_translator.ir.instructions import (
    CooperativeMatrixLoadInst, CooperativeMatrixStoreInst, CooperativeMatrixMulAddInst
)
from cuda_translator.ir.types import CooperativeMatrixType, F16, F32


class MatrixAcceleratorPass:
    """Pass that routes WMMA Tensor Core operations to target matrix hardware."""

    def __init__(self, target_backend: str = "vulkan", tile_m: int = 16, tile_n: int = 16, tile_k: int = 16) -> None:
        self.target_backend = target_backend
        self.tile_m = tile_m
        self.tile_n = tile_n
        self.tile_k = tile_k

    def run_on_module(self, module: Module) -> Module:
        for kernel in module.kernels:
            self.run_on_kernel(kernel)
        return module

    def run_on_kernel(self, kernel: Kernel) -> None:
        """Analyze and bind cooperative matrix types for fragments in kernel."""
        for block in kernel.blocks:
            for inst in block.instructions:
                if isinstance(inst, CooperativeMatrixLoadInst):
                    # Bind fragment type based on parsed instruction dimensions and role
                    inst_rows = getattr(inst, "rows", 16)
                    inst_cols = getattr(inst, "cols", 16)
                    if (inst_rows, inst_cols) != (16, 16):
                        rows, cols = inst_rows, inst_cols
                    elif inst.role == "matrix_b":
                        rows, cols = self.tile_k, self.tile_n
                    elif inst.role == "accumulator":
                        rows, cols = self.tile_m, self.tile_n
                    else:
                        rows, cols = self.tile_m, self.tile_k
                    kernel.registers[inst.dest_frag] = CooperativeMatrixType(
                        element_type=inst.element_type,
                        rows=rows,
                        cols=cols,
                        use=inst.role
                    )
                elif isinstance(inst, CooperativeMatrixMulAddInst):
                    # Accumulator fragment: infer (M, N) from registered A/B fragments if present
                    reg_a = kernel.registers.get(inst.frag_a)
                    reg_b = kernel.registers.get(inst.frag_b)
                    rows = reg_a.rows if isinstance(reg_a, CooperativeMatrixType) else self.tile_m
                    cols = reg_b.cols if isinstance(reg_b, CooperativeMatrixType) else self.tile_n
                    kernel.registers[inst.dest_frag] = CooperativeMatrixType(
                        element_type=F32,
                        rows=rows,
                        cols=cols,
                        use="accumulator"
                    )
