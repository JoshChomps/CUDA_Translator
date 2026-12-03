"""Microarchitectural transformation and normalization passes."""

from cuda_translator.transform.warp_to_wavefront import WarpToWavefrontPass
from cuda_translator.transform.lds_normalizer import LDSNormalizerPass
from cuda_translator.transform.matrix_accelerator import MatrixAcceleratorPass
from cuda_translator.transform.function_inliner import FunctionInlinerPass
from cuda_translator.transform.optimizer import (
    RegisterCompactorPass,
    SharedCounterAtomicPass,
    MemoryCoalescingPass,
    DeadCodeEliminationPass,
    ExecutionOptimizerPass
)

__all__ = [
    "WarpToWavefrontPass",
    "LDSNormalizerPass",
    "MatrixAcceleratorPass",
    "FunctionInlinerPass",
    "RegisterCompactorPass",
    "SharedCounterAtomicPass",
    "MemoryCoalescingPass",
    "DeadCodeEliminationPass",
    "ExecutionOptimizerPass",
]
