"""Regenerate rust/tests/golden/ from the Python reference.

For each benchmark kernel and target this stores the exact string the Python
backend returns (`translate` with optimization on, as the CLI runs it), so
`cargo test` can check the Rust output without Python installed.
Usage: python rust/difftest/make_golden.py
"""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from cuda_translator.backend.hip_backend import HIPBackend  # noqa: E402
from cuda_translator.backend.tpu_backend import TPUBackend  # noqa: E402
from cuda_translator.backend.vulkan_backend import VulkanBackend  # noqa: E402
from cuda_translator.frontend.ptx_lexer import PTXLexer  # noqa: E402
from cuda_translator.frontend.ptx_parser import PTXParser  # noqa: E402
from cuda_translator.transform.function_inliner import FunctionInlinerPass  # noqa: E402
from cuda_translator.transform.lds_normalizer import LDSNormalizerPass  # noqa: E402
from cuda_translator.transform.matrix_accelerator import MatrixAcceleratorPass  # noqa: E402
from cuda_translator.transform.optimizer import ExecutionOptimizerPass  # noqa: E402
from cuda_translator.transform.warp_to_wavefront import WarpToWavefrontPass  # noqa: E402


def translate(path: Path, target: str) -> str:
    # Same steps and order as cli.cmd_translate with optimization enabled.
    src = path.read_text(encoding="utf-8")
    module = PTXParser(PTXLexer(src).tokenize()).parse_module(module_name=path.stem)
    wave = 64 if target == "hip" else 32
    FunctionInlinerPass().run_on_module(module)
    WarpToWavefrontPass(target_wavefront_size=wave).run_on_module(module)
    LDSNormalizerPass().run_on_module(module)
    MatrixAcceleratorPass(target_backend=target).run_on_module(module)
    ExecutionOptimizerPass().run_on_module(module)
    backend = {"vulkan": VulkanBackend(), "hip": HIPBackend(target_wavefront_size=wave), "tpu": TPUBackend()}[target]
    return backend.generate(module)


out = REPO / "rust" / "tests" / "golden"
out.mkdir(parents=True, exist_ok=True)
for p in sorted((REPO / "benchmarks" / "kernels").glob("*.ptx")):
    for t in ("vulkan", "hip", "tpu"):
        (out / f"{p.stem}.{t}.txt").write_bytes(translate(p, t).encode("utf-8"))

# Regression inputs (tests/regressions): the generated code, or the exception
# line for the `bad_*` inputs the translator must reject.
for p in sorted((REPO / "tests" / "regressions").glob("*.ptx")):
    for t in ("vulkan", "hip", "tpu"):
        try:
            text = translate(p, t)
            name = f"regress_{p.stem}.{t}.txt"
        except Exception as e:  # noqa: BLE001 - recorded, compared by the Rust test
            cls = type(e)
            qual = cls.__qualname__ if cls.__module__ == "builtins" else f"{cls.__module__}.{cls.__qualname__}"
            text = f"{qual}: {e}\n"
            name = f"regress_{p.stem}.{t}.error.txt"
        (out / name).write_bytes(text.encode("utf-8"))

# Driver runtime: target code of one launch through CUDADriverRuntime (shared counters
# off, Vulkan local size / TPU block and grid taken from the launch).
from cuda_translator.runtime.driver_api import CUDADriverRuntime  # noqa: E402

for t in ("vulkan", "hip", "tpu"):
    rt = CUDADriverRuntime(target_backend=t)
    rt.cuInit(0)
    src = (REPO / "benchmarks" / "kernels" / "vector_add.ptx").read_text(encoding="utf-8")
    _, mid = rt.cuModuleLoadData(src)
    _, kernel = rt.cuModuleGetFunction(mid, "vector_add")
    assert rt.cuLaunchKernel(kernel, (2, 1, 1), (64, 1, 1), []) == 0
    (out / f"driver_vector_add.{t}.txt").write_bytes(rt.last_target_code.encode("utf-8"))
print(f"wrote {len(list(out.glob('*.txt')))} golden files")
