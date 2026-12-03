"""Generators for driver op scripts (see runtime_runner.py for the format)."""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from cuda_translator.frontend.fatbin_unpacker import unpack_ptx_source  # noqa: E402
from cuda_translator.frontend.ptx_lexer import PTXLexer  # noqa: E402
from cuda_translator.frontend.ptx_parser import PTXParser  # noqa: E402

TARGETS = ("vulkan", "hip", "tpu")
LAUNCH_DIMS = [((1, 1, 1), (1, 1, 1)), ((2, 1, 1), (32, 1, 1)), ((1, 2, 3), (8, 4, 2)), ((4, 1, 1), (1024, 1, 1)),
               ((1, 1, 1), (1025, 1, 1)), ((0, 1, 1), (32, 1, 1)), ((1, 1, 1), (32, 1, 1)), ((2, 1, 1), (32, 1, 1))]


def basics() -> list[tuple[str, dict]]:
    pre_init = [{"op": "cuDeviceGetCount"}, {"op": "cuMemAlloc", "size": 16, "as": "d"}, {"op": "cuMemFree", "dptr": 1},
                {"op": "host", "as": "h", "size": 4}, {"op": "cuMemcpyHtoD", "dptr": 0x10000000, "hex": "00"},
                {"op": "cuMemcpyDtoH", "host": "h", "dptr": 0x10000000}, {"op": "cuCtxSynchronize"},
                {"op": "cuStreamCreate", "as": "s"}, {"op": "cuEventCreate", "as": "e"},
                {"op": "cuModuleLoadData", "file": str(REPO / "benchmarks/kernels/vector_add.ptx"), "mode": "bytes", "as": "m"},
                {"op": "cuModuleGetFunction", "module": 1, "name": "vector_add"}, {"op": "cuModuleGetGlobal", "module": 1, "name": "x"},
                {"op": "cuModuleUnload", "module": 1},
                {"op": "cuLaunchKernel", "kernel": None, "grid": [1, 1, 1], "block": [1, 1, 1]}, {"op": "cuInit"},
                {"op": "cuDeviceGetCount"}]
    ordering = [
        {"op": "cuInit"}, {"op": "cuMemAlloc", "size": 64, "as": "d"}, {"op": "cuStreamCreate", "as": "s1"},
        {"op": "cuStreamCreate", "as": "s2"}, {"op": "cuEventCreate", "as": "e1"}, {"op": "host", "as": "h", "size": 16},
        {"op": "cuMemcpyHtoDAsync", "dptr": "$d", "hex": "11" * 16, "a3": None, "a4": "$s1"},
        {"op": "cuEventRecord", "event": "$e1", "stream": "$s1"},
        {"op": "cuMemcpyHtoDAsync", "dptr": "$d", "hex": "22" * 8, "a4": "$s1"},
        {"op": "cuMemcpyHtoDAsync", "dptr": "$d", "hex": "33" * 8, "a3": 4},
        {"op": "cuStreamWaitEvent", "stream": "$s2", "event": "$e1"},
        {"op": "cuMemcpyDtoHAsync", "host": "h", "dptr": "$d", "a3": 16, "a4": "$s2"},
        {"op": "dumpHost", "host": "h"}, {"op": "cuStreamSynchronize", "stream": "$s2"}, {"op": "dumpHost", "host": "h"},
        {"op": "cuEventSynchronize", "event": "$e1"}, {"op": "cuMemFree", "dptr": "$d"},
        {"op": "cuMemcpyDtoHAsync", "host": "h", "dptr": "$d", "a4": "$s1"}, {"op": "cuCtxSynchronize"},
        {"op": "dumpHost", "host": "h"}, {"op": "cuEventElapsedTime", "start": "$e1", "end": "$e1"},
        {"op": "cuStreamDestroy", "stream": "$s1"}, {"op": "cuStreamDestroy", "stream": "$s1"}, {"op": "cuStreamDestroy", "stream": 0},
        {"op": "cuEventSynchronize", "event": "$e1"}, {"op": "cuEventDestroy", "event": "$e1"},
        {"op": "cuEventDestroy", "event": "$e1"},
    ]
    # A write queued on a stream lands in a buffer that is freed before the flush.
    freed_then_flushed = [
        {"op": "cuInit"}, {"op": "cuMemAlloc", "size": 8, "as": "d"}, {"op": "host", "as": "h", "size": 8},
        {"op": "cuStreamCreate", "as": "s"}, {"op": "cuMemcpyHtoD", "dptr": "$d", "hex": "0102030405060708"},
        {"op": "cuMemcpyDtoHAsync", "host": "h", "dptr": "$d+2", "a3": 4, "a4": "$s"}, {"op": "cuMemFree", "dptr": "$d"},
        {"op": "cuStreamSynchronize", "stream": "$s"}, {"op": "dumpHost", "host": "h"},
        {"op": "cuMemsetD32", "dptr": "$d", "value": -1, "count": 1}, {"op": "cuMemsetD8", "dptr": 0x10000000, "value": 300, "count": 1},
    ]
    return [("basics_pre_init", {"target": "vulkan", "ops": pre_init}),
            ("basics_ordering", {"target": "vulkan", "ops": ordering}),
            ("basics_freed_then_flushed", {"target": "vulkan", "ops": freed_then_flushed})]


def random_memory_scripts(n: int, length: int = 80) -> list[tuple[str, dict]]:
    out = []
    for seed in range(n):
        rnd = random.Random(seed)
        ops: list[dict] = []
        dptrs: list[tuple[str, int]] = []
        streams: list[str] = []
        events: list[str] = []
        hosts: list[tuple[str, int]] = []
        counter = 0
        if rnd.random() < 0.9:
            ops.append({"op": "cuInit"})

        def fresh(prefix: str) -> str:
            nonlocal counter
            counter += 1
            return f"{prefix}{counter}"

        def dptr_ref():
            if dptrs and rnd.random() < 0.85:
                name, size = rnd.choice(dptrs)
                off = rnd.choice([0, 0, rnd.randrange(0, size + 1), size, size + rnd.randrange(1, 64)])
                return f"${name}+{off}" if off else f"${name}"
            return rnd.choice([0, 0x10000000, 0x10000000 + 7, 12345, 0x7FFFFFFF])

        def stream_ref():
            r = rnd.random()
            if streams and r < 0.6:
                return f"${rnd.choice(streams)}"
            return rnd.choice([None, 0, 0x40999])

        def event_ref():
            return f"${rnd.choice(events)}" if events and rnd.random() < 0.85 else rnd.choice([0, 0x50999])

        for _ in range(length):
            k = rnd.random()
            if k < 0.12 or not dptrs:
                name = fresh("d")
                size = rnd.choice([1, 4, 16, 31, 64, 256, 300, 0, -4])
                ops.append({"op": "cuMemAlloc", "size": size, "as": name})
                if size > 0:
                    dptrs.append((name, size))
            elif k < 0.16:
                ops.append({"op": "cuMemFree", "dptr": dptr_ref()})
            elif k < 0.21:
                name = fresh("h")
                size = rnd.randrange(1, 48)
                hosts.append((name, size))
                ops.append({"op": "host", "as": name, "size": size})
            elif k < 0.30:
                data = bytes(rnd.randrange(256) for _ in range(rnd.randrange(0, 40))).hex()
                ops.append({"op": "cuMemcpyHtoD", "dptr": dptr_ref(), "hex": data})
            elif k < 0.38:
                data = bytes(rnd.randrange(256) for _ in range(rnd.randrange(0, 40))).hex()
                form = rnd.randrange(4)
                op = {"op": "cuMemcpyHtoDAsync", "dptr": dptr_ref(), "hex": data}
                # (dst, src, ByteCount, hStream), as in the CUDA API.
                if form == 1:
                    op["a4"] = stream_ref()
                elif form == 2:
                    op["a3"], op["a4"] = rnd.randrange(-2, 44), stream_ref()
                elif form == 3:
                    op["a3"] = rnd.randrange(0, 40)
                ops.append(op)
            elif k < 0.46 and hosts:
                name, size = rnd.choice(hosts)
                if rnd.random() < 0.5:
                    ops.append({"op": "cuMemcpyDtoH", "host": name, "dptr": dptr_ref()})
                else:
                    op = {"op": "cuMemcpyDtoHAsync", "host": name, "dptr": dptr_ref()}
                    form = rnd.randrange(4)
                    if form == 1:
                        op["a4"] = stream_ref()
                    elif form == 2:
                        op["a3"], op["a4"] = rnd.randrange(-2, size + 4), stream_ref()
                    elif form == 3:
                        op["a3"] = rnd.randrange(0, size + 2)
                    ops.append(op)
            elif k < 0.52:
                op = {"op": rnd.choice(["cuMemcpyDtoD", "cuMemcpyDtoDAsync"]), "dst": dptr_ref(), "src": dptr_ref(),
                      "count": rnd.randrange(-2, 64)}
                if op["op"] == "cuMemcpyDtoDAsync":
                    op["stream"] = stream_ref()
                ops.append(op)
            elif k < 0.58:
                ops.append({"op": rnd.choice(["cuMemsetD32", "cuMemsetD8"]), "dptr": dptr_ref(),
                            "value": rnd.choice([0, 1, 255, 256, -1, 0xDEADBEEF, 2**40 + 5]), "count": rnd.randrange(-1, 20),
                            "stream": stream_ref()})
            elif k < 0.63:
                name = fresh("s")
                streams.append(name)
                ops.append({"op": "cuStreamCreate", "as": name})
            elif k < 0.67:
                name = fresh("e")
                events.append(name)
                ops.append({"op": "cuEventCreate", "as": name})
            elif k < 0.73:
                ops.append({"op": "cuEventRecord", "event": event_ref(), "stream": stream_ref()})
            elif k < 0.77:
                ops.append({"op": "cuStreamWaitEvent", "stream": stream_ref(), "event": event_ref()})
            elif k < 0.81:
                ops.append({"op": "cuStreamSynchronize", "stream": stream_ref()})
            elif k < 0.84:
                ops.append({"op": "cuEventSynchronize", "event": event_ref()})
            elif k < 0.86:
                ops.append({"op": "cuEventElapsedTime", "start": event_ref(), "end": event_ref()})
            elif k < 0.88:
                ops.append({"op": "cuStreamDestroy", "stream": stream_ref()})
            elif k < 0.90:
                ops.append({"op": "cuEventDestroy", "event": event_ref()})
            elif k < 0.93:
                ops.append({"op": "cuCtxSynchronize"})
            elif hosts:
                ops.append({"op": "dumpHost", "host": rnd.choice(hosts)[0]})
        for name, _ in hosts:
            ops.append({"op": "dumpHost", "host": name})
        out.append((f"random_{seed:03d}", {"target": "vulkan", "ops": ops}))
    return out


def ptx_names(text: str) -> tuple[list[str], list[str]]:
    """Kernel names and `.const` names, from the Python parser (generation only)."""
    try:
        mod = PTXParser(PTXLexer(text).tokenize()).parse_module()
        kernels = [k.name for k in mod.kernels]
        consts = [a.name for a in mod.const_allocs] + [a.name for k in mod.kernels for a in k.const_allocs]
    except Exception:  # noqa: BLE001 -- malformed inputs: fall back to a regex scan
        kernels = re.findall(r"\.entry\s+([A-Za-z_$%][\w$.]*)", text)
        consts = re.findall(r"\.const\s+(?:\.align\s+\d+\s+)?(?:\.\w+\s+)+([A-Za-z_$%][\w$.]*)", text)
    return list(dict.fromkeys(kernels)), list(dict.fromkeys(consts))


def module_ops(path: Path, mode: str, tag: str) -> list[dict]:
    data = path.read_bytes()
    try:
        text = data.decode("utf-8") if mode == "text" else unpack_ptx_source(data)
    except Exception:  # noqa: BLE001
        text = ""
    kernels, consts = ptx_names(text)
    m = f"m_{tag}"
    ops: list[dict] = [{"op": "cuModuleLoadData", "file": str(path), "mode": mode, "as": m}]
    for g in consts + ["no_such_global"]:
        ops.append({"op": "cuModuleGetGlobal", "module": f"${m}", "name": g})
    for i, kname in enumerate(kernels[:4] + ["no_such_kernel"]):
        f = f"f_{tag}_{i}"
        ops.append({"op": "cuModuleGetFunction", "module": f"${m}", "name": kname, "as": f})
        for grid, block in LAUNCH_DIMS:
            ops.append({"op": "cuLaunchKernel", "kernel": f, "grid": list(grid), "block": list(block)})
    return ops


def unload_ops(path: Path, mode: str, tag: str) -> list[dict]:
    """After module_ops: unload, then use the module and its first function again."""
    m = f"m_{tag}"
    return [{"op": "cuModuleUnload", "module": f"${m}"},
            {"op": "cuLaunchKernel", "kernel": f"f_{tag}_0", "grid": [1, 1, 1], "block": [32, 1, 1]},
            {"op": "cuModuleGetGlobal", "module": f"${m}", "name": "no_such_global"},
            {"op": "cuModuleGetFunction", "module": f"${m}", "name": "no_such_kernel"},
            {"op": "cuModuleUnload", "module": f"${m}"}]


def module_scripts(corpus: Path, manifest: list[dict]) -> list[tuple[str, dict]]:
    inputs: list[tuple[Path, str]] = []
    for c in manifest:
        if c["kind"] == "ptx":
            inputs.append((corpus / c["file"], "text"))
            inputs.append((corpus / c["file"], "bytes"))
        elif c["kind"] == "image":
            inputs.append((corpus / c["file"], "bytes"))
    out = []
    for target in TARGETS:
        all_ops: list[dict] = [{"op": "cuInit"}]
        for i, (path, mode) in enumerate(inputs):
            ops = module_ops(path, mode, str(i))
            tail = unload_ops(path, mode, str(i))
            out.append((f"module_{target}_{i:03d}_{mode}_{path.stem}", {"target": target, "ops": [{"op": "cuInit"}, *ops, *tail]}))
            all_ops.extend(ops)
        # One runtime for every input: inliner counters, module ids and globals accumulate.
        out.append((f"module_{target}_all_inputs", {"target": target, "ops": all_ops}))
        # QMD cache: 600 distinct launches evict the oldest 88 entries, then relaunch them.
        bench = REPO / "benchmarks" / "kernels" / "vector_add.ptx"
        ev = [{"op": "cuInit"}, {"op": "cuModuleLoadData", "file": str(bench), "mode": "text", "as": "m"},
              {"op": "cuModuleGetFunction", "module": "$m", "name": "vector_add", "as": "f"}]
        for x in list(range(1, 601)) + list(range(1, 100)):
            ev.append({"op": "cuLaunchKernel", "kernel": "f", "grid": [1 + x % 3, 1, 1], "block": [x, 1, 1]})
        out.append((f"qmd_eviction_{target}", {"target": target, "ops": ev}))
    return out
