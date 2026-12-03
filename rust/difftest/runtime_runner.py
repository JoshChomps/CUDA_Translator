"""Run a driver op script against the Python `CUDADriverRuntime`.

The script format and the result shape are exactly what `ct-diff runtime`
produces for the Rust `runtime::driver::Driver`, so the two JSON results can be
compared with `==`. See `runtime_scripts.py` for the generators.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from cuda_translator.runtime.driver_api import CUDADriverRuntime  # noqa: E402


def run_script(script: dict, base: Path) -> dict:
    rt = CUDADriverRuntime(target_backend=script["target"])
    saved: dict[str, object] = {}

    def iv(v):
        if v is None or isinstance(v, int):
            return v
        name, _, off = v[1:].partition("+")
        x = saved[name]
        return None if x is None else x + (int(off) if off else 0)

    results = []
    for op in script["ops"]:
        n = op["op"]
        if n == "cuInit":
            r = [rt.cuInit(0)]
        elif n == "cuDeviceGetCount":
            r = list(rt.cuDeviceGetCount())
        elif n == "cuMemAlloc":
            c, d = rt.cuMemAlloc(iv(op["size"]))
            saved[op.get("as", "_")] = d
            r = [c, d]
        elif n == "cuMemFree":
            r = [rt.cuMemFree(iv(op["dptr"]) or 0)]
        elif n == "host":
            saved[op["as"]] = bytearray(op["size"])
            r = []
        elif n == "cuMemcpyHtoD":
            r = [rt.cuMemcpyHtoD(iv(op["dptr"]) or 0, bytes.fromhex(op["hex"]))]
        elif n == "cuMemcpyDtoH":
            r = [rt.cuMemcpyDtoH(saved[op["host"]], iv(op["dptr"]) or 0)]
        elif n == "cuMemcpyHtoDAsync":
            r = [rt.cuMemcpyHtoDAsync(iv(op["dptr"]) or 0, bytes.fromhex(op["hex"]), iv(op.get("a3")), iv(op.get("a4")))]
        elif n == "cuMemcpyDtoHAsync":
            r = [rt.cuMemcpyDtoHAsync(saved[op["host"]], iv(op["dptr"]) or 0, iv(op.get("a3")), iv(op.get("a4")))]
        elif n == "cuMemcpyDtoD":
            r = [rt.cuMemcpyDtoD(iv(op["dst"]) or 0, iv(op["src"]) or 0, iv(op["count"]) or 0)]
        elif n == "cuMemcpyDtoDAsync":
            r = [rt.cuMemcpyDtoDAsync(iv(op["dst"]) or 0, iv(op["src"]) or 0, iv(op["count"]) or 0, iv(op.get("stream")))]
        elif n in ("cuMemsetD32", "cuMemsetD8"):
            fn = rt.cuMemsetD32 if n == "cuMemsetD32" else rt.cuMemsetD8
            r = [fn(iv(op["dptr"]) or 0, iv(op["value"]) or 0, iv(op["count"]) or 0, iv(op.get("stream")))]
        elif n == "cuCtxSynchronize":
            r = [rt.cuCtxSynchronize()]
        elif n == "cuStreamCreate":
            c, s = rt.cuStreamCreate()
            saved[op.get("as", "_")] = s
            r = [c, s]
        elif n == "cuStreamSynchronize":
            r = [rt.cuStreamSynchronize(iv(op.get("stream")))]
        elif n == "cuStreamWaitEvent":
            r = [rt.cuStreamWaitEvent(iv(op.get("stream")), iv(op["event"]) or 0)]
        elif n == "cuStreamDestroy":
            r = [rt.cuStreamDestroy(iv(op.get("stream")))]
        elif n == "cuEventCreate":
            c, e = rt.cuEventCreate()
            saved[op.get("as", "_")] = e
            r = [c, e]
        elif n == "cuEventRecord":
            r = [rt.cuEventRecord(iv(op["event"]) or 0, iv(op.get("stream")))]
        elif n == "cuEventSynchronize":
            r = [rt.cuEventSynchronize(iv(op["event"]) or 0)]
        elif n == "cuEventElapsedTime":
            r = [rt.cuEventElapsedTime(iv(op["start"]) or 0, iv(op["end"]) or 0)[0]]
        elif n == "cuEventDestroy":
            r = [rt.cuEventDestroy(iv(op["event"]) or 0)]
        elif n == "cuModuleLoadData":
            data = (base / op["file"]).read_bytes()
            image = data.decode("utf-8") if op["mode"] == "text" else data
            try:
                c, m = rt.cuModuleLoadData(image)
                saved[op.get("as", "_")] = m
                r = [c, m]
            except Exception as e:  # noqa: BLE001 -- the Python lets these propagate
                saved[op.get("as", "_")] = None
                r = {"exc": traceback.format_exception_only(type(e), e)[-1].rstrip("\n")}
        elif n == "cuModuleGetFunction":
            c, k = rt.cuModuleGetFunction(iv(op["module"]) or 0, op["name"])
            saved[op.get("as", "_")] = k
            r = [c, k.name if k is not None else None]
        elif n == "cuModuleUnload":
            r = [rt.cuModuleUnload(iv(op["module"]) or 0)]
        elif n == "cuModuleGetGlobal":
            r = list(rt.cuModuleGetGlobal(iv(op["module"]) or 0, op["name"]))
        elif n == "cuLaunchKernel":
            k = saved.get(op["kernel"]) if op.get("kernel") else None
            c = rt.cuLaunchKernel(k, tuple(op["grid"]), tuple(op["block"]), [], execute_host_sim=False, stream=iv(op.get("stream")))
            r = [c, rt.last_target_code, len(rt.qmd_cache), rt.qmd_cache_hits]
        elif n == "dumpHost":
            r = [bytes(saved[op["host"]]).hex()]
        else:
            raise ValueError(f"unknown op {n}")
        results.append(r)
    state = {
        "allocations": [[d, b.size_bytes, bytes(b.buffer).hex()] for d, b in rt.allocations.items()],
        "streams": [[s, len(st.queue)] for s, st in rt.streams.items()],
        "events": [[i, e.recorded, e.completed, e.stream_id, e.record_seq] for i, e in rt.events.items()],
        "modules": len(rt.modules),
        "qmd_entries": len(rt.qmd_cache),
        "qmd_hits": rt.qmd_cache_hits,
        "qmd": [[q.kernel_name, list(q.block_dim), list(q.grid_dim) if q.grid_dim is not None else None, q.shared_mem_bytes, q.register_count]
                for q in rt.qmd_cache.values()],
    }
    return {"results": results, "state": state}
