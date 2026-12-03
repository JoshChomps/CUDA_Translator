"""Drive a CUDA Driver API DLL through ctypes, for run_runtime_diff.py Part B.

    python abi_driver.py <dll> <scenario.json> <out.json>

"core" scenarios use only calls whose behaviour must equal interceptor.c's.
"modules" scenarios exercise the module/launch path the Rust interposer adds;
`run_modules_python` produces the same result shape from the Python driver.
Device pointers differ between DLLs, so results record whether a pointer is
non-NULL, never its value. Elapsed times are wall-clock: only codes compare.
"""
from __future__ import annotations

import ctypes as C
import json
import random
import time
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PAD = 1 << 20
MAX_CONTAINER_BYTES = 16 * 1024 * 1024
FATBIN_MAGIC = 0xBA55ED50
P = C.c_void_p
SZ = C.c_size_t
U = C.c_uint
I = C.c_int

SIGS = {
    "cuInit": [U], "cuDeviceGetCount": [P], "cuDeviceGet": [P, I], "cuDeviceGetName": [P, I, I],
    "cuDeviceGetAttribute": [P, I, I], "cuCtxCreate": [P, U, I], "cuCtxCreate_v2": [P, U, I], "cuCtxDestroy": [P],
    "cuCtxDestroy_v2": [P], "cuCtxGetCurrent": [P], "cuCtxSynchronize": [],
    "cuMemAlloc": [P, SZ], "cuMemAlloc_v2": [P, SZ], "cuMemFree": [SZ], "cuMemFree_v2": [SZ],
    "cuMemcpyHtoD": [SZ, P, SZ], "cuMemcpyHtoD_v2": [SZ, P, SZ], "cuMemcpyDtoH": [P, SZ, SZ], "cuMemcpyDtoH_v2": [P, SZ, SZ],
    "cuMemcpyHtoDAsync": [SZ, P, SZ, P], "cuMemcpyHtoDAsync_v2": [SZ, P, SZ, P],
    "cuMemcpyDtoHAsync": [P, SZ, SZ, P], "cuMemcpyDtoHAsync_v2": [P, SZ, SZ, P],
    "cuMemcpyDtoD": [SZ, SZ, SZ], "cuMemcpyDtoD_v2": [SZ, SZ, SZ], "cuMemcpyDtoDAsync": [SZ, SZ, SZ, P],
    "cuMemcpyDtoDAsync_v2": [SZ, SZ, SZ, P], "cuMemsetD32": [SZ, U, SZ], "cuMemsetD32_v2": [SZ, U, SZ],
    "cuMemsetD8": [SZ, C.c_ubyte, SZ], "cuMemsetD8_v2": [SZ, C.c_ubyte, SZ],
    "cuStreamCreate": [P, U], "cuStreamSynchronize": [P], "cuStreamWaitEvent": [P, P, U], "cuStreamDestroy": [P],
    "cuStreamDestroy_v2": [P], "cuEventCreate": [P, U], "cuEventRecord": [P, P], "cuEventSynchronize": [P],
    "cuEventElapsedTime": [P, P, P], "cuEventDestroy": [P], "cuEventDestroy_v2": [P],
    "cuModuleLoadData": [P, P], "cuModuleLoadDataEx": [P, P, U, P, P], "cuModuleGetFunction": [P, P, C.c_char_p],
    "cuModuleGetGlobal": [P, P, P, C.c_char_p], "cuModuleGetGlobal_v2": [P, P, P, C.c_char_p], "cuModuleUnload": [P],
    "cuLaunchKernel": [P, U, U, U, U, U, U, U, P, P, P],
    "cuGetProcAddress": [C.c_char_p, P, I, C.c_uint64], "cuGetProcAddress_v2": [C.c_char_p, P, I, C.c_uint64, P],
}
ALL_SYMBOLS = list(SIGS)


def c_visible_image(buf: bytes) -> bytes:
    """The bytes cuModuleLoadData can see behind a pointer (same rule as the Rust interposer)."""
    cap = MAX_CONTAINER_BYTES + 1
    head = b""
    while len(head) < 4 and buf[len(head)] != 0:
        head += buf[len(head):len(head) + 1]
    if len(head) == 4 and struct.unpack("<I", head)[0] == FATBIN_MAGIC:
        hdr, = struct.unpack_from("<H", buf, 6)
        fat, = struct.unpack_from("<Q", buf, 8)
        return buf[:min(max(hdr + fat, 16), cap)]
    if head == b"\x7fELF":
        # End of the section table, the program header table, section data
        # (not NOBITS) and segment data, whichever is last.
        phoff, shoff = struct.unpack_from("<QQ", buf, 32)
        phent, phnum, shent, shnum = struct.unpack_from("<HHHH", buf, 54)
        sh_end, ph_end = shoff + shent * shnum, phoff + phent * phnum
        end = max(64, sh_end if shoff else 0, ph_end if phoff else 0)
        if shoff and shent >= 64 and sh_end <= cap:
            for i in range(shnum):
                o = shoff + i * shent
                sh_type, = struct.unpack_from("<I", buf, o + 4)
                off, size = struct.unpack_from("<QQ", buf, o + 24)
                if sh_type != 8:  # SHT_NOBITS
                    end = max(end, off + size)
        if phoff and phent >= 56 and ph_end <= cap:
            for i in range(phnum):
                o = phoff + i * phent
                off, = struct.unpack_from("<Q", buf, o + 8)
                filesz, = struct.unpack_from("<Q", buf, o + 32)
                end = max(end, off + filesz)
        return buf[:min(end, cap)]
    n = buf.find(b"\x00")
    return buf[:min(n if n >= 0 else len(buf), cap)]


class Dll:
    def __init__(self, path: str):
        self.lib = C.CDLL(path)
        for name, args in SIGS.items():
            f = getattr(self.lib, name)
            f.argtypes, f.restype = args, I
        self.has_last = hasattr(self.lib, "ctLastTargetCode")
        if self.has_last:
            self.lib.ctLastTargetCode.argtypes, self.lib.ctLastTargetCode.restype = [P, SZ], SZ

    def addr(self, name: str) -> int:
        return C.cast(getattr(self.lib, name), P).value or 0

    def last_code(self) -> str | None:
        n = self.lib.ctLastTargetCode(None, 0)
        buf = C.create_string_buffer(n + 1)
        self.lib.ctLastTargetCode(buf, n + 1)
        return buf.raw[:n].decode("utf-8")


def run_core(d: Dll, ops: list[dict]) -> list:
    saved: dict[str, int] = {}
    keep = []

    def ref(v):
        if v is None:
            return None
        if isinstance(v, int):
            return v
        name, _, off = v[1:].partition("+")
        return saved.get(name, 0) + (int(off) if off else 0)

    def out_ptr(null: bool, ctype=P):
        if null:
            return None, None
        cell = ctype()
        return C.byref(cell), cell

    res = []
    L = d.lib
    for op in ops:
        n = op["op"]
        v2 = "_v2" if op.get("v2") else ""
        if n == "init":
            r = [L.cuInit(op["flags"])]
        elif n == "devCount":
            p, cell = out_ptr(op.get("null", False), I)
            r = [L.cuDeviceGetCount(p), cell.value if cell is not None else None]
        elif n == "devGet":
            p, cell = out_ptr(op.get("null", False), I)
            r = [L.cuDeviceGet(p, op["ordinal"]), cell.value if cell is not None else None]
        elif n == "devName":
            size = max(op["len"], 0) + 8
            buf = C.create_string_buffer(b"\xcc" * size, size)
            r = [L.cuDeviceGetName(None if op.get("null") else buf, op["len"], 0), buf.raw.hex()]
        elif n == "devAttr":
            p, cell = out_ptr(op.get("null", False), I)
            r = [L.cuDeviceGetAttribute(p, op["attr"], 0), cell.value if cell is not None else None]
        elif n == "ctxCreate":
            p, cell = out_ptr(op.get("null", False))
            r = [getattr(L, "cuCtxCreate" + v2)(p, 0, op.get("dev", 0)), cell.value if cell is not None else None]
        elif n == "ctxDestroy":
            r = [getattr(L, "cuCtxDestroy" + v2)(op.get("ctx"))]
        elif n == "ctxGetCurrent":
            p, cell = out_ptr(op.get("null", False))
            r = [L.cuCtxGetCurrent(p), cell.value if cell is not None else None]
        elif n == "ctxSync":
            r = [L.cuCtxSynchronize()]
        elif n == "memAlloc":
            p, cell = out_ptr(op.get("null", False), SZ)
            code = getattr(L, "cuMemAlloc" + v2)(p, op["size"])
            saved[op["as"]] = cell.value if (cell is not None and code == 0) else 0
            r = [code, bool(cell is not None and cell.value)]
        elif n == "memFree":
            r = [getattr(L, "cuMemFree" + v2)(ref(op["dptr"]))]
        elif n == "htod":
            data = bytes.fromhex(op["hex"])
            count = op.get("count", len(data))
            src = None if op.get("nullsrc") else C.create_string_buffer(data.ljust(count, b"\x00"), max(count, 1))
            keep.append(src)
            if op.get("async"):
                r = [getattr(L, "cuMemcpyHtoDAsync" + v2)(ref(op["dptr"]), src, count, ref(op.get("stream")))]
            else:
                r = [getattr(L, "cuMemcpyHtoD" + v2)(ref(op["dptr"]), src, count)]
        elif n == "dtoh":
            count = op["count"]
            dst = None if op.get("nulldst") else C.create_string_buffer(b"\xaa" * max(count, 1), max(count, 1))
            if op.get("async"):
                code = getattr(L, "cuMemcpyDtoHAsync" + v2)(dst, ref(op["dptr"]), count, ref(op.get("stream")))
            else:
                code = getattr(L, "cuMemcpyDtoH" + v2)(dst, ref(op["dptr"]), count)
            r = [code, dst.raw.hex() if dst is not None else None]
        elif n == "dtod":
            if op.get("async"):
                r = [getattr(L, "cuMemcpyDtoDAsync" + v2)(ref(op["dst"]), ref(op["src"]), op["count"], ref(op.get("stream")))]
            else:
                r = [getattr(L, "cuMemcpyDtoD" + v2)(ref(op["dst"]), ref(op["src"]), op["count"])]
        elif n == "memset32":
            r = [getattr(L, "cuMemsetD32" + v2)(ref(op["dptr"]), op["value"] & 0xFFFFFFFF, op["count"])]
        elif n == "memset8":
            r = [getattr(L, "cuMemsetD8" + v2)(ref(op["dptr"]), op["value"] & 0xFF, op["count"])]
        elif n in ("streamCreate", "eventCreate"):
            p, cell = out_ptr(op.get("null", False))
            code = (L.cuStreamCreate if n == "streamCreate" else L.cuEventCreate)(p, 0)
            saved[op["as"]] = cell.value if (cell is not None and code == 0 and cell.value) else 0
            r = [code, bool(cell is not None and cell.value)]
        elif n == "streamSync":
            r = [L.cuStreamSynchronize(ref(op.get("stream")))]
        elif n == "streamWait":
            r = [L.cuStreamWaitEvent(ref(op.get("stream")), ref(op.get("event")), 0)]
        elif n == "streamDestroy":
            r = [getattr(L, "cuStreamDestroy" + v2)(ref(op.get("stream")))]
        elif n == "eventRecord":
            r = [L.cuEventRecord(ref(op.get("event")), ref(op.get("stream")))]
        elif n == "eventSync":
            r = [L.cuEventSynchronize(ref(op.get("event")))]
        elif n == "eventElapsed":
            ms = C.c_float()
            code = L.cuEventElapsedTime(None if op.get("null") else C.byref(ms), ref(op.get("start")), ref(op.get("end")))
            # The value is timing-dependent; its sign is not when the records are
            # separated by a "sleep" op (an end recorded first gives a negative time).
            r = [code] + ([("neg" if ms.value < 0 else "pos" if ms.value > 0 else "zero")] if op.get("sign") and code == 0 else [])
        elif n == "sleep":
            time.sleep(op["ms"] / 1000.0)
            r = []
        elif n == "eventDestroy":
            r = [getattr(L, "cuEventDestroy" + v2)(ref(op.get("event")))]
        elif n == "procAddr":
            pfn = C.c_void_p(0x1234)
            status = C.c_int(-7)
            name = op["name"].encode() if op["name"] is not None else None
            pp = None if op.get("nullpfn") else C.byref(pfn)
            if op.get("v2"):
                code = L.cuGetProcAddress_v2(name, pp, 12000, 0, C.byref(status) if op.get("status") else None)
            else:
                code = L.cuGetProcAddress(name, pp, 12000, 0)
            own = d.addr(op["name"]) if op["name"] in ALL_SYMBOLS else -1
            kind = "null" if not pfn.value else ("self" if pfn.value == own else ("untouched" if pfn.value == 0x1234 else "other"))
            r = [code, kind, status.value]
        elif n == "moduleLoadNull":
            mod = C.c_void_p()
            img = C.create_string_buffer(b".version 7.8\n")
            r = [L.cuModuleLoadData(None if op["nullmod"] else C.byref(mod), None if op["nullimg"] else img)]
        elif n == "moduleUnloadNull":
            r = [L.cuModuleUnload(None)]
        elif n == "launchInvalid":
            f = None if op["case"] == "nullf" else C.c_void_p(0x1234)
            grid = (0, 1, 1) if op["case"] == "zerodim" else (1, 1, 1)
            block = (1025, 1, 1) if op["case"] == "bigblock" else (32, 1, 1)
            stream = C.c_void_p(0x1234) if op["case"] == "badstream" else None
            r = [L.cuLaunchKernel(f, *grid, *block, 0, stream, None, None)]
        else:
            raise ValueError(f"unknown op {n}")
        res.append(r)
    return res


def context_scenario() -> list[dict]:
    """Contexts: bad device numbers, double and stale destroys, the current-context stack, the 64-entry table."""
    base = 0x1000C001  # both interposers hand out this handle first
    return [
        {"op": "ctxCreate", "dev": 1}, {"op": "ctxCreate", "dev": -1, "v2": True}, {"op": "ctxGetCurrent"},
        {"op": "ctxCreate"}, {"op": "ctxCreate"}, {"op": "ctxCreate", "v2": True}, {"op": "ctxGetCurrent"},
        {"op": "ctxDestroy", "ctx": base + 1}, {"op": "ctxDestroy", "ctx": base + 1}, {"op": "ctxGetCurrent"},
        {"op": "ctxDestroy", "ctx": base + 2, "v2": True}, {"op": "ctxGetCurrent"},
        {"op": "ctxDestroy", "ctx": base + 2}, {"op": "ctxDestroy", "ctx": base + 63}, {"op": "ctxDestroy", "ctx": base + 64},
        {"op": "ctxDestroy", "ctx": base - 1}, {"op": "ctxCreate"}, {"op": "ctxGetCurrent"},
        {"op": "ctxDestroy", "ctx": base}, {"op": "ctxDestroy", "ctx": base}, {"op": "ctxDestroy", "ctx": base + 1},
        {"op": "ctxGetCurrent"}, *[{"op": "ctxCreate"} for _ in range(66)], {"op": "ctxGetCurrent"},
    ]


def core_scenarios() -> list[tuple[str, list[dict]]]:
    fixed = [
        {"op": "init", "flags": 1}, {"op": "init", "flags": 0}, {"op": "init", "flags": 0},
        {"op": "devCount"}, {"op": "devCount", "null": True}, {"op": "devGet", "ordinal": 0}, {"op": "devGet", "ordinal": 1},
        {"op": "devGet", "ordinal": 0, "null": True},
        *[{"op": "devName", "len": n} for n in (0, -3, 1, 2, 10, 54, 55, 56, 80)], {"op": "devName", "len": 10, "null": True},
        *[{"op": "devAttr", "attr": a} for a in (16, 34, 10, 39, 75, 76, 0, 1, 999, -1)], {"op": "devAttr", "attr": 16, "null": True},
        {"op": "ctxCreate"}, {"op": "ctxCreate", "v2": True}, {"op": "ctxCreate", "null": True}, {"op": "ctxDestroy"},
        {"op": "ctxDestroy", "v2": True, "ctx": 5}, {"op": "ctxGetCurrent"}, {"op": "ctxGetCurrent", "null": True}, {"op": "ctxSync"},
        {"op": "memAlloc", "size": 0, "as": "z"}, {"op": "memAlloc", "size": 2**64 - 255, "as": "huge"},
        {"op": "memAlloc", "size": 100, "as": "a", "null": True}, {"op": "memAlloc", "size": 100, "as": "a"},
        {"op": "memAlloc", "size": 1, "as": "b", "v2": True}, {"op": "memAlloc", "size": 256, "as": "c"},
        {"op": "htod", "dptr": "$a", "hex": "00112233445566778899"}, {"op": "htod", "dptr": "$a+95", "hex": "aabbccddee"},
        {"op": "htod", "dptr": "$a+96", "hex": "aabbccddee"}, {"op": "htod", "dptr": "$a+100", "hex": "01"},
        {"op": "htod", "dptr": "$a", "hex": "", "count": 0}, {"op": "htod", "dptr": 0, "hex": "01"},
        {"op": "htod", "dptr": "$a", "hex": "01", "nullsrc": True}, {"op": "htod", "dptr": 12345, "hex": "01"},
        {"op": "dtoh", "dptr": "$a", "count": 100}, {"op": "dtoh", "dptr": "$a+90", "count": 11},
        {"op": "dtoh", "dptr": "$a", "count": 4, "nulldst": True}, {"op": "dtoh", "dptr": "$b", "count": 1, "v2": True},
        {"op": "dtod", "dst": "$c", "src": "$a", "count": 100}, {"op": "dtod", "dst": "$c+200", "src": "$a", "count": 57},
        {"op": "dtod", "dst": "$a+1", "src": "$a", "count": 50}, {"op": "dtod", "dst": 0, "src": "$a", "count": 1},
        {"op": "dtoh", "dptr": "$c", "count": 256}, {"op": "dtoh", "dptr": "$a", "count": 100},
        {"op": "memset32", "dptr": "$c+1", "value": 0xDEADBEEF, "count": 63}, {"op": "memset32", "dptr": "$c", "value": 1, "count": 65},
        {"op": "memset32", "dptr": "$c", "value": 1, "count": 2**62}, {"op": "memset8", "dptr": "$a+3", "value": 0x5A, "count": 97},
        {"op": "memset8", "dptr": "$a+3", "value": 0x5A, "count": 98, "v2": True}, {"op": "memset8", "dptr": 0, "value": 1, "count": 1},
        {"op": "dtoh", "dptr": "$c", "count": 256}, {"op": "dtoh", "dptr": "$a", "count": 100},
        {"op": "streamCreate", "as": "s1"}, {"op": "streamCreate", "as": "s2"}, {"op": "streamCreate", "as": "x", "null": True},
        {"op": "eventCreate", "as": "e1"}, {"op": "eventCreate", "as": "e2"},
        {"op": "htod", "dptr": "$b", "hex": "7f", "async": True, "stream": "$s1"},
        {"op": "htod", "dptr": "$b", "hex": "7f", "async": True, "stream": "$s1+1"},
        {"op": "htod", "dptr": "$b", "hex": "7e", "async": True, "stream": None, "v2": True},
        {"op": "dtoh", "dptr": "$b", "count": 1, "async": True, "stream": "$s2"}, {"op": "dtoh", "dptr": "$b", "count": 1, "async": True, "stream": 0x1234},
        {"op": "dtod", "dst": "$c", "src": "$b", "count": 1, "async": True, "stream": "$s2"},
        {"op": "streamSync", "stream": "$s1"}, {"op": "streamSync", "stream": None}, {"op": "streamSync", "stream": "$e1"},
        {"op": "streamWait", "stream": "$s1", "event": "$e1"}, {"op": "streamWait", "stream": None, "event": "$e1"},
        {"op": "streamWait", "stream": "$s1", "event": None}, {"op": "streamWait", "stream": "$s1", "event": "$s1"},
        {"op": "eventElapsed", "start": "$e1", "end": "$e2"}, {"op": "eventRecord", "event": "$e1", "stream": "$s1"},
        {"op": "eventRecord", "event": "$e2", "stream": None}, {"op": "eventRecord", "event": "$e2", "stream": "$s1+32"},
        {"op": "eventElapsed", "start": "$e1", "end": "$e2"}, {"op": "eventElapsed", "start": "$e1", "end": "$e2", "null": True},
        {"op": "eventSync", "event": "$e1"}, {"op": "eventSync", "event": None}, {"op": "eventSync", "event": "$e1+4"},
        {"op": "streamDestroy", "stream": "$s1"}, {"op": "streamDestroy", "stream": "$s1"}, {"op": "streamDestroy", "stream": None},
        {"op": "streamSync", "stream": "$s1"}, {"op": "streamDestroy", "stream": "$s2", "v2": True},
        {"op": "eventDestroy", "event": "$e1"}, {"op": "eventDestroy", "event": "$e1"}, {"op": "eventDestroy", "event": "$e2", "v2": True},
        {"op": "eventRecord", "event": "$e1", "stream": None},
        {"op": "memFree", "dptr": "$a+1"}, {"op": "memFree", "dptr": "$a"}, {"op": "memFree", "dptr": "$a"},
        {"op": "memFree", "dptr": 0}, {"op": "memFree", "dptr": "$b", "v2": True}, {"op": "dtoh", "dptr": "$a", "count": 1},
        *[{"op": "procAddr", "name": s} for s in ALL_SYMBOLS],
        *[{"op": "procAddr", "name": s, "v2": True, "status": True} for s in ("cuInit", "cuMemAlloc_v2", "cuNotAThing", "ctLastTargetCode")],
        {"op": "procAddr", "name": "cuNotAThing"}, {"op": "procAddr", "name": None}, {"op": "procAddr", "name": "cuInit", "nullpfn": True},
        {"op": "procAddr", "name": "cuInit", "v2": True, "status": False},
        {"op": "moduleLoadNull", "nullmod": True, "nullimg": False}, {"op": "moduleLoadNull", "nullmod": False, "nullimg": True},
        {"op": "moduleUnloadNull"},
        *[{"op": "launchInvalid", "case": c} for c in ("nullf", "zerodim", "bigblock", "badstream")],
    ]
    capacity = [{"op": "init", "flags": 0}]
    capacity += [{"op": "memAlloc", "size": 1 + (i % 7), "as": f"m{i}"} for i in range(1026)]
    capacity += [{"op": "memFree", "dptr": f"$m{i}"} for i in range(0, 1026, 3)]
    capacity += [{"op": "memAlloc", "size": 8, "as": f"r{i}"} for i in range(345)]
    capacity += [{"op": "streamCreate", "as": f"s{i}"} for i in range(258)] + [{"op": "streamDestroy", "stream": "$s5"},
                                                                              {"op": "streamCreate", "as": "s_again"}]
    capacity += [{"op": "eventCreate", "as": f"e{i}"} for i in range(258)] + [{"op": "eventDestroy", "event": "$e9"},
                                                                             {"op": "eventCreate", "as": "e_again"}]
    # End event recorded before the start: the real driver reports a negative time.
    elapsed_order = [
        {"op": "init", "flags": 0}, {"op": "eventCreate", "as": "e1"}, {"op": "eventCreate", "as": "e2"},
        {"op": "eventRecord", "event": "$e2", "stream": None}, {"op": "sleep", "ms": 5},
        {"op": "eventRecord", "event": "$e1", "stream": None},
        {"op": "eventElapsed", "start": "$e1", "end": "$e2", "sign": True},
        {"op": "eventElapsed", "start": "$e2", "end": "$e1", "sign": True},
        {"op": "eventElapsed", "start": "$e1", "end": "$e1", "sign": True},
    ]
    out = [("core_fixed", fixed), ("core_capacity", capacity), ("core_elapsed_order", elapsed_order),
           ("core_contexts", context_scenario())]
    for seed in range(40):
        rnd = random.Random(1000 + seed)
        ops: list[dict] = [{"op": "init", "flags": 0}] if rnd.random() < 0.9 else []
        allocs: list[tuple[str, int]] = []
        streams: list[str] = []
        events: list[str] = []
        for i in range(120):
            k = rnd.random()

            def dref():
                if allocs and rnd.random() < 0.85:
                    name, size = rnd.choice(allocs)
                    off = rnd.choice([0, 0, rnd.randrange(0, size + 1), size, size + 3])
                    return f"${name}+{off}" if off else f"${name}"
                return rnd.choice([0, 1, 4096])

            def sref():
                if streams and rnd.random() < 0.6:
                    s = rnd.choice(streams)
                    return rnd.choice([f"${s}", f"${s}", f"${s}+1"])
                return rnd.choice([None, None, 0x1234])

            def eref():
                return f"${rnd.choice(events)}" if events and rnd.random() < 0.8 else rnd.choice([None, 0x1234])

            if k < 0.15 or not allocs:
                size = rnd.choice([1, 3, 16, 64, 255, 256, 257, 0])
                ops.append({"op": "memAlloc", "size": size, "as": f"a{i}", "v2": rnd.random() < 0.3})
                if size:
                    allocs.append((f"a{i}", size))
            elif k < 0.20:
                d = dref()
                ops.append({"op": "memFree", "dptr": d, "v2": rnd.random() < 0.3})
                # A freed pointer may be reused by the next malloc, and which
                # address the heap hands back differs between processes, so later
                # ops never touch it (use-after-free is undefined in the C original).
                allocs = [(n, s) for n, s in allocs if d != f"${n}"]
            elif k < 0.35:
                data = bytes(rnd.randrange(256) for _ in range(rnd.randrange(0, 40))).hex()
                ops.append({"op": "htod", "dptr": dref(), "hex": data, "async": rnd.random() < 0.3, "stream": sref(), "v2": rnd.random() < 0.3})
            elif k < 0.50:
                ops.append({"op": "dtoh", "dptr": dref(), "count": rnd.randrange(0, 40), "async": rnd.random() < 0.3, "stream": sref()})
            elif k < 0.58:
                ops.append({"op": "dtod", "dst": dref(), "src": dref(), "count": rnd.randrange(0, 40), "async": rnd.random() < 0.3,
                            "stream": sref()})
            elif k < 0.66:
                ops.append({"op": rnd.choice(["memset32", "memset8"]), "dptr": dref(), "value": rnd.randrange(2**32),
                            "count": rnd.randrange(0, 20)})
            elif k < 0.72:
                streams.append(f"s{i}")
                ops.append({"op": "streamCreate", "as": f"s{i}"})
            elif k < 0.78:
                events.append(f"e{i}")
                ops.append({"op": "eventCreate", "as": f"e{i}"})
            elif k < 0.84:
                ops.append({"op": "eventRecord", "event": eref(), "stream": sref()})
            elif k < 0.88:
                ops.append({"op": rnd.choice(["streamSync", "streamDestroy"]), "stream": sref()})
            elif k < 0.92:
                ops.append({"op": rnd.choice(["eventSync", "eventDestroy"]), "event": eref()})
            elif k < 0.96:
                ops.append({"op": "eventElapsed", "start": eref(), "end": eref()})
            else:
                ops.append({"op": "streamWait", "stream": sref(), "event": eref()})
        for name, size in allocs:
            ops.append({"op": "dtoh", "dptr": f"${name}", "count": size})
        out.append((f"core_random_{seed:02d}", ops))
    return out


# ---------------------------------------------------------------- modules (Rust DLL vs Python driver)

LAUNCHES = [((1, 1, 1), (32, 1, 1)), ((2, 3, 1), (8, 4, 2)), ((1, 1, 1), (1025, 1, 1)), ((1, 1, 1), (32, 1, 1))]


def module_scenario(corpus: Path, manifest: list[dict]) -> list[dict]:
    sys.path.insert(0, str(HERE))
    from runtime_scripts import ptx_names  # noqa: E402
    from cuda_translator.frontend.fatbin_unpacker import unpack_ptx_source  # noqa: E402

    ops: list[dict] = []
    for i, c in enumerate(manifest):
        if c["kind"] not in ("ptx", "image"):
            continue
        path = corpus / c["file"]
        data = path.read_bytes() + b"\x00" * PAD
        seen = c_visible_image(data)
        try:
            text = unpack_ptx_source(seen)
        except Exception:  # noqa: BLE001
            text = ""
        kernels, consts = ptx_names(text)
        m = f"m{i}"
        ops.append({"op": "modLoad", "file": str(path), "as": m})
        for g in consts + ["no_such_global"]:
            ops.append({"op": "modGetGlobal", "module": m, "name": g})
        for j, k in enumerate(kernels[:3] + ["no_such_kernel"]):
            f = f"f{i}_{j}"
            ops.append({"op": "modGetFunction", "module": m, "name": k, "as": f})
            for grid, block in LAUNCHES:
                ops.append({"op": "launch", "f": f, "grid": list(grid), "block": list(block)})
        if i % 2 == 0:
            # Unload every other module, then use it and its first function again.
            grid, block = LAUNCHES[0]
            ops += [{"op": "modUnload", "module": m},
                    {"op": "launch", "f": f"f{i}_0", "grid": list(grid), "block": list(block)},
                    {"op": "modGetGlobal", "module": m, "name": "no_such_global"},
                    {"op": "modUnload", "module": m}]
    ops.append({"op": "modUnload", "module": None})
    ops.append({"op": "modGetFunction", "module": None, "name": "x", "as": "nf"})
    ops.append({"op": "modGetGlobal", "module": None, "name": "x"})
    return ops


def run_modules_dll(d: Dll, ops: list[dict]) -> list:
    L = d.lib
    L.cuInit(0)
    saved: dict[str, int] = {}
    keep = []
    res = []
    for op in ops:
        n = op["op"]
        if n == "modLoad":
            data = Path(op["file"]).read_bytes() + b"\x00" * PAD
            buf = C.create_string_buffer(data, len(data))
            keep.append(buf)
            mod = C.c_void_p()
            code = L.cuModuleLoadData(C.byref(mod), buf)
            saved[op["as"]] = mod.value if code == 0 else 0
            res.append([code])
        elif n == "modGetFunction":
            f = C.c_void_p()
            code = L.cuModuleGetFunction(C.byref(f), saved.get(op["module"]) if op["module"] else None, op["name"].encode())
            saved[op["as"]] = f.value if code == 0 else 0
            res.append([code])
        elif n == "modGetGlobal":
            dptr, size = C.c_size_t(), C.c_size_t()
            code = L.cuModuleGetGlobal(C.byref(dptr), C.byref(size), saved.get(op["module"]) if op["module"] else None, op["name"].encode())
            content = ""
            if code == 0:
                buf = C.create_string_buffer(size.value)
                L.cuMemcpyDtoH(buf, dptr.value, size.value)
                content = buf.raw.hex()
            res.append([code, size.value, content])
        elif n == "modUnload":
            res.append([L.cuModuleUnload(saved.get(op["module"]) if op["module"] else None)])
        elif n == "launch":
            f = saved.get(op["f"]) or None
            code = L.cuLaunchKernel(f, *op["grid"], *op["block"], 0, None, None, None)
            res.append([code, d.last_code() if code == 0 else None])
    return res


def run_modules_python(ops: list[dict], target: str) -> list:
    sys.path.insert(0, str(REPO))
    from cuda_translator.runtime.driver_api import CUDADriverRuntime  # noqa: E402

    rt = CUDADriverRuntime(target_backend=target)
    rt.cuInit(0)
    saved: dict[str, object] = {}
    res = []
    for op in ops:
        n = op["op"]
        if n == "modLoad":
            image = c_visible_image(Path(op["file"]).read_bytes() + b"\x00" * PAD)
            try:
                code, mid = rt.cuModuleLoadData(image)
            except Exception:  # noqa: BLE001 -- cannot cross the C ABI; the DLL reports INVALID_IMAGE
                code, mid = 200, None
            saved[op["as"]] = mid
            res.append([code])
        elif n == "modGetFunction":
            mid = saved.get(op["module"]) if op["module"] else None
            code, k = rt.cuModuleGetFunction(mid if mid is not None else 0, op["name"])
            saved[op["as"]] = k
            res.append([code])
        elif n == "modGetGlobal":
            mid = saved.get(op["module"]) if op["module"] else None
            code, dptr, size = rt.cuModuleGetGlobal(mid if mid is not None else 0, op["name"])
            content = bytes(rt.allocations[dptr].buffer[:size]).hex() if code == 0 else ""
            res.append([code, size if code == 0 else 0, content])
        elif n == "modUnload":
            mid = saved.get(op["module"]) if op["module"] else None
            res.append([rt.cuModuleUnload(mid if mid is not None else 0)])
        elif n == "launch":
            k = saved.get(op["f"])
            code = rt.cuLaunchKernel(k, tuple(op["grid"]), tuple(op["block"]), [], execute_host_sim=False, stream=0)
            res.append([code, rt.last_target_code if code == 0 else None])
    return res


def main() -> int:
    dll_path, scen_path, out_path = sys.argv[1:4]
    scen = json.loads(Path(scen_path).read_text(encoding="utf-8"))
    d = Dll(dll_path)
    res = run_core(d, scen["ops"]) if scen["kind"] == "core" else run_modules_dll(d, scen["ops"])
    Path(out_path).write_text(json.dumps(res), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
