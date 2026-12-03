"""Differential test of the runtime port (Phase 2).

Part A, driver logic: every op script from runtime_scripts.py runs through
the Python `CUDADriverRuntime` (in-process, runtime_runner.py) and the Rust
`runtime::driver::Driver` (`ct-diff runtime`). The JSON results must be equal:
return codes, handles, device pointers, host buffers, generated target code,
QMD cache contents and the final state (allocation bytes, queues, events).

Part B, C ABI (abi_driver.py): the Rust `cuda_translator_interposer` DLL is
compared in two ways:
- against `interceptor.c` compiled with clang, on every call whose behaviour
  is meant to be unchanged: return codes, out-values, memory contents and
  stdout bytes;
- against the Python driver, on module loads, lookups, globals and launch
  target code. That is the behaviour the DLL adopts from `driver_api.py`.

Usage: python rust/difftest/run_runtime_diff.py [--no-build] [--parts A,B]
Exit code 0 only if every comparison matched.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUST = REPO / "rust"
# CT_DIFF_WORK / CT_RUST_BIN override the work and binary folders, e.g. to run
# the harness on Linux (WSL) against a cross-compiled build.
WORK = Path(os.environ["CT_DIFF_WORK"]) / "runtime" if os.environ.get("CT_DIFF_WORK") else RUST / "target" / "difftest" / "runtime"
BIN = Path(os.environ["CT_RUST_BIN"]) if os.environ.get("CT_RUST_BIN") else RUST / "target" / "release"
CORPUS = (Path(os.environ["CT_DIFF_WORK"]) if os.environ.get("CT_DIFF_WORK") else RUST / "target" / "difftest") / "corpus"
EXE = ".exe" if os.name == "nt" else ""
CT_DIFF = BIN / f"ct-diff{EXE}"
RS_DLL = BIN / ("cuda_translator_interposer.dll" if os.name == "nt" else "libcuda_translator_interposer.so")
C_DLL = WORK / ("interceptor_c.dll" if os.name == "nt" else "libinterceptor_c.so")

sys.path.insert(0, str(HERE))
import runtime_runner  # noqa: E402
import runtime_scripts  # noqa: E402


def first_difference(a, b, path="") -> str:
    if type(a) is not type(b):
        return f"{path}: {str(a)[:120]!r} vs {str(b)[:120]!r}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                return first_difference(a.get(k), b.get(k), f"{path}.{k}")
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return first_difference(x, y, f"{path}[{i}]")
    return f"{path}: {str(a)[:120]!r} vs {str(b)[:120]!r}"


def part_a(jobs: int) -> tuple[int, list[str]]:
    manifest = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))["cases"]
    scripts = runtime_scripts.basics() + runtime_scripts.random_memory_scripts(150) + runtime_scripts.module_scripts(CORPUS, manifest)
    sdir = WORK / "scripts"
    sdir.mkdir(parents=True, exist_ok=True)

    def one(item):
        name, script = item
        sp = sdir / f"{name}.json"
        sp.write_text(json.dumps(script), encoding="utf-8")
        out = sdir / f"{name}.rs.json"
        p = subprocess.run([str(CT_DIFF), "runtime", str(sp), str(out)], capture_output=True, text=True)
        if p.returncode != 0:
            return name, f"ct-diff failed: {p.stderr.strip()[:300]}"
        rs = json.loads(out.read_text(encoding="utf-8"))
        return name, rs

    # Python side runs in this process (it is the reference); Rust side in parallel subprocesses.
    py_results = {name: runtime_runner.run_script(script, REPO) for name, script in scripts}
    failures = []
    with cf.ThreadPoolExecutor(jobs) as ex:
        for name, rs in ex.map(one, scripts):
            if isinstance(rs, str):
                failures.append(f"{name}: {rs}")
            elif rs != py_results[name]:
                failures.append(f"{name}: {first_difference(py_results[name], rs)}")
    return len(scripts), failures


def build_c_reference() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    src = REPO / "cuda_translator" / "runtime" / "interceptor.c"
    if C_DLL.exists() and C_DLL.stat().st_mtime > src.stat().st_mtime:
        return
    cc = os.environ.get("CC") or ("clang" if shutil.which("clang") else "gcc")
    cmd = [cc, "-shared", "-O1", "-o", str(C_DLL), str(src)]
    if os.name != "nt":
        cmd[1:1] = ["-fPIC", "-pthread"]
    subprocess.run(cmd, check=True)


def part_b(jobs: int) -> tuple[int, list[str]]:
    build_c_reference()
    import abi_driver

    manifest = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))["cases"]
    core = abi_driver.core_scenarios()
    failures: list[str] = []
    comparisons = 0

    def run_dll(dll: Path, scenario_file: Path, out: Path, env_target: str | None = None):
        env = dict(os.environ)
        if env_target:
            env["CUDA_TRANSLATOR_TARGET"] = env_target
        p = subprocess.run([sys.executable, str(HERE / "abi_driver.py"), str(dll), str(scenario_file), str(out)],
                           capture_output=True, env=env)
        return p.returncode, p.stdout, p.stderr

    sdir = WORK / "abi"
    sdir.mkdir(parents=True, exist_ok=True)

    def one_core(item):
        name, ops = item
        sf = sdir / f"{name}.json"
        sf.write_text(json.dumps({"kind": "core", "ops": ops}), encoding="utf-8")
        res = {}
        for tag, dll in (("c", C_DLL), ("rs", RS_DLL)):
            out = sdir / f"{name}.{tag}.json"
            code, so, se = run_dll(dll, sf, out)
            res[tag] = (code, so, se, json.loads(out.read_text(encoding="utf-8")) if out.exists() and code == 0 else None)
        c, r = res["c"], res["rs"]
        if c[0] != 0 or r[0] != 0:
            return f"{name}: driver failed (c={c[0]}, rs={r[0]}): {(c[2] + r[2]).decode(errors='replace')[-300:]}"
        if c[1] != r[1]:
            return f"{name}: stdout differs: {c[1]!r} vs {r[1]!r}"
        if c[3] != r[3]:
            return f"{name}: {first_difference(c[3], r[3])}"
        return None

    with cf.ThreadPoolExecutor(jobs) as ex:
        for f in ex.map(one_core, core):
            comparisons += 1
            if f:
                failures.append(f)

    # Module behaviour: Rust DLL vs the Python driver, one process per target.
    for target in runtime_scripts.TARGETS:
        scen = abi_driver.module_scenario(CORPUS, manifest)
        sf = sdir / f"modules_{target}.json"
        sf.write_text(json.dumps({"kind": "modules", "ops": scen}), encoding="utf-8")
        out = sdir / f"modules_{target}.rs.json"
        code, so, se = run_dll(RS_DLL, sf, out, env_target=target)
        if code != 0:
            failures.append(f"modules_{target}: driver failed: {se.decode(errors='replace')[-400:]}")
            continue
        rs = json.loads(out.read_text(encoding="utf-8"))
        py = abi_driver.run_modules_python(scen, target)
        for i, (a, b) in enumerate(zip(py, rs)):
            comparisons += 1
            if a != b:
                failures.append(f"modules_{target}[{i}] {scen[i].get('op')} {scen[i].get('file', scen[i].get('name', ''))}: "
                                f"{first_difference(a, b)}")
        if len(py) != len(rs):
            failures.append(f"modules_{target}: {len(py)} vs {len(rs)} results")
    return comparisons, failures


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--parts", default="A,B")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()
    if not args.no_build:
        subprocess.run(["cargo", "build", "--release", "--workspace", "--quiet"], cwd=RUST, check=True)
    subprocess.run([sys.executable, str(HERE / "build_corpus.py"), str(CORPUS)], cwd=REPO, check=True, capture_output=True)
    total_fail = 0
    for part in args.parts.split(","):
        n, failures = part_a(args.jobs) if part == "A" else part_b(args.jobs)
        label = "A driver op scripts" if part == "A" else "B C ABI comparisons"
        print(f"Part {label}: {n} compared, {len(failures)} mismatches")
        for f in failures[:20]:
            print(f"  MISMATCH {f}")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more")
        total_fail += len(failures)
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
