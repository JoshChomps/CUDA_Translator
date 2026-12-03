"""Differential test: Python reference vs Rust port, byte for byte.

For every corpus case (see build_corpus.py) this runs the same command through
both implementations and requires identical results:

* ptx / bad / truncated inputs, 8 CLI runs each:
    translate -t {vulkan,hip,tpu} x {optimize, --no-opt} -o FILE   (6 runs)
    translate -t hip   (code printed to stdout)                    (1 run)
    inspect                                                         (1 run)
  compared: exit code, stdout bytes, the generated file's bytes, and the
  final stderr line (Python's `ExceptionType: message`; the Rust prints only
  that line, not a traceback).
* images: `unpack_ptx_source(bytes)` (Python, in-process) vs `ct-diff unpack`:
  the returned PTX bytes, or the exception line.
* asm sources: `extract_inline_ptx_kernel` vs `ct-diff inline-asm`.
* cli: argv vectors exercising usage errors, help, missing / directory
  inputs and a long module name; compared after replacing the program name
  (`cli.py` vs `cuda-translator-rs`).

Python runs with COLUMNS=4096 and PYTHONIOENCODING=utf-8 so `rich`/`argparse`
do not wrap and print UTF-8. Python results are cached under
rust/target/difftest/pycache keyed by input bytes, arguments and a hash of the
Python sources, so re-runs (e.g. the deliberate-break check) only re-run Rust.

Usage: python rust/difftest/run_diff.py [--kinds ptx,bad,...] [--jobs N] [--no-build]
Exit code 0 only if every comparison matched.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUST = REPO / "rust"
# CT_DIFF_WORK / CT_RUST_BIN override the work and binary folders, e.g. to run
# the harness on Linux (WSL) against a cross-compiled build.
# CT_DIFF_WORK must be inside the repository (the CLI runs get paths relative to it).
WORK = Path(os.environ["CT_DIFF_WORK"]).resolve() if os.environ.get("CT_DIFF_WORK") else RUST / "target" / "difftest"
BIN = Path(os.environ["CT_RUST_BIN"]) if os.environ.get("CT_RUST_BIN") else RUST / "target" / "release"
CORPUS = WORK / "corpus"
EXE = ".exe" if os.name == "nt" else ""
RUST_CLI = BIN / f"cuda-translator-rs{EXE}"
CT_DIFF = BIN / f"ct-diff{EXE}"
PY_ENV = dict(os.environ, COLUMNS="4096", PYTHONIOENCODING="utf-8")

sys.path.insert(0, str(REPO))


def python_source_hash() -> str:
    h = hashlib.sha256(sys.platform.encode())  # Windows and Linux outputs differ (newlines, boxes)
    for p in sorted((REPO / "cuda_translator").rglob("*.py")):
        h.update(p.relative_to(REPO).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def last_line(b: bytes) -> str:
    lines = [ln for ln in b.decode("utf-8", "replace").replace("\r\n", "\n").split("\n") if ln.strip()]
    return lines[-1] if lines else ""


def run(cmd: list[str], env=None) -> tuple[int, bytes, bytes]:
    p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True)
    return p.returncode, p.stdout, p.stderr


class Cache:
    def __init__(self, root: Path, salt: str):
        self.root = root / salt
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, *parts: bytes | str) -> Path:
        h = hashlib.sha256()
        for p in parts:
            h.update(p if isinstance(p, bytes) else p.encode())
            h.update(b"\0")
        return self.root / h.hexdigest()

    def get(self, k: Path):
        f = k.with_suffix(".json")
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    def put(self, k: Path, val) -> None:
        # A Windows NTSTATUS exit code (e.g. 0xC0000142, the process could not
        # start under load) is not a Python result; caching it would replay the
        # failure on every later run.
        if isinstance(val, dict) and isinstance(val.get("code"), int) and val["code"] >= 0xC0000000:
            return
        k.with_suffix(".json").write_text(json.dumps(val), encoding="utf-8")


def cli_compare(case_id: str, argv: list[str], out_rel: str | None, cache: Cache, input_bytes: bytes) -> dict:
    """Run argv through both CLIs; argv may contain the token OUT for the output path."""
    out_path = REPO / out_rel if out_rel else None
    real = [out_rel if a == "OUT" else a for a in argv]
    key = cache.key(input_bytes, json.dumps(real))
    py = cache.get(key)
    if py is None:
        if out_path and out_path.exists():
            out_path.unlink()
        code, so, se = run([sys.executable, "-m", "cuda_translator.cli", *real], env=PY_ENV)
        file_bytes = out_path.read_bytes().hex() if out_path and out_path.exists() else None
        py = {"code": code, "stdout": so.hex(), "stderr_last": last_line(se), "stderr": se.hex(), "file": file_bytes}
        cache.put(key, py)
    if out_path and out_path.exists():
        out_path.unlink()
    code, so, se = run([str(RUST_CLI), *real])
    file_bytes = out_path.read_bytes().hex() if out_path and out_path.exists() else None
    if out_path and out_path.exists():
        out_path.unlink()
    rs = {"code": code, "stdout": so.hex(), "stderr_last": last_line(se), "stderr": se.hex(), "file": file_bytes}
    problems = []
    if py["code"] != rs["code"]:
        problems.append(f"exit code {py['code']} vs {rs['code']}")
    py_out = bytes.fromhex(py["stdout"]).replace(b"cli.py", b"cuda-translator-rs")
    if py_out != bytes.fromhex(rs["stdout"]):
        problems.append("stdout differs")
    if py["code"] == 2:  # argparse: compare the whole stderr
        if bytes.fromhex(py["stderr"]).replace(b"cli.py", b"cuda-translator-rs") != bytes.fromhex(rs["stderr"]):
            problems.append("stderr differs")
    elif py["stderr_last"] != rs["stderr_last"]:
        problems.append("error line differs")
    if py["file"] != rs["file"]:
        problems.append("output file differs")
    return {"id": case_id, "argv": real, "ok": not problems, "problems": problems, "py": py, "rs": rs}


def lib_compare(case_id: str, kind: str, src: Path, kernel: str | None, cache: Cache) -> dict:
    data = src.read_bytes()
    key = cache.key(kind, data, kernel or "")
    py = cache.get(key)
    if py is None:
        from cuda_translator.frontend.fatbin_unpacker import extract_inline_ptx_kernel, unpack_ptx_source

        try:
            if kind == "image":
                text = unpack_ptx_source(data)
            else:
                text = extract_inline_ptx_kernel(data.decode("utf-8"), kernel_name=kernel)
            py = {"ok": True, "out": text.encode("utf-8").hex()}
        except Exception as e:  # noqa: BLE001 -- any exception is a comparable outcome
            py = {"ok": False, "out": traceback.format_exception_only(type(e), e)[-1].rstrip("\n")}
        cache.put(key, py)
    out = WORK / "ct_out" / f"{case_id.replace('/', '_')}.ptx"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    cmd = [str(CT_DIFF), "unpack", str(src), str(out)] if kind == "image" else [str(CT_DIFF), "inline-asm", str(src), kernel, str(out)]
    code, so, se = run(cmd)
    if code == 0:
        rs = {"ok": True, "out": out.read_bytes().hex()}
    elif code == 1:
        rs = {"ok": False, "out": so.decode("utf-8").rstrip("\r\n")}
    else:
        rs = {"ok": None, "out": se.decode("utf-8", "replace")}
    ok = py == rs
    return {"id": case_id, "ok": ok, "problems": [] if ok else ["result differs"], "py": py, "rs": rs}


def cli_cases(manifest: list[dict]) -> list[tuple[str, list[str], str | None, bytes]]:
    jobs = []
    for c in manifest:
        if c["kind"] not in ("ptx", "bad", "truncated"):
            continue
        rel = (CORPUS / c["file"]).relative_to(REPO).as_posix()
        data = (CORPUS / c["file"]).read_bytes()
        stem = c["file"].replace("/", "_")
        for target in ("vulkan", "hip", "tpu"):
            for opt in ("-O", "--no-opt"):
                out_rel = (WORK / "out" / f"{stem}.{target}{opt}.txt").relative_to(REPO).as_posix()
                jobs.append((f"{c['kind']}:{c['file']}:{target}:{opt}", ["translate", rel, "-t", target, opt, "-o", "OUT"], out_rel, data))
        jobs.append((f"{c['kind']}:{c['file']}:stdout", ["translate", rel, "-t", "hip"], None, data))
        jobs.append((f"{c['kind']}:{c['file']}:inspect", ["inspect", rel], None, data))
    return jobs


def argv_cases() -> list[tuple[str, list[str], str | None, bytes]]:
    bench = "benchmarks/kernels/vector_add.ptx"
    long_name = WORK / "corpus" / ("k_" + "very_long_module_name_" * 4 + "end.ptx")
    shutil.copyfile(REPO / bench, long_name)
    long_rel = long_name.relative_to(REPO).as_posix()
    vectors = [
        [], ["-h"], ["--help"], ["--he"], ["-hx"], ["foo"], ["--bogus"], ["--bogus", "translate", bench],
        ["translate"], ["translate", "-h"], ["inspect", "-h"], ["inspect"], ["inspect", "a", "b"],
        ["translate", bench, "-t", "cuda"], ["translate", bench, "-o"], ["translate", bench, "--foo"],
        ["translate", bench, "--o", "x"], ["translate", bench, "--tar", "hip"], ["translate", bench, "-thip", "--no-opt", "-O"],
        ["translate", bench, "--target=tpu"], ["translate", bench, "--optimize=yes"], ["translate", bench, "-Ox"],
        ["translate", bench, "-Oh"], ["translate", bench, "-t"], ["translate", bench, "-t", "-5"], ["translate", "-5"],
        ["translate", "missing_file.ptx"], ["inspect", "missing_file.ptx"], ["translate", "nope/../missing.ptx", "-o", "x/y.txt"],
        ["translate", "benchmarks/kernels"], ["inspect", "benchmarks/kernels"], ["translate", "--", bench],
        ["translate", bench, "extra1", "extra2"], ["inspect", long_rel], ["translate", long_rel, "-t", "tpu"],
        ["translate", "./benchmarks//kernels/./warp_shuffle.ptx", "-t", "vulkan", "-o", "OUT"],
    ]
    jobs = []
    for i, v in enumerate(vectors):
        out_rel = (WORK / "out" / f"argv_{i}.txt").relative_to(REPO).as_posix() if "OUT" in v else None
        jobs.append((f"cli:{i}:{' '.join(v)}", v, out_rel, b"argv"))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="ptx,bad,truncated,image,asm,cli")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--report", default=str(WORK / "report.json"))
    args = ap.parse_args()
    kinds = set(args.kinds.split(","))

    if not args.no_build:
        subprocess.run(["cargo", "build", "--release", "--workspace", "--quiet"], cwd=RUST, check=True)
    subprocess.run([sys.executable, str(RUST / "difftest" / "build_corpus.py"), str(CORPUS)], cwd=REPO, check=True, capture_output=True)
    (WORK / "out").mkdir(parents=True, exist_ok=True)
    manifest = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))["cases"]
    cache = Cache(WORK / "pycache", python_source_hash())

    cli_jobs = [j for j in cli_cases(manifest) if j[0].split(":")[0] in kinds]
    if "cli" in kinds:
        cli_jobs += argv_cases()
    lib_jobs = [(f"{c['kind']}:{c['file']}", c["kind"], CORPUS / c["file"], c.get("kernel_name")) for c in manifest if c["kind"] in ("image", "asm") and c["kind"] in kinds]

    results = []
    with cf.ThreadPoolExecutor(args.jobs) as ex:
        futs = [ex.submit(cli_compare, cid, argv, out, cache, data) for cid, argv, out, data in cli_jobs]
        futs += [ex.submit(lib_compare, cid, kind, src, kernel, cache) for cid, kind, src, kernel in lib_jobs]
        for f in cf.as_completed(futs):
            results.append(f.result())

    by_kind: dict[str, list[int]] = {}
    for r in results:
        k = r["id"].split(":")[0]
        tot = by_kind.setdefault(k, [0, 0])
        tot[0] += 1
        tot[1] += 0 if r["ok"] else 1
    inputs = {k: sum(1 for c in manifest if c["kind"] == k) for k in ("ptx", "bad", "truncated", "image", "asm")}
    failed = [r for r in results if not r["ok"]]
    Path(args.report).write_text(json.dumps({"by_kind": by_kind, "inputs": inputs, "failures": failed}, indent=1), encoding="utf-8")

    print(f"{'kind':<10} {'inputs':>7} {'comparisons':>12} {'mismatches':>11}")
    for k in ("ptx", "bad", "truncated", "image", "asm", "cli"):
        if k in by_kind:
            n_in = inputs.get(k, by_kind[k][0])
            print(f"{k:<10} {n_in:>7} {by_kind[k][0]:>12} {by_kind[k][1]:>11}")
    print(f"{'total':<10} {'':>7} {len(results):>12} {len(failed):>11}")
    for r in sorted(failed, key=lambda r: r["id"])[:25]:
        print(f"MISMATCH {r['id']}: {', '.join(r['problems'])}")
    if len(failed) > 25:
        print(f"... and {len(failed) - 25} more (see {args.report})")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
