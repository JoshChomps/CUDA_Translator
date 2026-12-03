"""Build the differential-test corpus for the Rust port.

Every input comes from the Python repo itself, so both implementations see
exactly what the Python test suite and benchmarks exercise:

* ptx/      every benchmarks/kernels/*.ptx and tests/fixtures/kernels/*.ptx file, every PTX string literal in
            tests/*.py (found with `ast`), PTX produced by unpacking the fatbin
            and SASS images below, PTX produced from the inline-asm sources,
            and a few hand-written valid kernels that stress literal formatting.
* bad/      malformed inputs: hand-written error cases (each one aimed at a
            distinct Python exception path) and truncated prefixes of every
            corpus PTX file.
* img/      binary images for `unpack_ptx_source`: the blobs the tests build
            (bombs, bad magic, CUBIN-only, SASS cubins, ELF wrappers), every
            PTX file packed compressed / uncompressed / ELF-wrapped, and
            corrupted or truncated variants.
* asm/      CUDA C++ inline-asm sources for `extract_inline_ptx_kernel`.

Usage:  python rust/difftest/build_corpus.py <out_dir>
Writes <out_dir>/manifest.json describing every case.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import struct
import sys
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from cuda_translator.frontend.fatbin_unpacker import (  # noqa: E402
    FATBIN_FLAG_COMPRESSED,
    FATBIN_KIND_ELF,
    FATBIN_MAGIC,
    MAX_CONTAINER_BYTES,
    extract_inline_ptx_kernel,
    pack_fatbin_container,
    unpack_ptx_source,
)
from cuda_translator.frontend.sass_lifter import encode_sm80_inst, pack_sass_cubin_section  # noqa: E402


def _load_test_module(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "tests" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ptx_literals_from_tests() -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for path in sorted((REPO / "tests").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if ".entry" in node.value or ".func" in node.value:
                    found.append((f"{path.stem}_L{node.lineno}", node.value))
    return found


def _asm_literals_from_tests() -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for path in sorted((REPO / "tests").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "asm" in node.value and "(" in node.value and ":" in node.value:
                    found.append((f"{path.stem}_L{node.lineno}", node.value))
    return found


# Hand-written inputs, each aimed at one behaviour of the Python reference.
HANDWRITTEN_VALID = {
    "float_literals": """
.version 7.8
.target sm_80
.visible .entry float_literals(.param .u64 out_ptr)
{
    .reg .f32 %f<13>;
    .reg .f64 %fd<8>;
    .reg .u64 %rd<2>;
    ld.param.u64 %rd0, [out_ptr];
    mov.f32 %f0, 0f3DCCCCCD;
    mov.f32 %f1, 0f4B000000;
    mov.f32 %f2, 0f5A0E1BCA;
    mov.f32 %f3, 0f00000001;
    mov.f32 %f4, 0f80000000;
    mov.f32 %f5, 0f7FC00000;
    mov.f32 %f6, 0f7F800000;
    mov.f32 %f7, 0fFF800000;
    mov.f32 %f8, 0f3F800000;
    mov.f32 %f9, 0F38D1B717;
    mov.f32 %f10, 0f49742400;
    mov.f64 %fd0, 0d3FB999999999999A;
    mov.f64 %fd1, 0d4341C37937E08000;
    mov.f64 %fd2, 0d7FF8000000000000;
    mov.f64 %fd3, 0dFFF0000000000000;
    mov.f64 %fd4, 0D3EE4F8B588E368F1;
    mov.f64 %fd5, 0d430C6BF526340000;
    mov.f64 %fd6, 0d4341C37937E07FFF;
    mov.f32 %f12, 0f5A0E1BC9;
    add.f32 %f11, %f0, %f1;
    st.global.f32 [%rd0], %f11;
    ret;
}
""",
    "crlf_bom": "﻿.version 7.8\r\n.target sm_80\r\n.visible .entry crlf_k(.param .u64 p)\r\n{\r\n    .reg .u32 %r<2>;\r\n    mov.u32 %r0, %tid.x;\r\n    ret;\r\n}\r\n",
    "lone_cr": ".version 7.8\r.target sm_80\r.visible .entry cr_k(.param .u64 p)\r{\r    ret;\r}\r",
    # A signed immediate outside a memory operand: the lexer reads `+5` as one number.
    "plus_sign_immediate": ".version 7.8\n.target sm_80\n.visible .entry plus_literals(.param .u64 out_ptr)\n{\n"
                           "    .reg .u32 %r<4>;\n    .reg .u64 %rd<2>;\n    ld.param.u64 %rd0, [out_ptr];\n"
                           "    mov.u32 %r0, %tid.x;\n    add.s32 %r1, %r0, +5;\n    add.s32 %r2, %r1, -3;\n"
                           "    st.global.u32 [%rd0+4], %r2;\n    ret;\n}\n",
    "empty_file": "",
    "no_kernels": ".version 7.8\n.target sm_80\n.address_size 64\n",
    "many_calls_depth_limit": ".version 7.8\n.target sm_80\n.func (.reg .u32 %r) inc(.reg .u32 %x) { add.u32 %r, %x, 1; ret; }\n"
    ".visible .entry many(.param .u64 out_ptr) { .reg .u32 %a;\n"
    + "".join("    call (%a), inc, (%a);\n" for _ in range(17))
    + "    ret; }\n",
    "unicode_string": ".version 7.8\n.visible .entry uni(.param .u64 p) { .reg .u32 %r<2>; mov.u32 %r0, \"hé llo\"; ret; }\n",
}

HANDWRITTEN_BAD = {
    "mem_plus_no_space": ".visible .entry k(.param .u64 p) { .reg .u64 %rd<2>; ld.global.u32 %r1, [%rd1+8]; ret; }\n",
    "fma_vector_attr_error": ".visible .entry k(.param .u64 p) { .reg .f32 %f<5>; fma.rn.v2.f32 %f1, %f2, %f3, %f4; ret; }\n",
    "const_bad_float": ".const .f32 cf[2] = {1.5, abc};\n.visible .entry k(.param .u64 p) { ret; }\n",
    "const_bad_int": ".const .u32 ci[2] = {1, abc};\n.visible .entry k(.param .u64 p) { ret; }\n",
    "const_f16_overflow": ".const .f16 ch = 1e10;\n.visible .entry k(.param .u64 p) { ret; }\n",
    "const_f32_overflow": ".const .f32 cf = 1e300;\n.visible .entry k(.param .u64 p) { ret; }\n",
    "const_vector_attr": ".const .v2 .f32 cv = 1.5;\n.visible .entry k(.param .u64 p) { ret; }\n",
    "shared_bad_count": ".visible .entry k(.param .u64 p) { .shared .f32 s[abc]; ret; }\n",
    "wait_group_bad": ".visible .entry k(.param .u64 p) { cp.async.wait_group abc; ret; }\n",
    "wmma_mma_no_operands": ".visible .entry k(.param .u64 p) { wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32; ret; }\n",
    "entry_missing_name": ".visible .entry (.param .u64 p) { ret; }\n",
    "recursive_func": "\n.version 7.8\n.target sm_80\n.func (.reg .u32 %r) boom(.reg .u32 %x) { call (%r), boom, (%x); ret; }\n"
    ".visible .entry entry_k(.param .u64 out_ptr) { .reg .u32 %a; call (%a), boom, (1); ret; }\n",
    "unterminated_body": ".visible .entry k(.param .u64 p) { .reg .u32 %r<4>; mov.u32 %r1, %tid.x;\n",
    "unterminated_block_comment": ".visible .entry k(.param .u64 p) { /* never closed\n mov.u32 %r1, %tid.x; ret; }\n",
    "param_missing_type": ".visible .entry k(.param p) { ret; }\n",
    "int_underscore_literal": ".visible .entry k(.param .u64 p) { .reg .u32 %r<2>; cp.async.wait_group 1_0; ret; }\n",
}

RAW_BAD_FILES = {
    "invalid_utf8_start.ptx": b"\xff\xfe.visible .entry k() { ret; }\n",
    "invalid_utf8_continuation.ptx": b".visible .entry k() { ret; }\n// \xe4\xb8x\n",
    "invalid_utf8_truncated.ptx": b".visible .entry k() { ret; }\n// \xe4\xb8",
    "invalid_utf8_surrogate.ptx": b".visible .entry k() { ret; }\n// \xed\xa0\x80\n",
}


def _truncations(text: str, n: int = 6) -> list[tuple[int, str]]:
    if len(text) < 20:
        return []
    cuts = sorted({max(1, (len(text) * k) // (n + 1)) for k in range(1, n + 1)})
    return [(c, text[:c]) for c in cuts]


def _wrap_elf(fat: bytes) -> bytes:
    return _load_test_module("test_research_adoptions_security_and_speed")._wrap_in_minimal_elf64_nv_fatbin(fat)


def main() -> int:
    out = Path(sys.argv[1]).resolve()
    for sub in ("ptx", "bad", "img", "asm"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    cases: list[dict] = []
    seen_ptx: set[str] = set()
    ptx_sources: list[tuple[str, str]] = []

    def add_ptx(name: str, text: str, origin: str) -> None:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen_ptx:
            return
        seen_ptx.add(digest)
        fname = f"{len(ptx_sources):03d}_{name}.ptx"
        (out / "ptx" / fname).write_bytes(text.encode("utf-8"))
        ptx_sources.append((fname, text))
        cases.append({"kind": "ptx", "file": f"ptx/{fname}", "origin": origin})

    # 1. Benchmarks (copied byte for byte; the CLI reads them in text mode).
    for p in sorted((REPO / "benchmarks" / "kernels").glob("*.ptx")):
        raw = p.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        seen_ptx.add(digest)
        fname = f"{len(ptx_sources):03d}_bench_{p.stem}.ptx"
        (out / "ptx" / fname).write_bytes(raw)
        ptx_sources.append((fname, raw.decode("utf-8")))
        cases.append({"kind": "ptx", "file": f"ptx/{fname}", "origin": f"benchmarks/kernels/{p.name}"})

    # 2. PTX literals in the Python tests.
    for name, text in _ptx_literals_from_tests():
        add_ptx(name, text, f"tests/{name.rsplit('_L', 1)[0]}.py line {name.rsplit('_L', 1)[1]}")

    # 3. Hand-written valid kernels.
    for name, text in HANDWRITTEN_VALID.items():
        fname = f"hw_{name}.ptx"
        (out / "ptx" / fname).write_bytes(text.encode("utf-8"))
        cases.append({"kind": "ptx", "file": f"ptx/{fname}", "origin": "handwritten"})
    # Repros of the bugs fixed after the port; `bad_*` ones must be rejected.
    for p in sorted((REPO / "tests" / "regressions").glob("*.ptx")):
        sub = "bad" if p.name.startswith("bad_") else "ptx"
        (out / sub / f"reg_{p.name}").write_bytes(p.read_bytes())
        cases.append({"kind": sub, "file": f"{sub}/reg_{p.name}", "origin": f"tests/regressions/{p.name}"})
    # Real compiler output (clang's and nvcc-style PTX) from tests/fixtures/kernels.
    for p in sorted((REPO / "tests" / "fixtures" / "kernels").glob("*.ptx")):
        (out / "ptx" / f"real_{p.name}").write_bytes(p.read_bytes())
        cases.append({"kind": "ptx", "file": f"ptx/real_{p.name}", "origin": f"tests/fixtures/kernels/{p.name}"})

    # 4. Inline asm sources from the tests (+ handwritten edge cases).
    asm_cases = list(_asm_literals_from_tests())
    asm_cases += [
        ("hw_asm_rw_and_literals", 'asm("mov.u32 %%r9, %0;\\n add.u32 %0, %0, %1;\\n @%p1 bra L1;\\n L1:" : "+r"(x) : "l"(y), "f"(z), "d"(w), "h"(q));'),
        ("hw_asm_no_operands", "__asm__ __volatile__ (\"bar.sync 0;\");"),
        ("hw_asm_out_of_range", 'asm("add.u32 %0, %1, %5;" : "=r"(a) : "r"(b));'),
        ("hw_asm_unterminated", 'asm("add.u32 %0, %1;" : "=r"(a) : "r"(b)'),
        ("hw_asm_missing", "int main() { return 0; }"),
        ("hw_asm_malformed_operand", 'asm("mov.u32 %0, 1;" : =r(a));'),
        ("hw_asm_no_template", "asm(x : \"=r\"(a));"),
    ]
    for i, (name, src) in enumerate(asm_cases):
        fname = f"{i:03d}_{name}.cu"
        (out / "asm" / fname).write_bytes(src.encode("utf-8"))
        kname = "inline_mix_bits" if "mix_bits" in src else f"asm_k{i}"
        cases.append({"kind": "asm", "file": f"asm/{fname}", "kernel_name": kname, "origin": name})
        try:
            add_ptx(f"from_asm_{i}", extract_inline_ptx_kernel(src, kernel_name=kname), f"extract_inline_ptx_kernel({name})")
        except Exception:
            pass

    # 5. Binary images.
    images: list[tuple[str, bytes]] = []
    research = _load_test_module("test_research_adoptions_security_and_speed")
    roadmap = _load_test_module("test_remaining_roadmap_modules")
    sample = research.SAMPLE_BITWISE_PTX
    images.append(("sample_uncompressed", pack_fatbin_container(sample, compress=False)))
    images.append(("sample_compressed", pack_fatbin_container(sample, compress=True)))
    images.append(("sample_elf", research._wrap_in_minimal_elf64_nv_fatbin(pack_fatbin_container(sample, compress=True))))

    huge_text = ("// padding\n" * 40000).encode("utf-8")
    bomb_comp = zlib.compress(huge_text, level=9)
    padded = bomb_comp + b"\x00" * ((-len(bomb_comp)) % 8)
    forged = struct.pack("<HHIIIIIHHIIIQQQ", 1, 0x0101, 64, len(padded), 0, len(bomb_comp), 0, 0, 1, 80, 0, 0,
                         FATBIN_FLAG_COMPRESSED, 1024, 0)
    images.append(("bomb_forged_size", struct.pack("<IHHQ", FATBIN_MAGIC, 1, 16, len(forged) + len(padded)) + forged + padded))
    forged0 = forged[:-16] + struct.pack("<QQ", 0, 0)
    images.append(("bomb_undeclared_size", struct.pack("<IHHQ", FATBIN_MAGIC, 1, 16, len(forged0) + len(padded)) + forged0 + padded))
    images.append(("oversized_zeros", b"\x00" * (MAX_CONTAINER_BYTES + 1)))
    images.append(("truncated_magic", b"\x50\xed\x55\xba\x01\x00"))
    images.append(("bad_magic_zeros", b"\xde\xad\xbe\xef" + b"\x00" * 32))
    images.append(("cubin_only", pack_fatbin_container(b"\x7fELF_CUBIN_ONLY", kind=FATBIN_KIND_ELF, compress=False)))
    images.append(("deadbeef_x8", b"\xde\xad\xbe\xef" * 8))
    images.append(("not_valid_ptx_text", b"not valid ptx code"))
    images.append(("plain_ptx_bytes", sample.encode("utf-8")))
    images.append(("empty", b""))
    images.append(("three_bytes", b"abc"))
    images.append(("non_utf8_bad_magic", b"\xff\xfe\xfd\xfc\x00"))

    stream = b"".join([
        encode_sm80_inst("LDC", rd=2, cbank_off=0x160, dtype="u64"),
        encode_sm80_inst("S2R", rd=3, sysreg=0x21, dtype="u32"),
        encode_sm80_inst("IMAD", rd=4, rs1=3, use_imm=True, imm=4, rs3=2, dtype="u64"),
        encode_sm80_inst("IADD3", rd=5, rs1=3, rs3=255, use_imm=True, imm=11, dtype="u32"),
        encode_sm80_inst("STG", rs1=4, rs2=5, dtype="u32"),
        encode_sm80_inst("EXIT"),
    ])
    cubin = pack_sass_cubin_section("sass_add11", stream, param_specs=[("out_ptr", "u64", 0x160)], sm_version=89)
    images.append(("sass_cubin_fatbin", roadmap._build_fatbin([(2, cubin)])))
    images.append(("sass_cubin_standalone", cubin))
    images.append(("sass_opaque_fatbin", roadmap._build_fatbin([(2, b"\x7fELF_OPAQUE_RAW_BINARY")])))
    # Every SASS opcode, predicates, branches, immediates and the SASS1 container format.
    rich_stream = b"".join([
        encode_sm80_inst("S2R", rd=0, sysreg=0x25),
        encode_sm80_inst("S2R", rd=1, sysreg=0x77),
        encode_sm80_inst("LDC", rd=2, cbank_off=0x160, dtype="u64"),
        encode_sm80_inst("LDC", rd=3, cbank_off=0x999, dtype="s32"),
        encode_sm80_inst("MOV", rd=4, use_imm=True, imm=-7, dtype="s32"),
        encode_sm80_inst("MOV", rd=5, rs1=4),
        encode_sm80_inst("IADD3", rd=6, rs1=4, rs2=5, rs3=0),
        encode_sm80_inst("IMAD", rd=7, rs1=6, rs2=5, rs3=4, dtype="s32"),
        encode_sm80_inst("FADD", rd=8, rs1=7, use_imm=True, imm=3),
        encode_sm80_inst("FMUL", rd=9, rs1=8, rs2=7),
        encode_sm80_inst("FFMA", rd=10, rs1=8, rs2=9, rs3=7),
        encode_sm80_inst("LOP3", rd=11, rs1=8, rs2=9, rs3=10, aux=0x1EA),
        encode_sm80_inst("ISETP", rd=1, rs1=11, use_imm=True, imm=0, aux=4, dtype="u32"),
        encode_sm80_inst("ISETP", rd=9, rs1=11, rs2=3, aux=7, dtype="s32"),
        encode_sm80_inst("LDG", rd=12, rs1=2, use_imm=True, imm=8, dtype="f32", pred=1),
        encode_sm80_inst("STG", rs1=2, rs2=12, use_imm=True, imm=16, pred=1, pred_neg=True),
        encode_sm80_inst("LDS", rd=13, rs1=0, dtype="u8"),
        encode_sm80_inst("STS", rs1=0, rs2=13, use_imm=True, imm=-4, dtype="s8"),
        encode_sm80_inst("BAR"),
        encode_sm80_inst("BRA", use_imm=True, imm=32, pred=1),
        encode_sm80_inst("BRA", use_imm=True, imm=-3),
        encode_sm80_inst("BRA", use_imm=True, imm=999),
        encode_sm80_inst("EXIT", pred=2),
        encode_sm80_inst("EXIT"),
    ])
    rich_cubin = pack_sass_cubin_section("sass_all_ops", rich_stream, num_params=3, sm_version=80)
    images.append(("sass_all_ops_standalone", rich_cubin))
    images.append(("sass_all_ops_fatbin", roadmap._build_fatbin([(2, rich_cubin), (1, sample.encode("utf-8"))])))
    images.append(("sass_no_exit", pack_sass_cubin_section("noexit", encode_sm80_inst("BAR"), num_params=0)))
    sass1 = b"SASS1\x00" + struct.pack("<HHHH", 86, len(b"sass1_k"), 2, len(rich_stream) // 16) + b"sass1_k" + rich_stream
    images.append(("sass1_payload_fatbin", roadmap._build_fatbin([(2, sass1)])))
    images.append(("sass1_bad_name_utf8", roadmap._build_fatbin([(2, b"SASS1\x00" + struct.pack("<HHHH", 80, 2, 0, 1) + b"\xff\xfe" + encode_sm80_inst("EXIT"))])))
    images.append(("elf_big_endian", b"\x7fELF\x02\x02" + b"\x00" * 70))
    images.append(("elf_no_sections", b"\x7fELF\x02\x01" + b"\x00" * 70))
    images.append(("ptx_entry_bad_utf8", roadmap._build_fatbin([(1, b".entry \xff\xfe")])))
    images.append(("multi_ptx_entries", roadmap._build_fatbin([(1, sample.encode()), (1, b".version 7.8\n.visible .entry k2() { ret; }\n"), (3, b"junk")])))

    for fname, text in list(ptx_sources):
        stem = fname[:-4]
        images.append((f"{stem}_raw", pack_fatbin_container(text, compress=False)))
        comp = pack_fatbin_container(text, compress=True)
        images.append((f"{stem}_zlib", comp))
        images.append((f"{stem}_elf", _wrap_elf(comp)))

    # Corruptions of the compressed sample.
    comp = pack_fatbin_container(sample, compress=True)
    for off in (80, 81, 82, 100, 140, len(comp) - 12, len(comp) - 9):
        if off < len(comp):
            mutated = bytearray(comp)
            mutated[off] ^= 0x5A
            images.append((f"sample_zlib_flip{off}", bytes(mutated)))
    for cut in (10, 16, 40, 79, 80, 120, len(comp) - 1):
        images.append((f"sample_zlib_cut{cut}", comp[:cut]))
    hdr_bad = bytearray(comp)
    struct.pack_into("<I", hdr_bad, 16 + 4, 8)  # entry header size < 64
    images.append(("entry_header_small", bytes(hdr_bad)))
    hdr_bad = bytearray(comp)
    struct.pack_into("<I", hdr_bad, 16 + 16, 0)  # compressed_size 0 but flag set
    images.append(("compressed_size_zero", bytes(hdr_bad)))
    hdr_bad = bytearray(comp)
    struct.pack_into("<Q", hdr_bad, 16 + 48, 5)  # wrong declared size
    images.append(("declared_size_mismatch", bytes(hdr_bad)))
    for declared, label in ((5_000_000, "declared_ratio_over_cap"), (20_000_000, "declared_size_over_max")):
        hdr_bad = bytearray(comp)
        struct.pack_into("<Q", hdr_bad, 16 + 48, declared)
        images.append((label, bytes(hdr_bad)))
    hdr_bad = bytearray(comp)
    struct.pack_into("<Q", hdr_bad, 8, 3)  # fat_size too small
    images.append(("fat_size_too_small", bytes(hdr_bad)))
    zdict = bytearray(comp)
    zdict[80] = 0x78
    zdict[81] = 0xBB  # FDICT set, valid FCHECK (0x78BB % 31 == 0)
    images.append(("zlib_needs_dict", bytes(zdict)))

    for i, (name, blob) in enumerate(images):
        fname = f"{i:03d}_{name}.bin"
        (out / "img" / fname).write_bytes(blob)
        cases.append({"kind": "image", "file": f"img/{fname}", "origin": name})
        try:
            text = unpack_ptx_source(blob)
        except Exception:
            continue
        add_ptx(f"from_img_{name}", text, f"unpack_ptx_source({name})")

    # 6. Bad PTX: handwritten error cases, raw bad bytes, truncations of every corpus PTX file.
    for name, text in HANDWRITTEN_BAD.items():
        fname = f"hw_{name}.ptx"
        (out / "bad" / fname).write_bytes(text.encode("utf-8"))
        cases.append({"kind": "bad", "file": f"bad/{fname}", "origin": "handwritten"})
    for fname, raw in RAW_BAD_FILES.items():
        (out / "bad" / fname).write_bytes(raw)
        cases.append({"kind": "bad", "file": f"bad/{fname}", "origin": "handwritten (raw bytes)"})
    for fname, text in ptx_sources:
        for cut, prefix in _truncations(text):
            tname = f"{fname[:-4]}_cut{cut}.ptx"
            (out / "bad" / tname).write_bytes(prefix.encode("utf-8"))
            cases.append({"kind": "truncated", "file": f"bad/{tname}", "origin": f"{fname} first {cut} chars"})

    (out / "manifest.json").write_text(json.dumps({"cases": cases}, indent=1), encoding="utf-8")
    counts: dict[str, int] = {}
    for c in cases:
        counts[c["kind"]] = counts.get(c["kind"], 0) + 1
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
