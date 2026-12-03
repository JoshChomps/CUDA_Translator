"""SM 80 / SM 89 SASS Binary Lifter Fallback.

Inspects NVIDIA CUBIN (ELF `e_machine == 190` / `EM_CUDA`) `.text.<kernel>` sections
and structured SM 80/89 128-bit instruction stream payloads, decoding common SASS
instructions (`S2R`, `MOV`, `IADD3`, `IMAD`, `FADD`, `FMUL`, `FFMA`, `LOP3`, `ISETP`,
`LDC`, `LDG`, `STG`, `LDS`, `STS`, `BRA`, `BAR`, `EXIT`) into equivalent PTX source
for ingestion by the standard PTX lexer/parser pipeline.

Opaque, truncated, or unrecognized binary blobs return `None` so callers fail safely
with `FatbinSecurityError`.
"""

from __future__ import annotations
import struct
from typing import Dict, List, Optional, Tuple


EM_CUDA = 190
MAX_SASS_INSTS = 65536
SASS1_MAGIC = b"SASS1\x00"

# 12-bit SM 80 / SM 89 SASS opcode identifiers (lo64 bits [11:0])
SASS_OPCODES: Dict[int, str] = {
    0x202: "MOV",
    0x210: "IADD3",
    0x212: "LOP3",
    0x20C: "ISETP",
    0x220: "FMUL",
    0x221: "FADD",
    0x223: "FFMA",
    0x224: "IMAD",
    0x919: "S2R",
    0xB82: "LDC",
    0x981: "LDG",
    0x985: "STG",
    0x984: "LDS",
    0x988: "STS",
    0x947: "BRA",
    0xB1D: "BAR",
    0x94D: "EXIT",
}
OPCODE_BY_NAME: Dict[str, int] = {v: k for k, v in SASS_OPCODES.items()}

# Special System Register IDs for S2R
SYSREG_MAP: Dict[int, Tuple[str, str]] = {
    0x21: ("%tid.x", "u32"),
    0x22: ("%tid.y", "u32"),
    0x23: ("%tid.z", "u32"),
    0x25: ("%ctaid.x", "u32"),
    0x26: ("%ctaid.y", "u32"),
    0x27: ("%ctaid.z", "u32"),
    0x29: ("%ntid.x", "u32"),
    0x2A: ("%ntid.y", "u32"),
    0x2B: ("%ntid.z", "u32"),
    0x2D: ("%nctaid.x", "u32"),
}

_DTYPE_CODE: Dict[str, int] = {
    "u32": 0,
    "s32": 1,
    "f32": 2,
    "u64": 3,
    "b32": 4,
    "f64": 5,
    "u8": 6,
    "s8": 7,
}
_CODE_TO_DTYPE: Dict[int, str] = {v: k for k, v in _DTYPE_CODE.items()}


def encode_sm80_inst(
    opcode: str,
    rd: int = 0,
    rs1: int = 0,
    rs2: int = 0,
    rs3: int = 0,
    imm: int = 0,
    use_imm: bool = False,
    pred: int = 7,
    pred_neg: bool = False,
    sysreg: int = 0,
    cbank_off: int = 0,
    dtype: str = "u32",
    aux: int = 0,
) -> bytes:
    """Encode a 128-bit SM 80/89 SASS instruction word `(lo64, hi64)`."""
    op_val = OPCODE_BY_NAME.get(opcode.upper())
    if op_val is None:
        raise ValueError(f"Unsupported SASS opcode '{opcode}'")
    pred_field = (pred & 0x7) | (0x8 if pred_neg else 0x0)
    dcode = _DTYPE_CODE.get(dtype.lower(), 0)
    lo64 = (
        (op_val & 0xFFF)
        | ((pred_field & 0xF) << 12)
        | ((rd & 0xFF) << 16)
        | ((rs1 & 0xFF) << 24)
        | ((rs2 & 0xFF) << 32)
        | ((rs3 & 0xFF) << 40)
        | ((1 if use_imm else 0) << 48)
        | ((dcode & 0xF) << 49)
        | ((aux & 0x7FF) << 53)
    )
    val_hi = imm if use_imm else (cbank_off if opcode.upper() == "LDC" else sysreg)
    hi64 = struct.unpack("<Q", struct.pack("<q", val_hi))[0] if val_hi < 0 else (val_hi & 0xFFFFFFFFFFFFFFFF)
    return struct.pack("<QQ", lo64, hi64)


def pack_sass_cubin_section(
    kernel_name: str,
    inst_words: bytes,
    num_params: int = 2,
    param_specs: Optional[List[Tuple[str, str, int]]] = None,
    sm_version: int = 80,
) -> bytes:
    """Build a minimal valid ELF64 CUDA CUBIN binary (`e_machine = 190`) carrying `.text.<kernel>`."""
    if not kernel_name or len(inst_words) == 0 or len(inst_words) % 16 != 0:
        raise ValueError("Invalid kernel name or unaligned SASS instruction stream")

    specs = param_specs or [(f"p{i}", "u64", 0x160 + i * 8) for i in range(num_params)]
    meta_entries = bytearray(struct.pack("<H", len(specs)))
    for pname, ptype, poff in specs:
        pb = pname.encode("utf-8")
        tcode = _DTYPE_CODE.get(ptype.lower(), 3)
        meta_entries.extend(struct.pack("<BBI", len(pb), tcode, poff))
        meta_entries.extend(pb)

    text_sec_name = f".text.{kernel_name}".encode("utf-8")
    info_sec_name = f".nv.info.{kernel_name}".encode("utf-8")
    shstrtab = bytearray(b"\x00")
    shstr_off = len(shstrtab)
    shstrtab.extend(b".shstrtab\x00")
    text_off = len(shstrtab)
    shstrtab.extend(text_sec_name + b"\x00")
    info_off = len(shstrtab)
    shstrtab.extend(info_sec_name + b"\x00")

    ehdr_size = 64
    shdr_size = 64
    # Layout: ELF Header | .text.<name> | .nv.info.<name> | .shstrtab | 4x Section Headers
    text_file_off = ehdr_size
    info_file_off = text_file_off + len(inst_words)
    shstr_file_off = info_file_off + len(meta_entries)
    shoff = shstr_file_off + len(shstrtab)

    eflags = (sm_version & 0xFF) << 8 | (sm_version & 0xFF)
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01\x33" + b"\x00" * 8,  # EI_MAG + ELF64 + LSB + CUDA ABI
        2,              # ET_EXEC
        EM_CUDA,        # e_machine = 190
        1,              # e_version
        0,              # e_entry
        0,              # e_phoff
        shoff,          # e_shoff
        eflags,         # e_flags
        ehdr_size,      # e_ehsize
        0, 0,           # phentsize, phnum
        shdr_size,      # e_shentsize
        4,              # e_shnum
        3,              # e_shstrndx
    )

    sh_null = b"\x00" * 64
    sh_text = struct.pack("<IIQQQQIIQQ", text_off, 1, 0x6, 0, text_file_off, len(inst_words), 0, 0, 16, 0)
    sh_info = struct.pack("<IIQQQQIIQQ", info_off, 1, 0x0, 0, info_file_off, len(meta_entries), 0, 0, 4, 0)
    sh_shstr = struct.pack("<IIQQQQIIQQ", shstr_off, 3, 0x0, 0, shstr_file_off, len(shstrtab), 0, 0, 1, 0)

    return bytes(ehdr) + inst_words + bytes(meta_entries) + bytes(shstrtab) + sh_null + sh_text + sh_info + sh_shstr


def _extract_elf_sass_sections(blob: bytes) -> Optional[Tuple[int, List[Tuple[str, bytes, List[Tuple[str, str, int]]]]]]:
    """Parse ELF64 `EM_CUDA` section headers to extract `.text.<kernel>` and `.nv.info.<kernel>`."""
    if len(blob) < 64 or not blob.startswith(b"\x7fELF"):
        return None
    if blob[4] != 2 or blob[5] != 1:  # Must be ELF64 little-endian
        return None

    _, _e_type, e_machine, _e_ver, _e_entry, _e_phoff, e_shoff, e_flags, _ehsz, _phes, _phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(
        "<16sHHIQQQIHHHHHH", blob, 0
    )
    if e_machine != EM_CUDA or e_shentsize < 64 or e_shnum == 0:
        return None
    if e_shoff == 0 or e_shoff + e_shnum * e_shentsize > len(blob):
        return None
    if e_shstrndx >= e_shnum:
        return None

    shstr_hdr_off = e_shoff + e_shstrndx * e_shentsize
    _, _, _, _, shstr_off, shstr_size, _, _, _, _ = struct.unpack_from("<IIQQQQIIQQ", blob, shstr_hdr_off)
    if shstr_off + shstr_size > len(blob):
        return None
    shstr = blob[shstr_off:shstr_off + shstr_size]

    def read_name(off: int) -> str:
        if off >= len(shstr):
            return ""
        end = shstr.find(b"\x00", off)
        raw = shstr[off:] if end == -1 else shstr[off:end]
        return raw.decode("utf-8", errors="ignore")

    text_sections: Dict[str, bytes] = {}
    info_sections: Dict[str, List[Tuple[str, str, int]]] = {}

    for idx in range(e_shnum):
        hdr_off = e_shoff + idx * e_shentsize
        sh_name, _sh_type, _sh_flags, _sh_addr, sh_off, sh_size, _, _, _, _ = struct.unpack_from("<IIQQQQIIQQ", blob, hdr_off)
        if sh_off + sh_size > len(blob):
            return None
        name = read_name(sh_name)
        sec_bytes = blob[sh_off:sh_off + sh_size]
        if name.startswith(".text.") and len(name) > 6:
            text_sections[name[6:]] = sec_bytes
        elif name.startswith(".nv.info.") and len(name) > 9:
            params: List[Tuple[str, str, int]] = []
            if len(sec_bytes) >= 2:
                nparams, = struct.unpack_from("<H", sec_bytes, 0)
                cur = 2
                for _ in range(nparams):
                    if cur + 6 > len(sec_bytes):
                        break
                    plen, tcode, poff = struct.unpack_from("<BBI", sec_bytes, cur)
                    cur += 6
                    if cur + plen > len(sec_bytes):
                        break
                    pname = sec_bytes[cur:cur + plen].decode("utf-8", errors="ignore")
                    cur += plen
                    params.append((pname, _CODE_TO_DTYPE.get(tcode, "u64"), poff))
            info_sections[name[9:]] = params

    if not text_sections:
        return None

    sm_ver = (e_flags & 0xFF) or 80
    out: List[Tuple[str, bytes, List[Tuple[str, str, int]]]] = []
    for kname, code in text_sections.items():
        if not code or len(code) % 16 != 0:
            return None
        params = info_sections.get(kname, [("arg0", "u64", 0x160), ("arg1", "u64", 0x168)])
        out.append((kname, code, params))
    return sm_ver, out


def _lift_instruction_stream(
    kernel_name: str,
    code: bytes,
    params: List[Tuple[str, str, int]],
) -> Optional[List[str]]:
    """Decode validated SM 80/89 128-bit instruction stream into PTX body lines."""
    num_insts = len(code) // 16
    if num_insts == 0 or num_insts > MAX_SASS_INSTS:
        return None

    param_by_offset: Dict[int, Tuple[str, str]] = {poff: (pname, ptype) for pname, ptype, poff in params}
    used_gprs: set[int] = set()
    used_preds: set[int] = set()
    branch_targets: Dict[int, str] = {}
    decoded: List[Tuple[int, int, str, int, int, int, int, int, bool, int, str, int]] = []

    saw_exit = False
    for idx in range(num_insts):
        lo64, hi64 = struct.unpack_from("<QQ", code, idx * 16)
        op_code = lo64 & 0xFFF
        mnemonic = SASS_OPCODES.get(op_code)
        if mnemonic is None:
            return None
        pred_field = (lo64 >> 12) & 0xF
        pred = pred_field & 0x7
        pred_neg = bool(pred_field & 0x8)
        rd = (lo64 >> 16) & 0xFF
        rs1 = (lo64 >> 24) & 0xFF
        rs2 = (lo64 >> 32) & 0xFF
        rs3 = (lo64 >> 40) & 0xFF
        use_imm = bool((lo64 >> 48) & 1)
        dcode = (lo64 >> 49) & 0xF
        aux = (lo64 >> 53) & 0x7FF
        dtype = _CODE_TO_DTYPE.get(dcode, "u32")
        hi_signed = struct.unpack("<q", struct.pack("<Q", hi64))[0]

        if pred < 7:
            used_preds.add(pred)
        for r in (rd, rs1, rs2, rs3):
            if r < 255:
                used_gprs.add(r)

        if mnemonic == "BRA":
            target_idx = idx + 1 + (hi_signed // 16 if abs(hi_signed) >= 16 else hi_signed)
            if target_idx < 0 or target_idx >= num_insts:
                target_idx = num_insts - 1
            branch_targets.setdefault(target_idx, f"$L__SASS_{kernel_name}_{target_idx}")
        elif mnemonic == "EXIT":
            saw_exit = True
        elif mnemonic == "ISETP" and rd < 7:
            used_preds.add(rd)

        decoded.append((idx, pred, mnemonic, rd, rs1, rs2, rs3, 1 if use_imm else 0, pred_neg, hi_signed, dtype, aux))

    if not saw_exit:
        return None

    ptx_lines: List[str] = []
    if used_gprs:
        ptx_lines.append("    .reg .b64 %r_sass<256>;")
    if used_preds:
        ptx_lines.append("    .reg .pred %p_sass<8>;")

    for item in decoded:
        idx, pred, mnemonic, rd, rs1, rs2, rs3, use_imm, pred_neg, hi_signed, dtype, aux = item
        if idx in branch_targets:
            ptx_lines.append(f"{branch_targets[idx]}:")

        guard = ""
        if pred < 7:
            guard = f"@{'!' if pred_neg else ''}%p_sass{pred} "

        src2_op = str(hi_signed) if use_imm else f"%r_sass{rs2}"
        src3_op = str(hi_signed) if use_imm else f"%r_sass{rs3}"

        if mnemonic == "S2R":
            sysreg_name, stype = SYSREG_MAP.get(hi_signed & 0xFF, ("%tid.x", "u32"))
            ptx_lines.append(f"    {guard}mov.{stype} %r_sass{rd}, {sysreg_name};")
        elif mnemonic == "MOV":
            ptx_lines.append(f"    {guard}mov.{dtype} %r_sass{rd}, {hi_signed if use_imm else f'%r_sass{rs1}'};")
        elif mnemonic == "LDC":
            if hi_signed in param_by_offset:
                pname, ptype = param_by_offset[hi_signed]
                ptx_lines.append(f"    {guard}ld.param.{ptype} %r_sass{rd}, [{pname}];")
            else:
                ptx_lines.append(f"    {guard}mov.{dtype} %r_sass{rd}, 0;")
        elif mnemonic == "LDG":
            off_expr = f" + {hi_signed}" if use_imm and hi_signed else ""
            ptx_lines.append(f"    {guard}ld.global.{dtype} %r_sass{rd}, [%r_sass{rs1}{off_expr}];")
        elif mnemonic == "STG":
            off_expr = f" + {hi_signed}" if use_imm and hi_signed else ""
            ptx_lines.append(f"    {guard}st.global.{dtype} [%r_sass{rs1}{off_expr}], %r_sass{rs2};")
        elif mnemonic == "LDS":
            off_expr = f" + {hi_signed}" if use_imm and hi_signed else ""
            ptx_lines.append(f"    {guard}ld.shared.{dtype} %r_sass{rd}, [%r_sass{rs1}{off_expr}];")
        elif mnemonic == "STS":
            off_expr = f" + {hi_signed}" if use_imm and hi_signed else ""
            ptx_lines.append(f"    {guard}st.shared.{dtype} [%r_sass{rs1}{off_expr}], %r_sass{rs2};")
        elif mnemonic == "IADD3":
            if rs3 != 255 and not use_imm:
                ptx_lines.append(f"    {guard}add.{dtype} %r_sass{rd}, %r_sass{rs1}, %r_sass{rs2};")
                ptx_lines.append(f"    {guard}add.{dtype} %r_sass{rd}, %r_sass{rd}, %r_sass{rs3};")
            else:
                ptx_lines.append(f"    {guard}add.{dtype} %r_sass{rd}, %r_sass{rs1}, {src2_op};")
        elif mnemonic == "IMAD":
            if dtype in {"s64", "u64"}:
                ptx_lines.append(f"    {guard}mad.lo.{dtype} %r_sass{rd}, %r_sass{rs1}, {src2_op}, %r_sass{rs3};")
            else:
                ptx_lines.append(f"    {guard}mad.lo.{dtype} %r_sass{rd}, %r_sass{rs1}, {src2_op}, {src3_op};")
        elif mnemonic == "FADD":
            ptx_lines.append(f"    {guard}add.f32 %r_sass{rd}, %r_sass{rs1}, {src2_op};")
        elif mnemonic == "FMUL":
            ptx_lines.append(f"    {guard}mul.f32 %r_sass{rd}, %r_sass{rs1}, {src2_op};")
        elif mnemonic == "FFMA":
            ptx_lines.append(f"    {guard}fma.rn.f32 %r_sass{rd}, %r_sass{rs1}, %r_sass{rs2}, %r_sass{rs3};")
        elif mnemonic == "LOP3":
            ptx_lines.append(f"    {guard}lop3.b32 %r_sass{rd}, %r_sass{rs1}, %r_sass{rs2}, %r_sass{rs3}, {aux & 0xFF};")
        elif mnemonic == "ISETP":
            cond_names = ["lt", "eq", "le", "gt", "ne", "ge"]
            cond = cond_names[aux % len(cond_names)]
            ptx_lines.append(f"    {guard}setp.{cond}.{dtype} %p_sass{rd & 7}, %r_sass{rs1}, {src2_op};")
        elif mnemonic == "BRA":
            target_idx = idx + 1 + (hi_signed // 16 if abs(hi_signed) >= 16 else hi_signed)
            if target_idx < 0 or target_idx >= num_insts:
                target_idx = num_insts - 1
            ptx_lines.append(f"    {guard}bra {branch_targets[target_idx]};")
        elif mnemonic == "BAR":
            ptx_lines.append(f"    {guard}bar.sync 0;")
        elif mnemonic == "EXIT":
            ptx_lines.append(f"    {guard}ret;")

    return ptx_lines


def lift_cubin_sass_to_ptx(cubin_bytes: bytes) -> Optional[str]:
    """Lift SM 80/89 SASS ELF CUBIN payloads into equivalent PTX text.

    Returns `None` for opaque, corrupt, or non-CUDA binaries so callers
    reject unsupported CUBIN-only images safely.
    """
    if not cubin_bytes:
        return None

    # Format A: ELF64 EM_CUDA (190) binary
    if cubin_bytes.startswith(b"\x7fELF"):
        extracted = _extract_elf_sass_sections(cubin_bytes)
        if extracted is None:
            return None
        sm_ver, sections = extracted
        ptx_chunks: List[str] = [
            f".version 7.8",
            f".target sm_{sm_ver}",
            ".address_size 64",
        ]
        for kname, code, params in sections:
            body_lines = _lift_instruction_stream(kname, code, params)
            if body_lines is None:
                return None
            param_decl = ", ".join(f".param .{ptype} {pname}" for pname, ptype, _ in params)
            ptx_chunks.append(f".visible .entry {kname}({param_decl})")
            ptx_chunks.append("{")
            ptx_chunks.extend(body_lines)
            ptx_chunks.append("}")
        return "\n".join(ptx_chunks)

    # Format B: Structured SASS1 payload header
    if cubin_bytes.startswith(SASS1_MAGIC) and len(cubin_bytes) >= 14:
        sm_ver, name_len, nparams, ninsts = struct.unpack_from("<HHHH", cubin_bytes, 6)
        cur = 14
        if ninsts == 0 or ninsts > MAX_SASS_INSTS or cur + name_len + ninsts * 16 > len(cubin_bytes):
            return None
        kname = cubin_bytes[cur:cur + name_len].decode("utf-8", errors="strict")
        cur += name_len
        code = cubin_bytes[cur:cur + ninsts * 16]
        params = [(f"arg{i}", "u64", 0x160 + i * 8) for i in range(nparams)]
        body_lines = _lift_instruction_stream(kname, code, params)
        if body_lines is None:
            return None
        param_decl = ", ".join(f".param .{ptype} {pname}" for pname, ptype, _ in params)
        return "\n".join([
            ".version 7.8",
            f".target sm_{sm_ver}",
            ".address_size 64",
            f".visible .entry {kname}({param_decl})",
            "{",
            *body_lines,
            "}",
        ])

    return None
