"""Safe Fatbin Unpacker & Inline PTX Extractor (ZLUDA / SCALE inspired).

Provides bounded, security-hardened extraction of PTX payloads from NVIDIA
`.nv_fatbin` / ELF fatbinary containers and CUDA C++ inline `asm(...)` blocks.
"""
from __future__ import annotations

import re
import struct
import zlib
from typing import Dict, List, Optional, Tuple, Union
from cuda_translator.frontend.sass_lifter import lift_cubin_sass_to_ptx


FATBIN_MAGIC = 0xBA55ED50
FATBIN_KIND_PTX = 1
FATBIN_KIND_ELF = 2  # Binary CUBIN; not portable PTX
FATBIN_FLAG_COMPRESSED = 0x2000

MAX_CONTAINER_BYTES = 16 * 1024 * 1024  # 16 MiB strict outer & output cap
MAX_DECOMPRESSED_RATIO = 32             # Reject >32x zlib decompression bombs

_OUTER_HEADER_FMT = "<IHHQ"   # magic(u32), version(u16), header_size(u16), fat_size(u64) = 16 bytes
_ENTRY_HEADER_FMT = "<HHIIIIIHHIIIQQQ"  # 64-byte fatBinaryDataHeader layout


class FatbinSecurityError(ValueError):
    """Raised when a fatbin container violates structural or resource safety bounds."""


def pack_fatbin_container(
    payload: Union[str, bytes],
    *,
    kind: int = FATBIN_KIND_PTX,
    compress: bool = True,
    arch: int = 80,
) -> bytes:
    """Pack a PTX string (or binary blob) into an NVIDIA-compatible 0xBA55ED50 fatbin container."""
    raw = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
    if len(raw) > MAX_CONTAINER_BYTES:
        raise FatbinSecurityError(
            f"Payload size {len(raw)} exceeds MAX_CONTAINER_BYTES ({MAX_CONTAINER_BYTES})"
        )

    uncompressed_size = len(raw)
    if compress:
        stored = zlib.compress(raw, level=6)
        flags = FATBIN_FLAG_COMPRESSED
        compressed_size = len(stored)
    else:
        stored = raw
        flags = 0
        compressed_size = 0

    # Pad payload to 8-byte alignment as real fatbin builders do
    pad_len = (-len(stored)) % 8
    padded_payload = stored + (b"\x00" * pad_len)

    entry_hdr = struct.pack(
        _ENTRY_HEADER_FMT,
        kind,
        0x0101,
        64,
        len(padded_payload),
        0,
        compressed_size,
        0,
        0,
        1,
        arch,
        0,
        0,
        flags,
        uncompressed_size,
        0,
    )
    fat_body = entry_hdr + padded_payload
    outer_hdr = struct.pack(_OUTER_HEADER_FMT, FATBIN_MAGIC, 1, 16, len(fat_body))
    return outer_hdr + fat_body


def _bounded_zlib_decompress(compressed: bytes, declared_size: int) -> bytes:
    """Decompress zlib data incrementally while enforcing ratio and byte caps."""
    if not compressed:
        if declared_size != 0:
            raise FatbinSecurityError("Compressed payload is empty while declared size is non-zero")
        return b""

    ratio_cap = max(len(compressed) * MAX_DECOMPRESSED_RATIO, 1)
    if len(compressed) > MAX_CONTAINER_BYTES:
        raise FatbinSecurityError("Compressed payload exceeds MAX_CONTAINER_BYTES")

    if declared_size > MAX_CONTAINER_BYTES:
        raise FatbinSecurityError(
            f"Declared decompressed size {declared_size} exceeds MAX_CONTAINER_BYTES ({MAX_CONTAINER_BYTES})"
        )
    if declared_size > 0 and declared_size > len(compressed) * MAX_DECOMPRESSED_RATIO:
        raise FatbinSecurityError(
            f"Declared decompression ratio ({declared_size / len(compressed):.1f}x) exceeds {MAX_DECOMPRESSED_RATIO}x cap"
        )

    allowed_max = min(MAX_CONTAINER_BYTES, ratio_cap)
    dobj = zlib.decompressobj()
    try:
        out = dobj.decompress(compressed, allowed_max)
        # Check if compressed stream actually produced additional bytes beyond allowed_max
        if dobj.unconsumed_tail:
            raise FatbinSecurityError(
                f"Decompression bomb detected: output exceeds {MAX_DECOMPRESSED_RATIO}x / container cap"
            )
        tail = dobj.flush()
    except zlib.error as exc:
        raise FatbinSecurityError(f"Corrupt compressed fatbin payload: {exc}") from exc

    total = out + tail
    if len(total) > MAX_CONTAINER_BYTES:
        raise FatbinSecurityError("Decompressed output exceeds MAX_CONTAINER_BYTES")
    if len(total) > len(compressed) * MAX_DECOMPRESSED_RATIO:
        raise FatbinSecurityError(
            f"Actual decompression ratio ({len(total) / len(compressed):.1f}x) exceeds {MAX_DECOMPRESSED_RATIO}x cap"
        )
    if declared_size > 0 and len(total) != declared_size:
        raise FatbinSecurityError(
            f"Decompressed byte count ({len(total)}) does not match header size ({declared_size})"
        )
    return total


def _extract_elf_nv_fatbin(blob: bytes) -> Optional[bytes]:
    """Safely extract the `.nv_fatbin` section bytes from an ELF64 object if present."""
    if len(blob) < 64 or not blob.startswith(b"\x7fELF"):
        return None
    ei_class = blob[4]
    ei_data = blob[5]
    if ei_class != 2 or ei_data != 1:
        raise FatbinSecurityError("Unsupported ELF class/endianness for fatbin container")

    e_shoff, = struct.unpack_from("<Q", blob, 40)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", blob, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64:
        return None
    table_end = e_shoff + e_shnum * e_shentsize
    if table_end > len(blob) or e_shstrndx >= e_shnum:
        raise FatbinSecurityError("Truncated or out-of-bounds ELF section header table")

    str_hdr_off = e_shoff + e_shstrndx * e_shentsize
    _, _, _, _, str_off, str_size = struct.unpack_from("<IIQQQQ", blob, str_hdr_off)
    if str_off + str_size > len(blob):
        raise FatbinSecurityError("Out-of-bounds ELF string table")
    shstrtab = blob[str_off:str_off + str_size]

    for idx in range(e_shnum):
        sh_off = e_shoff + idx * e_shentsize
        sh_name, _, _, _, sec_off, sec_size = struct.unpack_from("<IIQQQQ", blob, sh_off)
        if sh_name >= len(shstrtab):
            continue
        end_nul = shstrtab.find(b"\x00", sh_name)
        name_bytes = shstrtab[sh_name:end_nul if end_nul != -1 else len(shstrtab)]
        if name_bytes in {b".nv_fatbin", b"__nv_relfatbin"}:
            if sec_off + sec_size > len(blob):
                raise FatbinSecurityError("Out-of-bounds .nv_fatbin ELF section")
            return blob[sec_off:sec_off + sec_size]
    return None


def unpack_ptx_source(data: Union[str, bytes, bytearray, memoryview]) -> str:
    """Safely unpack PTX text from plain PTX, an ELF `.nv_fatbin` section, or a `0xBA55ED50` blob."""
    if isinstance(data, str):
        encoded = data.encode("utf-8")
        if len(encoded) > MAX_CONTAINER_BYTES:
            raise FatbinSecurityError(f"Input PTX exceeds MAX_CONTAINER_BYTES ({MAX_CONTAINER_BYTES})")
        return data

    blob = bytes(data)
    if len(blob) > MAX_CONTAINER_BYTES:
        raise FatbinSecurityError(f"Container size {len(blob)} exceeds MAX_CONTAINER_BYTES ({MAX_CONTAINER_BYTES})")
    if not blob:
        raise FatbinSecurityError("Empty image input")

    if blob.startswith(b"\x7fELF"):
        extracted = _extract_elf_nv_fatbin(blob)
        if extracted is None:
            lifted_standalone = lift_cubin_sass_to_ptx(blob)
            if lifted_standalone is not None:
                return lifted_standalone
            raise FatbinSecurityError("ELF image contains no .nv_fatbin section (binary-only ELF not supported)")
        blob = extracted

    # Check if container uses NVIDIA 0xBA55ED50 fatbin wrapper magic
    if len(blob) >= 4:
        magic, = struct.unpack_from("<I", blob, 0)
        if magic != FATBIN_MAGIC:
            # Allow plain UTF-8 PTX bytes only if they genuinely look like PTX text
            try:
                text = blob.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise FatbinSecurityError("Invalid fatbin magic and non-UTF8 payload") from exc
            if ".entry" in text or ".version" in text or ".visible" in text:
                return text
            raise FatbinSecurityError(f"Unexpected fatbin magic 0x{magic:08x}; expected 0x{FATBIN_MAGIC:08x}")
    else:
        raise FatbinSecurityError("Truncated fatbin header")

    if len(blob) < 16:
        raise FatbinSecurityError("Truncated outer fatbin header (< 16 bytes)")

    magic, _version, hdr_size, fat_size = struct.unpack_from(_OUTER_HEADER_FMT, blob, 0)
    if magic != FATBIN_MAGIC or hdr_size < 16:
        raise FatbinSecurityError("Invalid outer fatbin header")
    container_end = hdr_size + fat_size
    if container_end > len(blob) or container_end <= hdr_size:
        raise FatbinSecurityError("Corrupt or truncated fatbin container size")

    cursor = hdr_size
    ptx_candidates: List[str] = []
    saw_cubin_only = False

    while cursor < container_end:
        if cursor + 64 > container_end:
            raise FatbinSecurityError("Truncated fatbin entry header")
        (
            kind,
            _ver,
            entry_hdr_size,
            padded_size,
            _u0,
            compressed_size,
            _u1,
            _minor,
            _major,
            _arch,
            _name_off,
            _name_size,
            flags,
            uncompressed_size,
            _reserved,
        ) = struct.unpack_from(_ENTRY_HEADER_FMT, blob, cursor)

        if entry_hdr_size < 64 or cursor + entry_hdr_size > container_end:
            raise FatbinSecurityError("Invalid fatbin entry header size")

        payload_start = cursor + entry_hdr_size
        payload_end = payload_start + padded_size
        if payload_end > container_end:
            raise FatbinSecurityError("Fatbin entry payload overflows container bounds")

        is_compressed = bool(flags & FATBIN_FLAG_COMPRESSED) or compressed_size > 0
        if is_compressed:
            if compressed_size == 0 or compressed_size > padded_size:
                raise FatbinSecurityError("Invalid compressed_size in fatbin entry header")
            raw_payload = blob[payload_start:payload_start + compressed_size]
            decompressed = _bounded_zlib_decompress(raw_payload, uncompressed_size)
        else:
            raw_len = uncompressed_size if 0 < uncompressed_size <= padded_size else padded_size
            decompressed = blob[payload_start:payload_start + raw_len]

        if kind == FATBIN_KIND_PTX:
            ptx_text = decompressed.rstrip(b"\x00").decode("utf-8", errors="strict")
            ptx_candidates.append(ptx_text)
        elif kind == FATBIN_KIND_ELF:
            lifted = lift_cubin_sass_to_ptx(decompressed)
            if lifted is not None:
                ptx_candidates.append(lifted)
            else:
                saw_cubin_only = True

        cursor = payload_end

    if ptx_candidates:
        return "\n".join(ptx_candidates)
    if saw_cubin_only:
        raise FatbinSecurityError(
            "Fatbin contains only binary CUBIN (kind=2) payloads and no PTX (kind=1) source; "
            "compile with PTX retention (-arch=... / -gencode code=compute_XX)"
        )
    raise FatbinSecurityError("Fatbin container contained no extractable PTX entries")


def _skip_ws_and_comments(src: str, pos: int) -> int:
    n = len(src)
    while pos < n:
        if src[pos].isspace():
            pos += 1
        elif src.startswith("//", pos):
            nl = src.find("\n", pos)
            pos = n if nl == -1 else nl + 1
        elif src.startswith("/*", pos):
            end = src.find("*/", pos + 2)
            pos = n if end == -1 else end + 2
        else:
            break
    return pos


def _split_top_level(text: str, sep: str) -> List[str]:
    """Split C++ asm argument sections while ignoring string literals and parentheses."""
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    in_str = False
    i = 0
    while i < len(text):
        ch = text[i]
        if in_str:
            cur.append(ch)
            if ch == "\\" and i + 1 < len(text):
                i += 1
                cur.append(text[i])
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
                cur.append(ch)
            elif ch == "(":
                depth += 1
                cur.append(ch)
            elif ch == ")":
                depth = max(0, depth - 1)
                cur.append(ch)
            elif ch == sep and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
                i += 1
                continue
            else:
                cur.append(ch)
        i += 1
    parts.append("".join(cur).strip())
    return parts


def _decode_c_string_literals(expr: str) -> str:
    """Concatenate and unescape one or more adjacent C string literals."""
    literals = re.findall(r'"((?:\\.|[^"\\])*)"', expr)
    if not literals:
        raise ValueError(f"Expected quoted inline asm template in: {expr!r}")
    joined = "".join(literals)
    # Unescape standard C escapes cleanly
    joined = joined.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"').replace("\\\\", "\\")
    return joined


def _parse_operand_specs(section: str, is_output: bool) -> List[Tuple[str, str, str]]:
    """Parse operand list like `'=r'(out), 'f'(x)` -> list of (mode, reg_class, c_expr)."""
    if not section.strip():
        return []
    specs: List[Tuple[str, str, str]] = []
    for item in _split_top_level(section, ","):
        if not item:
            continue
        m = re.match(r'\s*"([^"]+)"\s*\((.*)\)\s*$', item, re.DOTALL)
        if not m:
            raise ValueError(f"Malformed inline PTX operand specification: {item!r}")
        constraint = m.group(1).strip()
        c_expr = m.group(2).strip()
        mode = "rw" if "+" in constraint else ("w" if is_output or "=" in constraint else "r")
        code = constraint.lstrip("=+&")[:1].lower()
        specs.append((mode, code or "r", c_expr))
    return specs


_CONSTRAINT_TO_PTX: Dict[str, Tuple[str, str]] = {
    "r": (".u32", "%r"),
    "b": (".u32", "%r"),
    "n": (".u32", "%r"),
    "i": (".u32", "%r"),
    "h": (".u16", "%rs"),
    "l": (".u64", "%rd"),
    "f": (".f32", "%f"),
    "d": (".f64", "%fd"),
}


def extract_inline_ptx_kernel(c_or_cu_source: str, kernel_name: str = "inline_asm_kernel") -> str:
    """Extract CUDA C++ `asm [volatile](...);` into a runnable PTX `.visible .entry` kernel."""
    m = re.search(r"\b(?:__asm__|asm)\b(?:\s+(?:__volatile__|volatile))?\s*\(", c_or_cu_source)
    if not m:
        raise ValueError("No inline PTX asm(...) block found in source")

    start = m.end()
    depth = 1
    in_str = False
    i = start
    while i < len(c_or_cu_source) and depth > 0:
        ch = c_or_cu_source[i]
        if in_str:
            if ch == "\\" and i + 1 < len(c_or_cu_source):
                i += 1
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
        i += 1

    if depth != 0:
        raise ValueError("Unterminated inline asm(...) block")

    inner = c_or_cu_source[start:i]
    sections = _split_top_level(inner, ":")
    template = _decode_c_string_literals(sections[0])
    outputs = _parse_operand_specs(sections[1], is_output=True) if len(sections) > 1 else []
    inputs = _parse_operand_specs(sections[2], is_output=False) if len(sections) > 2 else []
    all_ops = outputs + inputs

    params_decl: List[str] = []
    reg_decls_by_type: Dict[str, List[str]] = {}
    prologue: List[str] = []
    epilogue: List[str] = []
    op_regs: List[str] = []

    type_counters: Dict[str, int] = {}
    ptr_counter = 0

    for idx, (mode, code, _c_expr) in enumerate(all_ops):
        ptx_ty, prefix = _CONSTRAINT_TO_PTX.get(code, (".u32", "%r"))
        reg_idx = type_counters.get(prefix, 0)
        type_counters[prefix] = reg_idx + 1
        reg_name = f"{prefix}asm{reg_idx}"
        op_regs.append(reg_name)
        reg_decls_by_type.setdefault(ptx_ty, []).append(reg_name)

        pname = f"asm_param_{idx}"
        if mode in {"w", "rw"}:
            params_decl.append(f"    .param .u64 {pname}")
            ptr_reg = f"%rd_asm_ptr{ptr_counter}"
            ptr_counter += 1
            reg_decls_by_type.setdefault(".u64", []).append(ptr_reg)
            prologue.append(f"    ld.param.u64 {ptr_reg}, [{pname}];")
            if mode == "rw":
                prologue.append(f"    ld.global{ptx_ty} {reg_name}, [{ptr_reg}];")
            epilogue.append(f"    st.global{ptx_ty} [{ptr_reg}], {reg_name};")
        else:
            params_decl.append(f"    .param {ptx_ty} {pname}")
            prologue.append(f"    ld.param{ptx_ty} {reg_name}, [{pname}];")

    # Replace %N operand placeholders and %% escaped percent signs in one pass
    def _sub_placeholder(match: re.Match[str]) -> str:
        if match.group(1) == "%":
            return "%"
        op_idx = int(match.group(2))
        if op_idx >= len(op_regs):
            raise ValueError(f"Inline PTX operand %{op_idx} out of range (have {len(op_regs)})")
        return op_regs[op_idx]

    rendered_body = re.sub(r"%(%|(\d+))", _sub_placeholder, template)

    # Declare any literal %rN/%rdN/%fN/%pN registers referenced directly in template
    for lit_reg in set(re.findall(r"%(rd|r|f|p)\d+\b", rendered_body)):
        pass
    for match in re.finditer(r"(%(rd|r|f|p)\d+)\b", rendered_body):
        full_reg, family = match.group(1), match.group(2)
        ty = {"r": ".u32", "rd": ".u64", "f": ".f32", "p": ".pred"}[family]
        bucket = reg_decls_by_type.setdefault(ty, [])
        if full_reg not in bucket:
            bucket.append(full_reg)

    body_lines: List[str] = []
    for raw_line in rendered_body.splitlines():
        stmt = raw_line.strip()
        if not stmt:
            continue
        if not stmt.endswith(";") and not stmt.endswith(":"):
            stmt += ";"
        body_lines.append(f"    {stmt}")

    reg_lines = [
        f"    .reg {ptx_ty} {', '.join(regs)};"
        for ptx_ty, regs in reg_decls_by_type.items()
        if regs
    ]

    param_block = ",\n".join(params_decl)
    out_lines = [
        ".version 7.8",
        ".target sm_80",
        ".address_size 64",
        "",
        f".visible .entry {kernel_name}(",
    ]
    if param_block:
        out_lines.append(param_block)
    out_lines.extend([
        ")",
        "{",
        *reg_lines,
        *prologue,
        *body_lines,
        *epilogue,
        "    ret;",
        "}",
    ])
    return "\n".join(out_lines)
