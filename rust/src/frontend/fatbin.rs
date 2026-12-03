//! Bounded fatbin / ELF unpacker and inline-asm extractor (port of the
//! extraction side of `frontend/fatbin_unpacker.py`). `pack_fatbin_container`
//! only builds test fixtures and is not ported.

use flate2::{Decompress, FlushDecompress, Status};
use indexmap::IndexMap;

use super::sass::{lift_cubin_sass_to_ptx, u16_at, u32_at, u64_at};
use crate::py::{self, PyErr, PyResult};

pub const FATBIN_MAGIC: u32 = 0xBA55_ED50;
pub const FATBIN_FLAG_COMPRESSED: u64 = 0x2000;
pub const MAX_CONTAINER_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_DECOMPRESSED_RATIO: usize = 32;

/// `bytes.decode("utf-8")` with CPython's `UnicodeDecodeError` message.
pub fn decode_utf8_strict(b: &[u8]) -> PyResult<String> {
    match std::str::from_utf8(b) {
        Ok(s) => Ok(s.to_string()),
        Err(e) => {
            let start = e.valid_up_to();
            let (end, reason) = match e.error_len() {
                Some(n) => {
                    let lead = b[start];
                    let bad_start = n == 1 && ((0x80..=0xC1).contains(&lead) || lead >= 0xF5);
                    (
                        start + n,
                        if bad_start {
                            "invalid start byte"
                        } else {
                            "invalid continuation byte"
                        },
                    )
                }
                None => (b.len(), "unexpected end of data"),
            };
            let msg = if end - start == 1 {
                format!(
                    "'utf-8' codec can't decode byte 0x{:02x} in position {}: {}",
                    b[start], start, reason
                )
            } else {
                format!(
                    "'utf-8' codec can't decode bytes in position {}-{}: {}",
                    start,
                    end - 1,
                    reason
                )
            };
            Err(PyErr::new("UnicodeDecodeError", msg))
        }
    }
}

fn zlib_error(e: &flate2::DecompressError, during: &str) -> PyErr {
    let text = if e.needs_dictionary().is_some() {
        format!("Error 2 {during}")
    } else {
        format!(
            "Error -3 {during}: {}",
            e.message().unwrap_or("invalid input data")
        )
    };
    PyErr::fatbin(format!("Corrupt compressed fatbin payload: {text}"))
}

/// `_bounded_zlib_decompress(compressed, declared_size)`.
fn bounded_zlib_decompress(compressed: &[u8], declared: u64) -> PyResult<Vec<u8>> {
    let clen = compressed.len();
    if clen == 0 {
        if declared != 0 {
            return Err(PyErr::fatbin(
                "Compressed payload is empty while declared size is non-zero",
            ));
        }
        return Ok(Vec::new());
    }
    let ratio_cap = std::cmp::max(clen * MAX_DECOMPRESSED_RATIO, 1);
    if clen > MAX_CONTAINER_BYTES {
        return Err(PyErr::fatbin(
            "Compressed payload exceeds MAX_CONTAINER_BYTES",
        ));
    }
    if declared as u128 > MAX_CONTAINER_BYTES as u128 {
        return Err(PyErr::fatbin(format!("Declared decompressed size {declared} exceeds MAX_CONTAINER_BYTES ({MAX_CONTAINER_BYTES})")));
    }
    if declared > 0 && declared as u128 > (clen * MAX_DECOMPRESSED_RATIO) as u128 {
        return Err(PyErr::fatbin(format!(
            "Declared decompression ratio ({}x) exceeds {MAX_DECOMPRESSED_RATIO}x cap",
            fmt_1f(declared as f64 / clen as f64)
        )));
    }
    let allowed_max = std::cmp::min(MAX_CONTAINER_BYTES, ratio_cap);

    // dobj.decompress(compressed, allowed_max)
    let mut d = Decompress::new(true);
    let mut out = vec![0u8; allowed_max];
    let mut produced = 0usize;
    let mut ended = false;
    loop {
        let consumed = d.total_in() as usize;
        let before_out = produced;
        let st = d
            .decompress(
                &compressed[consumed..],
                &mut out[produced..],
                FlushDecompress::Sync,
            )
            .map_err(|e| zlib_error(&e, "while decompressing data"))?;
        produced = d.total_out() as usize;
        if st == Status::StreamEnd {
            ended = true;
            break;
        }
        if produced == allowed_max || (produced == before_out && d.total_in() as usize == consumed)
        {
            break;
        }
    }
    out.truncate(produced);
    let unconsumed_tail = !ended && (d.total_in() as usize) < clen;
    if unconsumed_tail {
        return Err(PyErr::fatbin(format!(
            "Decompression bomb detected: output exceeds {MAX_DECOMPRESSED_RATIO}x / container cap"
        )));
    }
    // dobj.flush(): drain whatever output is still pending inside the inflater.
    if !ended {
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let before = d.total_out();
            let st = d
                .decompress(&[], &mut buf, FlushDecompress::Finish)
                .map_err(|e| zlib_error(&e, "while flushing"))?;
            let n = (d.total_out() - before) as usize;
            out.extend_from_slice(&buf[..n]);
            if st == Status::StreamEnd || n == 0 {
                break;
            }
        }
    }
    let total = out;
    if total.len() > MAX_CONTAINER_BYTES {
        return Err(PyErr::fatbin(
            "Decompressed output exceeds MAX_CONTAINER_BYTES",
        ));
    }
    if total.len() > clen * MAX_DECOMPRESSED_RATIO {
        return Err(PyErr::fatbin(format!(
            "Actual decompression ratio ({}x) exceeds {MAX_DECOMPRESSED_RATIO}x cap",
            fmt_1f(total.len() as f64 / clen as f64)
        )));
    }
    if declared > 0 && total.len() as u64 != declared {
        return Err(PyErr::fatbin(format!(
            "Decompressed byte count ({}) does not match header size ({declared})",
            total.len()
        )));
    }
    Ok(total)
}

/// Python `f"{x:.1f}"`.
fn fmt_1f(x: f64) -> String {
    format!("{x:.1}")
}

/// `_extract_elf_nv_fatbin(blob)`.
fn extract_elf_nv_fatbin(blob: &[u8]) -> PyResult<Option<Vec<u8>>> {
    if blob.len() < 64 || !blob.starts_with(b"\x7fELF") {
        return Ok(None);
    }
    if blob[4] != 2 || blob[5] != 1 {
        return Err(PyErr::fatbin(
            "Unsupported ELF class/endianness for fatbin container",
        ));
    }
    let e_shoff = u64_at(blob, 40) as u128;
    let e_shentsize = u16_at(blob, 58) as u128;
    let e_shnum = u16_at(blob, 60) as u128;
    let e_shstrndx = u16_at(blob, 62) as u128;
    if e_shoff == 0 || e_shnum == 0 || e_shentsize < 64 {
        return Ok(None);
    }
    let table_end = e_shoff + e_shnum * e_shentsize;
    if table_end > blob.len() as u128 || e_shstrndx >= e_shnum {
        return Err(PyErr::fatbin(
            "Truncated or out-of-bounds ELF section header table",
        ));
    }
    let hdr = |off: u128| -> (u128, u128, u128) {
        let o = off as usize;
        (
            u32_at(blob, o) as u128,
            u64_at(blob, o + 24) as u128,
            u64_at(blob, o + 32) as u128,
        )
    };
    let (_, str_off, str_size) = hdr(e_shoff + e_shstrndx * e_shentsize);
    if str_off + str_size > blob.len() as u128 {
        return Err(PyErr::fatbin("Out-of-bounds ELF string table"));
    }
    let shstrtab = &blob[str_off as usize..(str_off + str_size) as usize];
    for idx in 0..e_shnum {
        let (sh_name, sec_off, sec_size) = hdr(e_shoff + idx * e_shentsize);
        if sh_name >= shstrtab.len() as u128 {
            continue;
        }
        let s = sh_name as usize;
        let end = shstrtab[s..]
            .iter()
            .position(|&c| c == 0)
            .map(|p| s + p)
            .unwrap_or(shstrtab.len());
        let name = &shstrtab[s..end];
        if name == b".nv_fatbin" || name == b"__nv_relfatbin" {
            if sec_off + sec_size > blob.len() as u128 {
                return Err(PyErr::fatbin("Out-of-bounds .nv_fatbin ELF section"));
            }
            return Ok(Some(
                blob[sec_off as usize..(sec_off + sec_size) as usize].to_vec(),
            ));
        }
    }
    Ok(None)
}

/// `unpack_ptx_source(data)` for a bytes input.
pub fn unpack_ptx_source(data: &[u8]) -> PyResult<String> {
    let mut blob: Vec<u8> = data.to_vec();
    if blob.len() > MAX_CONTAINER_BYTES {
        return Err(PyErr::fatbin(format!(
            "Container size {} exceeds MAX_CONTAINER_BYTES ({MAX_CONTAINER_BYTES})",
            blob.len()
        )));
    }
    if blob.is_empty() {
        return Err(PyErr::fatbin("Empty image input"));
    }
    if blob.starts_with(b"\x7fELF") {
        match extract_elf_nv_fatbin(&blob)? {
            None => {
                if let Some(lifted) = lift_cubin_sass_to_ptx(&blob)? {
                    return Ok(lifted);
                }
                return Err(PyErr::fatbin(
                    "ELF image contains no .nv_fatbin section (binary-only ELF not supported)",
                ));
            }
            Some(extracted) => blob = extracted,
        }
    }
    if blob.len() >= 4 {
        let magic = u32_at(&blob, 0);
        if magic != FATBIN_MAGIC {
            let text = decode_utf8_strict(&blob)
                .map_err(|_| PyErr::fatbin("Invalid fatbin magic and non-UTF8 payload"))?;
            if text.contains(".entry") || text.contains(".version") || text.contains(".visible") {
                return Ok(text);
            }
            return Err(PyErr::fatbin(format!(
                "Unexpected fatbin magic 0x{magic:08x}; expected 0x{FATBIN_MAGIC:08x}"
            )));
        }
    } else {
        return Err(PyErr::fatbin("Truncated fatbin header"));
    }
    if blob.len() < 16 {
        return Err(PyErr::fatbin("Truncated outer fatbin header (< 16 bytes)"));
    }
    let hdr_size = u16_at(&blob, 6) as u128;
    let fat_size = u64_at(&blob, 8) as u128;
    if hdr_size < 16 {
        return Err(PyErr::fatbin("Invalid outer fatbin header"));
    }
    let container_end = hdr_size + fat_size;
    if container_end > blob.len() as u128 || container_end <= hdr_size {
        return Err(PyErr::fatbin("Corrupt or truncated fatbin container size"));
    }
    let mut cursor = hdr_size;
    let mut candidates: Vec<String> = Vec::new();
    let mut saw_cubin_only = false;
    while cursor < container_end {
        if cursor + 64 > container_end {
            return Err(PyErr::fatbin("Truncated fatbin entry header"));
        }
        let c = cursor as usize;
        let kind = u16_at(&blob, c);
        let entry_hdr_size = u32_at(&blob, c + 4) as u128;
        let padded_size = u32_at(&blob, c + 8) as u128;
        let compressed_size = u32_at(&blob, c + 16) as u128;
        let flags = u64_at(&blob, c + 40);
        let uncompressed_size = u64_at(&blob, c + 48) as u128;
        if entry_hdr_size < 64 || cursor + entry_hdr_size > container_end {
            return Err(PyErr::fatbin("Invalid fatbin entry header size"));
        }
        let payload_start = cursor + entry_hdr_size;
        let payload_end = payload_start + padded_size;
        if payload_end > container_end {
            return Err(PyErr::fatbin(
                "Fatbin entry payload overflows container bounds",
            ));
        }
        let is_compressed = flags & FATBIN_FLAG_COMPRESSED != 0 || compressed_size > 0;
        let decompressed: Vec<u8> = if is_compressed {
            if compressed_size == 0 || compressed_size > padded_size {
                return Err(PyErr::fatbin(
                    "Invalid compressed_size in fatbin entry header",
                ));
            }
            let ps = payload_start as usize;
            bounded_zlib_decompress(
                &blob[ps..ps + compressed_size as usize],
                uncompressed_size as u64,
            )?
        } else {
            let raw_len = if 0 < uncompressed_size && uncompressed_size <= padded_size {
                uncompressed_size
            } else {
                padded_size
            };
            let ps = payload_start as usize;
            blob[ps..ps + raw_len as usize].to_vec()
        };
        if kind == 1 {
            let trimmed_len = decompressed
                .iter()
                .rposition(|&b| b != 0)
                .map(|p| p + 1)
                .unwrap_or(0);
            candidates.push(decode_utf8_strict(&decompressed[..trimmed_len])?);
        } else if kind == 2 {
            match lift_cubin_sass_to_ptx(&decompressed)? {
                Some(l) => candidates.push(l),
                None => saw_cubin_only = true,
            }
        }
        cursor = payload_end;
    }
    if !candidates.is_empty() {
        return Ok(candidates.join("\n"));
    }
    if saw_cubin_only {
        return Err(PyErr::fatbin(
            "Fatbin contains only binary CUBIN (kind=2) payloads and no PTX (kind=1) source; compile with PTX retention (-arch=... / -gencode code=compute_XX)",
        ));
    }
    Err(PyErr::fatbin(
        "Fatbin container contained no extractable PTX entries",
    ))
}

// ---------------------------------------------------------------- inline asm

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// `re.search(r"\b(?:__asm__|asm)\b(?:\s+(?:__volatile__|volatile))?\s*\(", src)` -> match end.
fn find_asm(s: &[char]) -> Option<usize> {
    let starts_at = |i: usize, w: &str| -> Option<usize> {
        let wc: Vec<char> = w.chars().collect();
        if i + wc.len() <= s.len() && s[i..i + wc.len()] == wc[..] {
            Some(i + wc.len())
        } else {
            None
        }
    };
    let boundary = |i: usize| -> bool {
        let before = i > 0 && is_word(s[i - 1]);
        let after = i < s.len() && is_word(s[i]);
        before != after
    };
    let ws_end = |mut i: usize| {
        while i < s.len() && py::is_space(s[i]) {
            i += 1;
        }
        i
    };
    for i in 0..s.len() {
        if !boundary(i) {
            continue;
        }
        for kw in ["__asm__", "asm"] {
            let Some(e) = starts_at(i, kw) else { continue };
            if !boundary(e) {
                continue;
            }
            // Optional `\s+(?:__volatile__|volatile)` (greedy, with backtracking).
            let w = ws_end(e);
            if w > e {
                for v in ["__volatile__", "volatile"] {
                    if let Some(ve) = starts_at(w, v) {
                        let p = ws_end(ve);
                        if p < s.len() && s[p] == '(' {
                            return Some(p + 1);
                        }
                    }
                }
            }
            let p = ws_end(e);
            if p < s.len() && s[p] == '(' {
                return Some(p + 1);
            }
        }
    }
    None
}

/// `_split_top_level(text, sep)`.
fn split_top_level(text: &[char], sep: char) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur: Vec<char> = Vec::new();
    let mut depth: i64 = 0;
    let mut in_str = false;
    let mut i = 0;
    while i < text.len() {
        let ch = text[i];
        if in_str {
            cur.push(ch);
            if ch == '\\' && i + 1 < text.len() {
                i += 1;
                cur.push(text[i]);
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
            cur.push(ch);
        } else if ch == '(' {
            depth += 1;
            cur.push(ch);
        } else if ch == ')' {
            depth = std::cmp::max(0, depth - 1);
            cur.push(ch);
        } else if ch == sep && depth == 0 {
            parts.push(py::strip(&cur.iter().collect::<String>()).to_string());
            cur.clear();
            i += 1;
            continue;
        } else {
            cur.push(ch);
        }
        i += 1;
    }
    parts.push(py::strip(&cur.iter().collect::<String>()).to_string());
    parts
}

/// `_decode_c_string_literals(expr)`.
fn decode_c_string_literals(expr: &str) -> PyResult<String> {
    let s: Vec<char> = expr.chars().collect();
    let mut lits = Vec::new();
    let mut p = 0;
    while p < s.len() {
        if s[p] != '"' {
            p += 1;
            continue;
        }
        let mut j = p + 1;
        let mut ok = None;
        while j < s.len() {
            match s[j] {
                '"' => {
                    ok = Some(j);
                    break;
                }
                '\\' => {
                    if j + 1 < s.len() && s[j + 1] != '\n' {
                        j += 2;
                    } else {
                        break;
                    }
                }
                _ => j += 1,
            }
        }
        match ok {
            Some(end) => {
                lits.push(s[p + 1..end].iter().collect::<String>());
                p = end + 1;
            }
            None => p += 1,
        }
    }
    if lits.is_empty() {
        return Err(PyErr::value_error(format!(
            "Expected quoted inline asm template in: {}",
            py::repr_str(expr)
        )));
    }
    let joined = lits.concat();
    Ok(joined
        .replace("\\n", "\n")
        .replace("\\t", "\t")
        .replace("\\\"", "\"")
        .replace("\\\\", "\\"))
}

/// `re.match(r'\s*"([^"]+)"\s*\((.*)\)\s*$', item, re.DOTALL)`.
fn match_operand(item: &str) -> Option<(String, String)> {
    let s: Vec<char> = item.chars().collect();
    let mut i = 0;
    while i < s.len() && py::is_space(s[i]) {
        i += 1;
    }
    if i >= s.len() || s[i] != '"' {
        return None;
    }
    let cs = i + 1;
    let mut j = cs;
    while j < s.len() && s[j] != '"' {
        j += 1;
    }
    if j == cs || j >= s.len() {
        return None;
    }
    let constraint: String = s[cs..j].iter().collect();
    let mut k = j + 1;
    while k < s.len() && py::is_space(s[k]) {
        k += 1;
    }
    if k >= s.len() || s[k] != '(' {
        return None;
    }
    let es = k + 1;
    // Greedy `.*` then `\)\s*$`: the last ')' followed only by whitespace.
    let mut close = None;
    for q in (es..s.len()).rev() {
        if s[q] == ')' && s[q + 1..].iter().all(|&c| py::is_space(c)) {
            close = Some(q);
            break;
        }
    }
    let q = close?;
    Some((constraint, s[es..q].iter().collect()))
}

type Spec = (String, String, String);

fn parse_operand_specs(section: &str, is_output: bool) -> PyResult<Vec<Spec>> {
    if py::strip(section).is_empty() {
        return Ok(Vec::new());
    }
    let mut specs = Vec::new();
    let chars: Vec<char> = section.chars().collect();
    for item in split_top_level(&chars, ',') {
        if item.is_empty() {
            continue;
        }
        let Some((constraint, c_expr)) = match_operand(&item) else {
            return Err(PyErr::value_error(format!(
                "Malformed inline PTX operand specification: {}",
                py::repr_str(&item)
            )));
        };
        let constraint = py::strip(&constraint).to_string();
        let mode = if constraint.contains('+') {
            "rw"
        } else if is_output || constraint.contains('=') {
            "w"
        } else {
            "r"
        };
        let code: String = py::lstrip_chars(&constraint, "=+&")
            .chars()
            .take(1)
            .collect::<String>()
            .to_lowercase();
        specs.push((
            mode.to_string(),
            if code.is_empty() {
                "r".to_string()
            } else {
                code
            },
            py::strip(&c_expr).to_string(),
        ));
    }
    Ok(specs)
}

fn constraint_to_ptx(code: &str) -> (&'static str, &'static str) {
    match code {
        "r" | "b" | "n" | "i" => (".u32", "%r"),
        "h" => (".u16", "%rs"),
        "l" => (".u64", "%rd"),
        "f" => (".f32", "%f"),
        "d" => (".f64", "%fd"),
        _ => (".u32", "%r"),
    }
}

/// `extract_inline_ptx_kernel(source, kernel_name)`.
pub fn extract_inline_ptx_kernel(src: &str, kernel_name: &str) -> PyResult<String> {
    let s: Vec<char> = src.chars().collect();
    let start = find_asm(&s)
        .ok_or_else(|| PyErr::value_error("No inline PTX asm(...) block found in source"))?;
    let mut depth = 1;
    let mut in_str = false;
    let mut i = start;
    while i < s.len() && depth > 0 {
        let ch = s[i];
        if in_str {
            if ch == '\\' && i + 1 < s.len() {
                i += 1;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
        } else if ch == '(' {
            depth += 1;
        } else if ch == ')' {
            depth -= 1;
            if depth == 0 {
                break;
            }
        }
        i += 1;
    }
    if depth != 0 {
        return Err(PyErr::value_error("Unterminated inline asm(...) block"));
    }
    let sections = split_top_level(&s[start..i], ':');
    let template = decode_c_string_literals(&sections[0])?;
    let outputs = if sections.len() > 1 {
        parse_operand_specs(&sections[1], true)?
    } else {
        Vec::new()
    };
    let inputs = if sections.len() > 2 {
        parse_operand_specs(&sections[2], false)?
    } else {
        Vec::new()
    };

    let mut params_decl = Vec::new();
    let mut regs_by_type: IndexMap<String, Vec<String>> = IndexMap::new();
    let mut prologue = Vec::new();
    let mut epilogue = Vec::new();
    let mut op_regs: Vec<String> = Vec::new();
    let mut counters: IndexMap<&str, usize> = IndexMap::new();
    let mut ptr_counter = 0;
    for (idx, (mode, code, _)) in outputs.iter().chain(inputs.iter()).enumerate() {
        let (ty, prefix) = constraint_to_ptx(code);
        let ri = *counters.get(prefix).unwrap_or(&0);
        counters.insert(prefix, ri + 1);
        let reg = format!("{prefix}asm{ri}");
        op_regs.push(reg.clone());
        regs_by_type
            .entry(ty.to_string())
            .or_default()
            .push(reg.clone());
        let pname = format!("asm_param_{idx}");
        if mode == "w" || mode == "rw" {
            params_decl.push(format!("    .param .u64 {pname}"));
            let ptr = format!("%rd_asm_ptr{ptr_counter}");
            ptr_counter += 1;
            regs_by_type
                .entry(".u64".to_string())
                .or_default()
                .push(ptr.clone());
            prologue.push(format!("    ld.param.u64 {ptr}, [{pname}];"));
            if mode == "rw" {
                prologue.push(format!("    ld.global{ty} {reg}, [{ptr}];"));
            }
            epilogue.push(format!("    st.global{ty} [{ptr}], {reg};"));
        } else {
            params_decl.push(format!("    .param {ty} {pname}"));
            prologue.push(format!("    ld.param{ty} {reg}, [{pname}];"));
        }
    }

    // re.sub(r"%(%|(\d+))", ...)
    let t: Vec<char> = template.chars().collect();
    let mut body = String::new();
    let mut p = 0;
    while p < t.len() {
        if t[p] == '%' && p + 1 < t.len() {
            if t[p + 1] == '%' {
                body.push('%');
                p += 2;
                continue;
            }
            if t[p + 1].is_ascii_digit() {
                let mut q = p + 1;
                while q < t.len() && t[q].is_ascii_digit() {
                    q += 1;
                }
                let digits: String = t[p + 1..q].iter().collect();
                let n = py::int_digits(&digits)?;
                if n < 0 || n as usize >= op_regs.len() {
                    return Err(PyErr::value_error(format!(
                        "Inline PTX operand %{n} out of range (have {})",
                        op_regs.len()
                    )));
                }
                body.push_str(&op_regs[n as usize]);
                p = q;
                continue;
            }
        }
        body.push(t[p]);
        p += 1;
    }

    // for match in re.finditer(r"(%(rd|r|f|p)\d+)\b", body)
    let b: Vec<char> = body.chars().collect();
    let mut q = 0;
    while q < b.len() {
        if b[q] == '%' {
            let mut found = None;
            for fam in ["rd", "r", "f", "p"] {
                let fc: Vec<char> = fam.chars().collect();
                let fs = q + 1;
                if fs + fc.len() <= b.len() && b[fs..fs + fc.len()] == fc[..] {
                    let ds = fs + fc.len();
                    let mut de = ds;
                    while de < b.len() && b[de].is_ascii_digit() {
                        de += 1;
                    }
                    if de > ds && (de >= b.len() || !is_word(b[de])) {
                        found = Some((fam, de));
                        break;
                    }
                }
            }
            if let Some((fam, end)) = found {
                let full: String = b[q..end].iter().collect();
                let ty = match fam {
                    "r" => ".u32",
                    "rd" => ".u64",
                    "f" => ".f32",
                    _ => ".pred",
                };
                let bucket = regs_by_type.entry(ty.to_string()).or_default();
                if !bucket.contains(&full) {
                    bucket.push(full);
                }
                q = end;
                continue;
            }
        }
        q += 1;
    }

    let mut body_lines = Vec::new();
    for raw in py::splitlines(&body) {
        let mut stmt = py::strip(raw).to_string();
        if stmt.is_empty() {
            continue;
        }
        if !stmt.ends_with(';') && !stmt.ends_with(':') {
            stmt.push(';');
        }
        body_lines.push(format!("    {stmt}"));
    }
    let reg_lines: Vec<String> = regs_by_type
        .iter()
        .filter(|(_, r)| !r.is_empty())
        .map(|(ty, r)| format!("    .reg {ty} {};", r.join(", ")))
        .collect();
    let param_block = params_decl.join(",\n");
    let mut out = vec![
        ".version 7.8".to_string(),
        ".target sm_80".to_string(),
        ".address_size 64".to_string(),
        String::new(),
        format!(".visible .entry {kernel_name}("),
    ];
    if !param_block.is_empty() {
        out.push(param_block);
    }
    out.push(")".into());
    out.push("{".into());
    out.extend(reg_lines);
    out.extend(prologue);
    out.extend(body_lines);
    out.extend(epilogue);
    out.push("    ret;".into());
    out.push("}".into());
    Ok(out.join("\n"))
}
