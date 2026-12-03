//! SM 80/89 SASS lifter (port of the decode side of `frontend/sass_lifter.py`).
//! The encoder helpers (`encode_sm80_inst`, `pack_sass_cubin_section`) only build
//! test fixtures and are not ported.

use indexmap::IndexMap;

use crate::py::PyResult;

const EM_CUDA: u16 = 190;
const MAX_SASS_INSTS: usize = 65536;

fn opcode_name(op: u64) -> Option<&'static str> {
    Some(match op {
        0x202 => "MOV",
        0x210 => "IADD3",
        0x212 => "LOP3",
        0x20C => "ISETP",
        0x220 => "FMUL",
        0x221 => "FADD",
        0x223 => "FFMA",
        0x224 => "IMAD",
        0x919 => "S2R",
        0xB82 => "LDC",
        0x981 => "LDG",
        0x985 => "STG",
        0x984 => "LDS",
        0x988 => "STS",
        0x947 => "BRA",
        0xB1D => "BAR",
        0x94D => "EXIT",
        _ => return None,
    })
}

fn sysreg(id: i64) -> (&'static str, &'static str) {
    match id {
        0x21 => ("%tid.x", "u32"),
        0x22 => ("%tid.y", "u32"),
        0x23 => ("%tid.z", "u32"),
        0x25 => ("%ctaid.x", "u32"),
        0x26 => ("%ctaid.y", "u32"),
        0x27 => ("%ctaid.z", "u32"),
        0x29 => ("%ntid.x", "u32"),
        0x2A => ("%ntid.y", "u32"),
        0x2B => ("%ntid.z", "u32"),
        0x2D => ("%nctaid.x", "u32"),
        _ => ("%tid.x", "u32"),
    }
}

fn code_to_dtype(code: u64) -> Option<&'static str> {
    Some(match code {
        0 => "u32",
        1 => "s32",
        2 => "f32",
        3 => "u64",
        4 => "b32",
        5 => "f64",
        6 => "u8",
        7 => "s8",
        _ => return None,
    })
}

pub(crate) fn u16_at(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
pub(crate) fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().expect("4 bytes"))
}
pub(crate) fn u64_at(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().expect("8 bytes"))
}

/// `bytes.decode("utf-8", errors="ignore")`.
fn decode_ignore(b: &[u8]) -> String {
    let mut out = String::new();
    let mut rest = b;
    loop {
        match std::str::from_utf8(rest) {
            Ok(s) => {
                out.push_str(s);
                return out;
            }
            Err(e) => {
                let good = e.valid_up_to();
                out.push_str(std::str::from_utf8(&rest[..good]).expect("valid prefix"));
                let skip = e.error_len().unwrap_or(rest.len() - good);
                rest = &rest[good + skip..];
            }
        }
    }
}

type Param = (String, String, i64);
/// (kernel name, instruction stream, parameters) of one `.text.<kernel>` section.
type KernelSection = (String, Vec<u8>, Vec<Param>);

fn extract_elf_sass_sections(blob: &[u8]) -> PyResult<Option<(u64, Vec<KernelSection>)>> {
    if blob.len() < 64 || !blob.starts_with(b"\x7fELF") {
        return Ok(None);
    }
    if blob[4] != 2 || blob[5] != 1 {
        return Ok(None);
    }
    let e_machine = u16_at(blob, 18);
    let e_shoff = u64_at(blob, 40) as u128;
    let e_flags = u32_at(blob, 48);
    let e_shentsize = u16_at(blob, 58) as u128;
    let e_shnum = u16_at(blob, 60) as u128;
    let e_shstrndx = u16_at(blob, 62) as u128;
    if e_machine != EM_CUDA || e_shentsize < 64 || e_shnum == 0 {
        return Ok(None);
    }
    if e_shoff == 0 || e_shoff + e_shnum * e_shentsize > blob.len() as u128 {
        return Ok(None);
    }
    if e_shstrndx >= e_shnum {
        return Ok(None);
    }
    let hdr = |off: u128| -> (u32, u128, u128) {
        let o = off as usize;
        (
            u32_at(blob, o),
            u64_at(blob, o + 24) as u128,
            u64_at(blob, o + 32) as u128,
        )
    };
    let (_, shstr_off, shstr_size) = hdr(e_shoff + e_shstrndx * e_shentsize);
    if shstr_off + shstr_size > blob.len() as u128 {
        return Ok(None);
    }
    let shstr = &blob[shstr_off as usize..(shstr_off + shstr_size) as usize];
    let read_name = |off: usize| -> String {
        if off >= shstr.len() {
            return String::new();
        }
        let end = shstr[off..]
            .iter()
            .position(|&c| c == 0)
            .map(|p| off + p)
            .unwrap_or(shstr.len());
        decode_ignore(&shstr[off..end])
    };
    let mut text: IndexMap<String, Vec<u8>> = IndexMap::new();
    let mut info: IndexMap<String, Vec<Param>> = IndexMap::new();
    for idx in 0..e_shnum {
        let (sh_name, sh_off, sh_size) = hdr(e_shoff + idx * e_shentsize);
        if sh_off + sh_size > blob.len() as u128 {
            return Ok(None);
        }
        let name = read_name(sh_name as usize);
        let sec = &blob[sh_off as usize..(sh_off + sh_size) as usize];
        if name.starts_with(".text.") && name.chars().count() > 6 {
            text.insert(name.chars().skip(6).collect(), sec.to_vec());
        } else if name.starts_with(".nv.info.") && name.chars().count() > 9 {
            let mut params = Vec::new();
            if sec.len() >= 2 {
                let np = u16_at(sec, 0);
                let mut cur = 2usize;
                for _ in 0..np {
                    if cur + 6 > sec.len() {
                        break;
                    }
                    let plen = sec[cur] as usize;
                    let tcode = sec[cur + 1] as u64;
                    let poff = u32_at(sec, cur + 2) as i64;
                    cur += 6;
                    if cur + plen > sec.len() {
                        break;
                    }
                    let pname = decode_ignore(&sec[cur..cur + plen]);
                    cur += plen;
                    params.push((
                        pname,
                        code_to_dtype(tcode).unwrap_or("u64").to_string(),
                        poff,
                    ));
                }
            }
            info.insert(name.chars().skip(9).collect(), params);
        }
    }
    if text.is_empty() {
        return Ok(None);
    }
    let sm = match (e_flags & 0xFF) as u64 {
        0 => 80,
        v => v,
    };
    let mut out = Vec::new();
    for (kname, code) in text {
        if code.is_empty() || code.len() % 16 != 0 {
            return Ok(None);
        }
        let params = info.get(&kname).cloned().unwrap_or_else(|| {
            vec![
                ("arg0".into(), "u64".into(), 0x160),
                ("arg1".into(), "u64".into(), 0x168),
            ]
        });
        out.push((kname, code, params));
    }
    Ok(Some((sm, out)))
}

/// Python floor division `a // b` for `b > 0`.
fn floordiv(a: i64, b: i64) -> i64 {
    a.div_euclid(b)
}

fn lift_stream(kname: &str, code: &[u8], params: &[Param]) -> Option<Vec<String>> {
    let n = code.len() / 16;
    if n == 0 || n > MAX_SASS_INSTS {
        return None;
    }
    let mut by_off: IndexMap<i64, (String, String)> = IndexMap::new();
    for (pn, pt, po) in params {
        by_off.insert(*po, (pn.clone(), pt.clone()));
    }
    let mut used_gprs = false;
    let mut used_preds = false;
    let mut targets: IndexMap<i64, String> = IndexMap::new();
    struct D {
        idx: i64,
        pred: u64,
        mn: &'static str,
        rd: u64,
        rs1: u64,
        rs2: u64,
        rs3: u64,
        imm: bool,
        neg: bool,
        hi: i64,
        dtype: &'static str,
        aux: u64,
    }
    let mut decoded = Vec::new();
    let mut saw_exit = false;
    let bra_target = |idx: i64, hi: i64| -> i64 {
        let step = if hi.unsigned_abs() >= 16 {
            floordiv(hi, 16)
        } else {
            hi
        };
        let mut t = idx as i128 + 1 + step as i128;
        if t < 0 || t >= n as i128 {
            t = n as i128 - 1;
        }
        t as i64
    };
    for idx in 0..n {
        let lo = u64_at(code, idx * 16);
        let hi_u = u64_at(code, idx * 16 + 8);
        let mn = opcode_name(lo & 0xFFF)?;
        let pf = (lo >> 12) & 0xF;
        let pred = pf & 7;
        let neg = pf & 8 != 0;
        let rd = (lo >> 16) & 0xFF;
        let rs1 = (lo >> 24) & 0xFF;
        let rs2 = (lo >> 32) & 0xFF;
        let rs3 = (lo >> 40) & 0xFF;
        let imm = (lo >> 48) & 1 != 0;
        let dcode = (lo >> 49) & 0xF;
        let aux = (lo >> 53) & 0x7FF;
        let dtype = code_to_dtype(dcode).unwrap_or("u32");
        let hi = hi_u as i64;
        if pred < 7 {
            used_preds = true;
        }
        if [rd, rs1, rs2, rs3].iter().any(|&r| r < 255) {
            used_gprs = true;
        }
        match mn {
            "BRA" => {
                let t = bra_target(idx as i64, hi);
                targets
                    .entry(t)
                    .or_insert_with(|| format!("$L__SASS_{kname}_{t}"));
            }
            "EXIT" => saw_exit = true,
            "ISETP" if rd < 7 => used_preds = true,
            _ => {}
        }
        decoded.push(D {
            idx: idx as i64,
            pred,
            mn,
            rd,
            rs1,
            rs2,
            rs3,
            imm,
            neg,
            hi,
            dtype,
            aux,
        });
    }
    if !saw_exit {
        return None;
    }
    let mut lines = Vec::new();
    if used_gprs {
        lines.push("    .reg .b64 %r_sass<256>;".to_string());
    }
    if used_preds {
        lines.push("    .reg .pred %p_sass<8>;".to_string());
    }
    for d in &decoded {
        if let Some(l) = targets.get(&d.idx) {
            lines.push(format!("{l}:"));
        }
        let g = if d.pred < 7 {
            format!("@{}%p_sass{} ", if d.neg { "!" } else { "" }, d.pred)
        } else {
            String::new()
        };
        let src2 = if d.imm {
            d.hi.to_string()
        } else {
            format!("%r_sass{}", d.rs2)
        };
        let src3 = if d.imm {
            d.hi.to_string()
        } else {
            format!("%r_sass{}", d.rs3)
        };
        let off = if d.imm && d.hi != 0 {
            format!(" + {}", d.hi)
        } else {
            String::new()
        };
        let (rd, rs1, rs2, rs3, dt) = (d.rd, d.rs1, d.rs2, d.rs3, d.dtype);
        match d.mn {
            "S2R" => {
                let (name, st) = sysreg(d.hi & 0xFF);
                lines.push(format!("    {g}mov.{st} %r_sass{rd}, {name};"));
            }
            "MOV" => {
                let v = if d.imm {
                    d.hi.to_string()
                } else {
                    format!("%r_sass{rs1}")
                };
                lines.push(format!("    {g}mov.{dt} %r_sass{rd}, {v};"));
            }
            "LDC" => {
                if let Some((pn, pt)) = by_off.get(&d.hi) {
                    lines.push(format!("    {g}ld.param.{pt} %r_sass{rd}, [{pn}];"));
                } else {
                    lines.push(format!("    {g}mov.{dt} %r_sass{rd}, 0;"));
                }
            }
            "LDG" => lines.push(format!(
                "    {g}ld.global.{dt} %r_sass{rd}, [%r_sass{rs1}{off}];"
            )),
            "STG" => lines.push(format!(
                "    {g}st.global.{dt} [%r_sass{rs1}{off}], %r_sass{rs2};"
            )),
            "LDS" => lines.push(format!(
                "    {g}ld.shared.{dt} %r_sass{rd}, [%r_sass{rs1}{off}];"
            )),
            "STS" => lines.push(format!(
                "    {g}st.shared.{dt} [%r_sass{rs1}{off}], %r_sass{rs2};"
            )),
            "IADD3" => {
                if rs3 != 255 && !d.imm {
                    lines.push(format!(
                        "    {g}add.{dt} %r_sass{rd}, %r_sass{rs1}, %r_sass{rs2};"
                    ));
                    lines.push(format!(
                        "    {g}add.{dt} %r_sass{rd}, %r_sass{rd}, %r_sass{rs3};"
                    ));
                } else {
                    lines.push(format!(
                        "    {g}add.{dt} %r_sass{rd}, %r_sass{rs1}, {src2};"
                    ));
                }
            }
            "IMAD" => {
                if dt == "s64" || dt == "u64" {
                    lines.push(format!(
                        "    {g}mad.lo.{dt} %r_sass{rd}, %r_sass{rs1}, {src2}, %r_sass{rs3};"
                    ));
                } else {
                    lines.push(format!(
                        "    {g}mad.lo.{dt} %r_sass{rd}, %r_sass{rs1}, {src2}, {src3};"
                    ));
                }
            }
            "FADD" => lines.push(format!("    {g}add.f32 %r_sass{rd}, %r_sass{rs1}, {src2};")),
            "FMUL" => lines.push(format!("    {g}mul.f32 %r_sass{rd}, %r_sass{rs1}, {src2};")),
            "FFMA" => lines.push(format!(
                "    {g}fma.rn.f32 %r_sass{rd}, %r_sass{rs1}, %r_sass{rs2}, %r_sass{rs3};"
            )),
            "LOP3" => lines.push(format!(
                "    {g}lop3.b32 %r_sass{rd}, %r_sass{rs1}, %r_sass{rs2}, %r_sass{rs3}, {};",
                d.aux & 0xFF
            )),
            "ISETP" => {
                let conds = ["lt", "eq", "le", "gt", "ne", "ge"];
                let c = conds[(d.aux % 6) as usize];
                lines.push(format!(
                    "    {g}setp.{c}.{dt} %p_sass{}, %r_sass{rs1}, {src2};",
                    rd & 7
                ));
            }
            "BRA" => {
                let t = bra_target(d.idx, d.hi);
                lines.push(format!("    {g}bra {};", targets[&t]));
            }
            "BAR" => lines.push(format!("    {g}bar.sync 0;")),
            "EXIT" => lines.push(format!("    {g}ret;")),
            _ => {}
        }
    }
    Some(lines)
}

fn param_decl(params: &[Param]) -> String {
    params
        .iter()
        .map(|(n, t, _)| format!(".param .{t} {n}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// `lift_cubin_sass_to_ptx(cubin_bytes)`.
pub fn lift_cubin_sass_to_ptx(cubin: &[u8]) -> PyResult<Option<String>> {
    if cubin.is_empty() {
        return Ok(None);
    }
    if cubin.starts_with(b"\x7fELF") {
        let Some((sm, sections)) = extract_elf_sass_sections(cubin)? else {
            return Ok(None);
        };
        let mut chunks = vec![
            ".version 7.8".to_string(),
            format!(".target sm_{sm}"),
            ".address_size 64".to_string(),
        ];
        for (kname, code, params) in &sections {
            let Some(body) = lift_stream(kname, code, params) else {
                return Ok(None);
            };
            chunks.push(format!(".visible .entry {kname}({})", param_decl(params)));
            chunks.push("{".into());
            chunks.extend(body);
            chunks.push("}".into());
        }
        return Ok(Some(chunks.join("\n")));
    }
    if cubin.starts_with(b"SASS1\x00") && cubin.len() >= 14 {
        let sm = u16_at(cubin, 6);
        let name_len = u16_at(cubin, 8) as usize;
        let nparams = u16_at(cubin, 10) as usize;
        let ninsts = u16_at(cubin, 12) as usize;
        let cur = 14;
        if ninsts == 0 || ninsts > MAX_SASS_INSTS || cur + name_len + ninsts * 16 > cubin.len() {
            return Ok(None);
        }
        let kname = super::fatbin::decode_utf8_strict(&cubin[cur..cur + name_len])?;
        let code = &cubin[cur + name_len..cur + name_len + ninsts * 16];
        let params: Vec<Param> = (0..nparams)
            .map(|i| (format!("arg{i}"), "u64".to_string(), 0x160 + i as i64 * 8))
            .collect();
        let Some(body) = lift_stream(&kname, code, &params) else {
            return Ok(None);
        };
        let mut out = vec![
            ".version 7.8".to_string(),
            format!(".target sm_{sm}"),
            ".address_size 64".to_string(),
            format!(".visible .entry {kname}({})", param_decl(&params)),
            "{".to_string(),
        ];
        out.extend(body);
        out.push("}".to_string());
        return Ok(Some(out.join("\n")));
    }
    Ok(None)
}
