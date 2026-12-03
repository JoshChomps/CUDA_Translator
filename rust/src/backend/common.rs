//! Helpers shared by the three backends (each Python backend has its own copy of
//! these methods; they are identical apart from the hex-float literal rendering).

use indexmap::IndexMap;

use crate::ir::inst::InstKind;
use crate::ir::module::{BasicBlock, Kernel};
use crate::ir::types::AddressSpace;
use crate::py;

pub fn special_reg(op: &str) -> Option<&'static str> {
    Some(match op {
        "%tid.x" => "tid_x",
        "%tid.y" => "tid_y",
        "%tid.z" => "tid_z",
        "%ctaid.x" => "ctaid_x",
        "%ctaid.y" => "ctaid_y",
        "%ctaid.z" => "ctaid_z",
        "%ntid.x" => "ntid_x",
        "%ntid.y" => "ntid_y",
        "%ntid.z" => "ntid_z",
        "%nctaid.x" => "nctaid_x",
        "%nctaid.y" => "nctaid_y",
        "%nctaid.z" => "nctaid_z",
        _ => return None,
    })
}

/// `_clean_reg_name(name)`.
pub fn clean_reg_name(name: &str) -> String {
    if let Some(s) = special_reg(name) {
        return s.to_string();
    }
    let r = name
        .replace('%', "r_")
        .replace(['.', '$'], "_")
        .replace(['[', ']'], "");
    py::strip(&r).to_string()
}

/// How a backend renders a decoded `0f`/`0d` hex float literal.
pub enum HexFloat {
    F32(f32, String),
    F64(f64),
}

/// Decode a PTX hex float literal exactly as `_resolve_operand` does
/// (`struct.unpack(">f", bytes.fromhex(op[2:]))`); `None` falls through.
pub fn decode_hex_float(op: &str) -> Option<HexFloat> {
    let n = op.chars().count();
    if (op.starts_with("0f") || op.starts_with("0F")) && n == 10 {
        let hex: String = op.chars().skip(2).collect();
        if let Some(b) = py::fromhex(&hex) {
            if b.len() == 4 {
                return Some(HexFloat::F32(
                    f32::from_be_bytes([b[0], b[1], b[2], b[3]]),
                    hex,
                ));
            }
        }
    }
    if (op.starts_with("0d") || op.starts_with("0D")) && n == 18 {
        let hex: String = op.chars().skip(2).collect();
        if let Some(b) = py::fromhex(&hex) {
            if b.len() == 8 {
                let mut a = [0u8; 8];
                a.copy_from_slice(&b);
                return Some(HexFloat::F64(f64::from_be_bytes(a)));
            }
        }
    }
    None
}

/// `s = f"{val}"; if "." not in s and "e" not in s: s += ".0"`.
pub fn float_literal(v: f64) -> String {
    let mut s = py::float_repr(v);
    if !s.contains('.') && !s.contains('e') {
        s.push_str(".0");
    }
    s
}

/// The generic sum-of-products expansion used for any LUT without a shortcut.
pub fn lop3_terms(a: &str, b: &str, c: &str, lut: i128) -> Vec<String> {
    let mut terms = Vec::new();
    for i in 0..8 {
        if (lut >> i) & 1 != 0 {
            let ta = if i & 4 != 0 {
                a.to_string()
            } else {
                format!("(~{a})")
            };
            let tb = if i & 2 != 0 {
                b.to_string()
            } else {
                format!("(~{b})")
            };
            let tc = if i & 1 != 0 {
                c.to_string()
            } else {
                format!("(~{c})")
            };
            terms.push(format!("({ta} & {tb} & {tc})"));
        }
    }
    terms
}

/// `_emit_lop3_expr` of the HIP and Vulkan backends (identical).
pub fn lop3_expr_c(a: &str, b: &str, c: &str, lut: i128) -> String {
    match lut {
        0xEA => format!("(({a} & {b}) | {c})"),
        0xAE => format!("(((~{a}) & ({b} | {c})) | ({a} & {c}))"),
        0x3C => format!("({a} ^ {b})"),
        0x00 => "0u".to_string(),
        0xFF => "(~0u)".to_string(),
        _ => {
            let t = lop3_terms(a, b, c, lut);
            if t.is_empty() {
                "0u".to_string()
            } else {
                t.join(" | ")
            }
        }
    }
}

pub fn cond_symbol(cond: &str) -> &'static str {
    match cond {
        "eq" | "equ" => "==",
        "ne" | "neu" => "!=",
        "lt" | "ltu" | "lo" => "<",
        "le" | "leu" | "ls" => "<=",
        "gt" | "gtu" | "hi" => ">",
        "ge" | "geu" | "hs" => ">=",
        _ => "==",
    }
}

pub fn binary_symbol(op: &str) -> &'static str {
    match op {
        "add" => "+",
        "sub" => "-",
        "mul" => "*",
        "div" => "/",
        "rem" => "%",
        "and" => "&",
        "or" => "|",
        "xor" => "^",
        "shl" => "<<",
        "shr" => ">>",
        _ => "+",
    }
}

/// `{alloc.name: alloc.count for alloc in kernel.shared_allocs}`.
pub fn shared_counts(k: &Kernel) -> IndexMap<String, i128> {
    let mut m = IndexMap::new();
    for a in &k.shared_allocs {
        m.insert(a.name.clone(), a.count);
    }
    m
}

/// The pointer-register -> value map every backend builds by following
/// `ld.param` loads through moves and add/sub. `value` turns a matching param
/// (index) into the stored value; `pointer_only` mirrors the HIP/Vulkan
/// `p.is_pointer` filter.
pub fn ptr_reg_map<V: Clone>(
    k: &Kernel,
    pointer_only: bool,
    value: impl Fn(usize) -> V,
) -> IndexMap<String, V> {
    let mut m: IndexMap<String, V> = IndexMap::new();
    for b in &k.blocks {
        for inst in &b.instructions {
            match &inst.kind {
                InstKind::Load {
                    space: AddressSpace::Param,
                    ptr,
                    dest,
                    ..
                } => {
                    for (pi, p) in k.params.iter().enumerate() {
                        if (!pointer_only || p.is_pointer)
                            && (p.name == *ptr || ptr.contains(p.name.as_str()))
                        {
                            m.insert(clean_reg_name(dest), value(pi));
                        }
                    }
                }
                InstKind::Convert { src, dest, .. } => {
                    let s = clean_reg_name(src);
                    if let Some(v) = m.get(&s).cloned() {
                        m.insert(clean_reg_name(dest), v);
                    }
                }
                InstKind::BinaryOp {
                    op,
                    src1,
                    src2,
                    dest,
                    ..
                } if op == "add" || op == "sub" => {
                    let s1 = clean_reg_name(src1);
                    let s2 = clean_reg_name(src2);
                    if let Some(v) = m.get(&s1).cloned() {
                        m.insert(clean_reg_name(dest), v);
                    } else if let Some(v) = m.get(&s2).cloned() {
                        m.insert(clean_reg_name(dest), v);
                    }
                }
                _ => {}
            }
        }
    }
    m
}

/// `_has_internal_branches` of the Vulkan and TPU backends.
pub fn has_internal_branches(blocks: &[BasicBlock]) -> bool {
    let mut map: IndexMap<&str, &BasicBlock> = IndexMap::new();
    for b in blocks {
        map.insert(b.label.as_str(), b);
    }
    for b in blocks {
        for inst in &b.instructions {
            if let InstKind::Branch { target, .. } = &inst.kind {
                if let Some(tb) = map.get(target.as_str()) {
                    let t = py::lower(target);
                    let trivial = (t.contains("exit") || t.contains("end"))
                        && tb
                            .instructions
                            .iter()
                            .all(|i| matches!(i.kind, InstKind::Return));
                    if !trivial {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Element size and offset index used by every load/store emitter.
pub fn elem_offset(bitwidth: i128, offset: i128) -> i128 {
    let elem_bytes = std::cmp::max(1, bitwidth.div_euclid(8));
    offset.div_euclid(elem_bytes)
}

/// `"{x} + {n}" if n != 0 else "{x}"` style index strings.
pub fn plus_idx(base: &str, n: i128) -> String {
    if n != 0 {
        format!("{base} + {n}")
    } else {
        base.to_string()
    }
}

/// `[clean(r) for r in raw[1:-1].split(",") if r.strip()]`.
pub fn braced_regs(raw: &str) -> Vec<String> {
    let inner = if raw.chars().count() >= 2 {
        &raw[1..raw.len() - 1]
    } else {
        ""
    };
    inner
        .split(',')
        .filter(|r| !py::strip(r).is_empty())
        .map(clean_reg_name)
        .collect()
}

/// `s.startswith("{") and s.endswith("}")` on a stripped string.
pub fn is_braced(s: &str) -> bool {
    s.starts_with('{') && s.ends_with('}')
}

pub fn vec_index(nregs: usize, i: usize, offset_idx: i128) -> String {
    if offset_idx != 0 {
        format!("(tid_x * {nregs} + {i}) + {offset_idx}")
    } else {
        format!("tid_x * {nregs} + {i}")
    }
}
