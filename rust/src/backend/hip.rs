//! AMD ROCm / HIP C++ code generator (port of `backend/hip_backend.py`).

use std::collections::HashSet;

use indexmap::IndexMap;

use super::common::*;
use crate::ir::inst::{Inst, InstKind};
use crate::ir::module::{Kernel, KernelParam, Module};
use crate::ir::types::{AddressSpace, Type};
use crate::py::strip;

pub fn map_type(t: &Type) -> &'static str {
    map_name(&t.to_string().to_lowercase())
}

fn map_name(name: &str) -> &'static str {
    match name {
        "f16" => "__half",
        "f32" => "float",
        "f64" => "double",
        "e4m3" | "e5m2" => "uint8_t",
        "s8" => "int8_t",
        "s16" => "int16_t",
        "s32" => "int",
        "s64" => "int64_t",
        "u8" => "uint8_t",
        "u16" => "uint16_t",
        "u32" => "unsigned int",
        "u64" => "uint64_t",
        "b8" => "uint8_t",
        "b16" => "uint16_t",
        "b32" => "unsigned int",
        "b64" => "uint64_t",
        "pred" => "bool",
        "bf16x2" | "f16x2" => "__half2",
        "e4m3x2" | "e5m2x2" => "uint16_t",
        "f32x2" => "float2",
        "f32x4" => "float4",
        "u32x2" | "b32x2" => "uint2",
        "u32x4" | "b32x4" => "uint4",
        "s32x2" => "int2",
        "s32x4" => "int4",
        _ => "unsigned int",
    }
}

/// Plain numeric types the backend converts between: (is_float, bits).
fn num(t: Option<&Type>) -> Option<(bool, i128)> {
    Some(match t?.to_string().to_lowercase().as_str() {
        "f32" => (true, 32),
        "f64" => (true, 64),
        "s8" | "u8" | "b8" => (false, 8),
        "s16" | "u16" | "b16" => (false, 16),
        "s32" | "u32" | "b32" => (false, 32),
        "s64" | "u64" | "b64" => (false, 64),
        _ => return None,
    })
}

fn as_float(expr: &str, bits: i128) -> String {
    if bits == 32 {
        format!("__uint_as_float({expr})")
    } else {
        format!("__longlong_as_double({expr})")
    }
}

fn as_bits(expr: &str, bits: i128) -> String {
    if bits == 32 {
        format!("__float_as_uint({expr})")
    } else {
        format!("__double_as_longlong({expr})")
    }
}

/// The value at byte address `base + off`.
fn deref(ctype: &str, base: &str, off: i128) -> String {
    let addr = if off != 0 {
        format!("{base} + {off}")
    } else {
        base.to_string()
    };
    format!("(*(({ctype}*)(uintptr_t)({addr})))")
}

/// The thread's element at byte address `base + off`.
fn indexed(ctype: &str, base: &str, off: i128) -> String {
    let addr = if off != 0 {
        format!("{base} + {off}")
    } else {
        base.to_string()
    };
    format!("(*(({ctype}*)(uintptr_t)({addr}) + global_idx))")
}

/// `0fXXXXXXXX` / `0dXXXXXXXXXXXXXXXX` of the given width: its hex digits.
fn hex_float_digits(s: &str, bits: i128) -> Option<&str> {
    let (prefixes, len) = if bits == 32 {
        (["0f", "0F"], 10)
    } else if bits == 64 {
        (["0d", "0D"], 18)
    } else {
        return None;
    };
    if !prefixes.iter().any(|p| s.starts_with(p)) || s.chars().count() != len {
        return None;
    }
    let digits = &s[2..];
    (!digits.is_empty() && digits.chars().all(|c| c.is_ascii_hexdigit())).then_some(digits)
}

fn resolve(op: &str) -> String {
    if let Some(s) = special_reg(op) {
        return s.to_string();
    }
    match decode_hex_float(op) {
        Some(HexFloat::F32(v, _)) => {
            let v = v as f64;
            if v.is_nan() {
                "__builtin_nanf(\"\")".to_string()
            } else if v.is_infinite() {
                if v > 0.0 {
                    "(__builtin_inff())"
                } else {
                    "(-__builtin_inff())"
                }
                .to_string()
            } else {
                format!("{}f", float_literal(v))
            }
        }
        Some(HexFloat::F64(v)) => {
            if v.is_nan() {
                "__builtin_nan(\"\")".to_string()
            } else if v.is_infinite() {
                if v > 0.0 {
                    "(__builtin_inf())"
                } else {
                    "(-__builtin_inf())"
                }
                .to_string()
            } else {
                float_literal(v)
            }
        }
        None => clean_reg_name(op),
    }
}

fn clean_label(label: &str) -> String {
    let c = clean_reg_name(label);
    if c.chars().next().is_some_and(|ch| ch.is_ascii_digit()) {
        format!("lbl_{c}")
    } else {
        c
    }
}

/// Per-kernel context for instruction emission.
struct Ctx<'a> {
    regs: &'a IndexMap<String, Type>,
    ptr_info: IndexMap<String, (String, &'static str)>,
    addr_regs: HashSet<String>,
    addr_syms: HashSet<String>,
    global_syms: HashSet<String>,
    params: IndexMap<String, &'a KernelParam>,
    shared: IndexMap<String, i128>,
    shared_bits: IndexMap<String, i128>,
}

impl Ctx<'_> {
    fn reg(&self, s: &str) -> Option<&Type> {
        self.regs.get(s)
    }

    /// `op` as a C expression of type `want`: a pointer used as a number becomes
    /// uint64_t, a float kept in an integer register (or the reverse) has its bits
    /// reinterpreted, a hex-float literal in an integer context keeps its bits,
    /// and with `cast_int` an integer register is cast to the instruction's type
    /// (signedness matters for compares, shifts, division, min/max, widening).
    fn operand(&self, op: &str, want: Option<&Type>, cast_int: bool) -> String {
        let s = strip(op);
        let c = clean_reg_name(s);
        if self.addr_syms.contains(s) || self.ptr_info.contains_key(&c) {
            return format!("((uint64_t)(uintptr_t){c})");
        }
        let Some((wf, wb)) = num(want) else {
            return resolve(op);
        };
        let rt = num(self.reg(s));
        if wf {
            if let Some((false, b)) = rt {
                if b == wb {
                    return as_float(&c, wb);
                }
            }
            return resolve(op);
        }
        if let Some(d) = hex_float_digits(s, wb) {
            return if wb == 32 {
                format!("0x{d}u")
            } else {
                format!("0x{d}ull")
            };
        }
        if let Some((true, b)) = rt {
            if b == wb {
                return as_bits(&c, wb);
            }
        }
        if let (true, Some((false, _)), Some(want)) = (cast_int, rt, want) {
            let wt = map_type(want);
            if map_type(&self.regs[s]) != wt {
                return format!("(({wt}){c})");
            }
        }
        resolve(op)
    }

    fn op(&self, op: &str, want: &Type) -> String {
        self.operand(op, Some(want), false)
    }

    fn op_int(&self, op: &str, want: &Type) -> String {
        self.operand(op, Some(want), true)
    }

    /// `dest = expr;`, reinterpreting the bits when a float result goes to an
    /// integer register of the same width, or an integer result to a float one.
    fn assign(&self, dest: &str, expr: String, rtype: Option<&Type>) -> String {
        let mut expr = expr;
        if let (Some((df, db)), Some((rf, rb))) = (num(self.reg(strip(dest))), num(rtype)) {
            if db == rb && df != rf {
                expr = if df {
                    as_float(&expr, db)
                } else {
                    as_bits(&expr, db)
                };
            }
        }
        format!("{} = {expr};", resolve(dest))
    }

    /// C type of a widening multiply's product (mul.wide / mad.wide: the
    /// destination register is twice the operand width), else None.
    fn wide_type(&self, dtype: &Type, dest: &str) -> Option<&'static str> {
        let (nf, nb) = num(Some(dtype))?;
        let (df, db) = num(self.reg(strip(dest)))?;
        if nf || df || db != 2 * nb {
            return None;
        }
        let sign = if dtype.to_string().to_lowercase().starts_with('s') {
            "s"
        } else {
            "u"
        };
        Some(map_name(&format!("{sign}{}", 2 * nb)))
    }

    /// An integer register used as an address (not a typed pointer): the
    /// thread index is implicit, as for a pointer register.
    fn is_int_reg(&self, ptr: &str) -> bool {
        let s = strip(ptr);
        matches!(num(self.reg(s)), Some((false, _)))
            && !self.ptr_info.contains_key(&clean_reg_name(s))
    }

    /// A shared array accessed at another width than its element type (clang's
    /// `.b8 tile[128]` read as .b32) is addressed in bytes, as the simulator does.
    fn shared_bytes(
        &self,
        cp: &str,
        data_type: &Type,
        offset: i128,
        ctype: &str,
    ) -> Option<String> {
        let ebits = *self.shared_bits.get(cp)?;
        let abits = data_type.bitwidth_or(32);
        if ebits == abits {
            return None;
        }
        let mut parts = vec![format!("(uint8_t*){cp}")];
        if offset != 0 {
            parts.push(offset.to_string());
        }
        if self.shared.get(cp).copied().unwrap_or(0) != 1 {
            parts.push(format!("tid_x * {}", (abits / 8).max(1)));
        }
        Some(format!("(*(({ctype}*)({})))", parts.join(" + ")))
    }
}

/// Clean names of the registers the host simulator treats as absolute
/// addresses ("computed"): results of arithmetic (BinaryOp, FMA) and copies of
/// them (mov/cvt, selp, st.param). A load, store or atomic through one uses the
/// byte address as it is; through any other register the thread's index is
/// implicit, as in the project's PTX dialect.
fn address_regs(k: &Kernel) -> HashSet<String> {
    let mut comp: HashSet<String> = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for b in &k.blocks {
            for inst in &b.instructions {
                let dest = match &inst.kind {
                    InstKind::BinaryOp { dest, .. } | InstKind::Fma { dest, .. } => Some(dest),
                    InstKind::Convert { dest, src, .. } if comp.contains(&clean_reg_name(src)) => {
                        Some(dest)
                    }
                    InstKind::Select {
                        dest, src1, src2, ..
                    } if comp.contains(&clean_reg_name(src1))
                        || comp.contains(&clean_reg_name(src2)) =>
                    {
                        Some(dest)
                    }
                    InstKind::Store {
                        space: AddressSpace::Param,
                        ptr,
                        src,
                        ..
                    } if comp.contains(&clean_reg_name(src)) => Some(ptr),
                    _ => None,
                };
                if let Some(d) = dest {
                    if comp.insert(clean_reg_name(d)) {
                        changed = true;
                    }
                }
            }
        }
    }
    comp
}

pub fn generate(module: &Module) -> String {
    let mut lines: Vec<String> = [
        "// Auto-generated by CUDA_Translator - AMD ROCm / HIP Backend",
        "#include <hip/hip_runtime.h>",
        "#include <rocwmma/rocwmma.hpp>",
        "",
        "using namespace rocwmma;",
        "",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    for k in &module.kernels {
        lines.extend(emit_kernel(k));
    }
    lines.join("\n")
}

fn emit_kernel(k: &Kernel) -> Vec<String> {
    let mut lines = Vec::new();
    let shared = shared_counts(k);
    let mut ptr_info: IndexMap<String, (String, &'static str)> = ptr_reg_map(k, true, |pi| {
        let p = &k.params[pi];
        let elem = p.pointee_type.as_ref().unwrap_or(&p.data_type);
        (p.name.clone(), map_type(elem))
    });
    // Registers holding absolute byte addresses are integers, not typed pointers.
    let addr_regs = address_regs(k);
    ptr_info.retain(|r, _| !addr_regs.contains(r));
    let mut addr_syms: HashSet<String> = k
        .params
        .iter()
        .filter(|p| p.is_pointer)
        .map(|p| p.name.clone())
        .collect();
    for a in k
        .shared_allocs
        .iter()
        .chain(k.local_allocs.iter())
        .chain(k.const_allocs.iter())
        .chain(k.global_allocs.iter())
    {
        addr_syms.insert(a.name.clone());
    }
    let global_syms: HashSet<String> = k.global_allocs.iter().map(|a| a.name.clone()).collect();
    let ctx = Ctx {
        regs: &k.registers,
        ptr_info,
        addr_regs,
        addr_syms,
        global_syms,
        params: k
            .params
            .iter()
            .map(|p| (clean_reg_name(&p.name), p))
            .collect(),
        shared,
        shared_bits: k
            .shared_allocs
            .iter()
            .map(|a| (a.name.clone(), a.element_type.bitwidth_or(32)))
            .collect(),
    };
    let mut params = Vec::new();
    for p in &k.params {
        if p.is_pointer {
            let elem = p.pointee_type.as_ref().unwrap_or(&p.data_type);
            params.push(format!("{}* __restrict__ {}", map_type(elem), p.name));
        } else {
            params.push(format!("{} {}", map_type(&p.data_type), p.name));
        }
    }
    for a in &k.global_allocs {
        lines.push(format!(
            "__device__ {} {}[{}];",
            map_type(&a.element_type),
            a.name,
            std::cmp::max(1, a.count)
        ));
    }
    for a in &k.const_allocs {
        lines.push(format!(
            "__constant__ {} {}[{}];",
            map_type(&a.element_type),
            a.name,
            a.count
        ));
    }
    lines.push(format!(
        "__global__ void {}({}) {{",
        k.name,
        params.join(", ")
    ));
    for l in [
        "    // Thread and block indexing",
        "    unsigned int tid_x = threadIdx.x;",
        "    unsigned int tid_y = threadIdx.y;",
        "    unsigned int tid_z = threadIdx.z;",
        "    unsigned int ctaid_x = blockIdx.x;",
        "    unsigned int ctaid_y = blockIdx.y;",
        "    unsigned int ctaid_z = blockIdx.z;",
        "    unsigned int ntid_x = blockDim.x;",
        "    unsigned int ntid_y = blockDim.y;",
        "    unsigned int ntid_z = blockDim.z;",
        "    unsigned int nctaid_x = gridDim.x;",
        "    unsigned int nctaid_y = gridDim.y;",
        "    unsigned int nctaid_z = gridDim.z;",
        "    unsigned int global_idx = (ctaid_z * nctaid_y * nctaid_x + ctaid_y * nctaid_x + ctaid_x) * (ntid_x * ntid_y * ntid_z) + (tid_z * ntid_y * ntid_x + tid_y * ntid_x + tid_x);",
        "",
    ] {
        lines.push(l.to_string());
    }
    if k.masked_half_wavefront {
        lines.push("    // Masked Half-Wavefront Execution: Upper 32 threads disabled for 32-lane warp semantics".into());
        lines.push("    if ((tid_x % 64) >= 32) return;".into());
        lines.push(String::new());
    } else if k.dual_warp_coalesced {
        lines.push("    // Dual-Warp Coalesced Lane Decomposition".into());
        lines.push("    unsigned int lane_id = tid_x % 32;".into());
        lines.push("    unsigned int warp_id = tid_x / 32;".into());
        lines.push(String::new());
    }
    for a in &k.shared_allocs {
        if a.is_dynamic || a.count == 0 {
            lines.push(format!(
                "    extern __shared__ {} {}[];",
                map_type(&a.element_type),
                a.name
            ));
        } else {
            // a byte array (clang's `.shared .align 4 .b8 tile[128]`) is read at wider types
            let align = if a.element_type.bitwidth_or(32) == 8 {
                " __attribute__((aligned(16)))"
            } else {
                ""
            };
            lines.push(format!(
                "    __shared__{align} {} {}[{}];",
                map_type(&a.element_type),
                a.name,
                a.count
            ));
        }
    }
    for a in &k.local_allocs {
        lines.push(format!(
            "    {} {}[{}] = {{}};",
            map_type(&a.element_type),
            a.name,
            a.count
        ));
    }
    let mut frag_layouts: IndexMap<&str, &str> = IndexMap::new();
    for b in &k.blocks {
        for inst in &b.instructions {
            if let InstKind::CoopLoad {
                dest_frag, layout, ..
            } = &inst.kind
            {
                frag_layouts.insert(dest_frag, layout);
            }
        }
    }
    for (reg, ty) in &k.registers {
        let clean = clean_reg_name(reg);
        if let Some((_, elem)) = ctx.ptr_info.get(&clean) {
            lines.push(format!("    {elem}* {clean} = nullptr;"));
        } else if let Type::CoopMatrix {
            elem,
            rows,
            cols,
            role,
        } = ty
        {
            let role_str = match role.as_str() {
                "matrix_a" => "rocwmma::matrix_a",
                "matrix_b" => "rocwmma::matrix_b",
                _ => "rocwmma::accumulator",
            };
            let suffix = if frag_layouts.get(reg.as_str()) == Some(&"col_major")
                && (role == "matrix_a" || role == "matrix_b")
            {
                ", rocwmma::mem_col_major"
            } else {
                ""
            };
            lines.push(format!(
                "    rocwmma::fragment<{role_str}, {rows}, {cols}, {cols}, {}{suffix}> {clean};",
                map_type(&Type::Prim(*elem))
            ));
        } else {
            lines.push(format!("    {} {clean} = {{}};", map_type(ty)));
        }
    }
    lines.push(String::new());
    for b in &k.blocks {
        lines.push(format!("  {}:", clean_label(&b.label)));
        for inst in &b.instructions {
            let code = emit_inst(inst, &ctx);
            if !code.is_empty() {
                lines.push(format!("    {code}"));
            }
        }
    }
    lines.push("}".into());
    lines.push(String::new());
    lines
}

fn emit_inst(inst: &Inst, ctx: &Ctx) -> String {
    let ptr_info = &ctx.ptr_info;
    let shared = &ctx.shared;
    let g = match inst.pred_truthy() {
        Some(p) => {
            let p = resolve(p);
            if inst.pred_negated {
                format!("if (!{p}) ")
            } else {
                format!("if ({p}) ")
            }
        }
        None => String::new(),
    };
    let r = |s: &str| resolve(s);
    let shared_idx = |clean_ptr: &str, off: i128| {
        if shared.get(clean_ptr).copied().unwrap_or(0) == 1 {
            "0".to_string()
        } else {
            plus_idx("tid_x", off)
        }
    };
    match &inst.kind {
        InstKind::Load {
            dest,
            ptr,
            data_type,
            space,
            offset,
        } => {
            let dest_raw = strip(dest);
            let cp = clean_reg_name(ptr);
            let off = elem_offset(data_type.bitwidth_or(32), *offset);
            let idx = plus_idx("global_idx", off);
            if is_braced(dest_raw) {
                let regs = braced_regs(dest_raw);
                let comps = ["x", "y", "z", "w"];
                let vt = map_type(data_type);
                let already = ptr_info.get(&cp).is_some_and(|(_, e)| *e == vt);
                let pe = if already {
                    cp.clone()
                } else {
                    format!("(({vt}*){cp})")
                };
                let mut assigns = Vec::new();
                for (i, reg) in regs.iter().enumerate() {
                    let comp = comps.get(i).copied().unwrap_or("x");
                    if ctx.addr_regs.contains(&cp) {
                        assigns.push(format!("{reg} = {}.{comp};", deref(vt, &cp, *offset)));
                        continue;
                    }
                    match space {
                        AddressSpace::Global => {
                            assigns.push(format!("{reg} = {pe}[{idx}].{comp};"))
                        }
                        AddressSpace::Shared => assigns
                            .push(format!("{reg} = {cp}[{}];", vec_index(regs.len(), i, off))),
                        _ => {}
                    }
                }
                format!("{g}{}", assigns.join(" "))
            } else {
                let d = r(dest);
                let ctype = map_type(data_type);
                if *space == AddressSpace::Param {
                    if ptr_info.contains_key(&clean_reg_name(dest)) {
                        return format!("{g}{d} = {cp};");
                    }
                    let param = ctx.params.get(&cp);
                    if param.is_some_and(|p| p.is_pointer) {
                        return format!("{g}{d} = ((uint64_t)(uintptr_t){cp});");
                    }
                    let ptype = match param {
                        Some(p) => Some(&p.data_type),
                        None => ctx.reg(strip(ptr)),
                    };
                    return format!("{g}{}", ctx.assign(dest, cp, ptype));
                }
                if ctx.addr_regs.contains(&cp) {
                    return format!(
                        "{g}{}",
                        ctx.assign(dest, deref(ctype, &cp, *offset), Some(data_type))
                    );
                }
                match space {
                    AddressSpace::Shared => {
                        match ctx.shared_bytes(&cp, data_type, *offset, ctype) {
                            Some(narrow) => {
                                format!("{g}{}", ctx.assign(dest, narrow, Some(data_type)))
                            }
                            None => format!("{g}{d} = {cp}[{}];", shared_idx(&cp, off)),
                        }
                    }
                    AddressSpace::Local | AddressSpace::Constant => {
                        format!("{g}{d} = {cp}[{off}];")
                    }
                    _ if ctx.global_syms.contains(&cp) => format!("{g}{d} = {cp}[{off}];"),
                    _ if ctx.is_int_reg(ptr) => format!(
                        "{g}{}",
                        ctx.assign(dest, indexed(ctype, &cp, *offset), Some(data_type))
                    ),
                    _ => format!("{g}{d} = {cp}[{idx}];"),
                }
            }
        }
        InstKind::Store {
            ptr,
            src,
            data_type,
            space,
            offset,
        } => {
            let src_raw = strip(src);
            let cp = clean_reg_name(ptr);
            let off = elem_offset(data_type.bitwidth_or(32), *offset);
            let idx = plus_idx("global_idx", off);
            if is_braced(src_raw) {
                let regs = braced_regs(src_raw);
                let ht = map_type(data_type);
                let val = format!("{ht}{{{}}}", regs.join(", "));
                let already = ptr_info.get(&cp).is_some_and(|(_, e)| *e == ht);
                let pe = if already {
                    cp.clone()
                } else {
                    format!("(({ht}*){cp})")
                };
                if ctx.addr_regs.contains(&cp) {
                    return format!("{g}{} = {val};", deref(ht, &cp, *offset));
                }
                match space {
                    AddressSpace::Global => format!("{g}{pe}[{idx}] = {val};"),
                    AddressSpace::Shared => {
                        let assigns: Vec<String> = regs
                            .iter()
                            .enumerate()
                            .map(|(i, reg)| {
                                format!("{cp}[{}] = {reg};", vec_index(regs.len(), i, off))
                            })
                            .collect();
                        format!("{g}{}", assigns.join(" "))
                    }
                    // Python falls off the end of the method here and returns None.
                    _ => String::new(),
                }
            } else {
                let ctype = map_type(data_type);
                let s = ctx.op(src, data_type);
                if *space == AddressSpace::Param {
                    // `st.param [param0], %r` before a call: a move into the parameter register
                    return format!("{g}{}", ctx.assign(ptr, s, Some(data_type)));
                }
                if ctx.addr_regs.contains(&cp) {
                    return format!("{g}{} = {s};", deref(ctype, &cp, *offset));
                }
                match space {
                    AddressSpace::Shared => {
                        match ctx.shared_bytes(&cp, data_type, *offset, ctype) {
                            Some(narrow) => format!("{g}{narrow} = {s};"),
                            None => format!("{g}{cp}[{}] = {s};", shared_idx(&cp, off)),
                        }
                    }
                    AddressSpace::Local => format!("{g}{cp}[{off}] = {s};"),
                    _ if ctx.global_syms.contains(&cp) => format!("{g}{cp}[{off}] = {s};"),
                    _ if ctx.is_int_reg(ptr) => {
                        format!("{g}{} = {s};", indexed(ctype, &cp, *offset))
                    }
                    _ => format!("{g}{cp}[{idx}] = {s};"),
                }
            }
        }
        InstKind::BinaryOp {
            dest,
            op,
            src1,
            src2,
            data_type,
            ..
        } => {
            let wide = if op == "mul" {
                ctx.wide_type(data_type, dest)
            } else {
                None
            };
            if let Some(w) = wide {
                // mul.wide: the product of the sign- or zero-extended operands
                let (a, b) = (ctx.op_int(src1, data_type), ctx.op_int(src2, data_type));
                return format!(
                    "{g}{}",
                    ctx.assign(dest, format!("({w})({a}) * ({w})({b})"), None)
                );
            }
            let signed_sensitive = matches!(op.as_str(), "div" | "rem" | "min" | "max" | "shr");
            let a = ctx.operand(src1, Some(data_type), signed_sensitive);
            let b = if op == "shl" || op == "shr" {
                r(src2)
            } else {
                ctx.operand(src2, Some(data_type), signed_sensitive)
            };
            let expr = match op.as_str() {
                "min" | "max" => format!("{op}({a}, {b})"),
                _ => format!("{a} {} {b}", binary_symbol(op)),
            };
            format!("{g}{}", ctx.assign(dest, expr, Some(data_type)))
        }
        InstKind::UnaryOp {
            dest,
            op,
            src,
            data_type,
        } => {
            let s = ctx.op(src, data_type);
            let expr = match op.as_str() {
                "neg" => format!("-{s}"),
                "not" => format!("~{s}"),
                "abs" => format!("fabsf({s})"),
                "sqrt" => format!("sqrtf({s})"),
                "rsqrt" => format!("rsqrtf({s})"),
                "rcp" => format!("(1.0f / ({s}))"),
                "sin" => format!("sinf({s})"),
                "cos" => format!("cosf({s})"),
                "ex2" => format!("exp2f({s})"),
                "lg2" => format!("log2f({s})"),
                "popc" => format!("__popc({s})"),
                "clz" => format!("__clz({s})"),
                "brev" => format!("__brev({s})"),
                _ => s,
            };
            format!("{g}{}", ctx.assign(dest, expr, Some(data_type)))
        }
        InstKind::Dp4a {
            dest,
            src_a,
            src_b,
            src_c,
            a_type,
            b_type,
        } => {
            let (d, sa, sb, sc) = (r(dest), r(src_a), r(src_b), r(src_c));
            let ca = if a_type.is_signed_or(true) {
                "int8_t"
            } else {
                "uint8_t"
            };
            let cb = if b_type.is_signed_or(true) {
                "int8_t"
            } else {
                "uint8_t"
            };
            let terms: Vec<String> =
                (0..4).map(|k| format!("(int)(({ca})((({sa}) >> {}) & 0xFF)) * (int)(({cb})((({sb}) >> {}) & 0xFF))", k * 8, k * 8)).collect();
            format!("{g}{d} = (int)({sc}) + ({}); /* dp4a */", terms.join(" + "))
        }
        InstKind::Prmt {
            dest,
            src_a,
            src_b,
            selector,
            ..
        } => {
            format!(
                "{g}{} = __byte_perm({}, {}, {});",
                r(dest),
                r(src_a),
                r(src_b),
                r(selector)
            )
        }
        InstKind::Bfe {
            dest,
            src,
            bit_pos,
            bit_len,
            ..
        } => {
            format!(
                "{g}{} = (((uint32_t)({}) >> ({})) & ((1u << ({})) - 1u));",
                r(dest),
                r(src),
                r(bit_pos),
                r(bit_len)
            )
        }
        InstKind::Bfi {
            dest,
            src_insert,
            src_base,
            bit_pos,
            bit_len,
            ..
        } => {
            let (d, ins, base, pos, len) =
                (r(dest), r(src_insert), r(src_base), r(bit_pos), r(bit_len));
            format!("{g}{d} = ((({base}) & ~(((1u << ({len})) - 1u) << ({pos}))) | ((({ins}) << ({pos})) & (((1u << ({len})) - 1u) << ({pos}))));")
        }
        InstKind::Select {
            dest,
            src1,
            src2,
            cond,
            data_type,
        } => {
            let (a, b) = (ctx.op(src1, data_type), ctx.op(src2, data_type));
            let expr = format!("({}) ? ({a}) : ({b})", r(cond));
            format!("{g}{}", ctx.assign(dest, expr, Some(data_type)))
        }
        InstKind::Atomic {
            dest,
            op,
            ptr,
            src,
            src_compare,
            space,
            data_type,
        } => {
            let cp = clean_reg_name(ptr);
            let addr = if ctx.addr_regs.contains(&cp) {
                format!("(({}*)(uintptr_t)({cp}))", map_type(data_type))
            } else {
                let idx = if *space == AddressSpace::Global {
                    "global_idx"
                } else if shared.get(&cp).copied().unwrap_or(0) == 1 {
                    "0"
                } else {
                    "tid_x"
                };
                format!("&{cp}[{idx}]")
            };
            let s = ctx.op(src, data_type);
            let f = match op.as_str() {
                "min" => "atomicMin",
                "max" => "atomicMax",
                "and" => "atomicAnd",
                "or" => "atomicOr",
                "xor" => "atomicXor",
                "exch" => "atomicExch",
                "cas" => {
                    let c = ctx.op(src_compare, data_type);
                    let expr = format!("atomicCAS({addr}, {c}, {s})");
                    return format!("{g}{}", ctx.assign(dest, expr, Some(data_type)));
                }
                _ => "atomicAdd",
            };
            format!(
                "{g}{}",
                ctx.assign(dest, format!("{f}({addr}, {s})"), Some(data_type))
            )
        }
        InstKind::Fma {
            dest,
            src_a,
            src_b,
            src_c,
            data_type,
        } => {
            if let Some((false, _)) = num(Some(data_type)) {
                // integer mad.lo / mad.wide: no fmaf
                if let Some(w) = ctx.wide_type(data_type, dest) {
                    let (a, b) = (ctx.op_int(src_a, data_type), ctx.op_int(src_b, data_type));
                    let expr = format!("({w})({a}) * ({w})({b}) + {}", r(src_c));
                    return format!("{g}{}", ctx.assign(dest, expr, None));
                }
                let (a, b, c) = (
                    ctx.op(src_a, data_type),
                    ctx.op(src_b, data_type),
                    ctx.op(src_c, data_type),
                );
                return format!(
                    "{g}{}",
                    ctx.assign(dest, format!("{a} * {b} + {c}"), Some(data_type))
                );
            }
            let f = if data_type.to_string().to_lowercase() == "f64" {
                "fma"
            } else {
                "fmaf"
            };
            let (a, b, c) = (
                ctx.op(src_a, data_type),
                ctx.op(src_b, data_type),
                ctx.op(src_c, data_type),
            );
            format!(
                "{g}{}",
                ctx.assign(dest, format!("{f}({a}, {b}, {c})"), Some(data_type))
            )
        }
        InstKind::VectorFma {
            dest,
            src_a,
            src_b,
            src_c,
            ..
        } => {
            format!(
                "{g}{} = __fma2_rn({}, {}, {});",
                r(dest),
                r(src_a),
                r(src_b),
                r(src_c)
            )
        }
        InstKind::Lop3 {
            dest,
            src1,
            src2,
            src3,
            lut,
            ..
        } => {
            format!(
                "{g}{} = {};",
                r(dest),
                lop3_expr_c(&r(src1), &r(src2), &r(src3), *lut)
            )
        }
        InstKind::Compare {
            dest,
            cond,
            src1,
            src2,
            data_type,
        } => format!(
            "{g}{} = ({} {} {});",
            r(dest),
            ctx.op_int(src1, data_type),
            cond_symbol(cond),
            ctx.op_int(src2, data_type)
        ),
        InstKind::Convert {
            dest,
            src,
            from_type,
            to_type,
        } => {
            if ptr_info.contains_key(&clean_reg_name(dest)) {
                return format!("{g}{} = {};", r(dest), r(src));
            }
            let mut s = ctx.op_int(src, from_type);
            if num(Some(from_type)).is_some()
                && num(Some(to_type)).is_some()
                && from_type.to_string().to_lowercase() != to_type.to_string().to_lowercase()
            {
                s = format!("(({})({s}))", map_type(to_type));
            }
            format!("{g}{}", ctx.assign(dest, s, Some(to_type)))
        }
        InstKind::Branch { target, .. } => format!("{g}goto {};", clean_label(target)),
        InstKind::Barrier { .. } => format!("{g}__syncthreads();"),
        InstKind::Shuffle {
            dest,
            src,
            delta_or_lane,
            width,
            mode,
        } => {
            let (d, s) = (r(dest), r(src));
            let f = match mode.as_str() {
                "bfly" => "__shfl_xor",
                "down" => "__shfl_down",
                "up" => "__shfl_up",
                _ => "__shfl",
            };
            format!("{g}{d} = {f}({s}, {delta_or_lane}, {width});")
        }
        InstKind::Ballot {
            dest, pred, mode, ..
        } => {
            let (d, p) = (r(dest), r(pred));
            match mode.as_str() {
                "all" => format!("{g}{d} = __all({p});"),
                "any" => format!("{g}{d} = __any({p});"),
                "uni" => format!("{g}{d} = (__all({p}) || !__any({p}));"),
                _ => format!("{g}{d} = __ballot({p});"),
            }
        }
        InstKind::Reduce {
            dest,
            src,
            op,
            width,
            ..
        } => {
            let (d, s) = (r(dest), r(src));
            let sym = match op.as_str() {
                "min" => "min",
                "max" => "max",
                "and" => "&",
                "or" => "|",
                "xor" => "^",
                _ => "+",
            };
            let comb = if sym == "min" || sym == "max" {
                format!("{d} = {sym}({d}, __shfl_xor({d}, offset, {width}));")
            } else {
                format!("{d} = {d} {sym} __shfl_xor({d}, offset, {width});")
            };
            format!("{g}{{ {d} = {s}; for (int offset = {width} >> 1; offset > 0; offset >>= 1) {{ {comb} }} }}")
        }
        InstKind::AsyncCopy {
            dst_shared,
            src_global,
            bytes_count,
            ..
        } => {
            format!(
                "{g}{}[tid_x] = {}[global_idx]; /* cp.async {bytes_count}B */",
                clean_reg_name(dst_shared),
                clean_reg_name(src_global)
            )
        }
        InstKind::AsyncWait { kind, .. } => {
            if matches!(
                kind.as_str(),
                "wait_group" | "wait_all" | "mbarrier_test_wait"
            ) {
                format!("{g}__syncthreads(); /* {kind} */")
            } else {
                format!("{g}/* {kind} */;")
            }
        }
        InstKind::CoopLoad {
            dest_frag,
            ptr,
            stride,
            ..
        } => format!(
            "{g}rocwmma::load_matrix_sync({}, {}, {stride});",
            r(dest_frag),
            clean_reg_name(ptr)
        ),
        InstKind::CoopMma {
            dest_frag,
            frag_a,
            frag_b,
            frag_c,
        } => {
            format!(
                "{g}rocwmma::mma_sync({}, {}, {}, {});",
                r(dest_frag),
                r(frag_a),
                r(frag_b),
                r(frag_c)
            )
        }
        InstKind::CoopStore {
            ptr,
            src_frag,
            stride,
            layout,
            ..
        } => {
            let la = if layout == "col_major" {
                "rocwmma::mem_col_major"
            } else {
                "rocwmma::mem_row_major"
            };
            format!(
                "{g}rocwmma::store_matrix_sync({}, {}, {stride}, {la});",
                clean_reg_name(ptr),
                r(src_frag)
            )
        }
        InstKind::Return => format!("{g}return;"),
        InstKind::Call { .. } => String::new(),
    }
}
