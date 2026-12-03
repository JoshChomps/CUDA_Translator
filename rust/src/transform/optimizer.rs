//! Execution optimizer (port of `transform/optimizer.py`).
//!
//! Pipeline per kernel: dead-code elimination, LOP3 synthesis, load hoisting
//! (the instruction-moving half of `ScoreboardAndReusePass`), memory coalescing,
//! shared-counter atomics and register compaction. The scoreboard *telemetry*
//! (`kernel.schedule_metadata`) is not ported: no compiler output uses it.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use indexmap::{IndexMap, IndexSet};

use crate::ir::inst::{Alloca, Inst, InstKind};
use crate::ir::module::{BasicBlock, Kernel, Module};
use crate::ir::types::{AddressSpace, Type, B32, PRED, U32};
use crate::py::{self, PyErr, PyResult};

const USE_ATTRS: [&str; 20] = [
    "src",
    "src1",
    "src2",
    "src3",
    "src_a",
    "src_b",
    "src_c",
    "src_compare",
    "delta_or_lane",
    "pred",
    "cond",
    "selector",
    "bit_pos",
    "bit_len",
    "src_insert",
    "src_base",
    "src_frag",
    "frag_a",
    "frag_b",
    "frag_c",
];
const SPECIAL4: [&str; 4] = ["%tid", "%ctaid", "%ntid", "%nctaid"];

/// `_inst_defs(inst)` (operand order).
pub fn inst_defs(inst: &Inst) -> IndexSet<String> {
    let mut defs = IndexSet::new();
    if let Some(d) = inst.attr_truthy("dest") {
        for r in py::strip_chars(d, "{}").split(',') {
            let r = py::strip(r);
            if !r.is_empty() {
                defs.insert(r.to_string());
            }
        }
    }
    if let Some(d) = inst.attr_truthy("dest_frag") {
        defs.insert(d.to_string());
    }
    if let InstKind::Call { ret_regs, .. } = &inst.kind {
        for r in ret_regs {
            let r = py::strip(r);
            if !r.is_empty() {
                defs.insert(r.to_string());
            }
        }
    }
    defs
}

fn ptr_base(v: &str) -> String {
    py::strip(
        v.split('+')
            .next()
            .unwrap_or("")
            .split('-')
            .next()
            .unwrap_or(""),
    )
    .to_string()
}

/// `_inst_uses(inst)` (operand order).
pub fn inst_uses(inst: &Inst) -> IndexSet<String> {
    let mut uses = IndexSet::new();
    if let Some(p) = inst.pred_truthy() {
        uses.insert(if p.starts_with('%') {
            p.to_string()
        } else {
            format!("%{p}")
        });
    }
    for a in USE_ATTRS {
        if let Some(v) = inst.attr_truthy(a) {
            if v.starts_with('{') {
                for r in py::strip_chars(v, "{}").split(',') {
                    let r = py::strip(r);
                    if !r.is_empty() {
                        uses.insert(r.to_string());
                    }
                }
            } else {
                uses.insert(v.to_string());
            }
        }
    }
    for a in ["ptr", "dst_shared", "src_global"] {
        if let Some(v) = inst.attr_truthy(a) {
            uses.insert(ptr_base(v));
        }
    }
    if let InstKind::AsyncWait { target, .. } = &inst.kind {
        if !target.is_empty() {
            uses.insert(ptr_base(target));
        }
    }
    if let InstKind::Call { args, .. } = &inst.kind {
        for a in args {
            let a = py::strip(a);
            if !a.is_empty() {
                uses.insert(a.to_string());
            }
        }
    }
    uses
}

fn intersects(a: &IndexSet<String>, b: &IndexSet<String>) -> bool {
    a.iter().any(|x| b.contains(x))
}

// ---------------------------------------------------------------- DCE

fn dce(kernel: &mut Kernel) {
    for b in kernel.blocks.iter_mut() {
        b.instructions.retain(|inst| {
            !matches!(&inst.kind, InstKind::Convert { dest, src, from_type, to_type }
                if dest == src && from_type == to_type && inst.pred_truthy().is_none())
        });
    }
}

// ---------------------------------------------------------------- coalescing

fn can_coalesce_2(i0: &Inst, i1: &Inst) -> bool {
    if i0.class_name() != i1.class_name() {
        return false;
    }
    if i0.predicate != i1.predicate || i0.pred_negated != i1.pred_negated {
        return false;
    }
    match (&i0.kind, &i1.kind) {
        (
            InstKind::Load {
                dest: d0,
                ptr: p0,
                data_type: t0,
                space: s0,
                offset: o0,
            },
            InstKind::Load {
                dest: d1,
                ptr: p1,
                data_type: t1,
                space: s1,
                offset: o1,
            },
        ) => {
            if !matches!(s0, AddressSpace::Global | AddressSpace::Shared)
                || !matches!(t0, Type::Prim(_))
            {
                return false;
            }
            if s0 != s1 || p0 != p1 || t0 != t1 {
                return false;
            }
            if d0.starts_with('{') || d1.starts_with('{') {
                return false;
            }
            if d0 == d1 || d0 == p0 || d1 == p1 {
                return false;
            }
            *o1 == *o0 + std::cmp::max(1, t0.bitwidth_or(32).div_euclid(8))
        }
        (
            InstKind::Store {
                src: r0,
                ptr: p0,
                data_type: t0,
                space: s0,
                offset: o0,
            },
            InstKind::Store {
                src: r1,
                ptr: p1,
                data_type: t1,
                space: s1,
                offset: o1,
            },
        ) => {
            if !matches!(s0, AddressSpace::Global | AddressSpace::Shared)
                || !matches!(t0, Type::Prim(_))
            {
                return false;
            }
            if s0 != s1 || p0 != p1 || t0 != t1 {
                return false;
            }
            if r0.starts_with('{') || r1.starts_with('{') {
                return false;
            }
            *o1 == *o0 + std::cmp::max(1, t0.bitwidth_or(32).div_euclid(8))
        }
        _ => false,
    }
}

/// Every adjacent pair must coalesce, so all four share one kind, pointer,
/// space, type and predicate, with consecutive offsets.
fn can_coalesce_4(q: &[Inst]) -> bool {
    if !(can_coalesce_2(&q[0], &q[1])
        && can_coalesce_2(&q[1], &q[2])
        && can_coalesce_2(&q[2], &q[3]))
    {
        return false;
    }
    if let InstKind::Load { ptr, .. } = &q[0].kind {
        let dests: HashSet<&String> = q
            .iter()
            .filter_map(|x| match &x.kind {
                InstKind::Load { dest, .. } => Some(dest),
                _ => None,
            })
            .collect();
        if dests.len() != 4 || dests.contains(ptr) {
            return false;
        }
    }
    true
}

fn fuse(batch: &[Inst]) -> PyResult<Inst> {
    let first = &batch[0];
    let n = batch.len() as i128;
    match &first.kind {
        InstKind::Load {
            ptr,
            data_type,
            space,
            offset,
            ..
        } => {
            let mut dests = Vec::new();
            for x in batch {
                match &x.kind {
                    InstKind::Load { dest, .. } => dests.push(dest.clone()),
                    _ => return Err(PyErr::attribute(x.class_name(), "dest")),
                }
            }
            let v = match data_type {
                Type::Prim(p) => Type::Vector(*p, n),
                other => other.clone(),
            };
            Ok(Inst::with_pred(
                first.predicate.clone(),
                first.pred_negated,
                InstKind::Load {
                    dest: format!("{{{}}}", dests.join(", ")),
                    ptr: ptr.clone(),
                    data_type: v,
                    space: *space,
                    offset: *offset,
                },
            ))
        }
        InstKind::Store {
            ptr,
            data_type,
            space,
            offset,
            ..
        } => {
            let mut srcs = Vec::new();
            for x in batch {
                match &x.kind {
                    InstKind::Store { src, .. } => srcs.push(src.clone()),
                    _ => return Err(PyErr::attribute(x.class_name(), "src")),
                }
            }
            let v = match data_type {
                Type::Prim(p) => Type::Vector(*p, n),
                other => other.clone(),
            };
            Ok(Inst::with_pred(
                first.predicate.clone(),
                first.pred_negated,
                InstKind::Store {
                    ptr: ptr.clone(),
                    src: format!("{{{}}}", srcs.join(", ")),
                    data_type: v,
                    space: *space,
                    offset: *offset,
                },
            ))
        }
        _ => unreachable!("coalescing candidates are loads or stores"),
    }
}

fn coalesce(kernel: &mut Kernel) -> PyResult<()> {
    for b in kernel.blocks.iter_mut() {
        let insts = std::mem::take(&mut b.instructions);
        let n = insts.len();
        let mut out = Vec::with_capacity(n);
        let mut i = 0;
        while i < n {
            if i + 3 < n && can_coalesce_4(&insts[i..i + 4]) {
                out.push(fuse(&insts[i..i + 4])?);
                i += 4;
                continue;
            } else if i + 1 < n && can_coalesce_2(&insts[i], &insts[i + 1]) {
                out.push(fuse(&insts[i..i + 2])?);
                i += 2;
                continue;
            }
            out.push(insts[i].clone());
            i += 1;
        }
        b.instructions = out;
    }
    // Update pointee_type for affected parameters (direct param loads only).
    let mut ptr_reg_to_param: IndexMap<String, usize> = IndexMap::new();
    for b in &kernel.blocks {
        for inst in &b.instructions {
            if let InstKind::Load {
                space: AddressSpace::Param,
                ptr,
                dest,
                ..
            } = &inst.kind
            {
                for (pi, p) in kernel.params.iter().enumerate() {
                    if p.name == *ptr || ptr.contains(p.name.as_str()) {
                        ptr_reg_to_param.insert(dest.clone(), pi);
                    }
                }
            }
        }
    }
    for b in &kernel.blocks {
        for inst in &b.instructions {
            match &inst.kind {
                InstKind::Load {
                    ptr,
                    data_type: t @ Type::Vector(..),
                    ..
                }
                | InstKind::Store {
                    ptr,
                    data_type: t @ Type::Vector(..),
                    ..
                } => {
                    let base = py::strip(ptr.split('+').next().unwrap_or(""));
                    if let Some(&pi) = ptr_reg_to_param.get(base) {
                        kernel.params[pi].pointee_type = Some(t.clone());
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- register compaction

fn rename_map(v: &str, m: &IndexMap<String, String>) -> String {
    m.get(v).cloned().unwrap_or_else(|| v.to_string())
}

fn rename_braced(v: &str, m: &IndexMap<String, String>) -> String {
    let inner = if v.len() >= 2 { &v[1..v.len() - 1] } else { "" };
    let items: Vec<String> = inner
        .split(',')
        .map(py::strip)
        .filter(|r| !r.is_empty())
        .map(|r| rename_map(r, m))
        .collect();
    format!("{{{}}}", items.join(", "))
}

fn rename_pred(p: &str, m: &IndexMap<String, String>) -> Option<String> {
    let with_pct = if p.starts_with('%') {
        p.to_string()
    } else {
        format!("%{p}")
    };
    let mapped = m.get(&with_pct).or_else(|| m.get(p))?;
    Some(if p.starts_with('%') {
        mapped.clone()
    } else {
        py::lstrip_chars(mapped, "%").to_string()
    })
}

fn rename_registers(inst: &mut Inst, m: &IndexMap<String, String>) {
    for a in ["dest", "src"] {
        if let Some(v) = inst.attr_truthy(a).map(str::to_string) {
            let new = if v.starts_with('{') {
                rename_braced(&v, m)
            } else {
                rename_map(&v, m)
            };
            *inst.attr_mut(a).expect("attr") = new;
        }
    }
    for a in [
        "src1",
        "src2",
        "src3",
        "src_a",
        "src_b",
        "src_c",
        "src_compare",
        "delta_or_lane",
    ] {
        if let Some(v) = inst.attr_mut(a) {
            if let Some(t) = m.get(v.as_str()) {
                *v = t.clone();
            }
        }
    }
    if let Some(p) = inst.attr_truthy("pred").map(str::to_string) {
        if let Some(new) = rename_pred(&p, m) {
            *inst.attr_mut("pred").expect("attr") = new;
        }
    }
    for a in [
        "dest_frag",
        "src_frag",
        "frag_a",
        "frag_b",
        "frag_c",
        "selector",
        "bit_pos",
        "bit_len",
        "src_insert",
        "src_base",
    ] {
        if let Some(v) = inst.attr_mut(a) {
            if !v.is_empty() {
                if let Some(t) = m.get(v.as_str()) {
                    *v = t.clone();
                }
            }
        }
    }
    if let InstKind::Select { cond, .. } = &mut inst.kind {
        if let Some(t) = m.get(cond.as_str()) {
            *cond = t.clone();
        }
    }
    for a in ["ptr", "dst_shared", "src_global"] {
        if let Some(v) = inst.attr_truthy(a).map(str::to_string) {
            let mut parts: Vec<String> = py::split_ws(&v).into_iter().map(str::to_string).collect();
            if let Some(t) = parts.first().and_then(|p0| m.get(p0)) {
                parts[0] = t.clone();
                *inst.attr_mut(a).expect("attr") = parts.join(" ");
            }
        }
    }
    if let InstKind::AsyncWait { target, .. } = &mut inst.kind {
        if !target.is_empty() {
            let mut parts: Vec<String> = py::split_ws(target)
                .into_iter()
                .map(str::to_string)
                .collect();
            if let Some(t) = parts.first().and_then(|p0| m.get(p0)) {
                parts[0] = t.clone();
                *target = parts.join(" ");
            }
        }
    }
    if let InstKind::Call { ret_regs, args, .. } = &mut inst.kind {
        for r in ret_regs.iter_mut() {
            *r = rename_map(r, m);
        }
        for a in args.iter_mut() {
            *a = rename_map(a, m);
        }
    }
    if let Some(p) = inst.pred_truthy().map(str::to_string) {
        if let Some(new) = rename_pred(&p, m) {
            inst.predicate = Some(new);
        }
    }
}

fn is_tracked(r: &str) -> bool {
    r.starts_with('%') && !SPECIAL4.iter().any(|s| r.starts_with(s))
}

fn compact_registers(kernel: &mut Kernel) {
    let mut intervals: IndexMap<String, (usize, usize)> = IndexMap::new();
    let mut block_start: HashMap<String, usize> = HashMap::new();
    let mut all: Vec<&Inst> = Vec::new();
    for b in &kernel.blocks {
        block_start.insert(b.label.clone(), all.len());
        all.extend(b.instructions.iter());
    }
    let mut backward: Vec<(usize, usize)> = Vec::new();
    for (idx, inst) in all.iter().enumerate() {
        if let InstKind::Branch { target, .. } = &inst.kind {
            if let Some(&t) = block_start.get(target) {
                if t <= idx {
                    backward.push((t, idx));
                }
            }
        }
        let mut touch = |r: &String| {
            if is_tracked(r) {
                let e = intervals.entry(r.clone()).or_insert((idx, idx));
                *e = (e.0.min(idx), e.1.max(idx));
            }
        };
        inst_defs(inst).iter().for_each(&mut touch);
        inst_uses(inst).iter().for_each(&mut touch);
    }
    if !backward.is_empty() {
        for (_, iv) in intervals.iter_mut() {
            let (start, mut end) = *iv;
            for &(t, bidx) in &backward {
                if start <= t && t <= end {
                    end = end.max(bidx);
                    *iv = (start, end);
                }
            }
        }
    }
    let mut param_regs: HashSet<String> = HashSet::new();
    for inst in &all {
        match &inst.kind {
            InstKind::Load {
                space: AddressSpace::Param,
                dest,
                ..
            } => {
                param_regs.insert(dest.clone());
            }
            InstKind::Convert { src, dest, .. } => {
                if param_regs.contains(src) {
                    param_regs.insert(dest.clone());
                }
            }
            InstKind::BinaryOp {
                op,
                src1,
                src2,
                dest,
                ..
            } if (op == "add" || op == "sub")
                && (param_regs.contains(src1) || param_regs.contains(src2)) =>
            {
                param_regs.insert(dest.clone());
            }
            _ => {}
        }
    }
    drop(all);

    let mut allocated: IndexMap<String, String> = IndexMap::new();
    let mut type_slots: HashMap<Type, Vec<(String, usize, usize)>> = HashMap::new();
    let mut order: Vec<(&String, &(usize, usize))> = intervals.iter().collect();
    order.sort_by_key(|(_, (s, _))| *s); // stable, like Python's sorted
    let b32 = Type::Prim(B32);
    for (reg, &(start, end)) in order {
        let reg_type = kernel.registers.get(reg).unwrap_or(&b32).clone();
        if param_regs.contains(reg) || matches!(reg_type, Type::CoopMatrix { .. }) {
            allocated.insert(reg.clone(), reg.clone());
            continue;
        }
        let slots = type_slots.entry(reg_type).or_default();
        let mut assigned: Option<String> = None;
        for k in 0..slots.len() {
            let (ref name, e_start, e_end) = slots[k];
            let coop = matches!(kernel.registers.get(name), Some(Type::CoopMatrix { .. }));
            if !param_regs.contains(name) && !coop && e_end < start {
                let name = name.clone();
                slots.remove(k);
                slots.push((name.clone(), e_start, end));
                assigned = Some(name);
                break;
            }
        }
        match assigned.filter(|a| !a.is_empty()) {
            Some(a) => {
                allocated.insert(reg.clone(), a);
            }
            None => {
                allocated.insert(reg.clone(), reg.clone());
                slots.push((reg.clone(), start, end));
            }
        }
    }
    if allocated.iter().any(|(o, t)| o != t) {
        for b in kernel.blocks.iter_mut() {
            for inst in b.instructions.iter_mut() {
                rename_registers(inst, &allocated);
            }
        }
        let mut new_regs: IndexMap<String, Type> = IndexMap::new();
        for (orig, ty) in &kernel.registers {
            let t = allocated.get(orig).cloned().unwrap_or_else(|| orig.clone());
            new_regs.insert(t, ty.clone());
        }
        kernel.registers = new_regs;
    }
}

// ---------------------------------------------------------------- shared-counter atomics

/// Kernel parameters, and registers holding the same value in every thread:
/// defined only by unpredicated `ld.param`, or by unpredicated moves of a
/// parameter or of another such register.
fn uniform_regs(kernel: &Kernel) -> HashSet<String> {
    let params: HashSet<String> = kernel.params.iter().map(|p| p.name.clone()).collect();
    let mut defs: IndexMap<String, Vec<&Inst>> = IndexMap::new();
    for b in &kernel.blocks {
        for inst in &b.instructions {
            for d in inst_defs(inst) {
                defs.entry(d).or_default().push(inst);
            }
        }
    }
    let mut uniform: HashSet<String> = defs
        .iter()
        .filter(|(_, ds)| {
            ds.iter().all(|i| {
                i.predicate.is_none()
                    && matches!(
                        &i.kind,
                        InstKind::Load {
                            space: AddressSpace::Param,
                            ..
                        } | InstKind::Convert { .. }
                    )
            })
        })
        .map(|(r, _)| r.clone())
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        let mut regs: Vec<String> = uniform.iter().cloned().collect();
        regs.sort();
        for r in regs {
            let bad = defs[&r].iter().any(|i| match &i.kind {
                InstKind::Convert { src, .. } => {
                    !uniform.contains(src.trim()) && !params.contains(src.trim())
                }
                _ => false,
            });
            if bad {
                uniform.remove(&r);
                changed = true;
            }
        }
    }
    uniform.extend(params);
    uniform
}

fn shared_counter_atomics(kernel: &mut Kernel) {
    // Only an atomic whose address is the same in every thread AND whose execution
    // point is CTA-uniform (never inside a divergent branch region) can safely insert
    // workgroup barriers and share one accumulator counter.
    let uniform = uniform_regs(kernel);
    let is_non_uniform_pred = |pred: Option<&str>| -> bool {
        let Some(p) = pred.filter(|p| !p.is_empty()) else {
            return false;
        };
        let pred_name = if p.starts_with('%') {
            p.to_string()
        } else {
            format!("%{p}")
        };
        !uniform.contains(&pred_name) && !uniform.contains(p)
    };
    let block_idx_map: IndexMap<String, usize> = kernel
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.label.clone(), i))
        .collect();
    let mut seeds: Vec<String> = Vec::new();
    for (b_idx, blk) in kernel.blocks.iter().enumerate() {
        for inst in &blk.instructions {
            match &inst.kind {
                InstKind::Branch { target, .. } if is_non_uniform_pred(inst.pred_truthy()) => {
                    if block_idx_map.contains_key(target) {
                        seeds.push(target.clone());
                    }
                    if b_idx + 1 < kernel.blocks.len() {
                        seeds.push(kernel.blocks[b_idx + 1].label.clone());
                    }
                }
                InstKind::Return
                    if is_non_uniform_pred(inst.pred_truthy())
                        && b_idx + 1 < kernel.blocks.len() =>
                {
                    seeds.push(kernel.blocks[b_idx + 1].label.clone());
                }
                _ => {}
            }
        }
    }
    let mut divergent_blocks: HashSet<String> = HashSet::new();
    let mut work = seeds;
    while let Some(lbl) = work.pop() {
        if divergent_blocks.contains(&lbl) {
            continue;
        }
        let Some(&cur_idx) = block_idx_map.get(&lbl) else {
            continue;
        };
        divergent_blocks.insert(lbl);
        let cur_blk = &kernel.blocks[cur_idx];
        let mut has_uncond_jump_or_ret = false;
        for inst in &cur_blk.instructions {
            match &inst.kind {
                InstKind::Branch { target, .. } => {
                    if block_idx_map.contains_key(target) {
                        work.push(target.clone());
                    }
                    if inst.pred_truthy().is_none() {
                        has_uncond_jump_or_ret = true;
                    }
                }
                InstKind::Return if inst.pred_truthy().is_none() => {
                    has_uncond_jump_or_ret = true;
                }
                _ => {}
            }
        }
        if !has_uncond_jump_or_ret && cur_idx + 1 < kernel.blocks.len() {
            work.push(kernel.blocks[cur_idx + 1].label.clone());
        }
    }

    let eligible = |k: &InstKind| {
        matches!(k, InstKind::Atomic { space: AddressSpace::Global, op, ptr, .. }
            if op == "add" && uniform.contains(ptr.trim()))
    };
    let mut counter_dtype: Option<Type> = None;
    for b in &kernel.blocks {
        if divergent_blocks.contains(&b.label) {
            continue;
        }
        let mut saw_cond_ctrl = false;
        for i in &b.instructions {
            if saw_cond_ctrl {
                break;
            }
            if matches!(i.kind, InstKind::Branch { .. } | InstKind::Return)
                && is_non_uniform_pred(i.pred_truthy())
            {
                saw_cond_ctrl = true;
                continue;
            }
            if let InstKind::Atomic { data_type, .. } = &i.kind {
                if eligible(&i.kind) {
                    counter_dtype = Some(data_type.clone());
                    break;
                }
            }
        }
        if counter_dtype.is_some() {
            break;
        }
    }
    let Some(cdt) = counter_dtype else { return };
    let counter = "smem_shared_atomic_counter";
    if !kernel.shared_allocs.iter().any(|a| a.name == counter) {
        kernel.shared_allocs.push(Alloca {
            name: counter.to_string(),
            element_type: cdt.clone(),
            count: 1,
            space: AddressSpace::Shared,
            is_dynamic: false,
        });
    }
    kernel
        .registers
        .insert("%p_is_leader".to_string(), Type::Prim(PRED));
    kernel.registers.insert("%r_leader_sum".to_string(), cdt);
    let leader = || Some("%p_is_leader".to_string());
    for b in kernel.blocks.iter_mut() {
        if divergent_blocks.contains(&b.label) {
            continue;
        }
        let mut out = Vec::new();
        let mut saw_cond_ctrl = false;
        for inst in b.instructions.drain(..) {
            if matches!(inst.kind, InstKind::Branch { .. } | InstKind::Return)
                && is_non_uniform_pred(inst.pred_truthy())
            {
                saw_cond_ctrl = true;
            }
            if !saw_cond_ctrl {
                if let InstKind::Atomic {
                    space: AddressSpace::Global,
                    data_type,
                    dest,
                    src,
                    ptr,
                    ..
                } = &inst.kind
                {
                    if eligible(&inst.kind) {
                        let dt = data_type.clone();
                        out.push(Inst::new(InstKind::Compare {
                            dest: "%p_is_leader".into(),
                            cond: "eq".into(),
                            src1: "%tid.x".into(),
                            src2: "0".into(),
                            data_type: Type::Prim(U32),
                        }));
                        out.push(Inst::with_pred(
                            leader(),
                            false,
                            InstKind::Store {
                                ptr: counter.into(),
                                src: if dt.is_float_or(false) {
                                    "0.0".into()
                                } else {
                                    "0".into()
                                },
                                data_type: dt.clone(),
                                space: AddressSpace::Shared,
                                offset: 0,
                            },
                        ));
                        out.push(Inst::new(InstKind::Barrier {
                            kind: "workgroup".into(),
                        }));
                        out.push(Inst::with_pred(
                            inst.predicate.clone(),
                            inst.pred_negated,
                            InstKind::Atomic {
                                dest: dest.clone(),
                                op: "add".into(),
                                ptr: counter.into(),
                                src: src.clone(),
                                src_compare: String::new(),
                                data_type: dt.clone(),
                                space: AddressSpace::Shared,
                            },
                        ));
                        out.push(Inst::new(InstKind::Barrier {
                            kind: "workgroup".into(),
                        }));
                        out.push(Inst::with_pred(
                            leader(),
                            false,
                            InstKind::Load {
                                dest: "%r_leader_sum".into(),
                                ptr: counter.into(),
                                data_type: dt.clone(),
                                space: AddressSpace::Shared,
                                offset: 0,
                            },
                        ));
                        out.push(Inst::with_pred(
                            leader(),
                            false,
                            InstKind::Atomic {
                                dest: "%r_leader_sum".into(),
                                op: "add".into(),
                                ptr: ptr.clone(),
                                src: "%r_leader_sum".into(),
                                src_compare: String::new(),
                                data_type: dt,
                                space: AddressSpace::Global,
                            },
                        ));
                        continue;
                    }
                }
            }
            out.push(inst);
        }
        b.instructions = out;
    }
}

// ---------------------------------------------------------------- LOP3 synthesis

#[derive(Debug)]
enum Ast {
    Leaf(String, i64),
    Not(Rc<Ast>),
    Bin(String, Rc<Ast>, Rc<Ast>),
    Lop3(Rc<Ast>, Rc<Ast>, Rc<Ast>, i128),
}

fn eval_ast(node: &Ast, env: &HashMap<String, i128>) -> i128 {
    match node {
        Ast::Leaf(name, _) => env[name] & 1,
        Ast::Not(a) => (eval_ast(a, env) ^ 1) & 1,
        Ast::Bin(op, l, r) => {
            let (lv, rv) = (eval_ast(l, env), eval_ast(r, env));
            match op.as_str() {
                "and" => lv & rv,
                "or" => lv | rv,
                _ => lv ^ rv,
            }
        }
        Ast::Lop3(a, b, c, lut) => {
            let idx = (eval_ast(a, env) << 2) | (eval_ast(b, env) << 1) | eval_ast(c, env);
            (lut >> idx) & 1
        }
    }
}

fn collect_leaves(node: &Ast, out: &mut Vec<(String, i64)>) {
    match node {
        Ast::Leaf(n, v) => {
            let pair = (n.clone(), *v);
            if !out.contains(&pair) {
                out.push(pair);
            }
        }
        Ast::Not(a) => collect_leaves(a, out),
        Ast::Bin(_, l, r) => {
            collect_leaves(l, out);
            collect_leaves(r, out);
        }
        Ast::Lop3(a, b, c, _) => {
            collect_leaves(a, out);
            collect_leaves(b, out);
            collect_leaves(c, out);
        }
    }
}

fn is_32bit_bitwise(t: &Type) -> bool {
    matches!(t, Type::Prim(p) if !p.is_float() && p.bitwidth == 32)
}

fn parse_int_literal(op: &str) -> Option<i128> {
    let s = py::strip(op);
    if s.is_empty() || s.starts_with('%') || s.starts_with('$') {
        return None;
    }
    py::int_base0(s).ok().map(|v| v & 0xFFFF_FFFF)
}

struct Expr {
    ast: Rc<Ast>,
    leaves: Vec<(String, i64)>,
    op_cnt: i64,
    def_idx: usize,
    absorbed: HashSet<usize>,
}

/// (expression, op count, absorbed instruction indices, dest, data type).
type Built = (Rc<Ast>, i64, HashSet<usize>, String, Type);

// `idx` is both the slot rewritten in place (`insts[idx] = ...`) and the
// definition index recorded for later folding, exactly as in the Python loop.
#[allow(clippy::needless_range_loop)]
fn lop3_block(
    block: &mut BasicBlock,
    total_defs: &HashMap<String, i64>,
    total_uses: &HashMap<String, i64>,
) {
    let mut insts = block.instructions.clone();
    let mut expr_map: IndexMap<String, Expr> = IndexMap::new();
    let mut reg_version: HashMap<String, i64> = HashMap::new();
    let mut dead: HashSet<usize> = HashSet::new();

    let operand_node = |op: &str,
                        expr_map: &IndexMap<String, Expr>,
                        reg_version: &HashMap<String, i64>|
     -> (Rc<Ast>, i64, HashSet<usize>) {
        if let Some(e) = expr_map.get(op) {
            if total_defs.get(op).copied().unwrap_or(0) == 1
                && total_uses.get(op).copied().unwrap_or(0) == 1
                && e.leaves
                    .iter()
                    .all(|(n, v)| reg_version.get(n).copied().unwrap_or(0) == *v)
            {
                let mut abs = e.absorbed.clone();
                abs.insert(e.def_idx);
                return (e.ast.clone(), e.op_cnt, abs);
            }
        }
        (
            Rc::new(Ast::Leaf(
                op.to_string(),
                reg_version.get(op).copied().unwrap_or(0),
            )),
            0,
            HashSet::new(),
        )
    };

    for idx in 0..insts.len() {
        let inst = insts[idx].clone();
        let mut built: Option<Built> = None;
        if inst.pred_truthy().is_none() {
            match &inst.kind {
                InstKind::BinaryOp {
                    op,
                    src1,
                    src2,
                    data_type,
                    dest,
                    ..
                } if matches!(op.as_str(), "and" | "or" | "xor") && is_32bit_bitwise(data_type) => {
                    let lit2 = parse_int_literal(src2);
                    let lit1 = parse_int_literal(src1);
                    let (ast, cnt, abs) = if op == "xor" && lit2 == Some(0xFFFF_FFFF) {
                        let (a, c, s) = operand_node(src1, &expr_map, &reg_version);
                        (Rc::new(Ast::Not(a)), c + 1, s)
                    } else if op == "xor" && lit1 == Some(0xFFFF_FFFF) {
                        let (a, c, s) = operand_node(src2, &expr_map, &reg_version);
                        (Rc::new(Ast::Not(a)), c + 1, s)
                    } else {
                        let (a1, c1, s1) = operand_node(src1, &expr_map, &reg_version);
                        let (a2, c2, s2) = operand_node(src2, &expr_map, &reg_version);
                        (
                            Rc::new(Ast::Bin(op.clone(), a1, a2)),
                            c1 + c2 + 1,
                            s1.union(&s2).copied().collect(),
                        )
                    };
                    built = Some((ast, cnt, abs, dest.clone(), data_type.clone()));
                }
                InstKind::UnaryOp {
                    op,
                    src,
                    data_type,
                    dest,
                } if op == "not" && is_32bit_bitwise(data_type) => {
                    let (a, c, s) = operand_node(src, &expr_map, &reg_version);
                    built = Some((
                        Rc::new(Ast::Not(a)),
                        c + 1,
                        s,
                        dest.clone(),
                        data_type.clone(),
                    ));
                }
                InstKind::Lop3 {
                    src1,
                    src2,
                    src3,
                    lut,
                    data_type,
                    dest,
                } if is_32bit_bitwise(data_type) => {
                    let (a1, c1, s1) = operand_node(src1, &expr_map, &reg_version);
                    let (a2, c2, s2) = operand_node(src2, &expr_map, &reg_version);
                    let (a3, c3, s3) = operand_node(src3, &expr_map, &reg_version);
                    let abs: HashSet<usize> = s1
                        .iter()
                        .chain(s2.iter())
                        .chain(s3.iter())
                        .copied()
                        .collect();
                    built = Some((
                        Rc::new(Ast::Lop3(a1, a2, a3, *lut)),
                        c1 + c2 + c3 + 1,
                        abs,
                        dest.clone(),
                        data_type.clone(),
                    ));
                }
                _ => {}
            }
        }
        for d in inst_defs(&inst) {
            *reg_version.entry(d.clone()).or_insert(0) += 1;
            expr_map.retain(|_, v| !v.leaves.iter().any(|(ln, _)| *ln == d));
            expr_map.shift_remove(&d);
        }
        let Some((ast, op_cnt, absorbed, dest, data_type)) = built else {
            if matches!(
                inst.kind,
                InstKind::Barrier { .. }
                    | InstKind::Branch { .. }
                    | InstKind::Return
                    | InstKind::AsyncWait { .. }
                    | InstKind::Call { .. }
            ) {
                expr_map.clear();
            }
            continue;
        };
        let mut leaves = Vec::new();
        collect_leaves(&ast, &mut leaves);
        let names: Vec<String> = leaves.iter().map(|(n, _)| n.clone()).collect();
        if (1..=3).contains(&names.len()) {
            if op_cnt >= 2
                && !absorbed.is_empty()
                && leaves
                    .iter()
                    .all(|(n, v)| reg_version.get(n).copied().unwrap_or(0) == *v)
            {
                let s1 = names[0].clone();
                let s2 = names.get(1).cloned().unwrap_or_else(|| names[0].clone());
                let s3 = names.get(2).cloned().unwrap_or_else(|| names[0].clone());
                let mut lut: i128 = 0;
                for ti in 0..8i128 {
                    let mut env: HashMap<String, i128> = HashMap::new();
                    for (slot, n) in names.iter().enumerate() {
                        env.insert(n.clone(), (ti >> (2 - slot as i128)) & 1);
                    }
                    if eval_ast(&ast, &env) & 1 != 0 {
                        lut |= 1 << ti;
                    }
                }
                insts[idx] = Inst::with_pred(
                    inst.predicate.clone(),
                    inst.pred_negated,
                    InstKind::Lop3 {
                        dest: dest.clone(),
                        src1: s1,
                        src2: s2,
                        src3: s3,
                        lut,
                        data_type,
                    },
                );
                dead.extend(absorbed.iter().copied());
                expr_map.insert(
                    dest,
                    Expr {
                        ast,
                        leaves,
                        op_cnt,
                        def_idx: idx,
                        absorbed: HashSet::new(),
                    },
                );
            } else {
                expr_map.insert(
                    dest,
                    Expr {
                        ast,
                        leaves,
                        op_cnt,
                        def_idx: idx,
                        absorbed,
                    },
                );
            }
        }
    }
    if !dead.is_empty() {
        block.instructions = insts
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !dead.contains(i))
            .map(|(_, x)| x)
            .collect();
    }
}

fn lop3_synthesis(kernel: &mut Kernel) {
    let mut total_defs: HashMap<String, i64> = HashMap::new();
    let mut total_uses: HashMap<String, i64> = HashMap::new();
    for b in &kernel.blocks {
        for inst in &b.instructions {
            for d in inst_defs(inst) {
                *total_defs.entry(d).or_insert(0) += 1;
            }
            for u in inst_uses(inst) {
                *total_uses.entry(u).or_insert(0) += 1;
            }
        }
    }
    for b in kernel.blocks.iter_mut() {
        lop3_block(b, &total_defs, &total_uses);
    }
}

// ---------------------------------------------------------------- load hoisting

fn is_pure_alu(inst: &Inst) -> bool {
    matches!(
        inst.kind,
        InstKind::BinaryOp { .. }
            | InstKind::UnaryOp { .. }
            | InstKind::Fma { .. }
            | InstKind::VectorFma { .. }
            | InstKind::Lop3 { .. }
            | InstKind::Compare { .. }
            | InstKind::Convert { .. }
            | InstKind::Select { .. }
            | InstKind::Dp4a { .. }
            | InstKind::Prmt { .. }
            | InstKind::Bfe { .. }
            | InstKind::Bfi { .. }
    )
}

fn hoist_loads(kernel: &mut Kernel) {
    for b in kernel.blocks.iter_mut() {
        let insts = &mut b.instructions;
        for idx in 1..insts.len() {
            let cur = &insts[idx];
            if !matches!(
                cur.kind,
                InstKind::Load {
                    space: AddressSpace::Global | AddressSpace::Shared,
                    ..
                }
            ) || cur.pred_truthy().is_some()
            {
                continue;
            }
            let cur_defs = inst_defs(cur);
            let cur_uses = inst_uses(cur);
            let mut pos = idx;
            while pos > 0 {
                let prev = &insts[pos - 1];
                if !is_pure_alu(prev) {
                    break;
                }
                let pd = inst_defs(prev);
                let pu = inst_uses(prev);
                if intersects(&pd, &cur_uses)
                    || intersects(&cur_defs, &pu)
                    || intersects(&cur_defs, &pd)
                {
                    break;
                }
                insts.swap(pos - 1, pos);
                pos -= 1;
            }
        }
    }
}

/// `ExecutionOptimizerPass()` with every sub-pass enabled (what the CLI runs).
pub fn run_execution_optimizer(module: &mut Module) -> PyResult<()> {
    run_execution_optimizer_with(module, true)
}

/// `ExecutionOptimizerPass(enable_shared_counters=...)`; the driver runtime
/// disables shared counters.
pub fn run_execution_optimizer_with(module: &mut Module, shared_counters: bool) -> PyResult<()> {
    for k in module.kernels.iter_mut() {
        dce(k);
        lop3_synthesis(k);
        hoist_loads(k);
        coalesce(k)?;
        if shared_counters {
            shared_counter_atomics(k);
        }
        compact_registers(k);
    }
    Ok(())
}
