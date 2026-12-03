//! Device subroutine inlining (port of `transform/function_inliner.py`).

use indexmap::IndexMap;

use crate::ir::inst::{Alloca, Inst, InstKind};
use crate::ir::module::{BasicBlock, DeviceFunction, Kernel, Module};
use crate::ir::types::{AddressSpace, Type, B32};
use crate::py::{self, PyErr, PyResult};

const STR_ATTRS: [&str; 22] = [
    "dest",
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
    "dest_frag",
    "src_frag",
    "frag_a",
    "frag_b",
    "frag_c",
];
const PTR_ATTRS: [&str; 4] = ["ptr", "dst_shared", "src_global", "target"];

/// `_pointer_attrs(inst)`: a branch target is a block label, renamed through
/// the label map, not a register.
fn pointer_attrs(inst: &Inst) -> &'static [&'static str] {
    if matches!(inst.kind, InstKind::Branch { .. }) {
        &PTR_ATTRS[..3]
    } else {
        &PTR_ATTRS
    }
}
const SPECIAL: [&str; 5] = ["%tid", "%ctaid", "%ntid", "%nctaid", "%laneid"];

fn is_reg(s: &str) -> bool {
    s.starts_with('%') || s.starts_with('$')
}

/// `tok.split("+")[0].split("-")[0].strip()`
fn ptr_head(v: &str) -> &str {
    py::strip(
        v.split('+')
            .next()
            .unwrap_or("")
            .split('-')
            .next()
            .unwrap_or(""),
    )
}

/// `_collect_regs(inst)`.
fn collect_regs(inst: &Inst) -> Vec<String> {
    let mut regs = Vec::new();
    let pred = inst.predicate.clone();
    let mut vals: Vec<Option<&str>> = STR_ATTRS.iter().map(|a| inst.attr_truthy(a)).collect();
    vals.push(pred.as_deref().filter(|p| !p.is_empty()));
    for v in vals.into_iter().flatten() {
        if v.starts_with('{') && v.ends_with('}') && v.len() >= 2 {
            for item in v[1..v.len() - 1].split(',') {
                let s = py::strip(item);
                if is_reg(s) {
                    regs.push(s.to_string());
                }
            }
        } else if is_reg(v) {
            regs.push(v.to_string());
        }
    }
    for &a in pointer_attrs(inst) {
        if let Some(v) = inst.attr_truthy(a) {
            let head = ptr_head(v);
            if is_reg(head) {
                regs.push(head.to_string());
            }
        }
    }
    if let InstKind::Call { ret_regs, args, .. } = &inst.kind {
        for r in ret_regs.iter().chain(args.iter()) {
            if is_reg(r) {
                regs.push(r.clone());
            }
        }
    }
    regs
}

fn remap_token(
    tok: &str,
    reg_map: &IndexMap<String, String>,
    alloc_map: &IndexMap<String, String>,
) -> String {
    if let Some(v) = reg_map.get(tok) {
        return v.clone();
    }
    if let Some(v) = alloc_map.get(tok) {
        return v.clone();
    }
    tok.to_string()
}

/// `_remap_inst(inst, reg_map, alloc_map, label_map=None)`.
fn remap_inst(
    inst: &mut Inst,
    reg_map: &IndexMap<String, String>,
    alloc_map: &IndexMap<String, String>,
) {
    for a in STR_ATTRS {
        let Some(val) = inst.attr(a).cloned() else {
            continue;
        };
        if val.is_empty() {
            continue;
        }
        let new = if val.starts_with('{') && val.ends_with('}') && val.len() >= 2 {
            let items: Vec<String> = val[1..val.len() - 1]
                .split(',')
                .map(py::strip)
                .filter(|x| !x.is_empty())
                .map(|x| remap_token(x, reg_map, alloc_map))
                .collect();
            format!("{{{}}}", items.join(", "))
        } else {
            remap_token(&val, reg_map, alloc_map)
        };
        *inst.attr_mut(a).expect("attr exists") = new;
    }
    if let Some(p) = inst.pred_truthy().map(str::to_string) {
        let key = if p.starts_with('%') {
            p.clone()
        } else {
            format!("%{p}")
        };
        let mapped = reg_map.get(&key).or_else(|| reg_map.get(&p)).cloned();
        if let Some(m) = mapped {
            inst.predicate = Some(if p.starts_with('%') {
                m
            } else {
                py::lstrip_chars(&m, "%").to_string()
            });
        }
    }
    for &a in pointer_attrs(inst) {
        let Some(val) = inst.attr(a).cloned() else {
            continue;
        };
        if val.is_empty() {
            continue;
        }
        let mut parts: Vec<String> = py::split_ws(&val).into_iter().map(str::to_string).collect();
        if !parts.is_empty() {
            parts[0] = remap_token(&parts[0], reg_map, alloc_map);
            *inst.attr_mut(a).expect("attr exists") = parts.join(" ");
        }
    }
    if let InstKind::Call { ret_regs, args, .. } = &mut inst.kind {
        for r in ret_regs.iter_mut() {
            *r = remap_token(r, reg_map, alloc_map);
        }
        for a in args.iter_mut() {
            *a = remap_token(a, reg_map, alloc_map);
        }
    }
}

/// `FunctionInlinerPass(max_inline_depth=16, max_inline_sites=4096)`.
pub struct FunctionInliner {
    /// Bounds call nesting (f calls g calls h ...).
    pub max_inline_depth: usize,
    /// Bounds the total number of inlined calls per kernel.
    pub max_inline_sites: usize,
    counter: i64,
}

impl Default for FunctionInliner {
    fn default() -> Self {
        FunctionInliner {
            max_inline_depth: 16,
            max_inline_sites: 4096,
            counter: 0,
        }
    }
}

impl FunctionInliner {
    pub fn run_on_module(&mut self, module: &mut Module) -> PyResult<()> {
        if module.functions.is_empty() {
            return Ok(());
        }
        let functions = module.functions.clone();
        for k in module.kernels.iter_mut() {
            self.inline_kernel(k, &functions)?;
        }
        Ok(())
    }

    fn inline_kernel(
        &mut self,
        kernel: &mut Kernel,
        functions: &IndexMap<String, DeviceFunction>,
    ) -> PyResult<()> {
        let mut sites = 0;
        loop {
            let site = kernel.blocks.iter().enumerate().find_map(|(bi, b)| {
                b.instructions
                    .iter()
                    .enumerate()
                    .find_map(|(ii, inst)| match &inst.kind {
                        InstKind::Call {
                            callee, call_chain, ..
                        } if functions.contains_key(callee) => Some((
                            bi,
                            ii,
                            callee.clone(),
                            call_chain.clone().unwrap_or_default(),
                        )),
                        _ => None,
                    })
            });
            let Some((bi, ii, callee, active)) = site else {
                return Ok(());
            };
            // The call chain holds the functions this call is nested in, so its
            // length is the nesting depth (recursion is rejected, so no repeats).
            if active.contains(&callee) {
                return Err(PyErr::value_error(format!(
                    "Recursive device function call cycle detected for '{callee}'"
                )));
            }
            if active.len() >= self.max_inline_depth {
                return Err(PyErr::value_error(format!(
                    "Device function inlining exceeded max depth ({}) at '{}'",
                    self.max_inline_depth, callee
                )));
            }
            if sites >= self.max_inline_sites {
                return Err(PyErr::value_error(format!(
                    "Device function inlining exceeded {} call sites at '{}'",
                    self.max_inline_sites, callee
                )));
            }
            let mut stack = active;
            stack.push(callee.clone());
            let call = kernel.blocks[bi].instructions[ii].clone();
            self.inline_call_site(kernel, bi, ii, &call, &functions[&callee], &stack);
            sites += 1;
        }
    }

    fn inline_call_site(
        &mut self,
        kernel: &mut Kernel,
        block_idx: usize,
        inst_idx: usize,
        call: &Inst,
        callee: &DeviceFunction,
        chain: &[String],
    ) {
        self.counter += 1;
        let cid = self.counter;
        let reg_prefix = format!("%__inl{cid}_");
        let lbl_prefix = format!("$L__inl{cid}_");
        let sym_prefix = format!("__inl{cid}_");
        let InstKind::Call {
            ret_regs: call_rets,
            args: call_args,
            ..
        } = &call.kind
        else {
            unreachable!("call site is a CallInst")
        };

        let mut reg_map: IndexMap<String, String> = IndexMap::new();
        for (rname, rtype) in &callee.registers {
            let mapped = format!("{reg_prefix}{}", py::lstrip_chars(rname, "%$"));
            reg_map.insert(rname.clone(), mapped.clone());
            kernel.registers.insert(mapped, rtype.clone());
        }
        let mut alloc_map: IndexMap<String, String> = IndexMap::new();
        for a in &callee.shared_allocs {
            let nn = format!("{sym_prefix}{}", a.name);
            alloc_map.insert(a.name.clone(), nn.clone());
            kernel.shared_allocs.push(Alloca {
                name: nn,
                element_type: a.element_type.clone(),
                count: a.count,
                space: AddressSpace::Shared,
                is_dynamic: a.is_dynamic,
            });
        }
        for a in &callee.local_allocs {
            let nn = format!("{sym_prefix}{}", a.name);
            alloc_map.insert(a.name.clone(), nn.clone());
            kernel.local_allocs.push(Alloca {
                name: nn,
                element_type: a.element_type.clone(),
                count: a.count,
                space: AddressSpace::Local,
                is_dynamic: false,
            });
        }

        let mut entry_setup: Vec<Inst> = Vec::new();
        let mut param_arg_map: IndexMap<String, String> = IndexMap::new();
        for (param, arg) in callee.params.iter().zip(call_args.iter()) {
            if is_reg(&param.name) {
                let dest = reg_map.get(&param.name).cloned().unwrap_or_else(|| {
                    format!("{reg_prefix}{}", py::lstrip_chars(&param.name, "%$"))
                });
                kernel
                    .registers
                    .entry(dest.clone())
                    .or_insert_with(|| param.data_type.clone());
                reg_map.insert(param.name.clone(), dest.clone());
                entry_setup.push(Inst::new(InstKind::Convert {
                    dest,
                    src: arg.clone(),
                    from_type: param.data_type.clone(),
                    to_type: param.data_type.clone(),
                }));
            } else {
                param_arg_map.insert(param.name.clone(), arg.clone());
            }
        }
        let mut ret_param_map: IndexMap<String, (String, Type)> = IndexMap::new();
        let mut reg_ret_bindings: Vec<(String, String, Type)> = Vec::new();
        for (rparam, rdest) in callee.ret_params.iter().zip(call_rets.iter()) {
            if is_reg(&rparam.name) {
                let src = reg_map.get(&rparam.name).cloned().unwrap_or_else(|| {
                    format!("{reg_prefix}{}", py::lstrip_chars(&rparam.name, "%$"))
                });
                kernel
                    .registers
                    .entry(src.clone())
                    .or_insert_with(|| rparam.data_type.clone());
                reg_map.insert(rparam.name.clone(), src.clone());
                reg_ret_bindings.push((rdest.clone(), src, rparam.data_type.clone()));
            } else {
                ret_param_map.insert(
                    rparam.name.clone(),
                    (rdest.clone(), rparam.data_type.clone()),
                );
            }
        }
        for b in &callee.blocks {
            for orig in &b.instructions {
                for tok in collect_regs(orig) {
                    if !reg_map.contains_key(&tok) && !SPECIAL.iter().any(|s| tok.starts_with(s)) {
                        let mapped = format!("{reg_prefix}{}", py::lstrip_chars(&tok, "%$"));
                        reg_map.insert(tok, mapped.clone());
                        kernel.registers.entry(mapped).or_insert(Type::Prim(B32));
                    }
                }
            }
        }

        let emit_ret_epilogue = |pred: Option<String>, neg: bool| -> Vec<Inst> {
            reg_ret_bindings
                .iter()
                .map(|(rdest, src, rtype)| {
                    Inst::with_pred(
                        pred.clone(),
                        neg,
                        InstKind::Convert {
                            dest: rdest.clone(),
                            src: src.clone(),
                            from_type: rtype.clone(),
                            to_type: rtype.clone(),
                        },
                    )
                })
                .collect()
        };

        let single_insts: Vec<Inst> = callee
            .blocks
            .first()
            .map(|b| b.instructions.clone())
            .unwrap_or_default();
        let is_single_block = callee.blocks.len() == 1 && !call.is_predicated();
        let ret_positions: Vec<usize> = single_insts
            .iter()
            .enumerate()
            .filter(|(_, i)| matches!(i.kind, InstKind::Return))
            .map(|(k, _)| k)
            .collect();
        let is_linear = is_single_block
            && !single_insts
                .iter()
                .any(|i| matches!(i.kind, InstKind::Branch { .. }))
            && (ret_positions.is_empty()
                || (ret_positions.len() == 1
                    && ret_positions[0] + 1 == single_insts.len()
                    && !single_insts.last().expect("non-empty").is_predicated()));

        let clone_and_lower = |orig: &Inst| -> Inst {
            let mut c = orig.clone();
            if let InstKind::Load {
                space: AddressSpace::Param,
                ptr,
                dest,
                data_type,
                ..
            } = &c.kind
            {
                let base = ptr_head(ptr);
                if let Some(arg) = param_arg_map.get(base) {
                    let d = reg_map.get(dest).cloned().unwrap_or_else(|| dest.clone());
                    let pm = c
                        .pred_truthy()
                        .map(|p| reg_map.get(p).cloned().unwrap_or_else(|| p.to_string()));
                    return Inst::with_pred(
                        pm,
                        c.pred_negated,
                        InstKind::Convert {
                            dest: d,
                            src: arg.clone(),
                            from_type: data_type.clone(),
                            to_type: data_type.clone(),
                        },
                    );
                }
            }
            if let InstKind::Store {
                space: AddressSpace::Param,
                ptr,
                src,
                ..
            } = &c.kind
            {
                let base = ptr_head(ptr);
                if let Some((rdest, rtype)) = ret_param_map.get(base) {
                    let s = reg_map.get(src).cloned().unwrap_or_else(|| src.clone());
                    let pm = c
                        .pred_truthy()
                        .map(|p| reg_map.get(p).cloned().unwrap_or_else(|| p.to_string()));
                    return Inst::with_pred(
                        pm,
                        c.pred_negated,
                        InstKind::Convert {
                            dest: rdest.clone(),
                            src: s,
                            from_type: rtype.clone(),
                            to_type: rtype.clone(),
                        },
                    );
                }
            }
            remap_inst(&mut c, &reg_map, &alloc_map);
            if let InstKind::Call { call_chain, .. } = &mut c.kind {
                *call_chain = Some(chain.to_vec());
            }
            c
        };

        if is_linear {
            let mut inlined: Vec<Inst> = entry_setup.clone();
            for orig in &single_insts {
                if matches!(orig.kind, InstKind::Return) {
                    inlined.extend(emit_ret_epilogue(None, false));
                    continue;
                }
                inlined.push(clone_and_lower(orig));
            }
            if ret_positions.is_empty() {
                inlined.extend(emit_ret_epilogue(None, false));
            }
            let insts = &mut kernel.blocks[block_idx].instructions;
            insts.splice(inst_idx..inst_idx + 1, inlined);
            return;
        }

        let cont_label = format!("{lbl_prefix}cont");
        let mut label_map: IndexMap<String, String> = IndexMap::new();
        for b in &callee.blocks {
            label_map.insert(b.label.clone(), format!("{lbl_prefix}{}", b.label));
        }
        let inl_entry = callee
            .blocks
            .first()
            .map(|b| label_map[&b.label].clone())
            .unwrap_or_else(|| cont_label.clone());

        let caller = &mut kernel.blocks[block_idx];
        let post: Vec<Inst> = caller.instructions.split_off(inst_idx + 1);
        caller.instructions.truncate(inst_idx);
        if call.is_predicated() {
            // Skip the inlined body when the call's guard is false. Backends and
            // the simulator guard on `predicate`, so it must be set here.
            caller.instructions.push(Inst::with_pred(
                call.predicate.clone(),
                !call.pred_negated,
                InstKind::Branch {
                    target: cont_label.clone(),
                    condition: call.predicate.clone(),
                },
            ));
        }
        caller.instructions.push(Inst::new(InstKind::Branch {
            target: inl_entry,
            condition: None,
        }));

        let mut inlined_blocks: Vec<BasicBlock> = Vec::new();
        for (b_pos, cb) in callee.blocks.iter().enumerate() {
            let mut nb = BasicBlock::new(label_map[&cb.label].clone());
            if b_pos == 0 {
                nb.instructions.extend(entry_setup.iter().cloned());
            }
            for orig in &cb.instructions {
                if matches!(orig.kind, InstKind::Return) {
                    let ret_pred = orig
                        .pred_truthy()
                        .map(|p| reg_map.get(p).cloned().unwrap_or_else(|| p.to_string()));
                    nb.instructions
                        .extend(emit_ret_epilogue(ret_pred.clone(), orig.pred_negated));
                    nb.instructions.push(Inst::with_pred(
                        ret_pred.clone(),
                        orig.pred_negated,
                        InstKind::Branch {
                            target: cont_label.clone(),
                            condition: ret_pred,
                        },
                    ));
                    continue;
                }
                let mut lowered = clone_and_lower(orig);
                if let InstKind::Branch { target, .. } = &mut lowered.kind {
                    if let Some(t) = label_map.get(target.as_str()) {
                        *target = t.clone();
                    }
                }
                nb.instructions.push(lowered);
            }
            if b_pos + 1 == callee.blocks.len()
                && !matches!(
                    nb.instructions.last().map(|i| &i.kind),
                    Some(InstKind::Branch { .. })
                )
            {
                nb.instructions.extend(emit_ret_epilogue(None, false));
                nb.instructions.push(Inst::new(InstKind::Branch {
                    target: cont_label.clone(),
                    condition: None,
                }));
            }
            inlined_blocks.push(nb);
        }
        let cont_block = BasicBlock {
            label: cont_label,
            instructions: post,
        };
        let tail: Vec<BasicBlock> = kernel.blocks.split_off(block_idx + 1);
        kernel.blocks.extend(inlined_blocks);
        kernel.blocks.push(cont_block);
        kernel.blocks.extend(tail);
    }
}
