//! Instruction set of the neutral GPU IR (port of `cuda_translator/ir/instructions.py`).
//!
//! The Python passes reach into instructions by attribute name
//! (`getattr(inst, "src1", None)`), so besides typed fields every instruction
//! exposes its string attributes through [`Inst::attr`] / [`Inst::attr_mut`]
//! with exactly the attribute names of the Python dataclass.

use super::types::{AddressSpace, Prim, Type, B32};

#[derive(Debug, Clone, PartialEq)]
pub struct Inst {
    pub predicate: Option<String>,
    pub pred_negated: bool,
    pub kind: InstKind,
}

#[derive(Debug, Clone, PartialEq)]
pub enum InstKind {
    Load {
        dest: String,
        ptr: String,
        data_type: Type,
        space: AddressSpace,
        offset: i128,
    },
    Store {
        ptr: String,
        src: String,
        data_type: Type,
        space: AddressSpace,
        offset: i128,
    },
    BinaryOp {
        dest: String,
        op: String,
        src1: String,
        src2: String,
        data_type: Type,
        is_wide: bool,
    },
    UnaryOp {
        dest: String,
        op: String,
        src: String,
        data_type: Type,
    },
    Fma {
        dest: String,
        src_a: String,
        src_b: String,
        src_c: String,
        data_type: Type,
    },
    VectorFma {
        dest: String,
        src_a: String,
        src_b: String,
        src_c: String,
        data_type: Type,
    },
    Lop3 {
        dest: String,
        src1: String,
        src2: String,
        src3: String,
        lut: i128,
        data_type: Type,
    },
    Compare {
        dest: String,
        cond: String,
        src1: String,
        src2: String,
        data_type: Type,
    },
    Convert {
        dest: String,
        src: String,
        from_type: Type,
        to_type: Type,
    },
    Select {
        dest: String,
        src1: String,
        src2: String,
        cond: String,
        data_type: Type,
    },
    Atomic {
        dest: String,
        op: String,
        ptr: String,
        src: String,
        src_compare: String,
        data_type: Type,
        space: AddressSpace,
    },
    Branch {
        target: String,
        condition: Option<String>,
    },
    Barrier {
        kind: String,
    },
    Shuffle {
        dest: String,
        src: String,
        delta_or_lane: String,
        width: i128,
        mode: String,
    },
    Ballot {
        dest: String,
        pred: String,
        width: i128,
        mode: String,
    },
    Dp4a {
        dest: String,
        src_a: String,
        src_b: String,
        src_c: String,
        a_type: Type,
        b_type: Type,
    },
    Prmt {
        dest: String,
        src_a: String,
        src_b: String,
        selector: String,
        mode: String,
    },
    Bfe {
        dest: String,
        src: String,
        bit_pos: String,
        bit_len: String,
        data_type: Type,
    },
    Bfi {
        dest: String,
        src_insert: String,
        src_base: String,
        bit_pos: String,
        bit_len: String,
        data_type: Type,
    },
    Reduce {
        dest: String,
        src: String,
        op: String,
        data_type: Type,
        width: i128,
    },
    AsyncCopy {
        dst_shared: String,
        src_global: String,
        bytes_count: i128,
        dst_offset: i128,
        src_offset: i128,
    },
    AsyncWait {
        kind: String,
        target: String,
        count: i128,
        dest: String,
        pred: String,
        target_offset: i128,
    },
    /// `call_chain` models the `_call_chain` attribute the inliner attaches to
    /// cloned calls (`None` when the attribute was never set).
    Call {
        callee: String,
        ret_regs: Vec<String>,
        args: Vec<String>,
        is_uniform: bool,
        call_chain: Option<Vec<String>>,
    },
    CoopLoad {
        dest_frag: String,
        ptr: String,
        stride: String,
        layout: String,
        role: String,
        element_type: Type,
        rows: i128,
        cols: i128,
    },
    CoopStore {
        ptr: String,
        src_frag: String,
        stride: String,
        layout: String,
        element_type: Type,
        rows: i128,
        cols: i128,
    },
    CoopMma {
        dest_frag: String,
        frag_a: String,
        frag_b: String,
        frag_c: String,
    },
    Return,
}

macro_rules! attr_table {
    ($kind:expr, $name:expr) => {
        match $kind {
            InstKind::Load { dest, ptr, .. } => match $name {
                "dest" => Some(dest),
                "ptr" => Some(ptr),
                _ => None,
            },
            InstKind::Store { ptr, src, .. } => match $name {
                "ptr" => Some(ptr),
                "src" => Some(src),
                _ => None,
            },
            InstKind::BinaryOp {
                dest,
                op,
                src1,
                src2,
                ..
            } => match $name {
                "dest" => Some(dest),
                "op" => Some(op),
                "src1" => Some(src1),
                "src2" => Some(src2),
                _ => None,
            },
            InstKind::UnaryOp { dest, op, src, .. } => match $name {
                "dest" => Some(dest),
                "op" => Some(op),
                "src" => Some(src),
                _ => None,
            },
            InstKind::Fma {
                dest,
                src_a,
                src_b,
                src_c,
                ..
            }
            | InstKind::VectorFma {
                dest,
                src_a,
                src_b,
                src_c,
                ..
            } => match $name {
                "dest" => Some(dest),
                "src_a" => Some(src_a),
                "src_b" => Some(src_b),
                "src_c" => Some(src_c),
                _ => None,
            },
            InstKind::Lop3 {
                dest,
                src1,
                src2,
                src3,
                ..
            } => match $name {
                "dest" => Some(dest),
                "src1" => Some(src1),
                "src2" => Some(src2),
                "src3" => Some(src3),
                _ => None,
            },
            InstKind::Compare {
                dest,
                cond,
                src1,
                src2,
                ..
            } => match $name {
                "dest" => Some(dest),
                "cond" => Some(cond),
                "src1" => Some(src1),
                "src2" => Some(src2),
                _ => None,
            },
            InstKind::Convert { dest, src, .. } => match $name {
                "dest" => Some(dest),
                "src" => Some(src),
                _ => None,
            },
            InstKind::Select {
                dest,
                src1,
                src2,
                cond,
                ..
            } => match $name {
                "dest" => Some(dest),
                "src1" => Some(src1),
                "src2" => Some(src2),
                "cond" => Some(cond),
                _ => None,
            },
            InstKind::Atomic {
                dest,
                op,
                ptr,
                src,
                src_compare,
                ..
            } => match $name {
                "dest" => Some(dest),
                "op" => Some(op),
                "ptr" => Some(ptr),
                "src" => Some(src),
                "src_compare" => Some(src_compare),
                _ => None,
            },
            InstKind::Branch { target, .. } => match $name {
                "target" => Some(target),
                _ => None,
            },
            InstKind::Barrier { kind } => match $name {
                "kind" => Some(kind),
                _ => None,
            },
            InstKind::Shuffle {
                dest,
                src,
                delta_or_lane,
                mode,
                ..
            } => match $name {
                "dest" => Some(dest),
                "src" => Some(src),
                "delta_or_lane" => Some(delta_or_lane),
                "mode" => Some(mode),
                _ => None,
            },
            InstKind::Ballot {
                dest, pred, mode, ..
            } => match $name {
                "dest" => Some(dest),
                "pred" => Some(pred),
                "mode" => Some(mode),
                _ => None,
            },
            InstKind::Dp4a {
                dest,
                src_a,
                src_b,
                src_c,
                ..
            } => match $name {
                "dest" => Some(dest),
                "src_a" => Some(src_a),
                "src_b" => Some(src_b),
                "src_c" => Some(src_c),
                _ => None,
            },
            InstKind::Prmt {
                dest,
                src_a,
                src_b,
                selector,
                mode,
            } => match $name {
                "dest" => Some(dest),
                "src_a" => Some(src_a),
                "src_b" => Some(src_b),
                "selector" => Some(selector),
                "mode" => Some(mode),
                _ => None,
            },
            InstKind::Bfe {
                dest,
                src,
                bit_pos,
                bit_len,
                ..
            } => match $name {
                "dest" => Some(dest),
                "src" => Some(src),
                "bit_pos" => Some(bit_pos),
                "bit_len" => Some(bit_len),
                _ => None,
            },
            InstKind::Bfi {
                dest,
                src_insert,
                src_base,
                bit_pos,
                bit_len,
                ..
            } => match $name {
                "dest" => Some(dest),
                "src_insert" => Some(src_insert),
                "src_base" => Some(src_base),
                "bit_pos" => Some(bit_pos),
                "bit_len" => Some(bit_len),
                _ => None,
            },
            InstKind::Reduce { dest, src, op, .. } => match $name {
                "dest" => Some(dest),
                "src" => Some(src),
                "op" => Some(op),
                _ => None,
            },
            InstKind::AsyncCopy {
                dst_shared,
                src_global,
                ..
            } => match $name {
                "dst_shared" => Some(dst_shared),
                "src_global" => Some(src_global),
                _ => None,
            },
            InstKind::AsyncWait {
                kind,
                target,
                dest,
                pred,
                ..
            } => match $name {
                "kind" => Some(kind),
                "target" => Some(target),
                "dest" => Some(dest),
                "pred" => Some(pred),
                _ => None,
            },
            InstKind::Call { callee, .. } => match $name {
                "callee" => Some(callee),
                _ => None,
            },
            InstKind::CoopLoad {
                dest_frag,
                ptr,
                stride,
                layout,
                role,
                ..
            } => match $name {
                "dest_frag" => Some(dest_frag),
                "ptr" => Some(ptr),
                "stride" => Some(stride),
                "layout" => Some(layout),
                "role" => Some(role),
                _ => None,
            },
            InstKind::CoopStore {
                ptr,
                src_frag,
                stride,
                layout,
                ..
            } => match $name {
                "ptr" => Some(ptr),
                "src_frag" => Some(src_frag),
                "stride" => Some(stride),
                "layout" => Some(layout),
                _ => None,
            },
            InstKind::CoopMma {
                dest_frag,
                frag_a,
                frag_b,
                frag_c,
            } => match $name {
                "dest_frag" => Some(dest_frag),
                "frag_a" => Some(frag_a),
                "frag_b" => Some(frag_b),
                "frag_c" => Some(frag_c),
                _ => None,
            },
            InstKind::Return => None,
        }
    };
}

impl Inst {
    pub fn new(kind: InstKind) -> Self {
        Inst {
            predicate: None,
            pred_negated: false,
            kind,
        }
    }
    pub fn with_pred(predicate: Option<String>, pred_negated: bool, kind: InstKind) -> Self {
        Inst {
            predicate,
            pred_negated,
            kind,
        }
    }
    pub fn is_predicated(&self) -> bool {
        self.predicate.is_some()
    }
    /// Truthiness of `inst.predicate` (None and "" are both falsy).
    pub fn pred_truthy(&self) -> Option<&str> {
        self.predicate.as_deref().filter(|p| !p.is_empty())
    }
    /// `getattr(inst, name, None)` for a string attribute.
    pub fn attr(&self, name: &str) -> Option<&String> {
        attr_table!(&self.kind, name)
    }
    pub fn attr_mut(&mut self, name: &str) -> Option<&mut String> {
        attr_table!(&mut self.kind, name)
    }
    /// `getattr(inst, name, None)` followed by a truthiness check.
    pub fn attr_truthy(&self, name: &str) -> Option<&str> {
        self.attr(name)
            .map(|s| s.as_str())
            .filter(|s| !s.is_empty())
    }
    /// The Python class name (used for `type(a) is type(b)`).
    pub fn class_name(&self) -> &'static str {
        match &self.kind {
            InstKind::Load { .. } => "LoadInst",
            InstKind::Store { .. } => "StoreInst",
            InstKind::BinaryOp { .. } => "BinaryOpInst",
            InstKind::UnaryOp { .. } => "UnaryOpInst",
            InstKind::Fma { .. } => "FusedMultiplyAddInst",
            InstKind::VectorFma { .. } => "VectorFmaInst",
            InstKind::Lop3 { .. } => "Lop3Inst",
            InstKind::Compare { .. } => "CompareInst",
            InstKind::Convert { .. } => "ConvertInst",
            InstKind::Select { .. } => "SelectInst",
            InstKind::Atomic { .. } => "AtomicOpInst",
            InstKind::Branch { .. } => "BranchInst",
            InstKind::Barrier { .. } => "BarrierInst",
            InstKind::Shuffle { .. } => "SubgroupShuffleInst",
            InstKind::Ballot { .. } => "SubgroupBallotInst",
            InstKind::Dp4a { .. } => "Dp4aInst",
            InstKind::Prmt { .. } => "PrmtInst",
            InstKind::Bfe { .. } => "BfeInst",
            InstKind::Bfi { .. } => "BfiInst",
            InstKind::Reduce { .. } => "SubgroupReduceInst",
            InstKind::AsyncCopy { .. } => "AsyncCopyInst",
            InstKind::AsyncWait { .. } => "AsyncWaitInst",
            InstKind::Call { .. } => "CallInst",
            InstKind::CoopLoad { .. } => "CooperativeMatrixLoadInst",
            InstKind::CoopStore { .. } => "CooperativeMatrixStoreInst",
            InstKind::CoopMma { .. } => "CooperativeMatrixMulAddInst",
            InstKind::Return => "ReturnInst",
        }
    }
}

/// `AllocaInst` (only ever stored in allocation lists, never in blocks).
#[derive(Debug, Clone, PartialEq)]
pub struct Alloca {
    pub name: String,
    pub element_type: Type,
    pub count: i128,
    pub space: AddressSpace,
    pub is_dynamic: bool,
}

/// Default-valued constructors mirroring the dataclass defaults.
pub fn convert(
    dest: impl Into<String>,
    src: impl Into<String>,
    from_type: Type,
    to_type: Type,
) -> InstKind {
    InstKind::Convert {
        dest: dest.into(),
        src: src.into(),
        from_type,
        to_type,
    }
}

pub fn default_b32() -> Type {
    Type::Prim(B32)
}

pub fn prim(p: Prim) -> Type {
    Type::Prim(p)
}
