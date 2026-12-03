//! Type system of the neutral GPU IR (port of `cuda_translator/ir/types.py`).

use std::fmt;

/// GPU memory hierarchies (`AddressSpace` enum values).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AddressSpace {
    Global,
    Shared,
    Local,
    Constant,
    Param,
}

impl AddressSpace {
    pub fn value(self) -> &'static str {
        match self {
            AddressSpace::Global => "global",
            AddressSpace::Shared => "shared",
            AddressSpace::Local => "local",
            AddressSpace::Constant => "constant",
            AddressSpace::Param => "param",
        }
    }
}

/// `PrimitiveType(name, bitwidth)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Prim {
    pub name: &'static str,
    pub bitwidth: i128,
}

impl Prim {
    pub fn is_float(self) -> bool {
        matches!(self.name, "f16" | "f32" | "f64" | "bf16" | "e4m3" | "e5m2")
    }
    pub fn is_signed(self) -> bool {
        matches!(self.name, "s8" | "s16" | "s32" | "s64")
    }
    pub fn is_predicate(self) -> bool {
        self.name == "pred"
    }
}

pub const F16: Prim = Prim {
    name: "f16",
    bitwidth: 16,
};
pub const F32: Prim = Prim {
    name: "f32",
    bitwidth: 32,
};
pub const F64: Prim = Prim {
    name: "f64",
    bitwidth: 64,
};
pub const BF16: Prim = Prim {
    name: "bf16",
    bitwidth: 16,
};
pub const E4M3: Prim = Prim {
    name: "e4m3",
    bitwidth: 8,
};
pub const E5M2: Prim = Prim {
    name: "e5m2",
    bitwidth: 8,
};
pub const S8: Prim = Prim {
    name: "s8",
    bitwidth: 8,
};
pub const S16: Prim = Prim {
    name: "s16",
    bitwidth: 16,
};
pub const S32: Prim = Prim {
    name: "s32",
    bitwidth: 32,
};
pub const S64: Prim = Prim {
    name: "s64",
    bitwidth: 64,
};
pub const U8: Prim = Prim {
    name: "u8",
    bitwidth: 8,
};
pub const U16: Prim = Prim {
    name: "u16",
    bitwidth: 16,
};
pub const U32: Prim = Prim {
    name: "u32",
    bitwidth: 32,
};
pub const U64: Prim = Prim {
    name: "u64",
    bitwidth: 64,
};
pub const B8: Prim = Prim {
    name: "b8",
    bitwidth: 8,
};
pub const B16: Prim = Prim {
    name: "b16",
    bitwidth: 16,
};
pub const B32: Prim = Prim {
    name: "b32",
    bitwidth: 32,
};
pub const B64: Prim = Prim {
    name: "b64",
    bitwidth: 64,
};
pub const PRED: Prim = Prim {
    name: "pred",
    bitwidth: 1,
};

/// Any IR type (`BaseType` subclasses). `PointerType` is never produced by the
/// compiler path and is not modelled.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Type {
    Prim(Prim),
    Vector(Prim, i128),
    CoopMatrix {
        elem: Prim,
        rows: i128,
        cols: i128,
        role: String,
    },
}

impl Type {
    pub fn class_name(&self) -> &'static str {
        match self {
            Type::Prim(_) => "PrimitiveType",
            Type::Vector(..) => "VectorType",
            Type::CoopMatrix { .. } => "CooperativeMatrixType",
        }
    }
    pub fn as_prim(&self) -> Option<Prim> {
        match self {
            Type::Prim(p) => Some(*p),
            _ => None,
        }
    }
    /// `getattr(t, "bitwidth", default)`.
    pub fn bitwidth_or(&self, default: i128) -> i128 {
        match self {
            Type::Prim(p) => p.bitwidth,
            Type::Vector(p, n) => p.bitwidth * n,
            Type::CoopMatrix { .. } => default,
        }
    }
    /// `getattr(t, "is_float", default)`.
    pub fn is_float_or(&self, default: bool) -> bool {
        match self {
            Type::Prim(p) => p.is_float(),
            _ => default,
        }
    }
    /// `getattr(t, "is_signed", default)`.
    pub fn is_signed_or(&self, default: bool) -> bool {
        match self {
            Type::Prim(p) => p.is_signed(),
            _ => default,
        }
    }
    /// `getattr(t, "is_predicate", default)`.
    pub fn is_predicate_or(&self, default: bool) -> bool {
        match self {
            Type::Prim(p) => p.is_predicate(),
            _ => default,
        }
    }
}

impl From<Prim> for Type {
    fn from(p: Prim) -> Self {
        Type::Prim(p)
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Prim(p) => f.write_str(p.name),
            Type::Vector(p, n) => write!(f, "{}x{}", p.name, n),
            Type::CoopMatrix {
                elem,
                rows,
                cols,
                role,
            } => {
                write!(f, "coop_matrix<{}, {}x{}, {}>", elem.name, rows, cols, role)
            }
        }
    }
}

fn prim_by_name(name: &str) -> Option<Prim> {
    Some(match name {
        "f16" => F16,
        "f32" => F32,
        "f64" => F64,
        "bf16" => BF16,
        "e4m3" => E4M3,
        "e5m2" => E5M2,
        "s8" => S8,
        "s16" => S16,
        "s32" => S32,
        "s64" => S64,
        "u8" => U8,
        "u16" => U16,
        "u32" => U32,
        "u64" => U64,
        "b8" => B8,
        "b16" => B16,
        "b32" => B32,
        "b64" => B64,
        "pred" => PRED,
        _ => return None,
    })
}

/// `parse_type(type_str)`.
pub fn parse_type(type_str: &str) -> Type {
    // re.sub(r"[._]+", "_", type_str.lstrip(".")).lower()
    let stripped = crate::py::lstrip_chars(type_str, ".");
    let mut cleaned = String::with_capacity(stripped.len());
    let mut in_run = false;
    for c in stripped.chars() {
        if c == '.' || c == '_' {
            if !in_run {
                cleaned.push('_');
            }
            in_run = true;
        } else {
            cleaned.push(c);
            in_run = false;
        }
    }
    let cleaned = cleaned.to_lowercase();
    if let Some(p) = prim_by_name(&cleaned) {
        return Type::Prim(p);
    }
    let vec = |p: Prim, n: i128| Some(Type::Vector(p, n));
    let mapped = match cleaned.as_str() {
        "bf16x2" | "bf162" | "v2_bf16" => vec(BF16, 2),
        "e4m3x2" | "e4m32" | "v2_e4m3" => vec(E4M3, 2),
        "e5m2x2" | "e5m22" | "v2_e5m2" => vec(E5M2, 2),
        "f16x2" | "f162" | "v2_f16" => vec(F16, 2),
        "f32x2" | "v2_f32" => vec(F32, 2),
        "f32x4" | "v4_f32" => vec(F32, 4),
        "u32x2" | "v2_u32" => vec(U32, 2),
        "u32x4" | "v4_u32" => vec(U32, 4),
        "s32x2" | "v2_s32" => vec(S32, 2),
        "s32x4" | "v4_s32" => vec(S32, 4),
        "b32x2" | "v2_b32" => vec(B32, 2),
        "b32x4" | "v4_b32" => vec(B32, 4),
        _ => None,
    };
    if let Some(t) = mapped {
        return t;
    }
    if let Some(rest) = cleaned.strip_prefix("v2_") {
        if let Type::Prim(p) = parse_type(rest) {
            return Type::Vector(p, 2);
        }
    } else if let Some(rest) = cleaned.strip_prefix("v4_") {
        if let Type::Prim(p) = parse_type(rest) {
            return Type::Vector(p, 4);
        }
    }
    Type::Prim(B32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_type_matches_python() {
        assert_eq!(parse_type(".f32"), Type::Prim(F32));
        assert_eq!(parse_type("v2_bf16x2"), Type::Prim(B32));
        assert_eq!(parse_type(".v4..u16"), Type::Vector(U16, 4));
        assert_eq!(parse_type("BF16X2"), Type::Vector(BF16, 2));
        assert_eq!(parse_type("unknown"), Type::Prim(B32));
        assert_eq!(Type::Vector(F32, 4).to_string(), "f32x4");
    }
}
