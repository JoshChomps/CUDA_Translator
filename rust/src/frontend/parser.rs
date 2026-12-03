//! PTX parser (port of `cuda_translator/frontend/ptx_parser.py`).

use indexmap::IndexMap;

use super::lexer::{Token, TokenType};
use crate::ir::inst::{Alloca, Inst, InstKind};
use crate::ir::module::{Body, DeviceFunction, Kernel, KernelParam, Module};
use crate::ir::types::{parse_type, AddressSpace, Prim, Type, B32, BF16, F16, F32, S8, U8};
use crate::py::{self, PyErr, PyResult};

/// Kernel-parameter attributes after the type: `.ptr`, its state space and `.align N`.
const PARAM_PTR_ATTRS: [&str; 6] = [".ptr", ".global", ".shared", ".const", ".local", ".align"];

/// ptxas allows 64 KB of `.const` data per file ("File uses too much global constant data").
pub const MAX_CONST_BYTES: u128 = 0x10000;

/// `_int_literal_out_of_range`: an integer literal outside the signed 128-bit
/// range (ptxas rejects these: "Constant overflow").
fn int_literal_out_of_range(value: &str) -> bool {
    let s = value.trim_end_matches(['u', 'U', 'l', 'L']);
    let (negative, body) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let (radix, digits) = if body.len() > 2 && (body.starts_with("0x") || body.starts_with("0X")) {
        (16, &body[2..])
    } else {
        (10, body)
    };
    if digits.is_empty() || !digits.chars().all(|c| c.is_digit(radix)) {
        return false;
    }
    let mut m: u128 = 0;
    for c in digits.chars() {
        let d = c.to_digit(radix).expect("checked digit") as u128;
        match m.checked_mul(radix as u128).and_then(|x| x.checked_add(d)) {
            Some(x) => m = x,
            None => return true,
        }
    }
    let limit = 1u128 << 127;
    if negative {
        m > limit
    } else {
        m >= limit
    }
}

/// `prev + count * elem` and whether it is over the `.const` limit, with the
/// total in hex as Python prints it (it can exceed 128 bits: count < 2^127,
/// elem <= 32).
fn const_total(prev: u128, count: u128, elem: u128) -> (u128, bool, String) {
    match count.checked_mul(elem).and_then(|x| x.checked_add(prev)) {
        Some(t) => (t, t > MAX_CONST_BYTES, format!("{t:#x}")),
        None => {
            let mask = u64::MAX as u128;
            let lo = (count & mask) * elem + prev;
            let hi = (count >> 64) * elem + (lo >> 64);
            (u128::MAX, true, format!("{hi:#x}{:016x}", lo & mask))
        }
    }
}

const TYPE_WORDS: [&str; 19] = [
    "f16", "f32", "f64", "bf16", "e4m3", "e5m2", "s8", "s16", "s32", "s64", "u8", "u16", "u32",
    "u64", "b8", "b16", "b32", "b64", "pred",
];

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    /// `.const` data declared so far in this file.
    const_bytes: u128,
}

fn opt(ops: &[String], i: usize, default: &str) -> String {
    ops.get(i).cloned().unwrap_or_else(|| default.to_string())
}

impl Parser {
    pub fn new(tokens: Vec<Token>) -> Self {
        Parser {
            tokens,
            pos: 0,
            const_bytes: 0,
        }
    }

    fn current(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("EOF token"))
    }

    fn peek(&self) -> &Token {
        self.tokens
            .get(self.pos + 1)
            .unwrap_or_else(|| self.tokens.last().expect("EOF token"))
    }

    fn matches(&self, ty: TokenType) -> bool {
        self.current().ty == ty
    }

    fn matches_val(&self, ty: TokenType, val: &str) -> bool {
        let t = self.current();
        t.ty == ty && t.value == val
    }

    fn consume_any(&mut self) -> Token {
        let t = self.current().clone();
        self.pos += 1;
        t
    }

    fn consume(&mut self, ty: TokenType) -> PyResult<Token> {
        let t = self.current().clone();
        if t.ty != ty {
            return Err(PyErr::parser(format!(
                "Expected token type {}, got {} ('{}') at L{}:{}",
                ty.name(),
                t.ty.name(),
                t.value,
                t.line,
                t.column
            )));
        }
        self.pos += 1;
        Ok(t)
    }

    fn consume_val(&mut self, ty: TokenType, val: &str) -> PyResult<Token> {
        let t = self.current().clone();
        if t.ty != ty {
            return Err(PyErr::parser(format!(
                "Expected token type {}, got {} ('{}') at L{}:{}",
                ty.name(),
                t.ty.name(),
                t.value,
                t.line,
                t.column
            )));
        }
        if t.value != val {
            return Err(PyErr::parser(format!(
                "Expected value '{}', got '{}' at L{}:{}",
                val, t.value, t.line, t.column
            )));
        }
        self.pos += 1;
        Ok(t)
    }

    fn skip_rest_of_directive(&mut self, line: usize) {
        while !self.matches(TokenType::Semicolon) && !self.matches(TokenType::Eof) {
            if self.current().line != line {
                break;
            }
            self.consume_any();
        }
        if self.matches(TokenType::Semicolon) {
            self.consume_any();
        }
    }

    /// `parse_module(module_name)`.
    pub fn parse_module(&mut self, module_name: &str) -> PyResult<Module> {
        if let Some(t) = self
            .tokens
            .iter()
            .find(|t| t.ty == TokenType::Number && int_literal_out_of_range(&t.value))
        {
            return Err(PyErr::parser(format!(
                "Constant overflow: {} at L{}:{}",
                t.value, t.line, t.column
            )));
        }
        let mut module = Module::new(module_name);
        while !self.matches(TokenType::Eof) {
            let tok = self.current().clone();
            if tok.ty == TokenType::Directive {
                match tok.value.as_str() {
                    ".version" | ".target" | ".address_size" => {
                        self.consume_any();
                        self.skip_rest_of_directive(tok.line);
                    }
                    ".visible" => {
                        let nxt = self.peek().clone();
                        if nxt.ty == TokenType::Directive && nxt.value == ".func" {
                            if let Some(f) = self.parse_function()? {
                                module.add_function(f);
                            }
                        } else if nxt.ty == TokenType::Directive && nxt.value == ".const" {
                            self.consume_val(TokenType::Directive, ".visible")?;
                            let (alloc, data) = self.parse_const_alloc()?;
                            let name = alloc.name.clone();
                            module.const_allocs.push(alloc);
                            if let Some(d) = data {
                                module.const_data.insert(name, d);
                            }
                        } else if nxt.ty == TokenType::Directive && nxt.value == ".global" {
                            self.consume_val(TokenType::Directive, ".visible")?;
                            let (alloc, data) = self.parse_global_alloc()?;
                            let name = alloc.name.clone();
                            module.global_allocs.push(alloc);
                            if let Some(d) = data {
                                module.global_data.insert(name, d);
                            }
                        } else {
                            let k = self.parse_kernel()?;
                            module.add_kernel(k);
                        }
                    }
                    ".entry" => {
                        let k = self.parse_kernel()?;
                        module.add_kernel(k);
                    }
                    ".func" => {
                        if let Some(f) = self.parse_function()? {
                            module.add_function(f);
                        }
                    }
                    ".const" => {
                        let (alloc, data) = self.parse_const_alloc()?;
                        let name = alloc.name.clone();
                        module.const_allocs.push(alloc);
                        if let Some(d) = data {
                            module.const_data.insert(name, d);
                        }
                    }
                    ".global" => {
                        let (alloc, data) = self.parse_global_alloc()?;
                        let name = alloc.name.clone();
                        module.global_allocs.push(alloc);
                        if let Some(d) = data {
                            module.global_data.insert(name, d);
                        }
                    }
                    ".extern" => {
                        let nxt = self.peek().clone();
                        if nxt.ty == TokenType::Directive && nxt.value == ".shared" {
                            self.consume_val(TokenType::Directive, ".extern")?;
                            let alloc = self.parse_extern_shared()?;
                            module.shared_allocs.push(alloc);
                        } else {
                            self.consume_any();
                            self.skip_rest_of_directive(tok.line);
                        }
                    }
                    _ => {
                        self.consume_any();
                        self.skip_rest_of_directive(tok.line);
                    }
                }
            } else {
                self.consume_any();
            }
        }
        Ok(module)
    }

    fn parse_param_list(&mut self) -> PyResult<Vec<KernelParam>> {
        let mut params = Vec::new();
        if !self.matches(TokenType::LParen) {
            return Ok(params);
        }
        self.consume(TokenType::LParen)?;
        while !self.matches(TokenType::RParen) && !self.matches(TokenType::Eof) {
            if self.matches(TokenType::Directive)
                && matches!(self.current().value.as_str(), ".param" | ".reg")
            {
                self.consume_any();
                if self.matches_val(TokenType::Directive, ".align") {
                    self.consume_any();
                    self.consume(TokenType::Number)?;
                }
                let type_tok = self.consume(TokenType::Directive)?;
                let p_type = parse_type(&type_tok.value);
                // Pointer attributes, as clang and nvcc emit them:
                // `.param .u64 .ptr [.global|.shared|.const|.local] [.align N] name`.
                let mut has_ptr_attr = false;
                while self.matches(TokenType::Directive)
                    && PARAM_PTR_ATTRS.contains(&self.current().value.as_str())
                {
                    let attr = self.consume_any().value;
                    has_ptr_attr = has_ptr_attr || attr == ".ptr";
                    if attr == ".align" {
                        self.consume(TokenType::Number)?;
                    }
                }
                let name = self.consume(TokenType::Identifier)?.value;
                if self.matches(TokenType::LBracket) {
                    self.consume(TokenType::LBracket)?;
                    if !self.matches(TokenType::RBracket) {
                        self.consume_any();
                    }
                    self.consume(TokenType::RBracket)?;
                }
                let is_ptr = has_ptr_attr
                    || p_type.bitwidth_or(32) == 64
                    || py::lower(&name).contains("ptr");
                params.push(KernelParam::new(name, p_type, is_ptr));
            }
            // Python: consume a comma, or any other token that is not the closing paren.
            if self.matches(TokenType::Comma) || !self.matches(TokenType::RParen) {
                self.consume_any();
            }
        }
        self.consume(TokenType::RParen)?;
        Ok(params)
    }

    fn pack_const_initializer(elem: &Type, raw_vals: &[String], count: i128) -> PyResult<Vec<u8>> {
        if let Type::Vector(p, n) = elem {
            // A vector variable is `count` vectors of `n` components.
            return Self::pack_const_initializer(&Type::Prim(*p), raw_vals, count * *n);
        }
        let bw = match elem {
            Type::Prim(p) => p.bitwidth,
            _ => 32,
        };
        let byte_sz = std::cmp::max(1, bw.div_euclid(8));
        let mut out: Vec<u8> = Vec::new();
        for raw in raw_vals {
            let v = py::strip(raw);
            if (v.starts_with("0f") || v.starts_with("0F")) && bw == 32 {
                let bits = (py::int_base16_wrapping(&v[2..])? & 0xFFFF_FFFF) as u32;
                out.extend_from_slice(&bits.to_le_bytes());
            } else if (v.starts_with("0d") || v.starts_with("0D")) && bw == 64 {
                let bits = (py::int_base16_wrapping(&v[2..])? & 0xFFFF_FFFF_FFFF_FFFF) as u64;
                out.extend_from_slice(&bits.to_le_bytes());
            } else if {
                // `elem_type.is_float` raises AttributeError on non-primitive types.
                match elem {
                    Type::Prim(p) => p.is_float(),
                    other => return Err(PyErr::attribute(other.class_name(), "is_float")),
                }
            } {
                let f = py::float_from_str(v)?;
                let name = elem.as_prim().map(|p| p.name).unwrap_or("");
                match bw {
                    32 => out.extend_from_slice(&py::pack_f32(f)?.to_le_bytes()),
                    64 => out.extend_from_slice(&f.to_le_bytes()),
                    16 => {
                        if name == "bf16" {
                            let bits32 = py::pack_f32(f)?.to_bits();
                            out.extend_from_slice(
                                &(((bits32 >> 16) & 0xFFFF) as u16).to_le_bytes(),
                            );
                        } else {
                            out.extend_from_slice(&py::pack_f16(f)?.to_le_bytes());
                        }
                    }
                    _ => out.push(0),
                }
            } else {
                let cleaned = py::rstrip_chars(v, "uUlL");
                let ival = py::int_base0(cleaned)?;
                match bw {
                    8 => out.push((ival & 0xFF) as u8),
                    16 => out.extend_from_slice(&((ival & 0xFFFF) as u16).to_le_bytes()),
                    64 => out
                        .extend_from_slice(&((ival & 0xFFFF_FFFF_FFFF_FFFF) as u64).to_le_bytes()),
                    _ => out.extend_from_slice(&((ival & 0xFFFF_FFFF) as u32).to_le_bytes()),
                }
            }
        }
        let target_len = count * byte_sz;
        if (out.len() as i128) < target_len {
            out.resize(target_len as usize, 0);
        }
        // bytes(out[:target_len]) with Python slice semantics (negative = from the end).
        let len = out.len() as i128;
        let end = if target_len < 0 {
            (len + target_len).max(0)
        } else {
            target_len.min(len)
        };
        out.truncate(end as usize);
        Ok(out)
    }

    fn parse_type_parts(&mut self) -> PyResult<Type> {
        let mut parts = vec![self.consume(TokenType::Directive)?.value];
        while self.matches(TokenType::Directive)
            && TYPE_WORDS
                .contains(&py::lower(py::lstrip_chars(&self.current().value, ".")).as_str())
        {
            parts.push(self.consume(TokenType::Directive)?.value);
        }
        let joined: Vec<&str> = parts.iter().map(|p| py::lstrip_chars(p, ".")).collect();
        Ok(parse_type(&joined.join("_")))
    }

    fn parse_space_alloc(
        &mut self,
        directive: &str,
        space: AddressSpace,
        enforce_const_limit: bool,
    ) -> PyResult<(Alloca, Option<Vec<u8>>)> {
        self.consume_val(TokenType::Directive, directive)?;
        if self.matches_val(TokenType::Directive, ".align") {
            self.consume_any();
            self.consume(TokenType::Number)?;
        }
        let elem = self.parse_type_parts()?;
        let name_tok = self.consume(TokenType::Identifier)?;
        let name = name_tok.value.clone();
        let mut count = 1;
        if self.matches(TokenType::LBracket) {
            self.consume(TokenType::LBracket)?;
            count = py::int_base0(&self.consume(TokenType::Number)?.value)?;
            self.consume(TokenType::RBracket)?;
        }
        if enforce_const_limit {
            // Checked before any bytes are packed: `c[2147483647]` would otherwise allocate 8.5 GB.
            let elem_bytes = std::cmp::max(1, elem.bitwidth_or(32).div_euclid(8)) as u128;
            let (total, over, hex) =
                const_total(self.const_bytes, count.max(0) as u128, elem_bytes);
            if over {
                return Err(PyErr::parser(format!(
                    "File uses too much global constant data ({hex} bytes, {MAX_CONST_BYTES:#x} max) at L{}:{}",
                    name_tok.line, name_tok.column
                )));
            }
            self.const_bytes = total;
        }
        let mut init = None;
        if self.matches(TokenType::LBrace) {
            self.consume(TokenType::LBrace)?;
            let mut vals = Vec::new();
            // Nested braces: arrays of vectors, `{{1.5, 2.5}, {3.5, 4.5}}`.
            let mut depth = 1;
            while depth > 0 && !self.matches(TokenType::Eof) {
                if self.matches(TokenType::LBrace) {
                    self.consume_any();
                    depth += 1;
                } else if self.matches(TokenType::RBrace) {
                    self.consume_any();
                    depth -= 1;
                } else if self.matches(TokenType::Comma) {
                    self.consume_any();
                } else {
                    vals.push(self.consume_any().value);
                }
            }
            init = Some(Self::pack_const_initializer(&elem, &vals, count)?);
        } else if self.matches(TokenType::Number) {
            let tok = self.consume_any();
            if matches!(elem, Type::Vector(..)) {
                // ptxas: "Initial value type mismatch" (a vector needs `{...}`).
                return Err(PyErr::parser(format!(
                    "Initial value type mismatch for vector {directive} '{name}' at L{}:{}",
                    tok.line, tok.column
                )));
            }
            init = Some(Self::pack_const_initializer(&elem, &[tok.value], count)?);
        }
        if self.matches(TokenType::Semicolon) {
            self.consume_any();
        }
        Ok((
            Alloca {
                name,
                element_type: elem,
                count,
                space,
                is_dynamic: false,
            },
            init,
        ))
    }

    fn parse_const_alloc(&mut self) -> PyResult<(Alloca, Option<Vec<u8>>)> {
        self.parse_space_alloc(".const", AddressSpace::Constant, true)
    }

    fn parse_global_alloc(&mut self) -> PyResult<(Alloca, Option<Vec<u8>>)> {
        self.parse_space_alloc(".global", AddressSpace::Global, false)
    }

    fn parse_extern_shared(&mut self) -> PyResult<Alloca> {
        self.consume_val(TokenType::Directive, ".shared")?;
        if self.matches_val(TokenType::Directive, ".align") {
            self.consume_any();
            py::int_base0(&self.consume(TokenType::Number)?.value)?;
        }
        let elem = parse_type(&self.consume(TokenType::Directive)?.value);
        let name = self.consume(TokenType::Identifier)?.value;
        let mut count = 0;
        let mut is_dynamic = true;
        if self.matches(TokenType::LBracket) {
            self.consume(TokenType::LBracket)?;
            if !self.matches(TokenType::RBracket) {
                count = py::int_base0(&self.consume(TokenType::Number)?.value)?;
                is_dynamic = count == 0;
            }
            self.consume(TokenType::RBracket)?;
        }
        if self.matches(TokenType::Semicolon) {
            self.consume_any();
        }
        Ok(Alloca {
            name,
            element_type: elem,
            count,
            space: AddressSpace::Shared,
            is_dynamic,
        })
    }

    fn parse_function(&mut self) -> PyResult<Option<DeviceFunction>> {
        if self.matches_val(TokenType::Directive, ".visible") {
            self.consume_any();
        }
        self.consume_val(TokenType::Directive, ".func")?;
        let mut ret_params = Vec::new();
        if self.matches(TokenType::LParen) {
            ret_params = self.parse_param_list()?;
        }
        let name = self.consume(TokenType::Identifier)?.value;
        let params = self.parse_param_list()?;
        if self.matches(TokenType::Semicolon) {
            self.consume_any();
            return Ok(None);
        }
        let mut f = DeviceFunction {
            name,
            ret_params,
            params,
            blocks: Vec::new(),
            shared_allocs: Vec::new(),
            local_allocs: Vec::new(),
            registers: IndexMap::new(),
        };
        let all: Vec<KernelParam> = f
            .ret_params
            .iter()
            .chain(f.params.iter())
            .cloned()
            .collect();
        for p in all {
            if p.name.starts_with('%') || p.name.starts_with('$') {
                f.registers.insert(p.name.clone(), p.data_type.clone());
            }
        }
        self.parse_body(&mut f)?;
        Ok(Some(f))
    }

    fn parse_body<B: Body>(&mut self, target: &mut B) -> PyResult<()> {
        self.consume(TokenType::LBrace)?;
        let mut current = target.get_or_create_block("entry");
        // nested `{ ... }` scopes, e.g. clang's `{ // callseq 0` around a call
        let mut depth = 0usize;
        while !(self.matches(TokenType::RBrace) && depth == 0) && !self.matches(TokenType::Eof) {
            let tok = self.current().clone();
            if tok.ty == TokenType::LBrace {
                self.consume_any();
                depth += 1;
                continue;
            }
            if tok.ty == TokenType::RBrace {
                self.consume_any();
                depth -= 1;
                continue;
            }
            if (tok.ty == TokenType::Identifier || tok.ty == TokenType::Number)
                && self.peek().ty == TokenType::Colon
            {
                self.consume_any();
                self.consume(TokenType::Colon)?;
                current = target.get_or_create_block(&tok.value);
                continue;
            }
            if tok.ty == TokenType::Directive && tok.value == ".reg" {
                self.consume_val(TokenType::Directive, ".reg")?;
                let reg_type = self.parse_type_parts()?;
                while !self.matches(TokenType::Semicolon) && !self.matches(TokenType::Eof) {
                    let reg_val = self.consume_any().value;
                    if let Some((base, count)) = match_reg_range(&reg_val) {
                        let count = py::int_digits(count)?;
                        let regs = target.registers_mut();
                        for i in 0..count {
                            regs.insert(format!("{base}{i}"), reg_type.clone());
                        }
                    } else if reg_val.starts_with('%') || reg_val.starts_with('$') {
                        target.registers_mut().insert(reg_val, reg_type.clone());
                    }
                    if self.matches(TokenType::Comma) {
                        self.consume_any();
                    }
                }
                self.consume(TokenType::Semicolon)?;
                continue;
            }
            // `.param .b32 param0;` inside a body declares a call-sequence register.
            if tok.ty == TokenType::Directive && tok.value == ".param" {
                self.consume_val(TokenType::Directive, ".param")?;
                if self.matches_val(TokenType::Directive, ".align") {
                    self.consume_any();
                    self.consume(TokenType::Number)?;
                }
                let p_type = parse_type(
                    self.consume(TokenType::Directive)?
                        .value
                        .trim_start_matches('.'),
                );
                let p_name = self.consume(TokenType::Identifier)?.value;
                if self.matches(TokenType::LBracket) {
                    // a byte array (struct argument): one register
                    self.consume(TokenType::LBracket)?;
                    if !self.matches(TokenType::RBracket) {
                        self.consume_any();
                    }
                    self.consume(TokenType::RBracket)?;
                }
                target.registers_mut().entry(p_name).or_insert(p_type);
                if self.matches(TokenType::Semicolon) {
                    self.consume_any();
                }
                continue;
            }
            if tok.ty == TokenType::Directive
                && tok.value == ".extern"
                && self.peek().ty == TokenType::Directive
                && self.peek().value == ".shared"
            {
                self.consume_val(TokenType::Directive, ".extern")?;
                let alloc = self.parse_extern_shared()?;
                target.shared_allocs_mut().push(alloc);
                continue;
            }
            if tok.ty == TokenType::Directive && (tok.value == ".shared" || tok.value == ".local") {
                self.consume_val(TokenType::Directive, &tok.value)?;
                if self.matches_val(TokenType::Directive, ".align") {
                    self.consume_any();
                    py::int_base0(&self.consume(TokenType::Number)?.value)?;
                }
                let elem = parse_type(&self.consume(TokenType::Directive)?.value);
                let name = self.consume(TokenType::Identifier)?.value;
                let mut count = 1;
                let mut is_dynamic = false;
                if self.matches(TokenType::LBracket) {
                    self.consume(TokenType::LBracket)?;
                    if self.matches(TokenType::RBracket) {
                        count = 0;
                        is_dynamic = true;
                    } else {
                        count = py::int_base0(&self.consume(TokenType::Number)?.value)?;
                        is_dynamic = count == 0;
                    }
                    self.consume(TokenType::RBracket)?;
                }
                self.consume(TokenType::Semicolon)?;
                if tok.value == ".shared" {
                    target.shared_allocs_mut().push(Alloca {
                        name,
                        element_type: elem,
                        count,
                        space: AddressSpace::Shared,
                        is_dynamic,
                    });
                } else {
                    target.local_allocs_mut().push(Alloca {
                        name,
                        element_type: elem,
                        count,
                        space: AddressSpace::Local,
                        is_dynamic: false,
                    });
                }
                continue;
            }
            if tok.ty == TokenType::Directive && tok.value == ".const" {
                let (alloc, data) = self.parse_const_alloc()?;
                if let Some((allocs, cdata)) = target.const_target() {
                    let name = alloc.name.clone();
                    allocs.push(alloc);
                    if let Some(d) = data {
                        cdata.insert(name, d);
                    }
                }
                continue;
            }
            if let Some(inst) = self.parse_instruction()? {
                target.blocks_mut()[current].instructions.push(inst);
            }
        }
        self.consume(TokenType::RBrace)?;
        Ok(())
    }

    fn parse_kernel(&mut self) -> PyResult<Kernel> {
        if self.matches_val(TokenType::Directive, ".visible") {
            self.consume_any();
        }
        self.consume_val(TokenType::Directive, ".entry")?;
        let name = self.consume(TokenType::Identifier)?.value;
        let mut kernel = Kernel::new(name);
        kernel.params = self.parse_param_list()?;
        self.parse_body(&mut kernel)?;

        // Infer pointee types for pointer parameters based on load/store usage.
        let mut ptr_reg_to_param: IndexMap<String, usize> = IndexMap::new();
        for b in 0..kernel.blocks.len() {
            for i in 0..kernel.blocks[b].instructions.len() {
                let inst = &kernel.blocks[b].instructions[i];
                match &inst.kind {
                    InstKind::Load {
                        space: AddressSpace::Param,
                        ptr,
                        dest,
                        ..
                    } => {
                        for (pi, p) in kernel.params.iter().enumerate() {
                            if p.name == *ptr || ptr.contains(p.name.as_str()) {
                                ptr_reg_to_param.insert(dest.clone(), pi);
                            }
                        }
                    }
                    InstKind::Convert { src, dest, .. } if ptr_reg_to_param.contains_key(src) => {
                        let v = ptr_reg_to_param[src];
                        ptr_reg_to_param.insert(dest.clone(), v);
                    }
                    InstKind::Convert { .. } => {}
                    InstKind::BinaryOp {
                        op,
                        src1,
                        src2,
                        dest,
                        ..
                    } if op == "add" || op == "sub" => {
                        if let Some(&v) = ptr_reg_to_param.get(src1) {
                            ptr_reg_to_param.insert(dest.clone(), v);
                        } else if let Some(&v) = ptr_reg_to_param.get(src2) {
                            ptr_reg_to_param.insert(dest.clone(), v);
                        }
                    }
                    InstKind::BinaryOp { .. } => {}
                    InstKind::Load {
                        space: AddressSpace::Global,
                        ptr,
                        data_type,
                        ..
                    }
                    | InstKind::Store {
                        space: AddressSpace::Global,
                        ptr,
                        data_type,
                        ..
                    }
                    | InstKind::Atomic {
                        space: AddressSpace::Global,
                        ptr,
                        data_type,
                        ..
                    } => {
                        let base = py::strip(ptr.split('+').next().unwrap_or(""));
                        if let Some(&pi) = ptr_reg_to_param.get(base) {
                            let p = &mut kernel.params[pi];
                            if p.is_pointer && p.pointee_type.is_none() {
                                p.pointee_type = Some(data_type.clone());
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for p in kernel.params.iter_mut() {
            if p.is_pointer && p.pointee_type.is_none() {
                p.pointee_type = Some(if p.data_type.bitwidth_or(32) == 64 {
                    Type::Prim(F32)
                } else {
                    p.data_type.clone()
                });
            }
        }
        Ok(kernel)
    }

    fn parse_instruction(&mut self) -> PyResult<Option<Inst>> {
        let mut predicate: Option<String> = None;
        let mut pred_negated = false;
        if self.matches(TokenType::Predicate) {
            let v = self.consume(TokenType::Predicate)?.value;
            if let Some(rest) = v.strip_prefix("@!") {
                pred_negated = true;
                predicate = Some(rest.to_string());
            } else {
                predicate = Some(v[1..].to_string());
            }
        }
        let tok = self.current().clone();
        if tok.ty != TokenType::Identifier && tok.ty != TokenType::Directive {
            self.consume_any();
            return Ok(None);
        }
        let mnemonic = tok.value.clone();
        self.consume_any();

        let mut ops: Vec<String> = Vec::new();
        while !self.matches(TokenType::Semicolon) && !self.matches(TokenType::Eof) {
            if self.matches(TokenType::Comma) {
                self.consume_any();
                continue;
            }
            if self.matches(TokenType::LBracket) {
                self.consume_any();
                let mut mem = self.consume_any().value;
                if self.matches(TokenType::Plus) {
                    self.consume_any();
                    let off = self.consume_any().value;
                    mem = format!("{mem} + {off}");
                } else if self.matches(TokenType::Minus) {
                    self.consume_any();
                    let off = self.consume_any().value;
                    mem = format!("{mem} - {off}");
                } else if self.matches(TokenType::Number)
                    && self.current().value.starts_with(['+', '-'])
                {
                    // `[%rd1+8]`: without spaces the lexer reads `+8` as one signed number.
                    let signed = self.consume_any().value;
                    mem = format!("{mem} {} {}", &signed[..1], &signed[1..]);
                }
                self.consume(TokenType::RBracket)?;
                ops.push(format!("[{mem}]"));
            } else if self.matches(TokenType::LBrace) {
                self.consume_any();
                let mut items = Vec::new();
                while !self.matches(TokenType::RBrace) && !self.matches(TokenType::Eof) {
                    if self.matches(TokenType::Comma) {
                        self.consume_any();
                        continue;
                    }
                    items.push(self.consume_any().value);
                }
                if self.matches(TokenType::RBrace) {
                    self.consume_any();
                }
                ops.push(format!("{{{}}}", items.join(", ")));
            } else if self.matches(TokenType::LParen) {
                self.consume_any();
                let mut items = Vec::new();
                while !self.matches(TokenType::RParen) && !self.matches(TokenType::Eof) {
                    if self.matches(TokenType::Comma) {
                        self.consume_any();
                        continue;
                    }
                    items.push(self.consume_any().value);
                }
                if self.matches(TokenType::RParen) {
                    self.consume_any();
                }
                ops.push(format!("({})", items.join(", ")));
            } else {
                ops.push(self.consume_any().value);
            }
        }
        if self.matches(TokenType::Semicolon) {
            self.consume_any();
        }

        let parts: Vec<&str> = mnemonic.split('.').collect();
        let has = |p: &str| parts.contains(&p);
        let opcode = parts[0];
        let last = *parts.last().expect("split yields at least one part");
        let dtype = if has("v2") || has("v4") {
            let n = if has("v2") { 2 } else { 4 };
            match parse_type(last) {
                Type::Prim(p) => Type::Vector(p, n),
                other => other,
            }
        } else if parts.len() > 1 {
            parse_type(last)
        } else {
            Type::Prim(B32)
        };
        let mk = |kind: InstKind| Some(Inst::with_pred(predicate.clone(), pred_negated, kind));
        let n = ops.len();

        match opcode {
            "ld" => {
                let space = if has("shared") {
                    AddressSpace::Shared
                } else if has("param") {
                    AddressSpace::Param
                } else if has("local") {
                    AddressSpace::Local
                } else if has("const") {
                    AddressSpace::Constant
                } else {
                    AddressSpace::Global
                };
                let dest = opt(&ops, 0, "");
                let (ptr, offset) = extract_ptr_offset(&opt(&ops, 1, ""));
                return Ok(mk(InstKind::Load {
                    dest,
                    ptr,
                    data_type: dtype,
                    space,
                    offset,
                }));
            }
            "st" => {
                let space = if has("shared") {
                    AddressSpace::Shared
                } else if has("local") {
                    AddressSpace::Local
                } else if has("param") {
                    AddressSpace::Param
                } else {
                    AddressSpace::Global
                };
                let (ptr, offset) = extract_ptr_offset(&opt(&ops, 0, ""));
                let src = opt(&ops, 1, "");
                return Ok(mk(InstKind::Store {
                    ptr,
                    src,
                    data_type: dtype,
                    space,
                    offset,
                }));
            }
            "add" | "sub" | "mul" | "div" | "rem" | "and" | "or" | "xor" | "shl" | "shr"
            | "min" | "max" => {
                if n >= 3 {
                    return Ok(mk(InstKind::BinaryOp {
                        dest: ops[0].clone(),
                        op: opcode.to_string(),
                        src1: ops[1].clone(),
                        src2: ops[2].clone(),
                        data_type: dtype,
                        is_wide: opcode == "mul" && has("wide"),
                    }));
                } else if n == 2 {
                    return Ok(mk(InstKind::UnaryOp {
                        dest: ops[0].clone(),
                        op: opcode.to_string(),
                        src: ops[1].clone(),
                        data_type: dtype,
                    }));
                }
            }
            "neg" | "not" | "abs" | "sqrt" | "rsqrt" | "rcp" | "sin" | "cos" | "ex2" | "lg2"
            | "popc" | "clz" | "brev" => {
                return Ok(mk(InstKind::UnaryOp {
                    dest: opt(&ops, 0, ""),
                    op: opcode.to_string(),
                    src: opt(&ops, 1, ""),
                    data_type: dtype,
                }));
            }
            "dp4a" => {
                let a_part = if parts.len() > 1 {
                    py::lower(parts[1])
                } else {
                    "s32".to_string()
                };
                let b_part = if parts.len() > 2 {
                    py::lower(parts[2])
                } else {
                    a_part.clone()
                };
                let a_t: Prim = if a_part.contains('s') { S8 } else { U8 };
                let b_t: Prim = if b_part.contains('s') { S8 } else { U8 };
                return Ok(mk(InstKind::Dp4a {
                    dest: opt(&ops, 0, ""),
                    src_a: opt(&ops, 1, ""),
                    src_b: opt(&ops, 2, ""),
                    src_c: opt(&ops, 3, "0"),
                    a_type: Type::Prim(a_t),
                    b_type: Type::Prim(b_t),
                }));
            }
            "prmt" => {
                let mode = parts[1..]
                    .iter()
                    .find(|p| matches!(**p, "f4e" | "b4e" | "rc8" | "ecl" | "ecr" | "rc16"))
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "default".to_string());
                return Ok(mk(InstKind::Prmt {
                    dest: opt(&ops, 0, ""),
                    src_a: opt(&ops, 1, ""),
                    src_b: opt(&ops, 2, ""),
                    selector: opt(&ops, 3, "0"),
                    mode,
                }));
            }
            "bfe" => {
                return Ok(mk(InstKind::Bfe {
                    dest: opt(&ops, 0, ""),
                    src: opt(&ops, 1, ""),
                    bit_pos: opt(&ops, 2, "0"),
                    bit_len: opt(&ops, 3, "0"),
                    data_type: dtype,
                }));
            }
            "bfi" => {
                return Ok(mk(InstKind::Bfi {
                    dest: opt(&ops, 0, ""),
                    src_insert: opt(&ops, 1, ""),
                    src_base: opt(&ops, 2, ""),
                    bit_pos: opt(&ops, 3, "0"),
                    bit_len: opt(&ops, 4, "0"),
                    data_type: dtype,
                }));
            }
            "selp" => {
                return Ok(mk(InstKind::Select {
                    dest: opt(&ops, 0, ""),
                    src1: opt(&ops, 1, ""),
                    src2: opt(&ops, 2, ""),
                    cond: opt(&ops, 3, ""),
                    data_type: dtype,
                }));
            }
            "atom" => {
                let space = if has("shared") {
                    AddressSpace::Shared
                } else {
                    AddressSpace::Global
                };
                // skip the state space and the memory-order / scope qualifiers (`atom.relaxed.sys.global.add`)
                let op = parts[1..]
                    .iter()
                    .find(|p| {
                        !matches!(
                            **p,
                            "global"
                                | "shared"
                                | "relaxed"
                                | "acquire"
                                | "release"
                                | "acq_rel"
                                | "cta"
                                | "cluster"
                                | "gpu"
                                | "sys"
                        )
                    })
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "add".to_string());
                let (ptr, _off) = extract_ptr_offset(&opt(&ops, 1, ""));
                return Ok(mk(InstKind::Atomic {
                    dest: opt(&ops, 0, ""),
                    op,
                    ptr,
                    src: opt(&ops, 2, ""),
                    src_compare: opt(&ops, 3, ""),
                    data_type: dtype,
                    space,
                }));
            }
            "fma" | "mad" => {
                // ptxas: "Vector qualifier is not allowed for instruction 'fma'".
                if has("v2") || has("v4") {
                    return Err(PyErr::parser(format!(
                        "Vector qualifier is not allowed for instruction '{opcode}' at L{}:{}",
                        tok.line, tok.column
                    )));
                }
                let packed_ok =
                    matches!(&dtype, Type::Vector(p, 2) if p.name == "bf16" || p.name == "f16");
                if matches!(dtype, Type::Vector(..)) && !packed_ok {
                    return Err(PyErr::parser(format!(
                        "Packed type '{last}' is not supported for instruction '{opcode}' at L{}:{}",
                        tok.line, tok.column
                    )));
                }
                let is_vec = has("bf16x2") || has("f16x2") || packed_ok;
                if is_vec && n >= 4 {
                    return Ok(mk(InstKind::VectorFma {
                        dest: ops[0].clone(),
                        src_a: ops[1].clone(),
                        src_b: ops[2].clone(),
                        src_c: ops[3].clone(),
                        data_type: dtype,
                    }));
                }
                if n >= 4 {
                    return Ok(mk(InstKind::Fma {
                        dest: ops[0].clone(),
                        src_a: ops[1].clone(),
                        src_b: ops[2].clone(),
                        src_c: ops[3].clone(),
                        data_type: dtype,
                    }));
                }
            }
            "lop3" => {
                let lut = py::int_base0(&opt(&ops, 4, "0")).unwrap_or(0);
                return Ok(mk(InstKind::Lop3 {
                    dest: opt(&ops, 0, ""),
                    src1: opt(&ops, 1, ""),
                    src2: opt(&ops, 2, ""),
                    src3: opt(&ops, 3, ""),
                    lut,
                    data_type: dtype,
                }));
            }
            "setp" => {
                let cond = if parts.len() > 1 {
                    parts[1].to_string()
                } else {
                    "eq".to_string()
                };
                if n >= 3 {
                    return Ok(mk(InstKind::Compare {
                        dest: ops[0].clone(),
                        cond,
                        src1: ops[1].clone(),
                        src2: ops[2].clone(),
                        data_type: dtype,
                    }));
                }
            }
            "bra" => {
                return Ok(mk(InstKind::Branch {
                    target: opt(&ops, 0, ""),
                    condition: predicate.clone(),
                }));
            }
            "bar" => {
                return Ok(mk(InstKind::Barrier {
                    kind: "workgroup".to_string(),
                }))
            }
            "shfl" => {
                let mode = if has("bfly") {
                    "bfly"
                } else if has("down") {
                    "down"
                } else if has("up") {
                    "up"
                } else {
                    "idx"
                };
                return Ok(mk(InstKind::Shuffle {
                    dest: opt(&ops, 0, ""),
                    src: opt(&ops, 1, ""),
                    delta_or_lane: opt(&ops, 2, "1"),
                    width: 32,
                    mode: mode.to_string(),
                }));
            }
            "vote" => {
                let mode = if has("all") {
                    "all"
                } else if has("any") {
                    "any"
                } else if has("uni") {
                    "uni"
                } else {
                    "ballot"
                };
                return Ok(mk(InstKind::Ballot {
                    dest: opt(&ops, 0, ""),
                    pred: opt(&ops, 1, ""),
                    width: 32,
                    mode: mode.to_string(),
                }));
            }
            "redux" => {
                let op = parts[1..]
                    .iter()
                    .find(|p| matches!(**p, "add" | "min" | "max" | "and" | "or" | "xor"))
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "add".to_string());
                return Ok(mk(InstKind::Reduce {
                    dest: opt(&ops, 0, ""),
                    src: opt(&ops, 1, ""),
                    op,
                    data_type: dtype,
                    width: 32,
                }));
            }
            "cp" if has("async") => {
                let wait = |kind: &str, count: i128| InstKind::AsyncWait {
                    kind: kind.to_string(),
                    target: String::new(),
                    count,
                    dest: String::new(),
                    pred: String::new(),
                    target_offset: 0,
                };
                if has("commit_group") {
                    return Ok(mk(wait("commit_group", 0)));
                } else if has("wait_group") {
                    let cnt = if ops.is_empty() {
                        0
                    } else {
                        py::int_base0(&ops[0])?
                    };
                    return Ok(mk(wait("wait_group", cnt)));
                } else if has("wait_all") {
                    return Ok(mk(wait("wait_all", 0)));
                }
                let (dst, dst_off) = extract_ptr_offset(&opt(&ops, 0, ""));
                let (src, src_off) = extract_ptr_offset(&opt(&ops, 1, ""));
                let size = if n > 2 { py::int_base0(&ops[2])? } else { 16 };
                return Ok(mk(InstKind::AsyncCopy {
                    dst_shared: dst,
                    src_global: src,
                    bytes_count: size,
                    dst_offset: dst_off,
                    src_offset: src_off,
                }));
            }
            "mbarrier" => {
                if has("init") {
                    let (ptr, off) = extract_ptr_offset(&opt(&ops, 0, ""));
                    let cnt = if n > 1 && is_int_literal(&ops[1]) {
                        py::int_base0(&ops[1])?
                    } else {
                        1
                    };
                    return Ok(mk(InstKind::AsyncWait {
                        kind: "mbarrier_init".to_string(),
                        target: ptr,
                        count: cnt,
                        dest: String::new(),
                        pred: String::new(),
                        target_offset: off,
                    }));
                } else if has("arrive") {
                    let dest = if n > 1 { ops[0].clone() } else { String::new() };
                    let raw = if n > 1 {
                        ops[1].clone()
                    } else {
                        opt(&ops, 0, "")
                    };
                    let (ptr, off) = extract_ptr_offset(&raw);
                    return Ok(mk(InstKind::AsyncWait {
                        kind: "mbarrier_arrive".to_string(),
                        target: ptr,
                        count: 0,
                        dest,
                        pred: String::new(),
                        target_offset: off,
                    }));
                } else if has("test_wait") || has("try_wait") {
                    let (ptr, off) = extract_ptr_offset(&opt(&ops, 1, ""));
                    return Ok(mk(InstKind::AsyncWait {
                        kind: "mbarrier_test_wait".to_string(),
                        target: ptr,
                        count: 0,
                        dest: opt(&ops, 0, ""),
                        pred: opt(&ops, 2, ""),
                        target_offset: off,
                    }));
                }
            }
            "call" => {
                let is_uni = has("uni");
                let mut ret_regs = Vec::new();
                let mut args = Vec::new();
                let mut callee = String::new();
                if !ops.is_empty() {
                    let rest: &[String];
                    if ops[0].starts_with('(') && ops[0].ends_with(')') && ops[0].len() >= 2 {
                        ret_regs = split_csv(&ops[0][1..ops[0].len() - 1]);
                        callee = opt(&ops, 1, "");
                        rest = if n > 2 { &ops[2..] } else { &[] };
                    } else {
                        callee = ops[0].clone();
                        rest = &ops[1..];
                    }
                    for item in rest {
                        let cleaned =
                            if item.starts_with('(') && item.ends_with(')') && item.len() >= 2 {
                                &item[1..item.len() - 1]
                            } else {
                                item.as_str()
                            };
                        args.extend(split_csv(cleaned));
                    }
                }
                return Ok(mk(InstKind::Call {
                    callee,
                    ret_regs,
                    args,
                    is_uniform: is_uni,
                    call_chain: None,
                }));
            }
            "wmma" | "mma" => {
                if opcode == "mma" {
                    let c_default = opt(&ops, 0, "");
                    return Ok(mk(InstKind::CoopMma {
                        dest_frag: opt(&ops, 0, ""),
                        frag_a: opt(&ops, 1, ""),
                        frag_b: opt(&ops, 2, ""),
                        frag_c: if n > 3 { ops[3].clone() } else { c_default },
                    }));
                }
                let sub = if parts.len() > 1 { parts[1] } else { "" };
                let (tm, tn, tk) = match_shape(&py::lower(&mnemonic))?.unwrap_or((16, 16, 16));
                let elem = if has("f32") {
                    F32
                } else if has("bf16") {
                    BF16
                } else {
                    F16
                };
                match sub {
                    "load" => {
                        let layout = if has("col") { "col_major" } else { "row_major" };
                        let window: &[&str] = if parts.len() > 2 {
                            &parts[2..parts.len().min(4)]
                        } else {
                            &[]
                        };
                        let role = if window.contains(&"b") || mnemonic.contains(".b.") {
                            "matrix_b"
                        } else if window.contains(&"c") || mnemonic.contains(".c.") {
                            "accumulator"
                        } else {
                            "matrix_a"
                        };
                        let (ptr, _) = extract_ptr_offset(&opt(&ops, 1, ""));
                        let (rows, cols) = match role {
                            "matrix_b" => (tk, tn),
                            "accumulator" => (tm, tn),
                            _ => (tm, tk),
                        };
                        return Ok(mk(InstKind::CoopLoad {
                            dest_frag: opt(&ops, 0, ""),
                            ptr,
                            stride: opt(&ops, 2, &tk.to_string()),
                            layout: layout.to_string(),
                            role: role.to_string(),
                            element_type: Type::Prim(elem),
                            rows,
                            cols,
                        }));
                    }
                    "store" => {
                        let layout = if has("col") { "col_major" } else { "row_major" };
                        let (ptr, _) = extract_ptr_offset(&opt(&ops, 0, ""));
                        return Ok(mk(InstKind::CoopStore {
                            ptr,
                            src_frag: opt(&ops, 1, ""),
                            stride: opt(&ops, 2, &tn.to_string()),
                            layout: layout.to_string(),
                            element_type: Type::Prim(elem),
                            rows: tm,
                            cols: tn,
                        }));
                    }
                    "mma" => {
                        if ops.is_empty() {
                            // ptxas: "Arguments mismatch for instruction 'wmma.mma'".
                            return Err(PyErr::parser(format!(
                                "Arguments mismatch for instruction 'wmma.mma': no operands at L{}:{}",
                                tok.line, tok.column
                            )));
                        }
                        let frag_c = if n > 3 {
                            ops[3].clone()
                        } else {
                            ops[0].clone()
                        };
                        return Ok(mk(InstKind::CoopMma {
                            dest_frag: opt(&ops, 0, ""),
                            frag_a: opt(&ops, 1, ""),
                            frag_b: opt(&ops, 2, ""),
                            frag_c,
                        }));
                    }
                    _ => {}
                }
            }
            "mov" | "cvt" | "cvta" => {
                let (to_type, from_type) = if opcode == "cvt" && parts.len() >= 3 {
                    (parse_type(parts[parts.len() - 2]), parse_type(last))
                } else {
                    (dtype.clone(), dtype.clone())
                };
                return Ok(mk(InstKind::Convert {
                    dest: opt(&ops, 0, ""),
                    src: opt(&ops, 1, ""),
                    from_type,
                    to_type,
                }));
            }
            "ret" | "exit" => return Ok(mk(InstKind::Return)),
            _ => {}
        }
        // Default fallback: treat as convert/assign.
        Ok(mk(InstKind::Convert {
            dest: opt(&ops, 0, ""),
            src: opt(&ops, 1, ""),
            from_type: dtype.clone(),
            to_type: dtype,
        }))
    }
}

/// `[r.strip() for r in s.split(",") if r.strip()]`
fn split_csv(s: &str) -> Vec<String> {
    s.split(',')
        .map(py::strip)
        .filter(|x| !x.is_empty())
        .map(str::to_string)
        .collect()
}

/// `re.match(r"([%$][a-zA-Z0-9_$]+)<([0-9]+)>", reg_val)` -> (base, count digits).
fn match_reg_range(v: &str) -> Option<(&str, &str)> {
    let b = v.as_bytes();
    if b.is_empty() || !(b[0] == b'%' || b[0] == b'$') {
        return None;
    }
    let mut i = 1;
    while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'$') {
        i += 1;
    }
    if i == 1 || i >= b.len() || b[i] != b'<' {
        return None;
    }
    let ds = i + 1;
    let mut j = ds;
    while j < b.len() && b[j].is_ascii_digit() {
        j += 1;
    }
    if j == ds || j >= b.len() || b[j] != b'>' {
        return None;
    }
    Some((&v[..i], &v[ds..j]))
}

/// `re.match(r"^-?(0x[0-9a-fA-F]+|[0-9]+)$", s)`.
fn is_int_literal(s: &str) -> bool {
    let s = s.strip_suffix('\n').unwrap_or(s);
    let body = s.strip_prefix('-').unwrap_or(s);
    if let Some(h) = body.strip_prefix("0x") {
        !h.is_empty() && h.chars().all(|c| c.is_ascii_hexdigit())
    } else {
        !body.is_empty() && body.chars().all(|c| c.is_ascii_digit())
    }
}

/// `re.search(r"m(\d+)n(\d+)k(\d+)", s)`.
fn match_shape(s: &str) -> PyResult<Option<(i128, i128, i128)>> {
    let c: Vec<char> = s.chars().collect();
    let digits = |i: usize| {
        let mut j = i;
        while j < c.len() && c[j].is_ascii_digit() {
            j += 1;
        }
        j
    };
    for start in 0..c.len() {
        if c[start] != 'm' {
            continue;
        }
        let a = digits(start + 1);
        if a == start + 1 || a >= c.len() || c[a] != 'n' {
            continue;
        }
        let b = digits(a + 1);
        if b == a + 1 || b >= c.len() || c[b] != 'k' {
            continue;
        }
        let k = digits(b + 1);
        if k == b + 1 {
            continue;
        }
        let g = |x: usize, y: usize| py::int_digits(&c[x..y].iter().collect::<String>());
        return Ok(Some((g(start + 1, a)?, g(a + 1, b)?, g(b + 1, k)?)));
    }
    Ok(None)
}

/// `_extract_ptr_offset("[%rd1 + 16]")` -> ("%rd1", 16).
pub fn extract_ptr_offset(mem: &str) -> (String, i128) {
    let cleaned = py::strip_chars(mem, "[] \t");
    if cleaned.contains('+') {
        let parts: Vec<&str> = cleaned.split('+').collect();
        let base = py::strip(parts[0]);
        match py::int_base0(py::strip(parts[1])) {
            Ok(off) => (base.to_string(), off),
            Err(_) => (cleaned.to_string(), 0),
        }
    } else if cleaned.contains('-') {
        let parts: Vec<&str> = cleaned.split('-').collect();
        let base = py::strip(parts[0]);
        match py::int_base0(py::strip(parts[1])) {
            Ok(off) => (base.to_string(), -off),
            Err(_) => (cleaned.to_string(), 0),
        }
    } else {
        (cleaned.to_string(), 0)
    }
}
