"""PTX Parser: Ingests PTX tokens and builds the Neutral GPU Intermediate Representation."""

from __future__ import annotations
import re
import struct
from typing import List, Optional, Dict, Any
from cuda_translator.frontend.ptx_lexer import Token, TokenType, PTXLexer
from cuda_translator.ir.types import (
    BaseType, AddressSpace, parse_type, B32, U8, S8, U32, S32, U64, F32, F16, BF16, E4M3, E5M2, PRED, PointerType,
    VectorType, PrimitiveType, BF16X2, F16X2
)
from cuda_translator.ir.instructions import (
    Instruction, AllocaInst, LoadInst, StoreInst, BinaryOpInst, UnaryOpInst,
    FusedMultiplyAddInst, VectorFmaInst, Lop3Inst, CompareInst, ConvertInst, SelectInst, AtomicOpInst,
    BranchInst, BarrierInst,
    SubgroupShuffleInst, SubgroupBallotInst, SubgroupReduceInst,
    Dp4aInst, PrmtInst, BfeInst, BfiInst,
    AsyncCopyInst, AsyncWaitInst, CallInst,
    CooperativeMatrixLoadInst,
    CooperativeMatrixStoreInst, CooperativeMatrixMulAddInst, ReturnInst
)
from cuda_translator.ir.module import KernelParam, BasicBlock, DeviceFunction, Kernel, Module

# Kernel-parameter attributes after the type: `.ptr`, its state space and `.align N`.
_PARAM_PTR_ATTRS = {".ptr", ".global", ".shared", ".const", ".local", ".align"}

# ptxas allows 64 KB of .const data per file ("File uses too much global constant data").
MAX_CONST_BYTES = 0x10000
_INT_LITERAL = re.compile(r"[+-]?(?:0[xX][0-9a-fA-F]+|[0-9]+)[uUlL]*")


def _int_literal_out_of_range(value: str) -> bool:
    """True for an integer literal outside the signed 128-bit range.

    ptxas rejects such literals ("Constant overflow"); rejecting them here too
    keeps every literal the translator accepts representable in 128 bits.
    """
    if not _INT_LITERAL.fullmatch(value):
        return False
    s = value.rstrip("uUlL")
    negative = s.startswith("-")
    body = s.lstrip("+-")
    magnitude = int(body[2:], 16) if body[:2] in ("0x", "0X") else int(body, 10)
    return magnitude > 2**127 if negative else magnitude >= 2**127


class PTXParserError(Exception):
    """Exception raised for syntax or semantic errors in PTX parsing."""
    pass


class PTXParser:
    """Parses PTX assembly into a Neutral GPU IR Module."""

    def __init__(self, tokens: List[Token]) -> None:
        self.tokens = tokens
        self.pos = 0
        self._const_bytes = 0  # .const data declared so far in this file

    def current(self) -> Token:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return self.tokens[-1]

    def peek(self, offset: int = 1) -> Token:
        idx = self.pos + offset
        if idx < len(self.tokens):
            return self.tokens[idx]
        return self.tokens[-1]

    def match(self, expected_type: TokenType, expected_val: Optional[str] = None) -> bool:
        tok = self.current()
        if tok.type != expected_type:
            return False
        if expected_val is not None and tok.value != expected_val:
            return False
        return True

    def consume(self, expected_type: Optional[TokenType] = None, expected_val: Optional[str] = None) -> Token:
        tok = self.current()
        if expected_type is not None and tok.type != expected_type:
            raise PTXParserError(f"Expected token type {expected_type.name}, got {tok.type.name} ('{tok.value}') at L{tok.line}:{tok.column}")
        if expected_val is not None and tok.value != expected_val:
            raise PTXParserError(f"Expected value '{expected_val}', got '{tok.value}' at L{tok.line}:{tok.column}")
        self.pos += 1
        return tok

    def parse_module(self, module_name: str = "cuda_module") -> Module:
        """Parse full PTX translation unit."""
        for tok in self.tokens:
            if tok.type == TokenType.NUMBER and _int_literal_out_of_range(tok.value):
                raise PTXParserError(f"Constant overflow: {tok.value} at L{tok.line}:{tok.column}")
        module = Module(name=module_name)

        while not self.match(TokenType.EOF):
            tok = self.current()

            # Global directives: .version, .target, .address_size, etc.
            if tok.type == TokenType.DIRECTIVE:
                if tok.value in {".version", ".target", ".address_size"}:
                    self.consume()
                    while not self.match(TokenType.SEMICOLON) and not self.match(TokenType.EOF):
                        # Some versions don't end in semicolon
                        if self.current().line != tok.line:
                            break
                        self.consume()
                    if self.match(TokenType.SEMICOLON):
                        self.consume()
                elif tok.value == ".visible":
                    nxt = self.peek()
                    if nxt.type == TokenType.DIRECTIVE and nxt.value == ".func":
                        fn = self.parse_function()
                        if fn is not None:
                            module.add_function(fn)
                    elif nxt.type == TokenType.DIRECTIVE and nxt.value == ".const":
                        self.consume(TokenType.DIRECTIVE, ".visible")
                        alloc, data = self._parse_const_alloc()
                        module.const_allocs.append(alloc)
                        if data is not None:
                            module.const_data[alloc.name] = data
                    elif nxt.type == TokenType.DIRECTIVE and nxt.value == ".global":
                        self.consume(TokenType.DIRECTIVE, ".visible")
                        alloc, data = self._parse_global_alloc()
                        module.global_allocs.append(alloc)
                        if data is not None:
                            module.global_data[alloc.name] = data
                    else:
                        kernel = self.parse_kernel()
                        module.add_kernel(kernel)
                elif tok.value == ".entry":
                    kernel = self.parse_kernel()
                    module.add_kernel(kernel)
                elif tok.value == ".func":
                    fn = self.parse_function()
                    if fn is not None:
                        module.add_function(fn)
                elif tok.value == ".const":
                    alloc, data = self._parse_const_alloc()
                    module.const_allocs.append(alloc)
                    if data is not None:
                        module.const_data[alloc.name] = data
                elif tok.value == ".global":
                    alloc, data = self._parse_global_alloc()
                    module.global_allocs.append(alloc)
                    if data is not None:
                        module.global_data[alloc.name] = data
                elif tok.value == ".extern":
                    nxt = self.peek()
                    if nxt.type == TokenType.DIRECTIVE and nxt.value == ".shared":
                        self.consume(TokenType.DIRECTIVE, ".extern")
                        module.shared_allocs.append(self._parse_extern_shared())
                    else:
                        cur_line = tok.line
                        self.consume()
                        while not self.match(TokenType.SEMICOLON) and not self.match(TokenType.EOF):
                            if self.current().line != cur_line:
                                break
                            self.consume()
                        if self.match(TokenType.SEMICOLON):
                            self.consume()
                else:
                    # Skip other global declarations/directives until semicolon or line change
                    cur_line = tok.line
                    self.consume()
                    while not self.match(TokenType.SEMICOLON) and not self.match(TokenType.EOF):
                        if self.current().line != cur_line:
                            break
                        self.consume()
                    if self.match(TokenType.SEMICOLON):
                        self.consume()
            else:
                self.consume()

        return module

    def _parse_param_list(self) -> List[KernelParam]:
        """Parse parenthesized parameter/return list for .entry or .func."""
        params: List[KernelParam] = []
        if not self.match(TokenType.LPAREN):
            return params
        self.consume(TokenType.LPAREN)
        while not self.match(TokenType.RPAREN) and not self.match(TokenType.EOF):
            if self.match(TokenType.DIRECTIVE) and self.current().value in {".param", ".reg"}:
                self.consume()
                if self.match(TokenType.DIRECTIVE, ".align"):
                    self.consume()
                    self.consume(TokenType.NUMBER)
                type_tok = self.consume(TokenType.DIRECTIVE)
                p_type = parse_type(type_tok.value)
                # Pointer attributes, as clang and nvcc emit them:
                # `.param .u64 .ptr [.global|.shared|.const|.local] [.align N] name`.
                has_ptr_attr = False
                while self.match(TokenType.DIRECTIVE) and self.current().value in _PARAM_PTR_ATTRS:
                    attr = self.consume().value
                    has_ptr_attr = has_ptr_attr or attr == ".ptr"
                    if attr == ".align":
                        self.consume(TokenType.NUMBER)
                param_name = self.consume(TokenType.IDENTIFIER).value
                if self.match(TokenType.LBRACKET):
                    self.consume(TokenType.LBRACKET)
                    if not self.match(TokenType.RBRACKET):
                        self.consume()
                    self.consume(TokenType.RBRACKET)
                is_ptr = has_ptr_attr or p_type.bitwidth == 64 or "ptr" in param_name.lower()
                params.append(KernelParam(name=param_name, data_type=p_type, is_pointer=is_ptr))
            if self.match(TokenType.COMMA):
                self.consume(TokenType.COMMA)
            elif not self.match(TokenType.RPAREN):
                self.consume()
        self.consume(TokenType.RPAREN)
        return params

    def _pack_const_initializer(self, elem_type: BaseType, raw_vals: List[str], count: int) -> bytes:
        """Pack PTX constant initializer values into little-endian bytes."""
        if isinstance(elem_type, VectorType):
            # A vector variable is `count` vectors of `elem_type.count` components.
            return self._pack_const_initializer(elem_type.element_type, raw_vals, count * elem_type.count)
        bw = elem_type.bitwidth if isinstance(elem_type, PrimitiveType) else 32
        byte_sz = max(1, bw // 8)
        out = bytearray()
        for raw in raw_vals:
            val_s = raw.strip()
            if val_s.startswith(("0f", "0F")) and bw == 32:
                bits = int(val_s[2:], 16) & 0xFFFFFFFF
                out.extend(struct.pack("<I", bits))
            elif val_s.startswith(("0d", "0D")) and bw == 64:
                bits = int(val_s[2:], 16) & 0xFFFFFFFFFFFFFFFF
                out.extend(struct.pack("<Q", bits))
            elif elem_type.is_float and isinstance(elem_type, PrimitiveType):
                fval = float(val_s)
                if bw == 32:
                    out.extend(struct.pack("<f", fval))
                elif bw == 64:
                    out.extend(struct.pack("<d", fval))
                elif bw == 16:
                    if elem_type.name == "bf16":
                        bits32 = struct.unpack("<I", struct.pack("<f", fval))[0]
                        out.extend(struct.pack("<H", (bits32 >> 16) & 0xFFFF))
                    else:
                        out.extend(struct.pack("<e", fval))
                else:
                    out.extend(b"\x00")
            else:
                cleaned = val_s.rstrip("uUlL")
                ival = int(cleaned, 0)
                if bw == 8:
                    out.extend(struct.pack("<B", ival & 0xFF))
                elif bw == 16:
                    out.extend(struct.pack("<H", ival & 0xFFFF))
                elif bw == 64:
                    out.extend(struct.pack("<Q", ival & 0xFFFFFFFFFFFFFFFF))
                else:
                    out.extend(struct.pack("<I", ival & 0xFFFFFFFF))
        target_len = count * byte_sz
        if len(out) < target_len:
            out.extend(b"\x00" * (target_len - len(out)))
        return bytes(out[:target_len])

    def _parse_space_alloc(self, space_directive: str, space: AddressSpace,
                           enforce_const_limit: bool) -> tuple[AllocaInst, Optional[bytes]]:
        """Parse a .const or .global declaration with optional initializer."""
        self.consume(TokenType.DIRECTIVE, space_directive)
        if self.match(TokenType.DIRECTIVE, ".align"):
            self.consume()
            self.consume(TokenType.NUMBER)
        type_parts = [self.consume(TokenType.DIRECTIVE).value]
        while self.match(TokenType.DIRECTIVE) and self.current().value.lstrip(".").lower() in {
            "f16", "f32", "f64", "bf16", "e4m3", "e5m2",
            "s8", "s16", "s32", "s64", "u8", "u16", "u32", "u64",
            "b8", "b16", "b32", "b64", "pred"
        }:
            type_parts.append(self.consume(TokenType.DIRECTIVE).value)
        elem_type = parse_type("_".join(p.lstrip(".") for p in type_parts))
        name_tok = self.consume(TokenType.IDENTIFIER)
        name = name_tok.value
        count = 1
        if self.match(TokenType.LBRACKET):
            self.consume(TokenType.LBRACKET)
            count = int(self.consume(TokenType.NUMBER).value, 0)
            self.consume(TokenType.RBRACKET)
        if enforce_const_limit:
            # Checked before any bytes are packed: `c[2147483647]` would otherwise allocate 8.5 GB.
            self._const_bytes += max(0, count) * max(1, getattr(elem_type, "bitwidth", 32) // 8)
            if self._const_bytes > MAX_CONST_BYTES:
                raise PTXParserError(
                    f"File uses too much global constant data ({self._const_bytes:#x} bytes, {MAX_CONST_BYTES:#x} max) "
                    f"at L{name_tok.line}:{name_tok.column}")
        init_bytes: Optional[bytes] = None
        if self.match(TokenType.LBRACE):
            self.consume(TokenType.LBRACE)
            vals: List[str] = []
            depth = 1  # nested braces: arrays of vectors, `{{1.5, 2.5}, {3.5, 4.5}}`
            while depth and not self.match(TokenType.EOF):
                if self.match(TokenType.LBRACE):
                    self.consume(TokenType.LBRACE)
                    depth += 1
                elif self.match(TokenType.RBRACE):
                    self.consume(TokenType.RBRACE)
                    depth -= 1
                elif self.match(TokenType.COMMA):
                    self.consume(TokenType.COMMA)
                else:
                    vals.append(self.consume().value)
            init_bytes = self._pack_const_initializer(elem_type, vals, count)
        elif self.match(TokenType.NUMBER):
            val_tok = self.consume()
            if isinstance(elem_type, VectorType):
                # ptxas: "Initial value type mismatch" (a vector needs `{...}`).
                raise PTXParserError(
                    f"Initial value type mismatch for vector {space_directive} '{name}' at L{val_tok.line}:{val_tok.column}")
            init_bytes = self._pack_const_initializer(elem_type, [val_tok.value], count)
        if self.match(TokenType.SEMICOLON):
            self.consume(TokenType.SEMICOLON)
        alloc = AllocaInst(name=name, element_type=elem_type, count=count, space=space)
        return alloc, init_bytes

    def _parse_const_alloc(self) -> tuple[AllocaInst, Optional[bytes]]:
        """Parse a .const global/symbol allocation with optional initializer."""
        return self._parse_space_alloc(".const", AddressSpace.CONSTANT, enforce_const_limit=True)

    def _parse_global_alloc(self) -> tuple[AllocaInst, Optional[bytes]]:
        """Parse a .global module-level variable allocation with optional initializer."""
        return self._parse_space_alloc(".global", AddressSpace.GLOBAL, enforce_const_limit=False)

    def _parse_extern_shared(self) -> AllocaInst:
        """Parse an .extern .shared dynamic shared memory declaration (e.g. `.extern .shared .align 8 .b8 s[];`)."""
        self.consume(TokenType.DIRECTIVE, ".shared")
        if self.match(TokenType.DIRECTIVE, ".align"):
            self.consume()
            int(self.consume(TokenType.NUMBER).value, 0)
        elem_type = parse_type(self.consume(TokenType.DIRECTIVE).value)
        name = self.consume(TokenType.IDENTIFIER).value
        count = 0
        is_dynamic = True
        if self.match(TokenType.LBRACKET):
            self.consume(TokenType.LBRACKET)
            if not self.match(TokenType.RBRACKET):
                count = int(self.consume(TokenType.NUMBER).value, 0)
                is_dynamic = count == 0
            self.consume(TokenType.RBRACKET)
        if self.match(TokenType.SEMICOLON):
            self.consume(TokenType.SEMICOLON)
        return AllocaInst(
            name=name,
            element_type=elem_type,
            count=count,
            space=AddressSpace.SHARED,
            is_dynamic=is_dynamic,
        )

    def parse_function(self) -> Optional[DeviceFunction]:
        """Parse a device subroutine (.func)."""
        if self.match(TokenType.DIRECTIVE, ".visible"):
            self.consume()
        self.consume(TokenType.DIRECTIVE, ".func")

        ret_params: List[KernelParam] = []
        if self.match(TokenType.LPAREN):
            ret_params = self._parse_param_list()

        name_tok = self.consume(TokenType.IDENTIFIER)
        params = self._parse_param_list()

        # Forward declaration (no body)
        if self.match(TokenType.SEMICOLON):
            self.consume(TokenType.SEMICOLON)
            return None

        fn = DeviceFunction(name=name_tok.value, ret_params=ret_params, params=params)
        for p in ret_params + params:
            if p.name.startswith(("%", "$")):
                fn.registers[p.name] = p.data_type
        self._parse_body(fn)
        return fn

    def _parse_body(self, target_fn: Any) -> None:
        """Parse function or kernel body { ... } into BasicBlocks."""
        self.consume(TokenType.LBRACE)
        current_block = target_fn.get_or_create_block("entry")
        depth = 0  # nested `{ ... }` scopes, e.g. clang's `{ // callseq 0` around a call

        while not (self.match(TokenType.RBRACE) and depth == 0) and not self.match(TokenType.EOF):
            tok = self.current()

            if tok.type == TokenType.LBRACE:
                self.consume(TokenType.LBRACE)
                depth += 1
                continue
            if tok.type == TokenType.RBRACE:
                self.consume(TokenType.RBRACE)
                depth -= 1
                continue

            # Label (e.g. $L__BB0_1:)
            if (tok.type == TokenType.IDENTIFIER or tok.type == TokenType.NUMBER) and self.peek().type == TokenType.COLON:
                lbl = tok.value
                self.consume()
                self.consume(TokenType.COLON)
                current_block = target_fn.get_or_create_block(lbl)
                continue

            # Register declarations: .reg .b32 %r<10>; or .reg .pred %p0; or .reg .e4m3 %e0;
            if tok.type == TokenType.DIRECTIVE and tok.value == ".reg":
                self.consume(TokenType.DIRECTIVE, ".reg")
                type_parts = [self.consume(TokenType.DIRECTIVE).value]
                while self.match(TokenType.DIRECTIVE) and self.current().value.lstrip(".").lower() in {
                    "f16", "f32", "f64", "bf16", "e4m3", "e5m2",
                    "s8", "s16", "s32", "s64", "u8", "u16", "u32", "u64",
                    "b8", "b16", "b32", "b64", "pred"
                }:
                    type_parts.append(self.consume(TokenType.DIRECTIVE).value)
                reg_type = parse_type("_".join(p.lstrip(".") for p in type_parts))
                while not self.match(TokenType.SEMICOLON) and not self.match(TokenType.EOF):
                    reg_tok = self.consume()
                    reg_val = reg_tok.value
                    m = re.match(r"([%$][a-zA-Z0-9_$]+)<([0-9]+)>", reg_val)
                    if m:
                        base = m.group(1)
                        count = int(m.group(2))
                        for i in range(count):
                            target_fn.registers[f"{base}{i}"] = reg_type
                    elif reg_val.startswith(("%", "$")):
                        target_fn.registers[reg_val] = reg_type
                    if self.match(TokenType.COMMA):
                        self.consume(TokenType.COMMA)
                self.consume(TokenType.SEMICOLON)
                continue

            # Call-sequence parameters inside a body (`.param .b32 param0;`, one per
            # argument and return value, as clang and nvcc emit them): each one is a
            # register that `st.param` writes and the inlined callee reads.
            if tok.type == TokenType.DIRECTIVE and tok.value == ".param":
                self.consume(TokenType.DIRECTIVE, ".param")
                if self.match(TokenType.DIRECTIVE, ".align"):
                    self.consume()
                    self.consume(TokenType.NUMBER)
                p_type = parse_type(self.consume(TokenType.DIRECTIVE).value.lstrip("."))
                p_name = self.consume(TokenType.IDENTIFIER).value
                if self.match(TokenType.LBRACKET):  # a byte array (struct argument): one register
                    self.consume(TokenType.LBRACKET)
                    if not self.match(TokenType.RBRACKET):
                        self.consume()
                    self.consume(TokenType.RBRACKET)
                target_fn.registers.setdefault(p_name, p_type)
                if self.match(TokenType.SEMICOLON):
                    self.consume(TokenType.SEMICOLON)
                continue

            # External dynamic shared memory inside a kernel/function body
            if tok.type == TokenType.DIRECTIVE and tok.value == ".extern":
                nxt = self.peek()
                if nxt.type == TokenType.DIRECTIVE and nxt.value == ".shared":
                    self.consume(TokenType.DIRECTIVE, ".extern")
                    target_fn.shared_allocs.append(self._parse_extern_shared())
                    continue

            # Shared or local memory allocation
            if tok.type == TokenType.DIRECTIVE and tok.value in {".shared", ".local"}:
                dir_val = tok.value
                self.consume(TokenType.DIRECTIVE, dir_val)
                if self.match(TokenType.DIRECTIVE, ".align"):
                    self.consume()
                    int(self.consume(TokenType.NUMBER).value, 0)
                elem_type = parse_type(self.consume(TokenType.DIRECTIVE).value)
                name = self.consume(TokenType.IDENTIFIER).value
                count = 1
                is_dynamic = False
                if self.match(TokenType.LBRACKET):
                    self.consume(TokenType.LBRACKET)
                    if self.match(TokenType.RBRACKET):
                        count = 0
                        is_dynamic = True
                    else:
                        count = int(self.consume(TokenType.NUMBER).value, 0)
                        is_dynamic = count == 0
                    self.consume(TokenType.RBRACKET)
                self.consume(TokenType.SEMICOLON)
                if dir_val == ".shared":
                    target_fn.shared_allocs.append(AllocaInst(
                        name=name, element_type=elem_type, count=count,
                        space=AddressSpace.SHARED, is_dynamic=is_dynamic
                    ))
                else:
                    target_fn.local_allocs.append(AllocaInst(
                        name=name, element_type=elem_type, count=count, space=AddressSpace.LOCAL
                    ))
                continue

            # Function/kernel-scoped .const declaration
            if tok.type == TokenType.DIRECTIVE and tok.value == ".const":
                alloc, data = self._parse_const_alloc()
                if hasattr(target_fn, "const_allocs"):
                    target_fn.const_allocs.append(alloc)
                if data is not None and hasattr(target_fn, "const_data"):
                    target_fn.const_data[alloc.name] = data
                continue

            inst = self.parse_instruction()
            if inst:
                current_block.add_instruction(inst)

        self.consume(TokenType.RBRACE)

    def parse_kernel(self) -> Kernel:
        """Parse a kernel function (.entry)."""
        if self.match(TokenType.DIRECTIVE, ".visible"):
            self.consume()

        self.consume(TokenType.DIRECTIVE, ".entry")
        name_tok = self.consume(TokenType.IDENTIFIER)
        kernel = Kernel(name=name_tok.value)
        kernel.params = self._parse_param_list()

        self._parse_body(kernel)

        # Infer pointee types for pointer parameters based on load/store usage
        ptr_reg_to_param: Dict[str, KernelParam] = {}
        for block in kernel.blocks:
            for inst in block.instructions:
                if isinstance(inst, LoadInst) and inst.space == AddressSpace.PARAM:
                    for p in kernel.params:
                        if p.name == inst.ptr or p.name in inst.ptr:
                            ptr_reg_to_param[inst.dest] = p
                elif isinstance(inst, ConvertInst) and inst.src in ptr_reg_to_param:
                    ptr_reg_to_param[inst.dest] = ptr_reg_to_param[inst.src]
                elif isinstance(inst, BinaryOpInst) and inst.op in {"add", "sub"}:
                    if inst.src1 in ptr_reg_to_param:
                        ptr_reg_to_param[inst.dest] = ptr_reg_to_param[inst.src1]
                    elif inst.src2 in ptr_reg_to_param:
                        ptr_reg_to_param[inst.dest] = ptr_reg_to_param[inst.src2]
                elif isinstance(inst, (LoadInst, StoreInst, AtomicOpInst)) and inst.space == AddressSpace.GLOBAL:
                    base_ptr = inst.ptr.split("+")[0].strip()
                    if base_ptr in ptr_reg_to_param:
                        p = ptr_reg_to_param[base_ptr]
                        if p.is_pointer and p.pointee_type is None:
                            p.pointee_type = inst.data_type

        for p in kernel.params:
            if p.is_pointer and p.pointee_type is None:
                p.pointee_type = F32 if p.data_type.bitwidth == 64 else p.data_type

        return kernel

    def parse_instruction(self) -> Optional[Instruction]:
        """Parse a single PTX instruction statement."""
        predicate: Optional[str] = None
        pred_negated = False

        # Handle predicate guard: @%p1 or @!%p1
        if self.match(TokenType.PREDICATE):
            pred_tok = self.consume(TokenType.PREDICATE)
            val = pred_tok.value
            if val.startswith("@!"):
                pred_negated = True
                predicate = val[2:]
            else:
                predicate = val[1:]

        tok = self.current()
        if tok.type not in {TokenType.IDENTIFIER, TokenType.DIRECTIVE}:
            self.consume()
            return None

        mnemonic = tok.value
        self.consume()

        # Collect operands until semicolon
        operands: List[str] = []
        while not self.match(TokenType.SEMICOLON) and not self.match(TokenType.EOF):
            if self.match(TokenType.COMMA):
                self.consume(TokenType.COMMA)
                continue
            if self.match(TokenType.LBRACKET):
                # Memory operand: [%rd1] or [%rd1 + 8]
                self.consume(TokenType.LBRACKET)
                mem_expr = self.consume().value
                if self.match(TokenType.PLUS):
                    self.consume(TokenType.PLUS)
                    offset = self.consume().value
                    mem_expr += f" + {offset}"
                elif self.match(TokenType.MINUS):
                    self.consume(TokenType.MINUS)
                    offset = self.consume().value
                    mem_expr += f" - {offset}"
                elif self.match(TokenType.NUMBER) and self.current().value[:1] in ("+", "-"):
                    # `[%rd1+8]`: without spaces the lexer reads `+8` as one signed number.
                    signed = self.consume().value
                    mem_expr += f" {signed[0]} {signed[1:]}"
                self.consume(TokenType.RBRACKET)
                operands.append(f"[{mem_expr}]")
            elif self.match(TokenType.LBRACE):
                # Register tuple operand: { %r0, %r1, %r2, %r3 }
                self.consume(TokenType.LBRACE)
                tuple_items = []
                while not self.match(TokenType.RBRACE) and not self.match(TokenType.EOF):
                    if self.match(TokenType.COMMA):
                        self.consume(TokenType.COMMA)
                        continue
                    tuple_items.append(self.consume().value)
                if self.match(TokenType.RBRACE):
                    self.consume(TokenType.RBRACE)
                operands.append("{" + ", ".join(tuple_items) + "}")
            elif self.match(TokenType.LPAREN):
                # Call argument or return tuple: (%r1, %r2)
                self.consume(TokenType.LPAREN)
                paren_items = []
                while not self.match(TokenType.RPAREN) and not self.match(TokenType.EOF):
                    if self.match(TokenType.COMMA):
                        self.consume(TokenType.COMMA)
                        continue
                    paren_items.append(self.consume().value)
                if self.match(TokenType.RPAREN):
                    self.consume(TokenType.RPAREN)
                operands.append("(" + ", ".join(paren_items) + ")")
            else:
                operands.append(self.consume().value)

        if self.match(TokenType.SEMICOLON):
            self.consume(TokenType.SEMICOLON)

        parts = mnemonic.split(".")
        opcode = parts[0]
        if "v2" in parts:
            base_dtype = parse_type(parts[-1])
            dtype = VectorType(base_dtype, 2) if isinstance(base_dtype, PrimitiveType) else base_dtype
        elif "v4" in parts:
            base_dtype = parse_type(parts[-1])
            dtype = VectorType(base_dtype, 4) if isinstance(base_dtype, PrimitiveType) else base_dtype
        else:
            dtype = parse_type(parts[-1]) if len(parts) > 1 else B32

        # Memory Load
        if opcode == "ld":
            space = AddressSpace.GLOBAL
            if "shared" in parts:
                space = AddressSpace.SHARED
            elif "param" in parts:
                space = AddressSpace.PARAM
            elif "local" in parts:
                space = AddressSpace.LOCAL
            elif "const" in parts:
                space = AddressSpace.CONSTANT

            dest = operands[0] if len(operands) > 0 else ""
            ptr_raw = operands[1] if len(operands) > 1 else ""
            ptr, offset = self._extract_ptr_offset(ptr_raw)
            return LoadInst(predicate=predicate, pred_negated=pred_negated,
                            dest=dest, ptr=ptr, data_type=dtype, space=space, offset=offset)

        # Memory Store
        elif opcode == "st":
            space = AddressSpace.GLOBAL
            if "shared" in parts:
                space = AddressSpace.SHARED
            elif "local" in parts:
                space = AddressSpace.LOCAL
            elif "param" in parts:
                space = AddressSpace.PARAM

            ptr_raw = operands[0] if len(operands) > 0 else ""
            src = operands[1] if len(operands) > 1 else ""
            ptr, offset = self._extract_ptr_offset(ptr_raw)
            return StoreInst(predicate=predicate, pred_negated=pred_negated,
                             ptr=ptr, src=src, data_type=dtype, space=space, offset=offset)

        # Binary & Unary Arithmetic
        elif opcode in {"add", "sub", "mul", "div", "rem", "and", "or", "xor", "shl", "shr", "min", "max"}:
            if len(operands) >= 3:
                return BinaryOpInst(
                    predicate=predicate, pred_negated=pred_negated,
                    dest=operands[0], op=opcode, src1=operands[1], src2=operands[2],
                    data_type=dtype, is_wide=(opcode == "mul" and "wide" in parts),
                )
            elif len(operands) == 2:
                return UnaryOpInst(predicate=predicate, pred_negated=pred_negated,
                                   dest=operands[0], op=opcode, src=operands[1], data_type=dtype)

        # Unary Math, Transcendental, and Bit-Manipulation Operations
        elif opcode in {"neg", "not", "abs", "sqrt", "rsqrt", "rcp", "sin", "cos", "ex2", "lg2", "popc", "clz", "brev"}:
            dest = operands[0] if len(operands) > 0 else ""
            src = operands[1] if len(operands) > 1 else ""
            return UnaryOpInst(predicate=predicate, pred_negated=pred_negated,
                               dest=dest, op=opcode, src=src, data_type=dtype)

        # 4-way 8-bit Integer Dot Product Accumulate (dp4a.atype.btype d, a, b, c)
        elif opcode == "dp4a":
            a_part = parts[1].lower() if len(parts) > 1 else "s32"
            b_part = parts[2].lower() if len(parts) > 2 else a_part
            a_t = S8 if "s" in a_part else U8
            b_t = S8 if "s" in b_part else U8
            return Dp4aInst(
                predicate=predicate, pred_negated=pred_negated,
                dest=operands[0] if len(operands) > 0 else "",
                src_a=operands[1] if len(operands) > 1 else "",
                src_b=operands[2] if len(operands) > 2 else "",
                src_c=operands[3] if len(operands) > 3 else "0",
                a_type=a_t,
                b_type=b_t,
            )

        # Byte Permute (prmt.b32[.mode] d, a, b, sel)
        elif opcode == "prmt":
            prmt_modes = {"f4e", "b4e", "rc8", "ecl", "ecr", "rc16"}
            mode = next((p for p in parts[1:] if p in prmt_modes), "default")
            return PrmtInst(
                predicate=predicate, pred_negated=pred_negated,
                dest=operands[0] if len(operands) > 0 else "",
                src_a=operands[1] if len(operands) > 1 else "",
                src_b=operands[2] if len(operands) > 2 else "",
                selector=operands[3] if len(operands) > 3 else "0",
                mode=mode,
            )

        # Bit-field Extract (bfe.type d, a, b, c)
        elif opcode == "bfe":
            return BfeInst(
                predicate=predicate, pred_negated=pred_negated,
                dest=operands[0] if len(operands) > 0 else "",
                src=operands[1] if len(operands) > 1 else "",
                bit_pos=operands[2] if len(operands) > 2 else "0",
                bit_len=operands[3] if len(operands) > 3 else "0",
                data_type=dtype,
            )

        # Bit-field Insert (bfi.type d, a, b, c, e)
        elif opcode == "bfi":
            return BfiInst(
                predicate=predicate, pred_negated=pred_negated,
                dest=operands[0] if len(operands) > 0 else "",
                src_insert=operands[1] if len(operands) > 1 else "",
                src_base=operands[2] if len(operands) > 2 else "",
                bit_pos=operands[3] if len(operands) > 3 else "0",
                bit_len=operands[4] if len(operands) > 4 else "0",
                data_type=dtype,
            )

        # Conditional Select (selp.type dest, src1, src2, cond)
        elif opcode == "selp":
            dest = operands[0] if len(operands) > 0 else ""
            s1 = operands[1] if len(operands) > 1 else ""
            s2 = operands[2] if len(operands) > 2 else ""
            c = operands[3] if len(operands) > 3 else ""
            return SelectInst(predicate=predicate, pred_negated=pred_negated,
                              dest=dest, src1=s1, src2=s2, cond=c, data_type=dtype)

        # Atomic Memory Operations (atom.space.op)
        elif opcode == "atom":
            space = AddressSpace.SHARED if "shared" in parts else AddressSpace.GLOBAL
            # skip the state space and the memory-order / scope qualifiers (`atom.relaxed.sys.global.add`)
            filtered_parts = [p for p in parts[1:] if p not in {
                "global", "shared", "relaxed", "acquire", "release", "acq_rel", "cta", "cluster", "gpu", "sys"}]
            atom_op = filtered_parts[0] if filtered_parts else "add"
            dest = operands[0] if len(operands) > 0 else ""
            ptr_raw = operands[1] if len(operands) > 1 else ""
            src = operands[2] if len(operands) > 2 else ""
            src_cmp = operands[3] if len(operands) > 3 else ""
            ptr, offset = self._extract_ptr_offset(ptr_raw)
            return AtomicOpInst(predicate=predicate, pred_negated=pred_negated,
                                dest=dest, op=atom_op, ptr=ptr, src=src, src_compare=src_cmp,
                                data_type=dtype, space=space)

        # Fused Multiply Add / MAD
        elif opcode in {"fma", "mad"}:
            # ptxas: "Vector qualifier is not allowed for instruction 'fma'".
            if "v2" in parts or "v4" in parts:
                raise PTXParserError(f"Vector qualifier is not allowed for instruction '{opcode}' at L{tok.line}:{tok.column}")
            if isinstance(dtype, VectorType) and dtype not in (BF16X2, F16X2):
                raise PTXParserError(f"Packed type '{parts[-1]}' is not supported for instruction '{opcode}' at L{tok.line}:{tok.column}")
            if "bf16x2" in parts or "f16x2" in parts or dtype in (BF16X2, F16X2):
                if len(operands) >= 4:
                    return VectorFmaInst(predicate=predicate, pred_negated=pred_negated,
                                         dest=operands[0], src_a=operands[1], src_b=operands[2], src_c=operands[3], data_type=dtype)
            if len(operands) >= 4:
                return FusedMultiplyAddInst(predicate=predicate, pred_negated=pred_negated,
                                            dest=operands[0], src_a=operands[1], src_b=operands[2], src_c=operands[3], data_type=dtype)

        # Three-input arbitrary bitwise logic operation (lop3)
        elif opcode == "lop3":
            dest = operands[0] if len(operands) > 0 else ""
            s1 = operands[1] if len(operands) > 1 else ""
            s2 = operands[2] if len(operands) > 2 else ""
            s3 = operands[3] if len(operands) > 3 else ""
            lut_raw = operands[4] if len(operands) > 4 else "0"
            try:
                lut_val = int(lut_raw, 0)
            except ValueError:
                lut_val = 0
            return Lop3Inst(predicate=predicate, pred_negated=pred_negated,
                            dest=dest, src1=s1, src2=s2, src3=s3, lut=lut_val, data_type=dtype)

        # Comparison / Set Predicate (setp)
        elif opcode == "setp":
            cond = parts[1] if len(parts) > 1 else "eq"
            if len(operands) >= 3:
                return CompareInst(predicate=predicate, pred_negated=pred_negated,
                                   dest=operands[0], cond=cond, src1=operands[1], src2=operands[2], data_type=dtype)

        # Branch
        elif opcode == "bra":
            target = operands[0] if len(operands) > 0 else ""
            return BranchInst(predicate=predicate, pred_negated=pred_negated, target=target, condition=predicate)

        # Synchronization Barrier
        elif opcode == "bar":
            return BarrierInst(predicate=predicate, pred_negated=pred_negated)

        # Register Shuffle (Warp Intrinsic)
        elif opcode == "shfl":
            mode = "bfly" if "bfly" in parts else "down" if "down" in parts else "up" if "up" in parts else "idx"
            dest = operands[0] if len(operands) > 0 else ""
            src = operands[1] if len(operands) > 1 else ""
            delta = operands[2] if len(operands) > 2 else "1"
            return SubgroupShuffleInst(predicate=predicate, pred_negated=pred_negated,
                                       dest=dest, src=src, delta_or_lane=delta, mode=mode)

        # Warp Ballot / Vote (vote.sync.{ballot,all,any,uni})
        elif opcode == "vote":
            mode = "all" if "all" in parts else "any" if "any" in parts else "uni" if "uni" in parts else "ballot"
            dest = operands[0] if len(operands) > 0 else ""
            pred_src = operands[1] if len(operands) > 1 else ""
            return SubgroupBallotInst(predicate=predicate, pred_negated=pred_negated,
                                      dest=dest, pred=pred_src, width=32, mode=mode)

        # Warp Reduction (redux.sync.{add,min,max,and,or,xor}.type dst, src, membermask)
        elif opcode == "redux":
            red_op = next((p for p in parts[1:] if p in {"add", "min", "max", "and", "or", "xor"}), "add")
            return SubgroupReduceInst(
                predicate=predicate, pred_negated=pred_negated,
                dest=operands[0] if len(operands) > 0 else "",
                src=operands[1] if len(operands) > 1 else "",
                op=red_op,
                data_type=dtype,
                width=32,
            )

        # Asynchronous Global-to-Shared DMA (cp.async...)
        elif opcode == "cp" and "async" in parts:
            if "commit_group" in parts:
                return AsyncWaitInst(predicate=predicate, pred_negated=pred_negated, kind="commit_group")
            elif "wait_group" in parts:
                cnt = int(operands[0], 0) if operands else 0
                return AsyncWaitInst(predicate=predicate, pred_negated=pred_negated, kind="wait_group", count=cnt)
            elif "wait_all" in parts:
                return AsyncWaitInst(predicate=predicate, pred_negated=pred_negated, kind="wait_all", count=0)
            dst_raw = operands[0] if len(operands) > 0 else ""
            src_raw = operands[1] if len(operands) > 1 else ""
            dst_ptr, dst_off = self._extract_ptr_offset(dst_raw)
            src_ptr, src_off = self._extract_ptr_offset(src_raw)
            size_bytes = int(operands[2], 0) if len(operands) > 2 else 16
            return AsyncCopyInst(
                predicate=predicate, pred_negated=pred_negated,
                dst_shared=dst_ptr, src_global=src_ptr, bytes_count=size_bytes,
                dst_offset=dst_off, src_offset=src_off,
            )

        # Asynchronous Memory Barriers (mbarrier.{init,arrive,test_wait})
        elif opcode == "mbarrier":
            if "init" in parts:
                ptr_raw = operands[0] if len(operands) > 0 else ""
                ptr, offset = self._extract_ptr_offset(ptr_raw)
                cnt = int(operands[1], 0) if len(operands) > 1 and re.match(r"^-?(0x[0-9a-fA-F]+|[0-9]+)$", operands[1]) else 1
                return AsyncWaitInst(
                    predicate=predicate, pred_negated=pred_negated,
                    kind="mbarrier_init", target=ptr, target_offset=offset, count=cnt,
                )
            elif "arrive" in parts:
                dest = operands[0] if len(operands) > 1 else ""
                ptr_raw = operands[1] if len(operands) > 1 else (operands[0] if len(operands) > 0 else "")
                ptr, offset = self._extract_ptr_offset(ptr_raw)
                return AsyncWaitInst(
                    predicate=predicate, pred_negated=pred_negated,
                    kind="mbarrier_arrive", dest=dest, target=ptr, target_offset=offset,
                )
            elif "test_wait" in parts or "try_wait" in parts:
                dest = operands[0] if len(operands) > 0 else ""
                ptr_raw = operands[1] if len(operands) > 1 else ""
                ptr, offset = self._extract_ptr_offset(ptr_raw)
                state = operands[2] if len(operands) > 2 else ""
                return AsyncWaitInst(
                    predicate=predicate, pred_negated=pred_negated,
                    kind="mbarrier_test_wait", dest=dest, target=ptr, target_offset=offset, pred=state,
                )

        # Device Subroutine Call (call[.uni] (ret...), callee, (arg...))
        elif opcode == "call":
            is_uni = "uni" in parts
            ret_regs: List[str] = []
            args: List[str] = []
            callee = ""
            if operands:
                if operands[0].startswith("(") and operands[0].endswith(")"):
                    ret_regs = [r.strip() for r in operands[0][1:-1].split(",") if r.strip()]
                    callee = operands[1] if len(operands) > 1 else ""
                    rest = operands[2:]
                else:
                    callee = operands[0]
                    rest = operands[1:]
                for op_item in rest:
                    cleaned_item = op_item[1:-1] if (op_item.startswith("(") and op_item.endswith(")")) else op_item
                    args.extend([a.strip() for a in cleaned_item.split(",") if a.strip()])
            return CallInst(
                predicate=predicate, pred_negated=pred_negated,
                callee=callee, ret_regs=ret_regs, args=args, is_uniform=is_uni,
            )

        # Cooperative Matrix / WMMA & Modern MMA
        elif opcode in {"wmma", "mma"}:
            if opcode == "mma":
                return CooperativeMatrixMulAddInst(
                    predicate=predicate, pred_negated=pred_negated,
                    dest_frag=operands[0] if len(operands) > 0 else "",
                    frag_a=operands[1] if len(operands) > 1 else "",
                    frag_b=operands[2] if len(operands) > 2 else "",
                    frag_c=operands[3] if len(operands) > 3 else (operands[0] if len(operands) > 0 else "")
                )
            sub = parts[1] if len(parts) > 1 else ""
            shape_match = re.search(r"m(\d+)n(\d+)k(\d+)", mnemonic.lower())
            tile_m, tile_n, tile_k = (
                (int(shape_match.group(1)), int(shape_match.group(2)), int(shape_match.group(3)))
                if shape_match else (16, 16, 16)
            )
            if sub == "load":
                layout = "col_major" if "col" in parts else "row_major"
                role = "matrix_b" if ("b" in parts[2:4] or ".b." in mnemonic) else ("accumulator" if ("c" in parts[2:4] or ".c." in mnemonic) else "matrix_a")
                elem_type = F32 if "f32" in parts else (BF16 if "bf16" in parts else F16)
                ptr_raw = operands[1] if len(operands) > 1 else ""
                ptr, _ = self._extract_ptr_offset(ptr_raw)
                rows, cols = (tile_k, tile_n) if role == "matrix_b" else ((tile_m, tile_n) if role == "accumulator" else (tile_m, tile_k))
                return CooperativeMatrixLoadInst(
                    predicate=predicate, pred_negated=pred_negated,
                    dest_frag=operands[0] if len(operands) > 0 else "",
                    ptr=ptr,
                    stride=operands[2] if len(operands) > 2 else str(tile_k),
                    layout=layout,
                    role=role,
                    element_type=elem_type,
                    rows=rows,
                    cols=cols
                )
            elif sub == "store":
                layout = "col_major" if "col" in parts else "row_major"
                elem_type = F32 if "f32" in parts else (BF16 if "bf16" in parts else F16)
                ptr_raw = operands[0] if len(operands) > 0 else ""
                ptr, _ = self._extract_ptr_offset(ptr_raw)
                return CooperativeMatrixStoreInst(
                    predicate=predicate, pred_negated=pred_negated,
                    ptr=ptr,
                    src_frag=operands[1] if len(operands) > 1 else "",
                    stride=operands[2] if len(operands) > 2 else str(tile_n),
                    layout=layout,
                    element_type=elem_type,
                    rows=tile_m,
                    cols=tile_n
                )
            elif sub == "mma":
                if not operands:
                    # ptxas: "Arguments mismatch for instruction 'wmma.mma'".
                    raise PTXParserError(
                        f"Arguments mismatch for instruction 'wmma.mma': no operands at L{tok.line}:{tok.column}")
                return CooperativeMatrixMulAddInst(
                    predicate=predicate, pred_negated=pred_negated,
                    dest_frag=operands[0] if len(operands) > 0 else "",
                    frag_a=operands[1] if len(operands) > 1 else "",
                    frag_b=operands[2] if len(operands) > 2 else "",
                    frag_c=operands[3] if len(operands) > 3 else operands[0]
                )

        # Register Move / Conversion
        elif opcode in {"mov", "cvt", "cvta"}:
            dest = operands[0] if len(operands) > 0 else ""
            src = operands[1] if len(operands) > 1 else ""
            if opcode == "cvt" and len(parts) >= 3:
                to_type = parse_type(parts[-2])
                from_type = parse_type(parts[-1])
            else:
                to_type = dtype
                from_type = dtype
            return ConvertInst(predicate=predicate, pred_negated=pred_negated,
                               dest=dest, src=src, from_type=from_type, to_type=to_type)

        # Return / Exit
        elif opcode in {"ret", "exit"}:
            return ReturnInst(predicate=predicate, pred_negated=pred_negated)

        # Default fallback: Treat as convert/assign
        dest = operands[0] if len(operands) > 0 else ""
        src = operands[1] if len(operands) > 1 else ""
        return ConvertInst(predicate=predicate, pred_negated=pred_negated,
                           dest=dest, src=src, from_type=dtype, to_type=dtype)

    def _extract_ptr_offset(self, mem_str: str) -> tuple[str, int]:
        """Extract base pointer and byte offset from [%rd1 + 16]."""
        cleaned = mem_str.strip("[] \t")
        if "+" in cleaned:
            parts = cleaned.split("+")
            base = parts[0].strip()
            try:
                offset = int(parts[1].strip(), 0)
                return base, offset
            except ValueError:
                return cleaned, 0
        elif "-" in cleaned:
            parts = cleaned.split("-")
            base = parts[0].strip()
            try:
                offset = -int(parts[1].strip(), 0)
                return base, offset
            except ValueError:
                return cleaned, 0
        return cleaned, 0
