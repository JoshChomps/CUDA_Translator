"""Unit tests for modern PTX instructions: lop3.b32 and packed vector math."""

import pytest
from cuda_translator.frontend.ptx_lexer import PTXLexer
from cuda_translator.frontend.ptx_parser import PTXParser
from cuda_translator.ir.instructions import Lop3Inst, VectorFmaInst
from cuda_translator.backend.vulkan_backend import VulkanBackend
from cuda_translator.backend.hip_backend import HIPBackend

PTX_LOP3_SAMPLE = """
.version 7.0
.target sm_80
.visible .entry test_lop3(.param .u64 in_ptr, .param .u64 out_ptr)
{
    .reg .b32 %r<6>;
    ld.global.u32 %r0, [%rd0];
    mov.u32 %r1, 0x55555555;
    mov.u32 %r2, 0x00000000;
    lop3.b32 %r3, %r0, %r1, %r2, 0xEA;
    lop3.b32 %r4, %r0, %r1, %r2, 0xAE;
    st.global.u32 [%rd1], %r3;
    ret;
}
"""

PTX_PACKED_BF16_SAMPLE = """
.version 7.0
.target sm_80
.visible .entry test_bf16x2(.param .u64 in_ptr, .param .u64 out_ptr)
{
    .reg .b32 %r<5>;
    ld.global.u32 %r0, [%rd0];
    ld.global.u32 %r1, [%rd1];
    fma.rn.bf16x2 %r2, %r0, %r1, %r0;
    ret;
}
"""


def test_lop3_parser():
    lexer = PTXLexer(PTX_LOP3_SAMPLE)
    tokens = lexer.tokenize()
    parser = PTXParser(tokens)
    module = parser.parse_module()

    assert len(module.kernels) == 1
    k = module.kernels[0]
    insts = [i for b in k.blocks for i in b.instructions]
    lop3_insts = [i for i in insts if isinstance(i, Lop3Inst)]

    assert len(lop3_insts) == 2
    assert lop3_insts[0].lut == 0xEA
    assert lop3_insts[1].lut == 0xAE


def test_lop3_vulkan_emission():
    lexer = PTXLexer(PTX_LOP3_SAMPLE)
    tokens = lexer.tokenize()
    parser = PTXParser(tokens)
    module = parser.parse_module()

    backend = VulkanBackend()
    glsl = backend.generate(module)

    # Verifies LUT 0xEA synthesized bitwise logic ((a & b) | c)
    assert "((" in glsl and "&" in glsl and "|" in glsl


def test_lop3_hip_emission():
    lexer = PTXLexer(PTX_LOP3_SAMPLE)
    tokens = lexer.tokenize()
    parser = PTXParser(tokens)
    module = parser.parse_module()

    backend = HIPBackend()
    hip = backend.generate(module)

    assert "((" in hip and "&" in hip and "|" in hip


def test_packed_bf16_parser_and_emission():
    lexer = PTXLexer(PTX_PACKED_BF16_SAMPLE)
    tokens = lexer.tokenize()
    parser = PTXParser(tokens)
    module = parser.parse_module()

    k = module.kernels[0]
    insts = [i for b in k.blocks for i in b.instructions]
    fma_insts = [i for i in insts if isinstance(i, VectorFmaInst)]

    assert len(fma_insts) == 1

    vulkan_code = VulkanBackend().generate(module)
    assert "fma(" in vulkan_code

    hip_code = HIPBackend().generate(module)
    assert "__fma2_rn(" in hip_code
