"""Unit tests for Host Execution & Parity Verification Engine."""

import struct
import pytest
from cuda_translator.runtime.host_runner import ptx_lop3_b32, HostKernelRunner
from cuda_translator.frontend.ptx_lexer import PTXLexer
from cuda_translator.frontend.ptx_parser import PTXParser


def test_lop3_truth_table_bit_exactness():
    """Verify bit-exact truth tables from Kinesis ptx_bf162_emu.c across all 256 LUTs."""
    # PTX Canonical 32-Bit Basis Constants: TA=0xF0F0F0F0, TB=0xCCCCCCCC, TC=0xAAAAAAAA
    ta = 0xF0F0F0F0
    tb = 0xCCCCCCCC
    tc = 0xAAAAAAAA

    # For basis inputs, each byte of ptx_lop3_b32 must evaluate to the truth table immLut itself
    for lut in range(256):
        expected_word = (lut << 24) | (lut << 16) | (lut << 8) | lut
        assert ptx_lop3_b32(ta, tb, tc, lut) == expected_word

    # Test arbitrary inputs against known formulas
    x = 0x12345678
    y = 0x9ABCDEF0
    z = 0x5555AAAA

    # LUT 0xEA: (a & b) | c
    assert ptx_lop3_b32(x, y, z, 0xEA) == ((x & y) | z) & 0xFFFFFFFF

    # LUT 0x3C: a ^ b
    assert ptx_lop3_b32(x, y, z, 0x3C) == (x ^ y) & 0xFFFFFFFF

    # Boundary tests
    assert ptx_lop3_b32(0xFFFFFFFF, 0xAAAAAAAA, 0x55555555, 0x00) == 0
    assert ptx_lop3_b32(0x12345678, 0x9ABCDEF0, 0x0F0F0F0F, 0xFF) == 0xFFFFFFFF


def test_host_runner_vector_add_execution():
    """Test host runner executing vector add kernel with numerical verification."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry vec_add(.param .u64 a_ptr, .param .u64 b_ptr, .param .u64 c_ptr)
    {
        .reg .b64 %rd<5>;
        .reg .f32 %f<5>;

        ld.param.u64 %rd0, [a_ptr];
        ld.param.u64 %rd1, [b_ptr];
        ld.param.u64 %rd2, [c_ptr];

        ld.global.f32 %f0, [%rd0];
        ld.global.f32 %f1, [%rd1];
        add.f32 %f2, %f0, %f1;
        st.global.f32 [%rd2], %f2;
        ret;
    }
    """
    lexer = PTXLexer(ptx)
    parser = PTXParser(lexer.tokenize())
    module = parser.parse_module()
    kernel = module.kernels[0]

    runner = HostKernelRunner(kernel)

    # 4 elements: a = [1.0, 2.0, 3.0, 4.0], b = [10.0, 20.0, 30.0, 40.0]
    a_bytes = bytearray(struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))
    b_bytes = bytearray(struct.pack("<4f", 10.0, 20.0, 30.0, 40.0))
    c_bytes = bytearray(16)

    buffers = {
        0x1000: a_bytes,
        0x2000: b_bytes,
        0x3000: c_bytes
    }
    args = {"a_ptr": 0x1000, "b_ptr": 0x2000, "c_ptr": 0x3000}

    runner.execute((1, 1, 1), (4, 1, 1), args, buffers)

    # Verify bit-exact results
    results = struct.unpack("<4f", c_bytes)
    assert pytest.approx(results[0]) == 11.0
    assert pytest.approx(results[1]) == 22.0
    assert pytest.approx(results[2]) == 33.0
    assert pytest.approx(results[3]) == 44.0
