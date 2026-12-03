//! Rust port of the CUDA_Translator compiler core.
//!
//! PTX text (or a fatbin / ELF / SASS image unpacked to PTX) is lexed and parsed
//! into the neutral IR, run through the same passes as the Python reference
//! (`cuda_translator/`), and lowered to HIP C++, Vulkan GLSL or TPU Pallas/JAX
//! source. The Python package stays the reference: `difftest/` checks that this
//! crate produces byte-identical output and identical errors.

pub mod backend;
pub mod cli;
pub mod frontend;
pub mod ir;
pub mod pipeline;
pub mod py;
pub mod runtime;
pub mod transform;

pub use pipeline::Target;
