//! The `translate` pipeline exactly as `cli.py::cmd_translate` runs it.

use crate::backend::{hip, tpu, vulkan};
use crate::frontend::{lexer, parser::Parser};
use crate::ir::module::Module;
use crate::py::PyResult;
use crate::transform::{inliner::FunctionInliner, optimizer, simple};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Vulkan,
    Hip,
    Tpu,
}

/// `PTXParser(PTXLexer(source).tokenize()).parse_module(module_name)`.
pub fn parse(source: &str, module_name: &str) -> PyResult<Module> {
    Parser::new(lexer::tokenize(source)).parse_module(module_name)
}

/// Run the passes and the backend; `log` receives the CLI's progress lines in
/// the order Python prints them (each before its pass runs).
pub fn transform_and_emit(
    module: &mut Module,
    target: Target,
    optimize: bool,
    mut log: impl FnMut(&str),
) -> PyResult<String> {
    let wavefront = if target == Target::Hip { 64 } else { 32 };
    log("Running Device Subroutine Inlining Pass...");
    FunctionInliner::default().run_on_module(module)?;
    log("Running Warp-to-Wavefront Scheduling Pass...");
    simple::warp_to_wavefront(module, wavefront);
    log("Running LDS & Cache Boundary Normalization Pass...");
    simple::lds_normalize(module);
    log("Running Matrix Acceleration Routing Pass...");
    simple::matrix_accelerate(module);
    if optimize {
        log("Running Execution Speed & Throughput Optimization Pass...");
        optimizer::run_execution_optimizer(module)?;
    }
    Ok(match target {
        Target::Vulkan => vulkan::generate(module),
        Target::Hip => hip::generate(module),
        Target::Tpu => tpu::generate(module),
    })
}

/// Parse and translate in one call (no progress output).
pub fn translate(
    source: &str,
    module_name: &str,
    target: Target,
    optimize: bool,
) -> PyResult<String> {
    let mut m = parse(source, module_name)?;
    transform_and_emit(&mut m, target, optimize, |_| {})
}
