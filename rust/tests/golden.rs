//! Golden-file check against outputs produced by the Python reference
//! (`difftest/make_golden.py`): the five benchmark kernels x three targets.
//! The full differential harness (`difftest/run_diff.py`) covers far more; this
//! keeps `cargo test` meaningful on a machine without Python.

use cuda_translator::{pipeline, Target};
use std::path::Path;

fn check(stem: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(
        root.join("../benchmarks/kernels")
            .join(format!("{stem}.ptx")),
    )
    .expect("benchmark kernel")
    .replace("\r\n", "\n");
    for (target, name) in [
        (Target::Vulkan, "vulkan"),
        (Target::Hip, "hip"),
        (Target::Tpu, "tpu"),
    ] {
        let got = pipeline::translate(&src, stem, target, true).expect("translate");
        let want =
            std::fs::read_to_string(root.join("tests/golden").join(format!("{stem}.{name}.txt")))
                .expect("golden file");
        assert_eq!(
            got, want,
            "{stem} -> {name} differs from the Python reference"
        );
    }
}

#[test]
fn lop3_lut_unpack() {
    check("lop3_lut_unpack");
}

#[test]
fn matrix_wmma() {
    check("matrix_wmma");
}

#[test]
fn packed_bf16x2_fma() {
    check("packed_bf16x2_fma");
}

#[test]
fn vector_add() {
    check("vector_add");
}

#[test]
fn warp_shuffle() {
    check("warp_shuffle");
}

/// The regression inputs in `tests/regressions/` (bugs fixed after the port):
/// generated code for each target, or the exception line for `bad_*` inputs.
#[test]
fn regressions() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut inputs: Vec<_> = std::fs::read_dir(root.join("../tests/regressions"))
        .expect("tests/regressions")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "ptx"))
        .collect();
    inputs.sort();
    assert!(inputs.len() >= 11, "regression inputs missing");
    for path in inputs {
        let stem = path.file_stem().and_then(|s| s.to_str()).expect("stem");
        let src = std::fs::read_to_string(&path)
            .expect("regression input")
            .replace("\r\n", "\n");
        for (target, name) in [
            (Target::Vulkan, "vulkan"),
            (Target::Hip, "hip"),
            (Target::Tpu, "tpu"),
        ] {
            let golden = root.join("tests/golden");
            let (got, file) = match pipeline::translate(&src, stem, target, true) {
                Ok(code) => (code, format!("regress_{stem}.{name}.txt")),
                Err(e) => (
                    format!("{}\n", e.traceback_line()),
                    format!("regress_{stem}.{name}.error.txt"),
                ),
            };
            let want = std::fs::read_to_string(golden.join(&file))
                .unwrap_or_else(|_| panic!("{stem} -> {name}: no golden file {file}"));
            assert_eq!(
                got, want,
                "{stem} -> {name} differs from the Python reference"
            );
        }
    }
}
