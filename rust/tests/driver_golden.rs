//! The Rust driver's launch output against the Python `CUDADriverRuntime`
//! (golden files from `difftest/make_golden.py`), so `cargo test` checks the
//! runtime path without Python. `difftest/run_runtime_diff.py` covers far more.

use cuda_translator::runtime::driver::{cu, Driver, Image};
use cuda_translator::Target;
use std::path::Path;

#[test]
fn driver_launch_matches_python_driver() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(root.join("../benchmarks/kernels/vector_add.ptx"))
        .expect("benchmark")
        .replace("\r\n", "\n");
    for (target, name) in [
        (Target::Vulkan, "vulkan"),
        (Target::Hip, "hip"),
        (Target::Tpu, "tpu"),
    ] {
        let mut d = Driver::new(target);
        assert_eq!(d.cu_init(0), cu::SUCCESS);
        let (code, module) = d
            .cu_module_load_data(Image::Text(&src))
            .expect("no exception");
        assert_eq!(code, cu::SUCCESS);
        let (code, kernel) = d.cu_module_get_function(module.expect("module"), "vector_add");
        assert_eq!(code, cu::SUCCESS);
        let code = d
            .cu_launch_kernel(kernel, [2, 1, 1], [64, 1, 1], false, None)
            .expect("no exception");
        assert_eq!(code, cu::SUCCESS);
        let want = std::fs::read_to_string(
            root.join(format!("tests/golden/driver_vector_add.{name}.txt")),
        )
        .expect("golden");
        assert_eq!(
            d.last_target_code.as_deref(),
            Some(want.as_str()),
            "{name} launch differs from the Python driver"
        );
    }
}
