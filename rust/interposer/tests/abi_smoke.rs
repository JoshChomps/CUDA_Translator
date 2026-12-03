//! Smoke test of the C ABI from Rust: memory round trip, handle validation and
//! the module -> launch path (compared with the Python driver's golden output).
//! The full comparison against interceptor.c and the Python driver is
//! `difftest/run_runtime_diff.py`.

use cuda_translator_interposer::*;
use std::ffi::{c_void, CString};
use std::path::Path;
use std::ptr::null_mut;

#[test]
fn c_abi_round_trip_and_launch() {
    unsafe {
        assert_eq!(cuInit(1), 1, "non-zero flags are rejected");
        assert_eq!(cuInit(0), 0);

        let mut d: usize = 0;
        assert_eq!(cuMemAlloc_v2(&mut d, 10), 0);
        let src = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        assert_eq!(cuMemcpyHtoD(d, src.as_ptr() as *const c_void, 10), 0);
        assert_eq!(
            cuMemcpyHtoD(d + 5, src.as_ptr() as *const c_void, 6),
            1,
            "past the end"
        );
        let mut back = [0u8; 10];
        assert_eq!(cuMemcpyDtoH(back.as_mut_ptr() as *mut c_void, d, 10), 0);
        assert_eq!(back, src);
        assert_eq!(cuMemFree(d + 1), 1, "interior pointer");
        assert_eq!(cuMemFree(d), 0);
        assert_eq!(cuMemFree(d), 1, "double free");

        let mut s: *mut c_void = null_mut();
        assert_eq!(cuStreamCreate(&mut s, 0), 0);
        assert_eq!(
            cuStreamSynchronize((s as usize + 1) as *mut c_void),
            1,
            "misaligned handle"
        );
        assert_eq!(cuStreamDestroy(s), 0);
        assert_eq!(cuStreamDestroy(s), 1, "destroyed twice");

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let ptx = std::fs::read_to_string(root.join("../benchmarks/kernels/vector_add.ptx"))
            .expect("benchmark")
            .replace("\r\n", "\n");
        let image = CString::new(ptx).expect("no NUL in PTX");
        let mut m: *mut c_void = null_mut();
        assert_eq!(cuModuleLoadData(&mut m, image.as_ptr() as *const c_void), 0);
        let mut f: *mut c_void = null_mut();
        assert_eq!(cuModuleGetFunction(&mut f, m, c"no_such".as_ptr()), 500);
        assert_eq!(cuModuleGetFunction(&mut f, m, c"vector_add".as_ptr()), 0);
        assert_eq!(
            cuLaunchKernel(f, 2, 1, 1, 64, 1, 1, 0, null_mut(), null_mut(), null_mut()),
            0
        );
        let n = ctLastTargetCode(null_mut(), 0);
        let mut buf = vec![0u8; n + 1];
        assert_eq!(ctLastTargetCode(buf.as_mut_ptr() as *mut _, n + 1), n);
        let got = String::from_utf8(buf[..n].to_vec()).expect("utf-8");
        // CUDA_TRANSLATOR_TARGET is unset in cargo test, so the target is Vulkan.
        let want = std::fs::read_to_string(root.join("tests/golden/driver_vector_add.vulkan.txt"))
            .expect("golden");
        assert_eq!(got, want);

        let mut bad: *mut c_void = null_mut();
        let junk = c"not valid ptx code";
        assert_eq!(
            cuModuleLoadData(&mut bad, junk.as_ptr() as *const c_void),
            200
        );
    }
}

/// `cuModuleUnload`: frees the module's `.const` globals; its function handles
/// and the module handle stop working (`CUDA_ERROR_INVALID_HANDLE`, 400).
#[test]
fn module_unload() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    // SAFETY: every pointer passed below is valid for the call.
    unsafe {
        assert_eq!(cuInit(0), 0);
        assert_eq!(cuModuleUnload(null_mut()), 400);
        let ptx = std::fs::read_to_string(
            root.join("../tests/regressions/bug13_const_vector_initializers.ptx"),
        )
        .expect("regression input")
        .replace("\r\n", "\n");
        let image = CString::new(ptx).expect("no NUL in PTX");
        let mut m: *mut c_void = null_mut();
        assert_eq!(cuModuleLoadData(&mut m, image.as_ptr() as *const c_void), 0);
        let mut f: *mut c_void = null_mut();
        assert_eq!(cuModuleGetFunction(&mut f, m, c"k".as_ptr()), 0);
        let (mut g, mut size): (CUdeviceptr, usize) = (0, 0);
        assert_eq!(cuModuleGetGlobal(&mut g, &mut size, m, c"cv".as_ptr()), 0);
        let mut bytes = [0u8; 16];
        assert_eq!(cuMemcpyDtoH(bytes.as_mut_ptr() as *mut c_void, g, 16), 0);
        let floats: Vec<f32> = bytes
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4")))
            .collect();
        assert_eq!(floats, [1.5, 2.5, 3.5, 4.5]);

        assert_eq!(cuModuleUnload(m), 0);
        assert_eq!(cuMemFree(g), 1, "the global was freed with the module");
        assert_eq!(
            cuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 0, null_mut(), null_mut(), null_mut()),
            400
        );
        assert_eq!(cuModuleUnload(m), 400);
    }
}
