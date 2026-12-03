//! `ct-diff`: library entry points the differential harness calls that the CLI
//! does not expose (the Python CLI has no fatbin, inline-asm or runtime input).
//!
//!   ct-diff unpack <image> <out.ptx>                unpack_ptx_source(bytes)
//!   ct-diff inline-asm <src.cu> <kernel> <out.ptx>  extract_inline_ptx_kernel
//!   ct-diff runtime <script.json> <out.json>        run a driver op script
//!   ct-diff translate <files.json> <out.json>       translate many PTX files (fuzzing)
//!
//! unpack / inline-asm: on success the PTX is written to the output file and the
//! exit code is 0; on a Python-equivalent exception its traceback line goes to
//! stdout and the exit code is 1. runtime: the op results are written as JSON in
//! the same shape `rust/difftest/runtime_runner.py` produces for the Python.

use std::collections::HashMap;
use std::rc::Rc;
use std::{cell::RefCell, path::Path};

use cuda_translator::frontend::fatbin;
use cuda_translator::runtime::driver::{Dim3, Driver, HostBuf, Image, KernelRef};
use cuda_translator::Target;
use serde_json::{json, Value};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let code = match (a.first().map(String::as_str), a.len()) {
        (Some("unpack"), 3) => lib_call(
            &a[2],
            std::fs::read(&a[1]).map(|b| fatbin::unpack_ptx_source(&b)),
        ),
        (Some("inline-asm"), 4) => lib_call(
            &a[3],
            std::fs::read(&a[1])
                .map(|b| fatbin::extract_inline_ptx_kernel(&String::from_utf8_lossy(&b), &a[2])),
        ),
        (Some("translate"), 3) => match translate_batch(Path::new(&a[1])) {
            Ok(v) => {
                std::fs::write(&a[2], serde_json::to_string(&v).expect("json"))
                    .expect("write results");
                0
            }
            Err(e) => {
                eprintln!("ct-diff translate: {e}");
                2
            }
        },
        (Some("runtime"), 3) => match run_script(Path::new(&a[1])) {
            Ok(v) => {
                std::fs::write(&a[2], serde_json::to_string(&v).expect("json"))
                    .expect("write results");
                0
            }
            Err(e) => {
                eprintln!("ct-diff runtime: {e}");
                2
            }
        },
        _ => {
            eprintln!("usage: ct-diff unpack <image> <out> | inline-asm <src> <kernel> <out> | runtime <script.json> <out.json>");
            2
        }
    };
    std::process::exit(code);
}

/// `translate`: for each PTX file in the JSON list, the CLI's `translate -O`
/// for every target (`pipeline::translate`, module name = file stem): the
/// generated code, the Python-style exception line, or a caught panic.
fn translate_batch(list: &Path) -> Result<Value, String> {
    let files: Vec<String> =
        serde_json::from_str(&std::fs::read_to_string(list).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    std::panic::set_hook(Box::new(|_| {}));
    let mut out = Vec::new();
    for f in files {
        let path = Path::new(&f);
        let src = std::fs::read_to_string(path)
            .map_err(|e| format!("{f}: {e}"))?
            .replace("\r\n", "\n");
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let mut res = serde_json::Map::new();
        for (target, name) in [
            (Target::Vulkan, "vulkan"),
            (Target::Hip, "hip"),
            (Target::Tpu, "tpu"),
        ] {
            let r = std::panic::catch_unwind(|| {
                cuda_translator::pipeline::translate(&src, &stem, target, true)
            });
            let v = match r {
                Ok(Ok(code)) => json!({"ok": true, "out": code}),
                Ok(Err(e)) => json!({"ok": false, "out": e.traceback_line()}),
                Err(p) => {
                    let msg = p
                        .downcast_ref::<&str>()
                        .map(|s| s.to_string())
                        .or_else(|| p.downcast_ref::<String>().cloned())
                        .unwrap_or_default();
                    json!({"ok": null, "out": format!("PANIC: {msg}")})
                }
            };
            res.insert(name.to_string(), v);
        }
        out.push(json!({"file": f, "results": res}));
    }
    Ok(Value::Array(out))
}

fn lib_call(out: &str, r: std::io::Result<cuda_translator::py::PyResult<String>>) -> i32 {
    match r {
        Err(e) => {
            eprintln!("ct-diff: {e}");
            2
        }
        Ok(Ok(text)) => match std::fs::write(out, text.as_bytes()) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("ct-diff: {e}");
                2
            }
        },
        Ok(Err(e)) => {
            println!("{}", e.traceback_line());
            1
        }
    }
}

#[derive(Clone)]
enum Saved {
    Int(Option<i128>),
    Kernel(Option<KernelRef>),
    Host(HostBuf),
}

struct Ctx {
    saved: HashMap<String, Saved>,
}

impl Ctx {
    /// An int operand: a JSON number, `"$name"`, `"$name+N"` or null.
    fn int(&self, v: &Value) -> Result<Option<i128>, String> {
        match v {
            Value::Null => Ok(None),
            Value::Number(n) => n
                .as_i64()
                .map(|x| Some(x as i128))
                .ok_or_else(|| format!("bad int {n}")),
            Value::String(s) => {
                let s = s.strip_prefix('$').ok_or_else(|| format!("bad ref {s}"))?;
                let (name, off) = match s.split_once('+') {
                    Some((n, o)) => (n, o.parse::<i128>().map_err(|e| e.to_string())?),
                    None => (s, 0),
                };
                match self.saved.get(name) {
                    Some(Saved::Int(Some(x))) => Ok(Some(x + off)),
                    Some(Saved::Int(None)) => Ok(None),
                    _ => Err(format!("unknown int ref {name}")),
                }
            }
            other => Err(format!("bad operand {other}")),
        }
    }
    fn u64(&self, v: &Value) -> Result<u64, String> {
        Ok(self.int(v)?.unwrap_or(0) as u64)
    }
    fn stream(&self, v: Option<&Value>) -> Result<Option<u64>, String> {
        Ok(self.int(v.unwrap_or(&Value::Null))?.map(|x| x as u64))
    }
    fn host(&self, v: &Value) -> Result<HostBuf, String> {
        match self.saved.get(v.as_str().unwrap_or("")) {
            Some(Saved::Host(h)) => Ok(h.clone()),
            _ => Err(format!("unknown host buffer {v}")),
        }
    }
    fn save(&mut self, op: &Value, val: Saved) {
        if let Some(name) = op.get("as").and_then(Value::as_str) {
            self.saved.insert(name.to_string(), val);
        }
    }
}

fn dim3(v: &Value) -> Result<Dim3, String> {
    let a = v.as_array().ok_or("dim3 must be an array")?;
    if a.len() != 3 {
        return Err("dim3 needs 3 entries".into());
    }
    let g = |i: usize| {
        a[i].as_i64()
            .map(|x| x as i128)
            .ok_or("dim3 entry must be an int")
    };
    Ok([g(0)?, g(1)?, g(2)?])
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Result<Vec<u8>, String> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| e.to_string()))
        .collect()
}

fn run_script(path: &Path) -> Result<Value, String> {
    let script: Value = serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let target = match script["target"].as_str() {
        Some("vulkan") => Target::Vulkan,
        Some("hip") => Target::Hip,
        Some("tpu") => Target::Tpu,
        other => return Err(format!("bad target {other:?}")),
    };
    let base = path.parent().unwrap_or(Path::new("."));
    let mut drv = Driver::new(target);
    let mut ctx = Ctx {
        saved: HashMap::new(),
    };
    let mut results = Vec::new();
    for op in script["ops"].as_array().ok_or("ops must be an array")? {
        let name = op["op"].as_str().ok_or("op name")?;
        let r: Value = match name {
            "cuInit" => json!([drv.cu_init(0)]),
            "cuDeviceGetCount" => {
                let (c, n) = drv.cu_device_get_count();
                json!([c, n])
            }
            "cuMemAlloc" => {
                let (c, d) = drv.cu_mem_alloc(ctx.int(&op["size"])?.unwrap_or(0));
                ctx.save(op, Saved::Int(Some(d as i128)));
                json!([c, d])
            }
            "cuMemFree" => json!([drv.cu_mem_free(ctx.u64(&op["dptr"])?)]),
            "host" => {
                let size = op["size"].as_u64().ok_or("host size")? as usize;
                ctx.save(op, Saved::Host(Rc::new(RefCell::new(vec![0; size]))));
                json!([])
            }
            "cuMemcpyHtoD" => json!([drv.cu_memcpy_htod(
                ctx.u64(&op["dptr"])?,
                &unhex(op["hex"].as_str().unwrap_or(""))?
            )]),
            "cuMemcpyDtoH" => {
                json!([drv.cu_memcpy_dtoh(&ctx.host(&op["host"])?, ctx.u64(&op["dptr"])?)])
            }
            "cuMemcpyHtoDAsync" => {
                let data = unhex(op["hex"].as_str().unwrap_or(""))?;
                json!([drv.cu_memcpy_htod_async(
                    ctx.u64(&op["dptr"])?,
                    &data,
                    ctx.int(&op["a3"])?,
                    ctx.stream(op.get("a4"))?
                )])
            }
            "cuMemcpyDtoHAsync" => {
                json!([drv.cu_memcpy_dtoh_async(
                    &ctx.host(&op["host"])?,
                    ctx.u64(&op["dptr"])?,
                    ctx.int(&op["a3"])?,
                    ctx.stream(op.get("a4"))?
                )])
            }
            "cuMemcpyDtoD" => json!([drv.cu_memcpy_dtod(
                ctx.u64(&op["dst"])?,
                ctx.u64(&op["src"])?,
                ctx.int(&op["count"])?.unwrap_or(0)
            )]),
            "cuMemcpyDtoDAsync" => json!([drv.cu_memcpy_dtod_async(
                ctx.u64(&op["dst"])?,
                ctx.u64(&op["src"])?,
                ctx.int(&op["count"])?.unwrap_or(0),
                ctx.stream(op.get("stream"))?
            )]),
            "cuMemsetD32" | "cuMemsetD8" => {
                let (d, v, n, s) = (
                    ctx.u64(&op["dptr"])?,
                    ctx.int(&op["value"])?.unwrap_or(0),
                    ctx.int(&op["count"])?.unwrap_or(0),
                    ctx.stream(op.get("stream"))?,
                );
                json!([if name == "cuMemsetD32" {
                    drv.cu_memset_d32(d, v, n, s)
                } else {
                    drv.cu_memset_d8(d, v, n, s)
                }])
            }
            "cuCtxSynchronize" => json!([drv.cu_ctx_synchronize()]),
            "cuStreamCreate" => {
                let (c, s) = drv.cu_stream_create(0);
                ctx.save(op, Saved::Int(Some(s as i128)));
                json!([c, s])
            }
            "cuStreamSynchronize" => {
                json!([drv.cu_stream_synchronize(ctx.stream(op.get("stream"))?)])
            }
            "cuStreamWaitEvent" => json!([
                drv.cu_stream_wait_event(ctx.stream(op.get("stream"))?, ctx.u64(&op["event"])?)
            ]),
            "cuStreamDestroy" => json!([drv.cu_stream_destroy(ctx.stream(op.get("stream"))?)]),
            "cuEventCreate" => {
                let (c, e) = drv.cu_event_create(0);
                ctx.save(op, Saved::Int(Some(e as i128)));
                json!([c, e])
            }
            "cuEventRecord" => {
                json!([drv.cu_event_record(ctx.u64(&op["event"])?, ctx.stream(op.get("stream"))?)])
            }
            "cuEventSynchronize" => json!([drv.cu_event_synchronize(ctx.u64(&op["event"])?)]),
            // Elapsed times are wall-clock; only the return code is comparable.
            "cuEventElapsedTime" => json!([drv
                .cu_event_elapsed_time(ctx.u64(&op["start"])?, ctx.u64(&op["end"])?)
                .0]),
            "cuEventDestroy" => json!([drv.cu_event_destroy(ctx.u64(&op["event"])?)]),
            "cuModuleLoadData" => {
                let bytes = std::fs::read(base.join(op["file"].as_str().ok_or("file")?))
                    .map_err(|e| e.to_string())?;
                let text;
                let image = if op["mode"] == "text" {
                    text = String::from_utf8(bytes).map_err(|e| e.to_string())?;
                    Image::Text(&text)
                } else {
                    Image::Bytes(&bytes)
                };
                match drv.cu_module_load_data(image) {
                    Ok((c, m)) => {
                        ctx.save(op, Saved::Int(m.map(|x| x as i128)));
                        json!([c, m])
                    }
                    Err(e) => {
                        ctx.save(op, Saved::Int(None));
                        json!({"exc": e.traceback_line()})
                    }
                }
            }
            "cuModuleGetFunction" => {
                let (c, k) = drv.cu_module_get_function(
                    ctx.u64(&op["module"])?,
                    op["name"].as_str().unwrap_or(""),
                );
                ctx.save(op, Saved::Kernel(k));
                let kname = k.map(|(m, i)| drv.modules[&m].kernels[i].name.clone());
                json!([c, kname])
            }
            "cuModuleUnload" => json!([drv.cu_module_unload(ctx.u64(&op["module"])?)]),
            "cuModuleGetGlobal" => {
                let (c, d, s) = drv.cu_module_get_global(
                    ctx.u64(&op["module"])?,
                    op["name"].as_str().unwrap_or(""),
                );
                json!([c, d, s])
            }
            "cuLaunchKernel" => {
                let k = match op["kernel"].as_str().and_then(|n| ctx.saved.get(n)) {
                    Some(Saved::Kernel(k)) => *k,
                    _ => None,
                };
                match drv.cu_launch_kernel(
                    k,
                    dim3(&op["grid"])?,
                    dim3(&op["block"])?,
                    false,
                    ctx.stream(op.get("stream"))?,
                ) {
                    Ok(c) => json!([c, drv.last_target_code, drv.qmd.entries.len(), drv.qmd.hits]),
                    Err(e) => json!({"exc": e.traceback_line()}),
                }
            }
            "dumpHost" => json!([hex(&ctx.host(&op["host"])?.borrow())]),
            other => return Err(format!("unknown op {other}")),
        };
        results.push(r);
    }
    let d = drv.dump();
    let state = json!({
        "allocations": d.allocations.iter().map(|(p, s, b)| json!([p, s, hex(b)])).collect::<Vec<_>>(),
        "streams": d.streams.iter().map(|(s, n)| json!([s, n])).collect::<Vec<_>>(),
        "events": d.events.iter().map(|(i, r, c, s, q)| json!([i, r, c, s, q])).collect::<Vec<_>>(),
        "modules": d.modules,
        "qmd_entries": d.qmd_entries,
        "qmd_hits": d.qmd_hits,
        "qmd": d.qmd.iter().map(|(n, b, g, sh, r)| json!([n, b, g, sh, r])).collect::<Vec<_>>(),
    });
    Ok(json!({"results": results, "state": state}))
}
