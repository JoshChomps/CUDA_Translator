//! The `cuda-translator` command line (port of `cuda_translator/cli.py`).
//!
//! Matches the Python CLI's commands, options, exit codes, generated files and
//! console text. Console text is compared against Python running with
//! `COLUMNS=4096` and `PYTHONIOENCODING=utf-8`: `rich` and `argparse` wrap to the
//! terminal width, colour a TTY and change box characters with the encoding,
//! and the port prints the plain, unwrapped form only.

use std::io::Write;
use std::path::Path;

use crate::py::{self, PyErr};
use crate::{pipeline, Target};

/// Python text-mode streams translate `\n` to the platform newline.
pub fn platform_newlines(s: &str) -> String {
    if cfg!(windows) {
        s.replace('\n', "\r\n")
    } else {
        s.to_string()
    }
}

struct Console {
    out: Vec<u8>,
}

impl Console {
    fn line(&mut self, s: &str) {
        self.out
            .extend_from_slice(platform_newlines(&format!("{s}\n")).as_bytes());
    }
    fn raw(&mut self, s: &str) {
        self.out.extend_from_slice(platform_newlines(s).as_bytes());
    }
}

/// Outcome of a CLI run: what goes to stdout and stderr, and the exit code.
pub struct CliResult {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub code: i32,
}

// ---------------------------------------------------------------- pathlib (Windows/POSIX str())

/// `str(Path(s))`.
pub fn py_path_str(s: &str) -> String {
    if !cfg!(windows) {
        if s.is_empty() {
            return ".".into();
        }
        let root = if s.starts_with("//") && !s.starts_with("///") {
            "//"
        } else if s.starts_with('/') {
            "/"
        } else {
            ""
        };
        let parts: Vec<&str> = s
            .split('/')
            .filter(|p| !p.is_empty() && *p != ".")
            .collect();
        let joined = format!("{root}{}", parts.join("/"));
        return if joined.is_empty() {
            ".".into()
        } else {
            joined
        };
    }
    let t = s.replace('/', "\\");
    let (drive, rest) = if let Some(unc) = t.strip_prefix("\\\\") {
        // UNC: \\server\share
        let segs: Vec<&str> = unc.splitn(3, '\\').collect();
        if segs.len() >= 2 && !segs[0].is_empty() && !segs[1].is_empty() {
            let d = format!("\\\\{}\\{}", segs[0], segs[1]);
            let r = if segs.len() == 3 {
                format!("\\{}", segs[2])
            } else {
                String::new()
            };
            (d, r)
        } else {
            (String::new(), t.clone())
        }
    } else if t.len() >= 2 && t.as_bytes()[1] == b':' && t.as_bytes()[0].is_ascii_alphabetic() {
        (t[..2].to_string(), t[2..].to_string())
    } else {
        (String::new(), t.clone())
    };
    let root = if rest.starts_with('\\') { "\\" } else { "" };
    let parts: Vec<&str> = rest
        .split('\\')
        .filter(|p| !p.is_empty() && *p != ".")
        .collect();
    let out = format!("{drive}{root}{}", parts.join("\\"));
    if out.is_empty() {
        ".".into()
    } else {
        out
    }
}

/// `Path(s).name`.
pub fn py_path_name(s: &str) -> String {
    let p = py_path_str(s);
    if p == "." {
        return String::new();
    }
    let sep = if cfg!(windows) { '\\' } else { '/' };
    let last = p.rsplit(sep).next().unwrap_or("");
    if cfg!(windows) && last.len() == 2 && last.ends_with(':') {
        return String::new();
    }
    last.to_string()
}

/// `Path(s).stem`.
pub fn py_path_stem(s: &str) -> String {
    let name = py_path_name(s);
    match name.rfind('.') {
        Some(i) if i > 0 && i < name.len() - 1 => name[..i].to_string(),
        _ => name,
    }
}

/// `open(path, "r", encoding="utf-8").read()`: strict UTF-8 plus universal newlines.
fn read_text(path_arg: &str) -> Result<String, PyErr> {
    let p = Path::new(path_arg);
    if p.is_dir() {
        // What CPython's open() raises for a directory differs by OS.
        #[cfg(windows)]
        let (kind, msg) = ("PermissionError", "[Errno 13] Permission denied");
        #[cfg(not(windows))]
        let (kind, msg) = ("IsADirectoryError", "[Errno 21] Is a directory");
        return Err(PyErr::new(
            kind,
            format!("{msg}: {}", py::repr_str(&py_path_str(path_arg))),
        ));
    }
    let bytes = std::fs::read(p).map_err(|e| PyErr::new("OSError", e.to_string()))?;
    let text = crate::frontend::fatbin::decode_utf8_strict(&bytes)?;
    Ok(text.replace("\r\n", "\n").replace('\r', "\n"))
}

// ---------------------------------------------------------------- argparse emulation

const MAIN_USAGE: &str = "usage: {prog} [-h] {translate,inspect} ...";
const TRANSLATE_USAGE: &str = "usage: {prog} translate [-h] [--target {vulkan,hip,tpu}] [--output OUTPUT] [--optimize] [--no-opt] input";
const INSPECT_USAGE: &str = "usage: {prog} inspect [-h] input";
const MAIN_HELP: &str = "usage: {prog} [-h] {translate,inspect} ...

CUDA_Translator: Cross-Architecture GPU Translation Layer

positional arguments:
  {translate,inspect}
    translate          Translate PTX kernel to target architecture
    inspect            Inspect Neutral IR from a PTX file

options:
  -h, --help           show this help message and exit
";
const TRANSLATE_HELP: &str = "usage: {prog} translate [-h] [--target {vulkan,hip,tpu}] [--output OUTPUT] [--optimize] [--no-opt] input

positional arguments:
  input                 Path to input .ptx file

options:
  -h, --help            show this help message and exit
  --target {vulkan,hip,tpu}, -t {vulkan,hip,tpu}
                        Target architecture backend (vulkan, hip, tpu)
  --output OUTPUT, -o OUTPUT
                        Output file path (default: stdout)
  --optimize, -O        Enable speed and throughput optimization passes (default: enabled)
  --no-opt              Disable speed optimization passes
";
const INSPECT_HELP: &str = "usage: {prog} inspect [-h] input

positional arguments:
  input       Path to input .ptx file

options:
  -h, --help  show this help message and exit
";

enum Parsed {
    Translate {
        input: String,
        target: Target,
        output: Option<String>,
        optimize: bool,
    },
    Inspect {
        input: String,
    },
}

enum ArgOutcome {
    Run(Parsed),
    /// Text for stdout, exit 0 (help).
    Help(String),
    /// (usage, prog-for-error, message), exit 2.
    Error(String, String, String),
}

fn looks_negative_number(s: &str) -> bool {
    let b = s.strip_prefix('-').unwrap_or("");
    if b.is_empty() {
        return false;
    }
    if b.chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    match b.split_once('.') {
        Some((i, f)) => {
            i.chars().all(|c| c.is_ascii_digit())
                && !f.is_empty()
                && f.chars().all(|c| c.is_ascii_digit())
        }
        None => false,
    }
}

fn is_optionish(s: &str) -> bool {
    s.starts_with('-') && s != "-" && !looks_negative_number(s)
}

fn parse_args(prog: &str, args: &[String]) -> ArgOutcome {
    let main_usage = MAIN_USAGE.replace("{prog}", prog);
    let err_main = |msg: String| ArgOutcome::Error(main_usage.clone(), prog.to_string(), msg);
    let mut extras: Vec<String> = Vec::new();
    let mut i = 0;
    let mut command: Option<String> = None;
    while i < args.len() {
        let a = &args[i];
        if a == "--" {
            i += 1;
            if i < args.len() {
                command = Some(args[i].clone());
                i += 1;
            }
            break;
        }
        if is_optionish(a) {
            let (name, val) = match a.split_once('=') {
                Some((n, v)) if a.starts_with("--") => (n, Some(v)),
                _ => (a.as_str(), None),
            };
            let is_help_long =
                name.starts_with("--") && name.len() > 2 && "--help".starts_with(name);
            if is_help_long || a.starts_with("-h") {
                let explicit = if is_help_long {
                    val.map(str::to_string)
                } else {
                    Some(a[2..].to_string()).filter(|t| !t.is_empty())
                };
                if let Some(v) = explicit {
                    return err_main(format!(
                        "argument -h/--help: ignored explicit argument {}",
                        py::repr_str(&v)
                    ));
                }
                return ArgOutcome::Help(MAIN_HELP.replace("{prog}", prog));
            }
            extras.push(a.clone());
            i += 1;
            continue;
        }
        command = Some(a.clone());
        i += 1;
        break;
    }
    let Some(cmd) = command else {
        return err_main("the following arguments are required: command".into());
    };
    if cmd != "translate" && cmd != "inspect" {
        return err_main(format!(
            "argument command: invalid choice: {} (choose from 'translate', 'inspect')",
            py::repr_str(&cmd)
        ));
    }
    let sub_prog = format!("{prog} {cmd}");
    let sub_usage = if cmd == "translate" {
        TRANSLATE_USAGE
    } else {
        INSPECT_USAGE
    }
    .replace("{prog}", prog);
    let err_sub = |msg: String| ArgOutcome::Error(sub_usage.clone(), sub_prog.clone(), msg);
    let longs: &[&str] = if cmd == "translate" {
        &["--help", "--target", "--output", "--optimize", "--no-opt"]
    } else {
        &["--help"]
    };
    let short = |c: char| -> Option<&'static str> {
        match (c, cmd.as_str()) {
            ('h', _) => Some("--help"),
            ('t', "translate") => Some("--target"),
            ('o', "translate") => Some("--output"),
            ('O', "translate") => Some("--optimize"),
            _ => None,
        }
    };
    let display = |canon: &str| match canon {
        "--help" => "-h/--help",
        "--target" => "--target/-t",
        "--output" => "--output/-o",
        "--optimize" => "--optimize/-O",
        _ => "--no-opt",
    };
    let mut input: Option<String> = None;
    let mut target = Target::Vulkan;
    let mut output: Option<String> = None;
    let mut optimize = true;
    let mut queue: std::collections::VecDeque<String> = args[i..].iter().cloned().collect();
    let mut positional_only = false;
    while let Some(a) = queue.pop_front() {
        if !positional_only && a == "--" {
            positional_only = true;
            continue;
        }
        if positional_only || !is_optionish(&a) {
            if input.is_none() {
                input = Some(a);
            } else {
                extras.push(a);
            }
            continue;
        }
        // (canonical option, explicit value, is a short-option cluster)
        let (canon, explicit, cluster): (&str, Option<String>, bool) =
            if let Some(body) = a.strip_prefix("--") {
                let (name, val) = match body.split_once('=') {
                    Some((n, v)) => (format!("--{n}"), Some(v.to_string())),
                    None => (a.clone(), None),
                };
                let matches: Vec<&str> = longs
                    .iter()
                    .copied()
                    .filter(|l| l.starts_with(name.as_str()))
                    .collect();
                match longs.iter().find(|l| **l == name) {
                    Some(e) => (*e, val, false),
                    None if matches.len() == 1 => (matches[0], val, false),
                    None if matches.is_empty() => {
                        extras.push(a);
                        continue;
                    }
                    None => {
                        return err_sub(format!(
                            "ambiguous option: {name} could match {}",
                            matches.join(", ")
                        ))
                    }
                }
            } else {
                let c = a.chars().nth(1).unwrap_or(' ');
                let tail: String = a.chars().skip(2).collect();
                match short(c) {
                    Some(canon) => (canon, if tail.is_empty() { None } else { Some(tail) }, true),
                    None => {
                        extras.push(a);
                        continue;
                    }
                }
            };
        match canon {
            "--target" | "--output" => {
                let value = match explicit {
                    Some(v) => v,
                    None => match queue.front() {
                        Some(n) if !is_optionish(n) && n != "--" => {
                            queue.pop_front().expect("front exists")
                        }
                        _ => {
                            return err_sub(format!(
                                "argument {}: expected one argument",
                                display(canon)
                            ))
                        }
                    },
                };
                if canon == "--target" {
                    target = match value.as_str() {
                        "vulkan" => Target::Vulkan,
                        "hip" => Target::Hip,
                        "tpu" => Target::Tpu,
                        _ => {
                            return err_sub(format!(
                                "argument --target/-t: invalid choice: {} (choose from 'vulkan', 'hip', 'tpu')",
                                py::repr_str(&value)
                            ))
                        }
                    };
                } else {
                    output = Some(value);
                }
            }
            _ => {
                // Flags (--help, --optimize, --no-opt). In a short cluster like `-Ox`
                // the rest must itself be a short option, else argparse rejects it.
                if let Some(v) = explicit {
                    let next_ok = cluster && v.chars().next().and_then(short).is_some();
                    if !next_ok {
                        return err_sub(format!(
                            "argument {}: ignored explicit argument {}",
                            display(canon),
                            py::repr_str(&v)
                        ));
                    }
                    queue.push_front(format!("-{v}"));
                }
                match canon {
                    "--help" => {
                        let h = if cmd == "translate" {
                            TRANSLATE_HELP
                        } else {
                            INSPECT_HELP
                        };
                        return ArgOutcome::Help(h.replace("{prog}", prog));
                    }
                    "--optimize" => optimize = true,
                    _ => optimize = false,
                }
            }
        }
    }
    finish(prog, &cmd, input, target, output, optimize, extras)
}

fn finish(
    prog: &str,
    cmd: &str,
    input: Option<String>,
    target: Target,
    output: Option<String>,
    optimize: bool,
    extras: Vec<String>,
) -> ArgOutcome {
    let Some(input) = input else {
        let usage = if cmd == "translate" {
            TRANSLATE_USAGE
        } else {
            INSPECT_USAGE
        }
        .replace("{prog}", prog);
        return ArgOutcome::Error(
            usage,
            format!("{prog} {cmd}"),
            "the following arguments are required: input".into(),
        );
    };
    if !extras.is_empty() {
        return ArgOutcome::Error(
            MAIN_USAGE.replace("{prog}", prog),
            prog.to_string(),
            format!("unrecognized arguments: {}", extras.join(" ")),
        );
    }
    ArgOutcome::Run(if cmd == "translate" {
        Parsed::Translate {
            input,
            target,
            output,
            optimize,
        }
    } else {
        Parsed::Inspect { input }
    })
}

// ---------------------------------------------------------------- commands

fn cmd_translate(
    con: &mut Console,
    input: &str,
    target: Target,
    output: Option<&str>,
    optimize: bool,
) -> Result<i32, PyErr> {
    if !Path::new(input).exists() {
        con.line(&format!(
            "Error: Input file '{}' not found.",
            py_path_str(input)
        ));
        return Ok(1);
    }
    let source = read_text(input)?;
    con.line(&format!(
        "Parsing PTX: {} ({} bytes)...",
        py_path_name(input),
        source.chars().count()
    ));
    let mut module = pipeline::parse(&source, &py_path_stem(input))?;
    let names: Vec<String> = module.kernels.iter().map(|k| k.name.clone()).collect();
    con.line(&format!("Ingested Kernels: {}", py::repr_str_list(&names)));
    let code = pipeline::transform_and_emit(&mut module, target, optimize, |step| con.line(step))?;
    match output {
        Some(out) => {
            let p = Path::new(out);
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| PyErr::new("OSError", e.to_string()))?;
                }
            }
            std::fs::write(p, platform_newlines(&code))
                .map_err(|e| PyErr::new("OSError", e.to_string()))?;
            con.line(&format!(
                "Successfully generated target code: {}",
                py_path_str(out)
            ));
        }
        None => con.raw(&format!("{code}\n")),
    }
    Ok(0)
}

fn cmd_inspect(con: &mut Console, input: &str) -> Result<i32, PyErr> {
    if !Path::new(input).exists() {
        con.line(&format!(
            "Error: Input file '{}' not found.",
            py_path_str(input)
        ));
        return Ok(1);
    }
    let source = read_text(input)?;
    let module = pipeline::parse(&source, &py_path_stem(input))?;
    let headers = [
        "Kernel Name",
        "Parameters",
        "Basic Blocks",
        "Instruction Count",
        "Shared Memory",
    ];
    let mut rows: Vec<Vec<String>> = Vec::new();
    for k in &module.kernels {
        let total: usize = k.blocks.iter().map(|b| b.instructions.len()).sum();
        let params: Vec<String> = k.params.iter().map(|p| p.to_string()).collect();
        let shared: Vec<String> = k
            .shared_allocs
            .iter()
            .map(|a| format!("{}[{}]", a.name, a.count))
            .collect();
        let shared = if shared.is_empty() {
            "None".to_string()
        } else {
            shared.join(", ")
        };
        rows.push(vec![
            k.name.clone(),
            params.join(", "),
            k.blocks.len().to_string(),
            total.to_string(),
            shared,
        ]);
    }
    for l in render_table(
        &format!("CUDA_Translator IR Module: {}", module.name),
        &headers,
        &rows,
    ) {
        con.line(&l);
    }
    Ok(0)
}

// ---------------------------------------------------------------- rich Table emulation

struct BoxChars {
    top: [char; 4],
    head: char,
    head_sep: [char; 4],
    body: char,
    bottom: [char; 4],
}

fn box_chars() -> BoxChars {
    if cfg!(windows) {
        // rich substitutes HEAVY_HEAD with SQUARE on a legacy Windows console / pipe.
        BoxChars {
            top: ['┌', '─', '┬', '┐'],
            head: '│',
            head_sep: ['├', '─', '┼', '┤'],
            body: '│',
            bottom: ['└', '─', '┴', '┘'],
        }
    } else {
        BoxChars {
            top: ['┏', '━', '┳', '┓'],
            head: '┃',
            head_sep: ['┡', '━', '╇', '┩'],
            body: '│',
            bottom: ['└', '─', '┴', '┘'],
        }
    }
}

fn cell_len(s: &str) -> usize {
    s.chars().count()
}

/// rich `divide_line` + centre justification of the table title.
fn wrap_center(text: &str, width: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    // words: r"\s*\S+\s*"
    let mut words: Vec<(usize, String)> = Vec::new();
    let mut p = 0;
    while p < chars.len() {
        let start = p;
        while p < chars.len() && chars[p].is_whitespace() {
            p += 1;
        }
        if p >= chars.len() {
            break;
        }
        while p < chars.len() && !chars[p].is_whitespace() {
            p += 1;
        }
        while p < chars.len() && chars[p].is_whitespace() {
            p += 1;
        }
        words.push((start, chars[start..p].iter().collect()));
    }
    let mut breaks: Vec<usize> = Vec::new();
    let mut offset = 0usize;
    for (start, word) in &words {
        let wlen = cell_len(word.trim_end());
        let remaining = width.saturating_sub(offset);
        if remaining >= wlen {
            offset += cell_len(word);
        } else if wlen > width {
            let wc: Vec<char> = word.chars().collect();
            let chunks: Vec<String> = wc
                .chunks(width.max(1))
                .map(|c| c.iter().collect())
                .collect();
            let mut s = *start;
            for (ci, chunk) in chunks.iter().enumerate() {
                if s > 0 {
                    breaks.push(s);
                }
                if ci + 1 == chunks.len() {
                    offset = cell_len(chunk);
                } else {
                    s += chunk.chars().count();
                }
            }
        } else {
            breaks.push(*start);
            offset = cell_len(word);
        }
    }
    let mut lines = Vec::new();
    let mut prev = 0;
    for b in breaks.iter().copied().chain(std::iter::once(chars.len())) {
        if b < prev {
            continue;
        }
        lines.push(chars[prev..b].iter().collect::<String>());
        prev = b;
    }
    lines
        .into_iter()
        .map(|l| {
            let l = l.trim_end().to_string();
            let len = cell_len(&l);
            let left = width.saturating_sub(len) / 2;
            let right = width.saturating_sub(len + left);
            format!("{}{}{}", " ".repeat(left), l, " ".repeat(right))
        })
        .collect()
}

fn render_table(title: &str, headers: &[&str], rows: &[Vec<String>]) -> Vec<String> {
    let bc = box_chars();
    let widths: Vec<usize> = (0..headers.len())
        .map(|c| {
            rows.iter()
                .map(|r| cell_len(&r[c]))
                .chain([cell_len(headers[c])])
                .max()
                .unwrap_or(0)
                + 2
        })
        .collect();
    let table_width = widths.iter().sum::<usize>() + widths.len() + 1;
    let rule = |c: [char; 4]| {
        let mut s = String::new();
        s.push(c[0]);
        for (i, w) in widths.iter().enumerate() {
            s.push_str(&c[1].to_string().repeat(*w));
            s.push(if i + 1 == widths.len() { c[3] } else { c[2] });
        }
        s
    };
    let row = |cells: &[String], v: char| {
        let mut s = String::new();
        s.push(v);
        for (i, w) in widths.iter().enumerate() {
            let c = &cells[i];
            s.push(' ');
            s.push_str(c);
            s.push_str(&" ".repeat(w - 2 - cell_len(c)));
            s.push(' ');
            s.push(v);
        }
        s
    };
    let mut out = wrap_center(title, table_width);
    out.push(rule(bc.top));
    let hdr: Vec<String> = headers.iter().map(|h| h.to_string()).collect();
    out.push(row(&hdr, bc.head));
    // rich prints the header separator even when the table has no rows.
    out.push(rule(bc.head_sep));
    for r in rows {
        out.push(row(r, bc.body));
    }
    out.push(rule(bc.bottom));
    out
}

// ---------------------------------------------------------------- entry point

/// Run the CLI with `args` (without the program name) and collect its output.
pub fn run(prog: &str, args: &[String]) -> CliResult {
    let mut con = Console { out: Vec::new() };
    let mut stderr = Vec::new();
    let code = match parse_args(prog, args) {
        ArgOutcome::Help(text) => {
            con.raw(&text);
            0
        }
        ArgOutcome::Error(usage, eprog, msg) => {
            stderr.extend_from_slice(
                platform_newlines(&format!("{usage}\n{eprog}: error: {msg}\n")).as_bytes(),
            );
            2
        }
        ArgOutcome::Run(p) => {
            let res = match &p {
                Parsed::Translate {
                    input,
                    target,
                    output,
                    optimize,
                } => cmd_translate(&mut con, input, *target, output.as_deref(), *optimize),
                Parsed::Inspect { input } => cmd_inspect(&mut con, input),
            };
            match res {
                Ok(c) => c,
                Err(e) => {
                    stderr.extend_from_slice(
                        platform_newlines(&format!("{}\n", e.traceback_line())).as_bytes(),
                    );
                    1
                }
            }
        }
    };
    CliResult {
        stdout: con.out,
        stderr,
        code,
    }
}

/// Binary entry point: run, write both streams, return the exit code.
pub fn main_with_args(prog: &str, args: &[String]) -> i32 {
    let r = run(prog, args);
    let _ = std::io::stdout().write_all(&r.stdout);
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().write_all(&r.stderr);
    r.code
}
