//! `cuda-translator-rs`: the Rust build of the `cuda-translator` CLI.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(cuda_translator::cli::main_with_args(
        "cuda-translator-rs",
        &args,
    ));
}
