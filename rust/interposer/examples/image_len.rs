//! Print the image length `cuModuleLoadData` infers for each file, next to the
//! file's real length, to check the inference rule against real NVIDIA cubins
//! and fatbins.
//!
//! Each file is copied into a buffer followed by 1 MiB of non-zero filler, so
//! an inference that relied on the data ending (or on a NUL) would show up as
//! a wrong length rather than a lucky right one.

use cuda_translator_interposer::image_bytes;

const FILLER: usize = 1 << 20;

fn main() {
    for path in std::env::args().skip(1) {
        let data = std::fs::read(&path).expect("read input");
        let mut buf = data.clone();
        buf.resize(data.len() + FILLER, 0xAB);
        // SAFETY: the buffer is readable for the file plus FILLER bytes. The
        // inference reads as far as the image's own headers say, so this holds
        // for well-formed inputs (the real binaries this is meant for); a header
        // that claimed more than the file plus FILLER would read past the buffer.
        let inferred = unsafe { image_bytes(buf.as_ptr()) }.len();
        let verdict = if inferred == data.len() {
            "exact"
        } else if inferred > data.len() {
            "overrun"
        } else {
            "short"
        };
        println!("{}\t{}\t{}\t{}", data.len(), inferred, verdict, path);
    }
}
