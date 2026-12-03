//! The image length `cuModuleLoadData` infers for an ELF image, on the layout
//! real ptxas cubins have: sections, then the section header table, then the
//! program header table at the very end, and a NOBITS section (shared memory)
//! whose size takes no file space. The `image_len` example checks the same rule
//! on real cubins.

use cuda_translator_interposer::image_bytes;

fn put(b: &mut [u8], at: usize, v: &[u8]) {
    b[at..at + v.len()].copy_from_slice(v);
}

/// An ELF64 image: 64-byte header, `data` bytes of section data, then the
/// section header table, then the program header table.
fn cubin_like(data: usize, nobits_size: u64) -> Vec<u8> {
    let shoff = 64 + data;
    let shnum = 3usize; // null, .text (PROGBITS), .nv.shared (NOBITS)
    let phoff = shoff + 64 * shnum;
    let phnum = 2usize;
    let total = phoff + 56 * phnum;
    let mut b = vec![0u8; total];
    put(&mut b, 0, b"\x7fELF\x02\x01\x01");
    put(&mut b, 32, &(phoff as u64).to_le_bytes());
    put(&mut b, 40, &(shoff as u64).to_le_bytes());
    put(&mut b, 54, &56u16.to_le_bytes());
    put(&mut b, 56, &(phnum as u16).to_le_bytes());
    put(&mut b, 58, &64u16.to_le_bytes());
    put(&mut b, 60, &(shnum as u16).to_le_bytes());
    // .text: PROGBITS covering the data.
    let s1 = shoff + 64;
    put(&mut b, s1 + 4, &1u32.to_le_bytes());
    put(&mut b, s1 + 24, &64u64.to_le_bytes());
    put(&mut b, s1 + 32, &(data as u64).to_le_bytes());
    // .nv.shared: NOBITS "at" the section table with a large size.
    let s2 = shoff + 128;
    put(&mut b, s2 + 4, &8u32.to_le_bytes());
    put(&mut b, s2 + 24, &(shoff as u64).to_le_bytes());
    put(&mut b, s2 + 32, &nobits_size.to_le_bytes());
    // One segment covering the program header table itself (PT_PHDR-like).
    put(&mut b, phoff + 8, &(phoff as u64).to_le_bytes());
    put(&mut b, phoff + 32, &((56 * phnum) as u64).to_le_bytes());
    b
}

fn inferred(image: &[u8]) -> usize {
    let mut buf = image.to_vec();
    buf.resize(image.len() + 65536, 0xAB);
    // SAFETY: the buffer covers every offset the image's headers name.
    unsafe { image_bytes(buf.as_ptr()) }.len()
}

#[test]
fn elf_length_includes_program_headers_at_the_end() {
    let img = cubin_like(1000, 0);
    assert_eq!(inferred(&img), img.len());
}

#[test]
fn elf_length_ignores_nobits_sizes() {
    let img = cubin_like(1000, 4096);
    assert_eq!(inferred(&img), img.len());
}

#[test]
fn nul_terminated_ptx_text() {
    let mut img = b".version 7.8\n.target sm_89\n".to_vec();
    let n = img.len();
    img.push(0);
    img.extend_from_slice(b"garbage after the terminator");
    // SAFETY: NUL-terminated within the buffer.
    assert_eq!(unsafe { image_bytes(img.as_ptr()) }.len(), n);
}
