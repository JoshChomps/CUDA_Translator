//! The three small normalization passes: warp-to-wavefront
//! (`warp_to_wavefront.py`), LDS bank padding (`lds_normalizer.py`) and matrix
//! routing (`matrix_accelerator.py`).

use indexmap::IndexMap;

use crate::ir::inst::InstKind;
use crate::ir::module::Module;
use crate::ir::types::{AddressSpace, Type, B64, F32};

/// `WarpToWavefrontPass(target_wavefront_size, enable_dual_warp_coalescing=False)`.
pub fn warp_to_wavefront(module: &mut Module, target_wavefront_size: i64) {
    for k in module.kernels.iter_mut() {
        k.wavefront_size = target_wavefront_size;
        // No half-wavefront mask: `if ((tid_x % 64) >= 32) return;` dropped
        // threads 32..63 of every 64, so a block of 64 did half its work.
        // Warp-level shuffles already stay within 32-lane segments (width 32).
        k.masked_half_wavefront = false;
        k.dual_warp_coalesced = false;
        for b in k.blocks.iter_mut() {
            for inst in b.instructions.iter_mut() {
                match &mut inst.kind {
                    InstKind::Shuffle { width, .. }
                        if target_wavefront_size == 64 || target_wavefront_size == 32 =>
                    {
                        *width = 32;
                    }
                    InstKind::Ballot { width, dest, .. } if target_wavefront_size == 64 => {
                        *width = 64;
                        k.registers.insert(dest.clone(), Type::Prim(B64));
                    }
                    _ => {}
                }
            }
        }
    }
}

/// `LDSNormalizerPass(target_bank_count=32, pad_elements_per_stride=1)`.
pub fn lds_normalize(module: &mut Module) {
    const BANKS: i128 = 32;
    const PAD: i128 = 1;
    for k in module.kernels.iter_mut() {
        let mut padded: IndexMap<String, i128> = IndexMap::new();
        for a in k.shared_allocs.iter_mut() {
            if a.space == AddressSpace::Shared && a.count > 0 && a.count.rem_euclid(BANKS) == 0 {
                let rows = a.count.div_euclid(BANKS);
                a.count += rows * PAD;
                padded.insert(a.name.clone(), PAD);
            }
        }
        if padded.is_empty() {
            continue;
        }
        for b in k.blocks.iter_mut() {
            for inst in b.instructions.iter_mut() {
                match &mut inst.kind {
                    InstKind::Load {
                        space: AddressSpace::Shared,
                        ptr,
                        data_type,
                        offset,
                        ..
                    }
                    | InstKind::Store {
                        space: AddressSpace::Shared,
                        ptr,
                        data_type,
                        offset,
                        ..
                    } => {
                        if let Some(&pad) = padded.get(ptr.as_str()) {
                            let elem_bytes =
                                std::cmp::max(1, data_type.bitwidth_or(32).div_euclid(8));
                            let stride = BANKS * elem_bytes;
                            if *offset >= stride && stride > 0 {
                                let rows = offset.div_euclid(stride);
                                *offset += rows * pad * elem_bytes;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

/// `MatrixAcceleratorPass(target_backend, tile 16x16x16)`.
pub fn matrix_accelerate(module: &mut Module) {
    const T: i128 = 16;
    for k in module.kernels.iter_mut() {
        for b in k.blocks.iter() {
            for inst in b.instructions.iter() {
                match &inst.kind {
                    InstKind::CoopLoad {
                        dest_frag,
                        role,
                        element_type,
                        rows,
                        cols,
                        ..
                    } => {
                        let (r, c) = if (*rows, *cols) != (16, 16) {
                            (*rows, *cols)
                        } else {
                            (T, T)
                        };
                        let elem = element_type
                            .as_prim()
                            .expect("parser always stores a primitive fragment type");
                        k.registers.insert(
                            dest_frag.clone(),
                            Type::CoopMatrix {
                                elem,
                                rows: r,
                                cols: c,
                                role: role.clone(),
                            },
                        );
                    }
                    InstKind::CoopMma {
                        dest_frag,
                        frag_a,
                        frag_b,
                        ..
                    } => {
                        let rows = match k.registers.get(frag_a) {
                            Some(Type::CoopMatrix { rows, .. }) => *rows,
                            _ => T,
                        };
                        let cols = match k.registers.get(frag_b) {
                            Some(Type::CoopMatrix { cols, .. }) => *cols,
                            _ => T,
                        };
                        k.registers.insert(
                            dest_frag.clone(),
                            Type::CoopMatrix {
                                elem: F32,
                                rows,
                                cols,
                                role: "accumulator".to_string(),
                            },
                        );
                    }
                    _ => {}
                }
            }
        }
    }
}
