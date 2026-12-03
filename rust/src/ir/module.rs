//! Module / kernel containers (port of `cuda_translator/ir/module.py`).
//!
//! Python dicts keep insertion order and are used that way (register
//! declarations are emitted in dict order), so every dict is an `IndexMap`.

use indexmap::IndexMap;

use super::inst::{Alloca, Inst};
use super::types::{AddressSpace, Type};

/// `(const_allocs, const_data)` of a body that has them.
pub type ConstTarget<'a> = (&'a mut Vec<Alloca>, &'a mut IndexMap<String, Vec<u8>>);

#[derive(Debug, Clone, PartialEq)]
pub struct KernelParam {
    pub name: String,
    pub data_type: Type,
    pub is_pointer: bool,
    pub pointee_type: Option<Type>,
    pub space: AddressSpace,
}

impl KernelParam {
    pub fn new(name: String, data_type: Type, is_pointer: bool) -> Self {
        KernelParam {
            name,
            data_type,
            is_pointer,
            pointee_type: None,
            space: AddressSpace::Global,
        }
    }
}

impl std::fmt::Display for KernelParam {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let elem = match (&self.pointee_type, self.is_pointer) {
            (Some(p), true) => p,
            _ => &self.data_type,
        };
        let suffix = if self.is_pointer { "*" } else { "" };
        write!(f, "{elem}{suffix} {}", self.name)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BasicBlock {
    pub label: String,
    pub instructions: Vec<Inst>,
}

impl BasicBlock {
    pub fn new(label: impl Into<String>) -> Self {
        BasicBlock {
            label: label.into(),
            instructions: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeviceFunction {
    pub name: String,
    pub ret_params: Vec<KernelParam>,
    pub params: Vec<KernelParam>,
    pub blocks: Vec<BasicBlock>,
    pub shared_allocs: Vec<Alloca>,
    pub local_allocs: Vec<Alloca>,
    pub registers: IndexMap<String, Type>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Kernel {
    pub name: String,
    pub params: Vec<KernelParam>,
    pub blocks: Vec<BasicBlock>,
    pub shared_allocs: Vec<Alloca>,
    pub local_allocs: Vec<Alloca>,
    pub const_allocs: Vec<Alloca>,
    pub const_data: IndexMap<String, Vec<u8>>,
    pub global_allocs: Vec<Alloca>,
    pub global_data: IndexMap<String, Vec<u8>>,
    pub registers: IndexMap<String, Type>,
    pub wavefront_size: i64,
    pub masked_half_wavefront: bool,
    pub dual_warp_coalesced: bool,
}

impl Kernel {
    pub fn new(name: String) -> Self {
        Kernel {
            name,
            params: Vec::new(),
            blocks: Vec::new(),
            shared_allocs: Vec::new(),
            local_allocs: Vec::new(),
            const_allocs: Vec::new(),
            const_data: IndexMap::new(),
            global_allocs: Vec::new(),
            global_data: IndexMap::new(),
            registers: IndexMap::new(),
            wavefront_size: 32,
            masked_half_wavefront: false,
            dual_warp_coalesced: false,
        }
    }
}

/// Shared shape of `Kernel` and `DeviceFunction` used by the body parser.
pub trait Body {
    fn blocks_mut(&mut self) -> &mut Vec<BasicBlock>;
    fn registers_mut(&mut self) -> &mut IndexMap<String, Type>;
    fn shared_allocs_mut(&mut self) -> &mut Vec<Alloca>;
    fn local_allocs_mut(&mut self) -> &mut Vec<Alloca>;
    /// `None` for `DeviceFunction`, which has no `const_allocs` attribute.
    fn const_target(&mut self) -> Option<ConstTarget<'_>>;

    /// `get_or_create_block(label)`: index of the block with that label.
    fn get_or_create_block(&mut self, label: &str) -> usize {
        let blocks = self.blocks_mut();
        // The Python map is rebuilt from the block list (last label wins).
        if let Some(i) = blocks.iter().rposition(|b| b.label == label) {
            return i;
        }
        blocks.push(BasicBlock::new(label));
        blocks.len() - 1
    }
}

impl Body for Kernel {
    fn blocks_mut(&mut self) -> &mut Vec<BasicBlock> {
        &mut self.blocks
    }
    fn registers_mut(&mut self) -> &mut IndexMap<String, Type> {
        &mut self.registers
    }
    fn shared_allocs_mut(&mut self) -> &mut Vec<Alloca> {
        &mut self.shared_allocs
    }
    fn local_allocs_mut(&mut self) -> &mut Vec<Alloca> {
        &mut self.local_allocs
    }
    fn const_target(&mut self) -> Option<ConstTarget<'_>> {
        Some((&mut self.const_allocs, &mut self.const_data))
    }
}

impl Body for DeviceFunction {
    fn blocks_mut(&mut self) -> &mut Vec<BasicBlock> {
        &mut self.blocks
    }
    fn registers_mut(&mut self) -> &mut IndexMap<String, Type> {
        &mut self.registers
    }
    fn shared_allocs_mut(&mut self) -> &mut Vec<Alloca> {
        &mut self.shared_allocs
    }
    fn local_allocs_mut(&mut self) -> &mut Vec<Alloca> {
        &mut self.local_allocs
    }
    fn const_target(&mut self) -> Option<ConstTarget<'_>> {
        None
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Module {
    pub name: String,
    pub kernels: Vec<Kernel>,
    pub functions: IndexMap<String, DeviceFunction>,
    pub shared_allocs: Vec<Alloca>,
    pub const_allocs: Vec<Alloca>,
    pub const_data: IndexMap<String, Vec<u8>>,
    pub global_allocs: Vec<Alloca>,
    pub global_data: IndexMap<String, Vec<u8>>,
}

impl Module {
    pub fn new(name: impl Into<String>) -> Self {
        Module {
            name: name.into(),
            kernels: Vec::new(),
            functions: IndexMap::new(),
            shared_allocs: Vec::new(),
            const_allocs: Vec::new(),
            const_data: IndexMap::new(),
            global_allocs: Vec::new(),
            global_data: IndexMap::new(),
        }
    }

    pub fn add_kernel(&mut self, mut kernel: Kernel) {
        for sa in &self.shared_allocs {
            if !kernel.shared_allocs.iter().any(|e| e.name == sa.name) {
                kernel.shared_allocs.push(sa.clone());
            }
        }
        for ca in &self.const_allocs {
            if !kernel.const_allocs.iter().any(|e| e.name == ca.name) {
                kernel.const_allocs.push(ca.clone());
            }
        }
        for (k, v) in &self.const_data {
            kernel
                .const_data
                .entry(k.clone())
                .or_insert_with(|| v.clone());
        }
        for ga in &self.global_allocs {
            if !kernel.global_allocs.iter().any(|e| e.name == ga.name) {
                kernel.global_allocs.push(ga.clone());
            }
        }
        for (k, v) in &self.global_data {
            kernel
                .global_data
                .entry(k.clone())
                .or_insert_with(|| v.clone());
        }
        self.kernels.push(kernel);
    }

    pub fn add_function(&mut self, func: DeviceFunction) {
        self.functions.insert(func.name.clone(), func);
    }
}
