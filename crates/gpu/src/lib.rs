//! GPU backend (phase 4) on wgpu: Vulkan, Metal, DirectX 12. Runs owlore_core's transformer with
//! weights stored as f32, f16, or Q8/Q4 blocks dequantized inside the kernels, and trains LoRA adapters on such a
//! frozen base (QLoRA for Q4).
mod gpu;
mod model;
pub mod pc;
mod quant;
mod train;

pub use gpu::{groups, AdamW, Gpu, Op};
pub use model::{GpuModel, CTX};
pub use quant::{f16_bits, f16_val, pack, unpack, WFmt};
pub use train::{train, GpuTrainer};

pub type Res<T> = Result<T, String>;
