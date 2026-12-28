//! The wgpu device, the compiled kernels and small helpers to make buffers and run them.
use crate::Res;
use std::collections::HashMap;
use wgpu::util::DeviceExt;

const SRC: &str = include_str!("kernels.wgsl");
const FMTS: [&str; 4] = ["f32", "f16", "q8", "q4"];

pub struct Gpu { pub device: wgpu::Device, pub queue: wgpu::Queue, pub info: wgpu::AdapterInfo, pipes: HashMap<String, wgpu::ComputePipeline> }

/// One kernel launch with its bindings fixed at load time.
pub struct Op { pipe: wgpu::ComputePipeline, bg: wgpu::BindGroup, groups: (u32, u32) }

/// Workgroups (256 threads each) for `n` elements, spilling into y past the 65535 limit.
pub fn groups(n: usize) -> (u32, u32) { let g = n.div_ceil(256) as u32; if g <= 65535 { (g, 1) } else { (65535, g.div_ceil(65535)) } }

fn section<'a>(name: &str) -> &'a str {
    SRC.split("// ---- ").find_map(|s| s.strip_prefix(name).filter(|r| r.starts_with(['\n', '\r']))).unwrap_or_else(|| panic!("kernel {name} missing"))
}

impl Gpu {
    /// The first hardware adapter, else wgpu's software fallback (WARP on DX12).
    pub fn new() -> Res<Gpu> {
        let inst = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let opt = |fallback| wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, force_fallback_adapter: fallback, ..Default::default() };
        let adapter = pollster::block_on(inst.request_adapter(&opt(false))).or_else(|_| pollster::block_on(inst.request_adapter(&opt(true)))).map_err(|e| format!("no GPU adapter: {e}"))?;
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() })).map_err(|e| format!("GPU device: {e}"))?;
        let mut names: Vec<String> = ["rms", "add", "rope", "attn", "gate", "adamw", "rmsr", "rmsb", "ropet", "bias", "softmax", "smb", "glu", "glub", "ce", "sumsq", "sumz"].map(String::from).to_vec();
        for f in FMTS { for k in ["mv", "embed", "mm", "gather"] { names.push(format!("{k}_{f}")) } }
        let pipes = names.into_iter().map(|n| {
            let body = match n.split_once('_') { Some((k, f)) if FMTS.contains(&f) => format!("{}{}", section(&format!("fmt_{f}")), section(k)), _ => section(&n).to_string() };
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(&n), source: wgpu::ShaderSource::Wgsl(format!("{}{body}", section("common")).into()) });
            let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(&n), layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
            (n, p)
        }).collect();
        Ok(Gpu { device, queue, info, pipes })
    }

    pub fn describe(&self) -> String { format!("{} ({:?}, {:?})", self.info.name, self.info.backend, self.info.device_type) }

    /// Largest buffer to make for one weight part; bigger matrices are split by rows.
    pub fn max_buffer(&self) -> u64 { let l = self.device.limits(); l.max_storage_buffer_binding_size.min(l.max_buffer_size).min(1 << 28) }

    pub fn upload<T: bytemuck::Pod>(&self, data: &[T]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(data), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST })
    }
    pub fn zeros(&self, n: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (n.max(1) * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
    }
    /// Submit pending uploads and wait, so their staging memory is freed.
    pub fn flush(&self) { self.queue.submit([]); self.device.poll(wgpu::PollType::wait_indefinitely()).ok(); }

    /// A launch of kernel `name` with parameters `p` (binding 0, padded to 16 bytes) and buffers at the given bindings.
    pub fn op<const N: usize>(&self, name: &str, p: [u32; N], bufs: &[(u32, &wgpu::Buffer)], groups: (u32, u32)) -> Op {
        let mut pv = p.to_vec(); pv.resize(N.div_ceil(4) * 4, 0);
        let u = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&pv), usage: wgpu::BufferUsages::UNIFORM });
        self.op_with(name, u.as_entire_binding(), bufs, groups)
    }
    /// `op` with the parameters already in a uniform buffer (training writes them all into one, so a step is not thousands of allocations).
    pub fn op_with(&self, name: &str, params: wgpu::BindingResource, bufs: &[(u32, &wgpu::Buffer)], groups: (u32, u32)) -> Op {
        let pipe = self.pipes.get(name).unwrap_or_else(|| panic!("no kernel {name}")).clone();
        let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: params }];
        entries.extend(bufs.iter().map(|(b, buf)| wgpu::BindGroupEntry { binding: *b, resource: buf.as_entire_binding() }));
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(name), layout: &pipe.get_bind_group_layout(0), entries: &entries });
        Op { pipe, bg, groups }
    }

    pub fn record(enc: &mut wgpu::CommandEncoder, ops: &[&Op]) {
        let mut pass = enc.begin_compute_pass(&Default::default());
        for o in ops { pass.set_pipeline(&o.pipe); pass.set_bind_group(0, &o.bg, &[]); pass.dispatch_workgroups(o.groups.0, o.groups.1, 1) }
    }
    pub fn run(&self, ops: &[&Op]) {
        let mut enc = self.device.create_command_encoder(&Default::default()); Gpu::record(&mut enc, ops);
        self.queue.submit([enc.finish()]);
    }

    /// Copy the first `n` floats of `b` back to the CPU.
    pub fn read(&self, b: &wgpu::Buffer, n: usize) -> Vec<f32> {
        let rb = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (n * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = self.device.create_command_encoder(&Default::default()); enc.copy_buffer_to_buffer(b, 0, &rb, 0, (n * 4) as u64);
        self.queue.submit([enc.finish()]); self.map_read(&rb)
    }
    pub(crate) fn map_read(&self, rb: &wgpu::Buffer) -> Vec<f32> {
        rb.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("GPU readback failed"));
        self.device.poll(wgpu::PollType::wait_indefinitely()).expect("GPU poll failed");
        let v = bytemuck::pod_collect_to_vec(&rb.slice(..).get_mapped_range().expect("GPU buffer not mapped"));
        rb.unmap(); v
    }
}

/// AdamW hyperparameters; `wd` is decoupled weight decay as in PyTorch's AdamW.
#[derive(Clone, Copy, Debug)]
pub struct AdamW { pub lr: f32, pub b1: f32, pub b2: f32, pub eps: f32, pub wd: f32 }
impl Default for AdamW { fn default() -> Self { AdamW { lr: 1e-3, b1: 0.9, b2: 0.999, eps: 1e-8, wd: 0.01 } } }

impl Gpu {
    /// One AdamW step (t counts from 1) on `n` parameters `w` with gradients `g` (times `gs`, for clipping) and moments `m`, `v`.
    pub fn adamw(&self, w: &wgpu::Buffer, g: &wgpu::Buffer, m: &wgpu::Buffer, v: &wgpu::Buffer, n: usize, h: AdamW, t: i32, gs: f32) {
        let f = |x: f32| x.to_bits();
        let p = [n as u32, f(h.lr), f(h.b1), f(h.b2), f(h.eps), f(h.wd), f(1.0 - h.b1.powi(t)), f(1.0 - h.b2.powi(t)), f(gs)];
        self.run(&[&self.op("adamw", p, &[(2, g), (4, w), (5, m), (6, v)], groups(n))]);
    }
}
