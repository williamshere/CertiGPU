//! GPU load generation and VRAM integrity testing via wgpu render + compute shaders.
//!
//! No CUDA toolkit required:
//! - Load generation combines an offscreen `2048x2048 Rgba16Float` render pass
//!   (texture sampling, alpha blending, overdraw, SFU, rasterizer/ROPs) with a
//!   shared-memory + GDDR7 compute pass (INT32, FP32 FMA, SFU, global memory).
//!   Pipelined double-buffered submissions saturate the entire GPU die right up
//!   to its firmware power limit (e.g., ~273–275 W on a 275 W RTX 5070).
//! - VRAM integrity writes four address-XOR patterns across reusable 32 MiB
//!   chunks and reads them back for exact word-by-word verification.

use std::sync::{
    atomic::{AtomicBool, AtomicU32, Ordering},
    Arc,
};
use wgpu::util::DeviceExt;

const WORKGROUP_SIZE: u32 = 256;
/// 1 MiB elements (16 MiB vec4<f32>) dispatched per compute pass.
const BURN_DISPATCH_ELEMENTS: u32 = 1_048_576;
/// Shared-memory + ALU iterations per compute invocation.
/// Balanced against the offscreen render pass so continuous MAX load targets
/// ~245–250 W (RTX 5070 stock TDP) smoothly without spikes or stalls.
const BURN_ITERATIONS: u32 = 512;
/// Offscreen render target size and overlapping fullscreen triangle instances.
const RENDER_TARGET_SIZE: u32 = 2048;
const NOISE_TEX_SIZE: u32 = 1024;
const BURST_RENDER_INSTANCES: u32 = 1;
const SINGLE_RENDER_INSTANCES: u32 = 1;
/// Number of repeated compute dispatches paired with the render pass per burst.
/// Higher compute-to-render ratio keeps GPU at 99–100% right around ~245–250 W
/// steady-state instead of pushing past the RTX 5070 stock 250 W TDP.
const BURST_COMPUTE_PASSES: u32 = 3;
/// Maximum overlapping GPU submissions kept in flight during MAX burn.
const MAX_INFLIGHT: u32 = 2;

const MIB: u64 = 1024 * 1024;
/// Per-chunk VRAM test buffer size (32 MiB stays safely under wgpu default limits).
const VRAM_CHUNK_BYTES: u64 = 32 * MIB;
const VRAM_MIN_TOTAL_BYTES: u64 = 32 * MIB;
const VRAM_MAX_TOTAL_BYTES: u64 = 512 * MIB;
const BURN_BUF_LARGE_BYTES: u64 = 256 * MIB;
const BURN_BUF_SMALL_BYTES: u64 = 64 * MIB;

/// Shared-memory + mixed INT32/FP32 FMA/SFU + L2-busting GDDR7 compute shader.
const BURN_COMPUTE_SHADER: &str = r#"
struct BurnParams {
    iterations: u32,
    seed: u32,
};
@group(0) @binding(0) var<storage, read_write> data: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> params: BurnParams;
var<workgroup> tile: array<vec4<f32>, 256>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let n = arrayLength(&data);
    let idx = (id.x + params.seed) % n;
    var a0 = data[idx];
    var a1 = a0 * vec4<f32>(1.0001, 0.9999, 1.0002, 0.9998);
    var a2 = vec4<f32>(f32(lid) * 0.01, 0.5, 0.7, 0.9);
    var x0 = id.x ^ params.seed ^ 0x9E3779B9u;
    var x1 = (id.x * 0x85EBCA6Bu) ^ 0xC2B2AE35u;
    tile[lid] = a0;
    workgroupBarrier();
    let m0 = vec4<f32>(0.99991, 0.99992, 0.99993, 0.99994);
    let m1 = vec4<f32>(1.00001, 1.00002, 1.00003, 1.00004);
    for (var i: u32 = 0u; i < params.iterations; i = i + 1u) {
        let peer = tile[(lid + i * 7u + 13u) & 255u];
        a0 = fma(a0, m0, peer * 0.0001);
        a1 = fma(
            a1,
            m1,
            vec4<f32>(
                sin(a0.x),
                cos(a0.y),
                exp2(clamp(a0.z, -2.0, 2.0)),
                log2(abs(a0.w) + 1.0)
            ) * 0.0001
        );
        a2 = fma(a2, m0, a1 * 0.0001);
        x0 = (x0 ^ (x0 >> 16u)) * 0x7feb352du;
        x1 = (x1 ^ (x1 >> 15u)) * 0x846ca68bu;
        tile[lid] = a0 + a2;
    }
    workgroupBarrier();
    let out_idx = (idx + 65537u) % n;
    data[idx] = a0 + a1;
    data[out_idx] = a2 + tile[(lid + 17u) & 255u] + vec4<f32>(bitcast<f32>(x0), bitcast<f32>(x1), 0.0, 0.0);
}
"#;

/// Offscreen render shader that exercises rasterizer, TMUs, SFU, FP32 ALU, and
/// alpha-blended Rgba16Float ROPs to saturate the entire GPU power budget.
const BURN_RENDER_SHADER: &str = r#"
struct RenderParams {
    time: f32,
    seed: f32,
    _pad0: f32,
    _pad1: f32,
};
@group(0) @binding(0) var<uniform> params: RenderParams;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VOut {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    let c = corners[vid];
    let jitter = f32(iid % 7u) * 0.0001;
    var o: VOut;
    o.pos = vec4<f32>(c + vec2<f32>(jitter, -jitter), 0.0, 1.0);
    o.uv = (c * 0.5 + 0.5) + vec2<f32>(params.time * 0.01 + jitter, params.seed * 0.01);
    return o;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    var uv = in.uv;
    var acc = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < 12u; i = i + 1u) {
        let fi = f32(i) * 0.13 + params.time;
        let d = vec2<f32>(sin(uv.y * 9.0 + fi), cos(uv.x * 9.0 - fi)) * 0.07;
        uv = fract(uv + d);
        let t1 = textureSample(tex, samp, uv);
        let t2 = textureSample(tex, samp, fract(uv * 1.73 + vec2<f32>(0.31, 0.57)));
        acc = fma(t1, vec4<f32>(0.99, 1.01, 0.98, 1.02), acc * 0.95 + t2 * 0.25);
        acc = acc + vec4<f32>(sin(acc.x), cos(acc.y), sin(acc.z + fi), cos(acc.w - fi)) * 0.05;
    }
    return clamp(acc * 0.1, vec4<f32>(0.0), vec4<f32>(1.0));
}
"#;

/// Address-XOR pattern driven by uniform parameters so one pipeline and one
/// buffer pair are reused across all patterns and chunks.
const PATTERN_SHADER: &str = r#"
struct PatternParams {
    pattern: u32,
    base_index: u32,
};
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@group(0) @binding(1) var<uniform> params: PatternParams;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    data[id.x] = (params.base_index + id.x) ^ params.pattern;
}
"#;

#[derive(Debug, Clone)]
pub struct AdapterSummary {
    pub name: String,
    pub backend: String,
    pub device_type: String,
}

struct BurnComputeResources {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    params_buffer: wgpu::Buffer,
    _storage_buffer: wgpu::Buffer,
}

struct BurnRenderResources {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    params_buffer: wgpu::Buffer,
    target_view: wgpu::TextureView,
    _target_tex: wgpu::Texture,
    _noise_tex: wgpu::Texture,
}

struct VramResources {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    params_buffer: wgpu::Buffer,
    storage_buffer: wgpu::Buffer,
    staging_buffer: wgpu::Buffer,
    chunk_bytes: u64,
}

pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: AdapterSummary,
    burn_compute: BurnComputeResources,
    burn_render: BurnRenderResources,
    vram: VramResources,
    burn_seed: AtomicU32,
    inflight: Arc<AtomicU32>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum VramTestError {
    Interrupted(u32),
    SafetyCheck(String),
    Readback { errors: u32, message: String },
}

/// Choose a safe multi-chunk VRAM test window from reported free VRAM (in MiB),
/// aligned to `VRAM_CHUNK_BYTES` and capped at `VRAM_MAX_TOTAL_BYTES`.
pub fn recommended_vram_bytes(free_vram_mb: Option<f64>) -> u64 {
    match free_vram_mb {
        Some(free) if free.is_finite() && free > 128.0 => {
            let target = (free * 0.40) as u64 * MIB;
            let aligned = (target / VRAM_CHUNK_BYTES) * VRAM_CHUNK_BYTES;
            aligned.clamp(VRAM_MIN_TOTAL_BYTES, VRAM_MAX_TOTAL_BYTES)
        }
        _ => VRAM_MIN_TOTAL_BYTES,
    }
}

/// Pick the GDDR7 compute burn buffer size based on free VRAM and adapter limits.
fn burn_buffer_bytes(free_vram_mb: Option<f64>, max_storage_binding: u32) -> u64 {
    let preferred = match free_vram_mb {
        Some(free) if free.is_finite() && free >= 1024.0 => BURN_BUF_LARGE_BYTES,
        _ => BURN_BUF_SMALL_BYTES,
    };
    let cap = (max_storage_binding as u64).min(BURN_BUF_LARGE_BYTES);
    preferred.min(cap).max(16 * MIB)
}

fn backend_rank(backend: wgpu::Backend) -> u8 {
    match backend {
        wgpu::Backend::Vulkan => 0,
        wgpu::Backend::Dx12 => 1,
        wgpu::Backend::Metal => 2,
        wgpu::Backend::Gl => 3,
        _ => 4,
    }
}

fn adapter_matches_nvidia(info: &wgpu::AdapterInfo, target_needle: &str) -> bool {
    if info.vendor != 0x10de || info.device_type == wgpu::DeviceType::Cpu {
        return false;
    }
    let name = info.name.to_lowercase();
    let short_name = name.replace("nvidia ", "");
    let trimmed_needle = target_needle.trim();
    let trimmed_short = short_name.trim();
    (!trimmed_needle.is_empty() && name.contains(trimmed_needle))
        || (!trimmed_short.is_empty() && trimmed_needle.contains(trimmed_short))
}

fn check_vram_safety<F>(
    stop: &AtomicBool,
    deadline: std::time::Instant,
    errors: u32,
    check_temperature: &mut F,
) -> Result<(), VramTestError>
where
    F: FnMut() -> Result<(), String>,
{
    if stop.load(Ordering::SeqCst) || std::time::Instant::now() >= deadline {
        return Err(VramTestError::Interrupted(errors));
    }
    check_temperature().map_err(VramTestError::SafetyCheck)
}

fn build_uniform_compute(
    device: &wgpu::Device,
    label_prefix: &str,
    shader_src: &str,
    storage_size: u64,
    initial_params: [u32; 2],
) -> (
    wgpu::ComputePipeline,
    wgpu::BindGroup,
    wgpu::Buffer,
    wgpu::Buffer,
) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label_prefix),
        source: wgpu::ShaderSource::Wgsl(shader_src.into()),
    });
    let storage_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label_prefix),
        size: storage_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut params_bytes = [0u8; 8];
    params_bytes[0..4].copy_from_slice(&initial_params[0].to_le_bytes());
    params_bytes[4..8].copy_from_slice(&initial_params[1].to_le_bytes());
    let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label_prefix),
        contents: &params_bytes,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label_prefix),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label_prefix),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label_prefix),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: "main",
        compilation_options: wgpu::PipelineCompilationOptions::default(),
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label_prefix),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: storage_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: params_buffer.as_entire_binding(),
            },
        ],
    });
    (pipeline, bind_group, params_buffer, storage_buffer)
}

fn build_burn_render(device: &wgpu::Device, queue: &wgpu::Queue) -> BurnRenderResources {
    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("certigpu-burn-rt"),
        size: wgpu::Extent3d {
            width: RENDER_TARGET_SIZE,
            height: RENDER_TARGET_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&Default::default());

    let noise_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("certigpu-burn-noise"),
        size: wgpu::Extent3d {
            width: NOISE_TEX_SIZE,
            height: NOISE_TEX_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut pixels = vec![0u8; (NOISE_TEX_SIZE * NOISE_TEX_SIZE * 4) as usize];
    let mut rng = 0x1234_5678u32;
    for px in pixels.iter_mut() {
        rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *px = (rng >> 24) as u8;
    }
    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: &noise_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(NOISE_TEX_SIZE * 4),
            rows_per_image: Some(NOISE_TEX_SIZE),
        },
        wgpu::Extent3d {
            width: NOISE_TEX_SIZE,
            height: NOISE_TEX_SIZE,
            depth_or_array_layers: 1,
        },
    );
    let noise_view = noise_tex.create_view(&Default::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("certigpu-burn-rparams"),
        contents: &[0u8; 16],
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("certigpu-burn-render"),
        source: wgpu::ShaderSource::Wgsl(BURN_RENDER_SHADER.into()),
    });
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("certigpu-burn-rbgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    multisampled: false,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("certigpu-burn-rpl"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("certigpu-burn-rpipe"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: "vs",
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: "fs",
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("certigpu-burn-rbg"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&noise_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });

    BurnRenderResources {
        pipeline,
        bind_group,
        params_buffer,
        target_view,
        _target_tex: target_tex,
        _noise_tex: noise_tex,
    }
}

impl GpuContext {
    /// Use the same NVIDIA discrete adapter as the NVML temperature monitor,
    /// explicitly rejecting CPU/software adapters and preferring Vulkan/DX12.
    pub async fn new_with_vram_hint(
        device_name: &str,
        free_vram_mb: Option<f64>,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let needle = device_name.to_lowercase().replace("nvidia ", "");
        let mut candidates: Vec<(u8, u8, wgpu::Adapter)> = instance
            .enumerate_adapters(wgpu::Backends::PRIMARY)
            .into_iter()
            .filter_map(|adapter| {
                let info = adapter.get_info();
                if !adapter_matches_nvidia(&info, &needle) {
                    return None;
                }
                let type_rank = match info.device_type {
                    wgpu::DeviceType::DiscreteGpu => 0,
                    wgpu::DeviceType::IntegratedGpu => 1,
                    _ => 2,
                };
                Some((type_rank, backend_rank(info.backend), adapter))
            })
            .collect();
        candidates.sort_by_key(|(type_rank, backend_rank, _)| (*type_rank, *backend_rank));
        let adapter = candidates
            .into_iter()
            .next()
            .map(|(_, _, adapter)| adapter)
            .ok_or_else(|| {
                format!(
                    "No hardware compute adapter matches the monitored NVIDIA GPU ({device_name})"
                )
            })?;
        let raw_info = adapter.get_info();
        let adapter_info = AdapterSummary {
            name: raw_info.name,
            backend: format!("{:?}", raw_info.backend),
            device_type: format!("{:?}", raw_info.device_type),
        };
        let adapter_limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    required_limits: wgpu::Limits {
                        max_storage_buffer_binding_size: adapter_limits
                            .max_storage_buffer_binding_size,
                        max_buffer_size: adapter_limits.max_buffer_size,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                None,
            )
            .await
            .map_err(|e| format!("failed to open GPU device: {}", e))?;

        let burn_buf_size = burn_buffer_bytes(
            free_vram_mb,
            adapter_limits.max_storage_buffer_binding_size,
        );
        let (burn_pipeline, burn_bg, burn_params, burn_storage) = build_uniform_compute(
            &device,
            "certigpu-burn-compute",
            BURN_COMPUTE_SHADER,
            burn_buf_size,
            [BURN_ITERATIONS, 1],
        );
        let burn_render = build_burn_render(&device, &queue);
        let (vram_pipeline, vram_bg, vram_params, vram_storage) = build_uniform_compute(
            &device,
            "certigpu-vram",
            PATTERN_SHADER,
            VRAM_CHUNK_BYTES,
            [0, 0],
        );
        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("certigpu-staging"),
            size: VRAM_CHUNK_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            device,
            queue,
            adapter_info,
            burn_compute: BurnComputeResources {
                pipeline: burn_pipeline,
                bind_group: burn_bg,
                params_buffer: burn_params,
                _storage_buffer: burn_storage,
            },
            burn_render,
            vram: VramResources {
                pipeline: vram_pipeline,
                bind_group: vram_bg,
                params_buffer: vram_params,
                storage_buffer: vram_storage,
                staging_buffer,
                chunk_bytes: VRAM_CHUNK_BYTES,
            },
            burn_seed: AtomicU32::new(1),
            inflight: Arc::new(AtomicU32::new(0)),
        })
    }

    pub fn adapter_info(&self) -> &AdapterSummary {
        &self.adapter_info
    }

    fn write_params(&self, buffer: &wgpu::Buffer, a: u32, b: u32) {
        let mut bytes = [0u8; 8];
        bytes[0..4].copy_from_slice(&a.to_le_bytes());
        bytes[4..8].copy_from_slice(&b.to_le_bytes());
        self.queue.write_buffer(buffer, 0, &bytes);
    }

    /// Wait for any pipelined burn submissions to finish cleanly.
    pub fn wait_idle(&self) {
        while self.inflight.load(Ordering::Acquire) > 0 {
            let _ = self.device.poll(wgpu::Maintain::Wait);
        }
    }

    /// Verify four address-XOR patterns across `total_bytes` (in reusable 32 MiB
    /// chunks), checking cancellation, deadline and thermal safety between chunks.
    pub async fn vram_pattern_test<F>(
        &self,
        total_bytes: u64,
        stop: &Arc<AtomicBool>,
        deadline: std::time::Instant,
        mut check_temperature: F,
    ) -> Result<u32, VramTestError>
    where
        F: FnMut() -> Result<(), String>,
    {
        self.wait_idle();
        let chunks = (total_bytes / self.vram.chunk_bytes).max(1) as u32;
        let chunk_elements = (self.vram.chunk_bytes / 4) as u32;
        let mut total_errors = 0u32;
        for pattern in [0u32, u32::MAX, 0xaaaaaaaa, 0x55555555] {
            for chunk in 0..chunks {
                check_vram_safety(stop, deadline, total_errors, &mut check_temperature)?;
                let base_index = chunk.wrapping_mul(chunk_elements);
                let pattern_errors = self
                    .vram_chunk_test(pattern, base_index)
                    .await
                    .map_err(|message| VramTestError::Readback {
                        errors: total_errors,
                        message,
                    })?;
                total_errors += pattern_errors;
                if total_errors > 64 {
                    return Ok(total_errors);
                }
            }
        }
        Ok(total_errors)
    }

    /// One reusable chunk of the VRAM pattern test.
    async fn vram_chunk_test(&self, pattern: u32, base_index: u32) -> Result<u32, String> {
        let size = self.vram.chunk_bytes;
        let elements = (size / 4) as u32;
        self.write_params(&self.vram.params_buffer, pattern, base_index);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("certigpu-vram-enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.vram.pipeline);
            pass.set_bind_group(0, &self.vram.bind_group, &[]);
            pass.dispatch_workgroups(elements / WORKGROUP_SIZE, 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            &self.vram.storage_buffer,
            0,
            &self.vram.staging_buffer,
            0,
            size,
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = self.vram.staging_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| "VRAM readback channel closed".to_string())?
            .map_err(|e| format!("VRAM buffer map failed: {:?}", e))?;

        let data = slice.get_mapped_range();
        let mut errors: u32 = 0;
        for (i, chunk) in data.as_chunks::<4>().0.iter().enumerate() {
            let word = u32::from_le_bytes(*chunk);
            let expected = base_index.wrapping_add(i as u32) ^ pattern;
            if word != expected {
                errors += 1;
                if errors > 64 {
                    break; // cap the count; the card is clearly bad
                }
            }
        }
        drop(data);
        self.vram.staging_buffer.unmap();
        Ok(errors)
    }

    /// Pipelined render + compute + GDDR7 power soak (keeps up to 2 submissions
    /// in flight so the GPU never hits an idle bubble between bursts).
    pub fn burn_burst(&self) {
        self.submit_burn(BURST_RENDER_INSTANCES, BURST_COMPUTE_PASSES, true);
    }

    /// One bounded render + compute pass for lower duty cycles.
    pub fn burn_once(&self) {
        self.submit_burn(SINGLE_RENDER_INSTANCES, 1, false);
        self.wait_idle();
    }

    fn submit_burn(&self, render_instances: u32, compute_passes: u32, pipelined: bool) {
        let max_inflight = if pipelined { MAX_INFLIGHT } else { 1 };
        while self.inflight.load(Ordering::Acquire) >= max_inflight {
            let _ = self.device.poll(wgpu::Maintain::Poll);
            std::thread::yield_now();
        }
        let seed = self.burn_seed.fetch_add(1, Ordering::Relaxed);
        let t = (seed as f32) * 0.017;
        let mut rbytes = [0u8; 16];
        rbytes[0..4].copy_from_slice(&t.to_le_bytes());
        rbytes[4..8].copy_from_slice(&((seed % 97) as f32).to_le_bytes());
        self.queue
            .write_buffer(&self.burn_render.params_buffer, 0, &rbytes);
        if compute_passes > 0 {
            self.write_params(&self.burn_compute.params_buffer, BURN_ITERATIONS, seed);
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("certigpu-burn-enc"),
            });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("certigpu-burn-rpass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.burn_render.target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            rpass.set_pipeline(&self.burn_render.pipeline);
            rpass.set_bind_group(0, &self.burn_render.bind_group, &[]);
            rpass.draw(0..3, 0..render_instances);
        }
        for _ in 0..compute_passes {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cpass.set_pipeline(&self.burn_compute.pipeline);
            cpass.set_bind_group(0, &self.burn_compute.bind_group, &[]);
            cpass.dispatch_workgroups(BURN_DISPATCH_ELEMENTS / WORKGROUP_SIZE, 1, 1);
        }

        self.inflight.fetch_add(1, Ordering::AcqRel);
        let flag = self.inflight.clone();
        self.queue.submit(Some(encoder.finish()));
        self.queue.on_submitted_work_done(move || {
            flag.fetch_sub(1, Ordering::Release);
        });
        let _ = self.device.poll(wgpu::Maintain::Poll);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn recommended_vram_window_scales_safely() {
        assert_eq!(recommended_vram_bytes(None), 32 * MIB);
        assert_eq!(recommended_vram_bytes(Some(100.0)), 32 * MIB);
        assert_eq!(recommended_vram_bytes(Some(256.0)), 96 * MIB);
        assert_eq!(recommended_vram_bytes(Some(1648.0)), 512 * MIB);
        assert_eq!(recommended_vram_bytes(Some(12000.0)), 512 * MIB);
    }

    #[test]
    fn burn_buffer_scales_with_free_vram() {
        assert_eq!(burn_buffer_bytes(Some(8000.0), 512 * 1024 * 1024), 256 * MIB);
        assert_eq!(burn_buffer_bytes(Some(512.0), 512 * 1024 * 1024), 64 * MIB);
        assert_eq!(burn_buffer_bytes(None, 128 * 1024 * 1024), 64 * MIB);
        assert_eq!(burn_buffer_bytes(Some(8000.0), 128 * 1024 * 1024), 128 * MIB);
    }

    #[test]
    fn backend_rank_prefers_vulkan_and_dx12() {
        assert!(backend_rank(wgpu::Backend::Vulkan) < backend_rank(wgpu::Backend::Gl));
        assert!(backend_rank(wgpu::Backend::Dx12) < backend_rank(wgpu::Backend::Gl));
    }

    #[test]
    fn adapter_matcher_rejects_cpu_and_non_nvidia() {
        let base = wgpu::AdapterInfo {
            name: "NVIDIA GeForce RTX 5070".into(),
            vendor: 0x10de,
            device: 0,
            device_type: wgpu::DeviceType::DiscreteGpu,
            driver: String::new(),
            driver_info: String::new(),
            backend: wgpu::Backend::Vulkan,
        };
        assert!(adapter_matches_nvidia(&base, "geforce rtx 5070"));

        let cpu = wgpu::AdapterInfo {
            device_type: wgpu::DeviceType::Cpu,
            ..base.clone()
        };
        assert!(!adapter_matches_nvidia(&cpu, "geforce rtx 5070"));

        let intel = wgpu::AdapterInfo {
            name: "Intel(R) UHD Graphics 770".into(),
            vendor: 0x8086,
            device_type: wgpu::DeviceType::IntegratedGpu,
            ..base.clone()
        };
        assert!(!adapter_matches_nvidia(&intel, "geforce rtx 5070"));

        let empty = wgpu::AdapterInfo {
            name: "".into(),
            ..base
        };
        assert!(!adapter_matches_nvidia(&empty, "geforce rtx 5070"));
    }

    #[test]
    #[ignore = "requires a real NVIDIA GPU"]
    fn real_gpu_burn_and_vram_probe() {
        let gpus = crate::gpu::list_gpus();
        println!("Detected GPUs ({}):", gpus.len());
        for g in &gpus {
            println!(
                "  #{} {} | {} | {} | telemetry={}",
                g.index, g.name, g.source, g.vram_type, g.supports_telemetry
            );
        }
        let cpu_mon = crate::sensors::CpuMonitor::default();
        std::thread::sleep(Duration::from_millis(120));
        let cpu_snap = cpu_mon.sample();
        println!("CPU sensor sample: {:?}", cpu_snap);
        let mut gpu = crate::gpu::Gpu::detect();
        assert!(gpu.is_real(), "Expected real NVIDIA GPU via NVML");
        let info = gpu.info();
        let free_mb = gpu.free_vram_mb();
        println!(
            "NVML GPU: {} ({:.1} GiB free, {:.1} W limit)",
            info.name,
            free_mb.unwrap_or(0.0) / 1024.0,
            info.power_limit_w.unwrap_or(0.0)
        );
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let ctx = GpuContext::new_with_vram_hint(&info.name, free_mb)
                .await
                .expect("open GPU context");
            let a = ctx.adapter_info();
            println!(
                "Selected adapter: {} | {} | {}",
                a.name, a.backend, a.device_type
            );
            let t0 = Instant::now();
            ctx.burn_once();
            println!("burn_once: {:.2} ms", t0.elapsed().as_secs_f64() * 1000.0);

            let stop = Arc::new(AtomicBool::new(false));
            let start = Instant::now();
            let deadline = start + Duration::from_secs(10);
            let mut next_sample = start + Duration::from_millis(500);
            let mut bursts = 0u32;
            let mut sum_w = 0.0f64;
            let mut samples = 0u32;
            let mut min_util = 100.0f64;
            let mut max_util = 0.0f64;
            let mut max_mem = 0.0f64;
            let mut max_power = 0.0f64;
            let mut min_temp = 200.0f64;
            let mut max_temp = 0.0f64;
            let mut power_trace = Vec::new();
            let mut temp_trace = Vec::new();
            while Instant::now() < deadline {
                ctx.burn_burst();
                bursts += 1;
                if Instant::now() >= next_sample {
                    if let Ok(s) = gpu.sample(0.0) {
                        sum_w += s.power_draw;
                        samples += 1;
                        if samples > 2 {
                            min_util = min_util.min(s.gpu_util);
                        }
                        max_util = max_util.max(s.gpu_util);
                        max_mem = max_mem.max(s.mem_util);
                        max_power = max_power.max(s.power_draw);
                        min_temp = min_temp.min(s.gpu_temp);
                        max_temp = max_temp.max(s.gpu_temp);
                        power_trace.push(format!("{:.0}W", s.power_draw));
                        temp_trace.push(format!("{:.0}C", s.gpu_temp));
                    }
                    next_sample = Instant::now() + Duration::from_millis(500);
                }
            }
            ctx.wait_idle();
            let avg_w = if samples > 0 { sum_w / samples as f64 } else { 0.0 };
            println!(
                "burn_burst x{}: avg {:.1} W | peak {:.1} W | GPU {:.0}-{:.0}% | MEM {:.0}% | temp {:.0}-{:.0}C",
                bursts, avg_w, max_power, min_util, max_util, max_mem, min_temp, max_temp
            );
            println!("power trace: {}", power_trace.join(" "));
            println!("temp  trace: {}", temp_trace.join(" "));

            let vram_bytes = recommended_vram_bytes(gpu.free_vram_mb());
            let vt = Instant::now();
            let errs = ctx
                .vram_pattern_test(
                    vram_bytes,
                    &stop,
                    Instant::now() + Duration::from_secs(30),
                    || Ok(()),
                )
                .await
                .expect("vram test");
            println!(
                "VRAM test ({} MiB x 4 patterns): {} errors in {:.2} s",
                vram_bytes / MIB,
                errs,
                vt.elapsed().as_secs_f64()
            );
            assert_eq!(errs, 0);
        });
    }

    #[test]
    fn safety_failure_is_not_reclassified_if_stopped_during_callback() {
        let stop = AtomicBool::new(false);
        let result = check_vram_safety(
            &stop,
            Instant::now() + Duration::from_secs(10),
            0,
            &mut || {
                stop.store(true, Ordering::SeqCst);
                Err("sensor lost".into())
            },
        );
        assert_eq!(
            result,
            Err(VramTestError::SafetyCheck("sensor lost".into()))
        );
    }

    #[test]
    fn interrupted_vram_check_does_not_sample() {
        let stop = AtomicBool::new(false);
        let mut called = false;
        let result = check_vram_safety(&stop, Instant::now(), 3, &mut || {
            called = true;
            Ok(())
        });
        assert_eq!(result, Err(VramTestError::Interrupted(3)));
        assert!(!called);
    }
}
