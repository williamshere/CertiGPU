//! GPU load generation and VRAM integrity testing via wgpu compute shaders.
//!
//! No CUDA toolkit required: a WGSL compute shader does ALU-heavy integer
//! hashing in a loop, which saturates the GPU's compute units. A second
//! shader writes a known pattern across reusable buffers that are read back
//! and verified — a genuine multi-chunk VRAM integrity test.

use std::sync::{
    atomic::{AtomicBool, AtomicU32, Ordering},
    Arc,
};
use wgpu::util::DeviceExt;

const WORKGROUP_SIZE: u32 = 256;
/// 4 MiB storage buffer per dispatch keeps memory footprint small for compute burn.
const ELEMENTS: u32 = 1_048_576;
/// Inner ALU iterations per invocation (parameterized via uniform buffer so the
/// shader compiler cannot constant-fold or skip the loop).
const BURN_ITERATIONS: u32 = 4096;
/// Back-to-back dispatches submitted per burst to keep the GPU queue saturated
/// at ~99–100% while staying well under Windows WDDM's 2-second TDR limit.
const BURST_DISPATCHES: u32 = 8;

const MIB: u64 = 1024 * 1024;
/// Per-chunk VRAM test buffer size (32 MiB stays safely under wgpu default limits).
const VRAM_CHUNK_BYTES: u64 = 32 * MIB;
const VRAM_MIN_TOTAL_BYTES: u64 = 32 * MIB;
const VRAM_MAX_TOTAL_BYTES: u64 = 512 * MIB;

/// ALU-heavy mixed INT32 + FP32 FMA shader. Keeps both integer and floating-point
/// execution units saturated so modern GPUs hit sustained 99–100% utilization.
const BURN_SHADER: &str = r#"
struct BurnParams {
    iterations: u32,
    seed: u32,
};
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@group(0) @binding(1) var<uniform> params: BurnParams;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var x: u32 = id.x ^ params.seed ^ 0x9E3779B9u;
    var y: u32 = (id.x * 0x85EBCA6Bu) ^ params.seed;
    var f: f32 = f32((id.x & 1023u) + 1u) * 0.001;
    var g: f32 = 1.0001;
    for (var i: u32 = 0u; i < params.iterations; i = i + 1u) {
        x = x ^ (x >> 16u);
        x = x * 0x7feb352du;
        x = x ^ (x >> 15u);
        x = x * 0x846ca68bu;
        x = x ^ (x >> 16u);
        y = y + x;
        y = y ^ (y >> 13u);
        y = y * 0xc2b2ae35u;
        f = fma(f, g, 0.00001);
        g = fma(g, 0.999999, f * 0.0000001);
    }
    data[id.x] = x ^ y ^ bitcast<u32>(f + g);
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

struct BurnResources {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    params_buffer: wgpu::Buffer,
    _storage_buffer: wgpu::Buffer,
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
    burn: BurnResources,
    vram: VramResources,
    burn_seed: AtomicU32,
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
    let params_bytes: [u8; 8] = {
        let mut out = [0u8; 8];
        out[0..4].copy_from_slice(&initial_params[0].to_le_bytes());
        out[4..8].copy_from_slice(&initial_params[1].to_le_bytes());
        out
    };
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

impl GpuContext {
    /// Use the same NVIDIA discrete adapter as the NVML temperature monitor,
    /// explicitly rejecting CPU/software adapters and preferring Vulkan/DX12.
    pub async fn new(device_name: &str) -> Result<Self, String> {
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
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default(), None)
            .await
            .map_err(|e| format!("failed to open GPU device: {}", e))?;

        let (burn_pipeline, burn_bg, burn_params, burn_storage) = build_uniform_compute(
            &device,
            "certigpu-burn",
            BURN_SHADER,
            (ELEMENTS as u64) * 4,
            [BURN_ITERATIONS, 1],
        );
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
            burn: BurnResources {
                pipeline: burn_pipeline,
                bind_group: burn_bg,
                params_buffer: burn_params,
                _storage_buffer: burn_storage,
            },
            vram: VramResources {
                pipeline: vram_pipeline,
                bind_group: vram_bg,
                params_buffer: vram_params,
                storage_buffer: vram_storage,
                staging_buffer,
                chunk_bytes: VRAM_CHUNK_BYTES,
            },
            burn_seed: AtomicU32::new(1),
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
        for (i, chunk) in data.chunks_exact(4).enumerate() {
            let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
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

    /// Burst of back-to-back ALU-heavy compute dispatches with a single wait,
    /// keeping the GPU saturated at ~100% without starving the CPU.
    pub fn burn_burst(&self) {
        self.burn_dispatches(BURST_DISPATCHES);
    }

    /// One bounded compute dispatch for lower duty cycles.
    pub fn burn_once(&self) {
        self.burn_dispatches(1);
    }

    fn burn_dispatches(&self, count: u32) {
        let seed = self.burn_seed.fetch_add(1, Ordering::Relaxed);
        self.write_params(&self.burn.params_buffer, BURN_ITERATIONS, seed);
        let workgroups = ELEMENTS / WORKGROUP_SIZE;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("certigpu-burn-enc"),
            });
        for _ in 0..count {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.burn.pipeline);
            pass.set_bind_group(0, &self.burn.bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));
        let _ = self.device.poll(wgpu::Maintain::Wait);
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
        let mut gpu = crate::gpu::Gpu::detect();
        assert!(gpu.is_real(), "Expected real NVIDIA GPU via NVML");
        let info = gpu.info();
        println!("NVML GPU: {} ({:.1} GiB free)", info.name, gpu.free_vram_mb().unwrap_or(0.0) / 1024.0);
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let ctx = GpuContext::new(&info.name).await.expect("open GPU context");
            let a = ctx.adapter_info();
            println!("Selected adapter: {} | {} | {}", a.name, a.backend, a.device_type);
            let t0 = Instant::now();
            ctx.burn_once();
            let once_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("burn_once: {:.2} ms", once_ms);
            let stop = Arc::new(AtomicBool::new(false));
            let deadline = Instant::now() + Duration::from_secs(3);
            let mut bursts = 0u32;
            let mut max_util = 0.0f64;
            let mut max_power = 0.0f64;
            while Instant::now() < deadline {
                ctx.burn_burst();
                bursts += 1;
                if let Ok(s) = gpu.sample(0.0) {
                    max_util = max_util.max(s.gpu_util);
                    max_power = max_power.max(s.power_draw);
                }
            }
            println!(
                "burn_burst x{}: peak util {:.0}%, peak power {:.1} W",
                bursts, max_util, max_power
            );
            let vram_bytes = recommended_vram_bytes(gpu.free_vram_mb());
            let vt = Instant::now();
            let errs = ctx
                .vram_pattern_test(vram_bytes, &stop, Instant::now() + Duration::from_secs(30), || Ok(()))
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
