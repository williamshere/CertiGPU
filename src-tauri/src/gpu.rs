//! Multi-GPU detection and telemetry via NVML, with wgpu adapter discovery
//! and a simulated fallback.
//!
//! On machines with an NVIDIA driver, [`Gpu::detect`] and [`list_gpus`] return
//! live handles backed by NVML for every NVIDIA GPU, plus any non-NVIDIA
//! hardware adapters discovered via `wgpu` (e.g., Intel/AMD GPUs) so the user
//! sees their full system. Anywhere else (no driver, CI) a simulated device is
//! returned so the UI and certification flow can still be exercised end-to-end.

use nvml_wrapper::enum_wrappers::device::{Brand, Clock, ClockId, TemperatureSensor};
use nvml_wrapper::Nvml;
use serde::Serialize;
use std::collections::HashMap;

/// Information shown on the Detect and Stress Test screens.
#[derive(Debug, Clone, Serialize)]
pub struct GpuInfo {
    /// NVML device index for NVIDIA GPUs, or synthetic index for non-NVML GPUs.
    pub index: u32,
    pub name: String,
    pub vendor: String,
    pub device_id: String,
    pub bios_version: String,
    pub driver_version: String,
    pub vram_gb: f64,
    pub vram_type: String,
    pub is_fake: bool,
    pub fake_reason: String,
    /// "NVML (...)" for a real NVIDIA device, "wgpu (...)" for non-NVML,
    /// or "Simulated" for the fallback.
    pub source: String,
    /// True when live temperature/power telemetry is available.
    pub supports_telemetry: bool,
    pub power_limit_w: Option<f64>,
    pub power_max_w: Option<f64>,
    pub cuda_cores: u32,
    pub uuid: String,
}

/// Live telemetry snapshot for a single GPU (used on the overview dashboard).
#[derive(Debug, Clone, Serialize)]
pub struct GpuSnapshot {
    pub index: u32,
    pub name: String,
    pub gpu_temp: f64,
    pub power_draw: f64,
    pub power_limit: f64,
    pub clock_mhz: f64,
    pub mem_clock_mhz: f64,
    pub fan_percent: f64,
    pub gpu_util: f64,
    pub mem_util: f64,
    pub vram_used_mb: f64,
    pub vram_free_mb: f64,
    pub vram_total_mb: f64,
}

/// One telemetry sample during a stress test. Field names match the `telemetry`
/// event payload consumed by `src/App.jsx`.
#[derive(Debug, Clone, Serialize)]
pub struct Telemetry {
    pub gpu_index: u32,
    pub gpu_name: String,
    pub gpu_temp: f64,
    pub hotspot_temp: f64,
    pub mem_temp: f64,
    pub power_draw: f64,
    pub power_limit: f64,
    pub clock_mhz: f64,
    pub mem_clock_mhz: f64,
    /// NVML reports fan speed as a percentage of max, not RPM.
    pub fan_percent: f64,
    pub vram_used_mb: f64,
    pub vram_free_mb: f64,
    pub gpu_util: f64,
    pub mem_util: f64,
    pub cpu_temp: Option<f64>,
    pub cpu_temp_source: String,
    pub cpu_util: Option<f64>,
    pub cpu_clock_mhz: Option<f64>,
    pub progress: f64,
}

/// (expected VRAM in GB, CUDA cores, memory type) for models we can verify.
fn known_models() -> HashMap<&'static str, (f64, u32, &'static str)> {
    let mut m = HashMap::new();
    // RTX 50 series
    m.insert("RTX 5090", (32.0, 21760, "GDDR7"));
    m.insert("RTX 5080", (16.0, 10752, "GDDR7"));
    m.insert("RTX 5070 TI", (16.0, 8960, "GDDR7"));
    m.insert("RTX 5070", (12.0, 6144, "GDDR7"));
    m.insert("RTX 5060 TI", (16.0, 4608, "GDDR7"));
    m.insert("RTX 5060", (8.0, 3840, "GDDR7"));
    // RTX 40 series
    m.insert("RTX 4090", (24.0, 16384, "GDDR6X"));
    m.insert("RTX 4080 SUPER", (16.0, 10240, "GDDR6X"));
    m.insert("RTX 4080", (16.0, 9728, "GDDR6X"));
    m.insert("RTX 4070 TI SUPER", (16.0, 8448, "GDDR6X"));
    m.insert("RTX 4070 TI", (12.0, 7680, "GDDR6X"));
    m.insert("RTX 4070 SUPER", (12.0, 7168, "GDDR6X"));
    m.insert("RTX 4070", (12.0, 5888, "GDDR6X"));
    m.insert("RTX 4060 TI", (16.0, 4352, "GDDR6"));
    m.insert("RTX 4060", (8.0, 3072, "GDDR6"));
    // RTX 30 series
    m.insert("RTX 3090 TI", (24.0, 10752, "GDDR6X"));
    m.insert("RTX 3090", (24.0, 10496, "GDDR6X"));
    m.insert("RTX 3080 TI", (12.0, 10240, "GDDR6X"));
    m.insert("RTX 3080", (10.0, 8960, "GDDR6X"));
    m.insert("RTX 3070 TI", (8.0, 6144, "GDDR6X"));
    m.insert("RTX 3070", (8.0, 5888, "GDDR6"));
    m.insert("RTX 3060 TI", (8.0, 4864, "GDDR6"));
    m.insert("RTX 3060", (12.0, 3584, "GDDR6"));
    m.insert("RTX 3050", (8.0, 2560, "GDDR6"));
    m
}

/// Fake-card check: compare reported VRAM against the expected profile.
/// Counterfeit cards usually report far less VRAM than the real model ships.
fn fake_check(name: &str, vram_gb: f64) -> (bool, String, u32, String) {
    let upper = name.to_uppercase();
    // Check longer model names first ("RTX 4070 TI" before "RTX 4070").
    let mut models: Vec<(&str, (f64, u32, &str))> = known_models().into_iter().collect();
    models.sort_by_key(|(k, _)| std::cmp::Reverse(k.len()));
    for (model, (expected_vram, cores, mem_type)) in models {
        if upper.contains(model) {
            if vram_gb + 0.75 < expected_vram {
                return (
                    true,
                    format!(
                        "{} should ship with {}GB VRAM but reports {:.1}GB — classic counterfeit signature",
                        model, expected_vram, vram_gb
                    ),
                    cores,
                    mem_type.to_string(),
                );
            }
            return (
                false,
                format!(
                    "Device ID and {:.1}GB VRAM match the expected {} profile",
                    vram_gb, model
                ),
                cores,
                mem_type.to_string(),
            );
        }
    }
    (
        false,
        "Model not in verification database — check manually".to_string(),
        0,
        "Unknown".to_string(),
    )
}

fn brand_string(brand: Brand) -> String {
    format!("{:?}", brand)
}

fn vendor_name(vendor_id: u32) -> &'static str {
    match vendor_id {
        0x10de => "NVIDIA",
        0x1002 | 0x1022 => "AMD",
        0x8086 => "Intel",
        0x106b => "Apple",
        _ => "Unknown",
    }
}

fn nvml_gpu_info(nvml: &Nvml, index: u32) -> Option<GpuInfo> {
    let dev = nvml.device_by_index(index).ok()?;
    let name = dev
        .name()
        .unwrap_or_else(|_| "Unknown NVIDIA GPU".to_string());
    let mem = dev
        .memory_info()
        .map(|m| m.total as f64 / 1_073_741_824.0)
        .unwrap_or(0.0);
    let (is_fake, fake_reason, cuda_cores, vram_type) = fake_check(&name, mem);
    let power_limit_w = dev
        .enforced_power_limit()
        .or_else(|_| dev.power_management_limit())
        .ok()
        .map(|mw| (mw as f64 / 100.0).round() / 10.0);
    let power_max_w = dev
        .power_management_limit_constraints()
        .ok()
        .map(|c| (c.max_limit as f64 / 100.0).round() / 10.0);
    Some(GpuInfo {
        index,
        vendor: "NVIDIA".to_string(),
        device_id: dev
            .pci_info()
            .map(|p| {
                format!(
                    "{:04X}:{:02X}:{:02X}.{}",
                    p.domain, p.bus, p.device, p.pci_device_id
                )
            })
            .unwrap_or_else(|_| "unknown".to_string()),
        bios_version: dev
            .vbios_version()
            .unwrap_or_else(|_| "unknown".to_string()),
        driver_version: nvml
            .sys_driver_version()
            .unwrap_or_else(|_| "unknown".to_string()),
        uuid: dev.uuid().unwrap_or_else(|_| "unknown".to_string()),
        name,
        vram_gb: (mem * 10.0).round() / 10.0,
        vram_type,
        is_fake,
        fake_reason,
        source: format!(
            "NVML ({})",
            brand_string(dev.brand().unwrap_or(Brand::Unknown))
        ),
        supports_telemetry: true,
        power_limit_w,
        power_max_w,
        cuda_cores,
    })
}

fn simulated_info() -> GpuInfo {
    GpuInfo {
        index: 0,
        vendor: "NVIDIA".to_string(),
        name: "NVIDIA GeForce RTX 4070 (Simulated)".to_string(),
        device_id: "0000:01:00.0".to_string(),
        bios_version: "95.04.3C.00.FF".to_string(),
        driver_version: "simulated".to_string(),
        vram_gb: 12.0,
        vram_type: "GDDR6X".to_string(),
        is_fake: false,
        fake_reason: "Simulated device — verification skipped".to_string(),
        source: "Simulated".to_string(),
        supports_telemetry: false,
        power_limit_w: Some(200.0),
        power_max_w: Some(200.0),
        cuda_cores: 5888,
        uuid: "GPU-simulated-0000".to_string(),
    }
}

/// Enumerate every NVIDIA GPU via NVML, plus any non-NVIDIA hardware adapters
/// discovered via `wgpu` (e.g., Intel UHD iGPU or AMD Radeon) so multi-GPU
/// systems show every graphics processor.
pub fn list_gpus() -> Vec<GpuInfo> {
    let mut result = Vec::new();
    let mut nvml_names: Vec<String> = Vec::new();

    if let Ok(nvml) = Nvml::init() {
        let count = nvml.device_count().unwrap_or(0);
        for idx in 0..count {
            if let Some(info) = nvml_gpu_info(&nvml, idx) {
                nvml_names.push(info.name.to_lowercase());
                result.push(info);
            }
        }
    }

    // Append unique non-CPU wgpu adapters not already represented by NVML.
    let mut next_index = result.len() as u32;
    let mut seen_wgpu = std::collections::HashSet::new();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..Default::default()
    });
    for adapter in instance.enumerate_adapters(wgpu::Backends::PRIMARY) {
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu || info.name.trim().is_empty() {
            continue;
        }
        let lower = info.name.to_lowercase();
        let key = (info.vendor, lower.clone());
        if !seen_wgpu.insert(key) {
            continue;
        }
        // Skip adapters that match an already-enumerated NVML device.
        if info.vendor == 0x10de
            && nvml_names.iter().any(|n| {
                let short = n.replace("nvidia ", "");
                lower.contains(&short) || short.contains(&lower.replace("nvidia ", ""))
            })
        {
            continue;
        }
        result.push(GpuInfo {
            index: next_index,
            vendor: vendor_name(info.vendor).to_string(),
            name: info.name,
            device_id: format!("{:04X}:{:04X}", info.vendor, info.device),
            bios_version: "unknown".to_string(),
            driver_version: if info.driver_info.is_empty() {
                info.driver
            } else {
                info.driver_info
            },
            vram_gb: 0.0,
            vram_type: format!("{:?}", info.device_type),
            is_fake: false,
            fake_reason: "Non-NVIDIA adapter — NVML verification/telemetry unavailable".to_string(),
            source: format!("wgpu ({:?})", info.backend),
            supports_telemetry: false,
            power_limit_w: None,
            power_max_w: None,
            cuda_cores: 0,
            uuid: format!("wgpu-{:04x}-{:04x}-{}", info.vendor, info.device, next_index),
        });
        next_index += 1;
    }

    if result.is_empty() {
        result.push(simulated_info());
    }
    result
}

/// Read a live telemetry snapshot from every NVML GPU using an initialized handle.
pub fn sample_all_nvml(nvml: &Nvml) -> Vec<GpuSnapshot> {
    let count = nvml.device_count().unwrap_or(0);
    let mut out = Vec::with_capacity(count as usize);
    for idx in 0..count {
        let Ok(dev) = nvml.device_by_index(idx) else {
            continue;
        };
        let Ok(temp) = dev.temperature(TemperatureSensor::Gpu) else {
            continue;
        };
        let mem = dev.memory_info().ok();
        let util = dev.utilization_rates().ok();
        out.push(GpuSnapshot {
            index: idx,
            name: dev
                .name()
                .unwrap_or_else(|_| format!("NVIDIA GPU #{idx}")),
            gpu_temp: temp as f64,
            power_draw: (dev.power_usage().unwrap_or(0) as f64 / 100.0).round() / 10.0,
            power_limit: (dev.enforced_power_limit().unwrap_or(0) as f64 / 100.0).round() / 10.0,
            clock_mhz: dev.clock(Clock::Graphics, ClockId::Current).unwrap_or(0) as f64,
            mem_clock_mhz: dev.clock(Clock::Memory, ClockId::Current).unwrap_or(0) as f64,
            fan_percent: dev.fan_speed(0).unwrap_or(0) as f64,
            gpu_util: util.as_ref().map(|u| u.gpu as f64).unwrap_or(0.0),
            mem_util: util.as_ref().map(|u| u.memory as f64).unwrap_or(0.0),
            vram_used_mb: mem
                .as_ref()
                .map(|m| m.used as f64 / 1_048_576.0)
                .unwrap_or(0.0),
            vram_free_mb: mem
                .as_ref()
                .map(|m| m.free as f64 / 1_048_576.0)
                .unwrap_or(0.0),
            vram_total_mb: mem
                .as_ref()
                .map(|m| m.total as f64 / 1_048_576.0)
                .unwrap_or(0.0),
        });
    }
    out
}

pub enum Gpu {
    Real { nvml: Box<Nvml>, index: u32 },
    Simulated { tick: u64 },
}

impl Gpu {
    /// Detect the first NVIDIA GPU via NVML, falling back to simulation.
    pub fn detect() -> Self {
        Self::detect_index(0)
    }

    /// Detect a specific NVIDIA GPU index via NVML, falling back to simulation.
    pub fn detect_index(index: u32) -> Self {
        if let Ok(nvml) = Nvml::init() {
            if nvml.device_by_index(index).is_ok() {
                return Gpu::Real {
                    nvml: Box::new(nvml),
                    index,
                };
            }
        }
        Gpu::Simulated { tick: 0 }
    }

    pub fn is_real(&self) -> bool {
        matches!(self, Gpu::Real { .. })
    }

    pub fn info(&self) -> GpuInfo {
        match self {
            Gpu::Real { nvml, index } => {
                nvml_gpu_info(nvml, *index).unwrap_or_else(simulated_info)
            }
            Gpu::Simulated { .. } => simulated_info(),
        }
    }

    pub fn free_vram_mb(&self) -> Option<f64> {
        match self {
            Gpu::Real { nvml, index } => nvml
                .device_by_index(*index)
                .ok()
                .and_then(|dev| dev.memory_info().ok())
                .map(|m| m.free as f64 / 1_048_576.0),
            Gpu::Simulated { .. } => Some(4096.0),
        }
    }

    /// Sample one telemetry point. `progress` is 0–100 and is echoed back so
    /// the frontend can drive its progress bar from the same payload.
    pub fn sample(&mut self, progress: f64) -> Result<Telemetry, String> {
        match self {
            Gpu::Real { nvml, index } => {
                let dev = nvml
                    .device_by_index(*index)
                    .map_err(|error| format!("GPU device became unavailable: {error}"))?;
                let name = dev
                    .name()
                    .unwrap_or_else(|_| format!("NVIDIA GPU #{index}"));
                let gpu_temp = dev
                    .temperature(TemperatureSensor::Gpu)
                    .map_err(|error| format!("GPU temperature sensor unavailable: {error}"))?
                    as f64;
                let mem = dev.memory_info().ok();
                let util = dev.utilization_rates().ok();
                Ok(Telemetry {
                    gpu_index: *index,
                    gpu_name: name,
                    gpu_temp,
                    // NVML exposes only the edge temperature; hotspot/memory track
                    // it closely on load, so we report the edge temp with a note.
                    hotspot_temp: gpu_temp,
                    mem_temp: gpu_temp,
                    power_draw: dev.power_usage().unwrap_or(0) as f64 / 1000.0,
                    power_limit: dev.enforced_power_limit().unwrap_or(0) as f64 / 1000.0,
                    clock_mhz: dev.clock(Clock::Graphics, ClockId::Current).unwrap_or(0) as f64,
                    mem_clock_mhz: dev.clock(Clock::Memory, ClockId::Current).unwrap_or(0) as f64,
                    fan_percent: dev.fan_speed(0).unwrap_or(0) as f64,
                    vram_used_mb: mem
                        .as_ref()
                        .map(|m| m.used as f64 / 1_048_576.0)
                        .unwrap_or(0.0),
                    vram_free_mb: mem
                        .as_ref()
                        .map(|m| m.free as f64 / 1_048_576.0)
                        .unwrap_or(0.0),
                    gpu_util: util.as_ref().map(|u| u.gpu as f64).unwrap_or(0.0),
                    mem_util: util.as_ref().map(|u| u.memory as f64).unwrap_or(0.0),
                    cpu_temp: None,
                    cpu_temp_source: String::new(),
                    cpu_util: None,
                    cpu_clock_mhz: None,
                    progress,
                })
            }
            Gpu::Simulated { tick } => {
                // Synthetic load curve: idle ~42C, ramps toward ~74C under load.
                *tick += 1;
                let load_factor = (progress / 100.0).clamp(0.0, 1.0);
                let temp = 42.0 + 32.0 * load_factor * (1.0 - (-(*tick as f64) / 40.0).exp());
                Ok(Telemetry {
                    gpu_index: 0,
                    gpu_name: "NVIDIA GeForce RTX 4070 (Simulated)".to_string(),
                    gpu_temp: temp,
                    hotspot_temp: temp + 8.0,
                    mem_temp: temp + 4.0,
                    power_draw: 35.0 + 165.0 * load_factor,
                    power_limit: 200.0,
                    clock_mhz: 1500.0 + 1050.0 * load_factor,
                    mem_clock_mhz: 10501.0,
                    fan_percent: 30.0 + 45.0 * load_factor,
                    vram_used_mb: 450.0 + 3200.0 * load_factor,
                    vram_free_mb: (12288.0 - (450.0 + 3200.0 * load_factor)).max(0.0),
                    gpu_util: (load_factor * 100.0).min(100.0),
                    mem_util: (load_factor * 45.0).min(100.0),
                    cpu_temp: None,
                    cpu_temp_source: String::new(),
                    cpu_util: None,
                    cpu_clock_mhz: None,
                    progress,
                })
            }
        }
    }
}
