//! Free GPU and CPU stress testing commands, live sensors, and event orchestration.
mod cpu;
mod gpu;
mod sensors;
mod stress;

use gpu::{Gpu, GpuInfo, GpuSnapshot};
use nvml_wrapper::Nvml;
use sensors::{CpuMonitor, CpuTelemetry};
use serde::Serialize;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};
use tauri::{Emitter, State};

const OVERHEAT_C: f64 = 92.0;

#[derive(Default)]
struct SensorState {
    cpu: CpuMonitor,
    nvml: Mutex<Option<Nvml>>,
}

impl SensorState {
    fn sample_gpus(&self) -> Vec<GpuSnapshot> {
        let Ok(mut guard) = self.nvml.lock() else {
            return Vec::new();
        };
        if guard.is_none() {
            *guard = Nvml::init().ok();
        }
        guard.as_ref().map(gpu::sample_all_nvml).unwrap_or_default()
    }
}

#[derive(Default, Clone)]
struct TestState {
    running: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
}

#[derive(Debug, Clone, Serialize)]
struct SystemSensors {
    gpus: Vec<GpuSnapshot>,
    cpu: CpuTelemetry,
}

#[derive(Debug, Clone, Serialize)]
struct Report {
    health_score: u32,
    verdict: String,
    summary: String,
    verify_url: String,
    cert_id: String,
    avg_temp: Option<f64>,
    max_hotspot: Option<f64>,
    vram_errors: Option<u32>,
    cpu_errors: Option<u64>,
    perf_vs_avg: String,
}

#[derive(Serialize)]
struct CpuInfo {
    name: String,
    logical_threads: usize,
    arch: String,
}

#[tauri::command]
async fn get_gpu_info() -> Result<GpuInfo, String> {
    Ok(Gpu::detect().info())
}

#[tauri::command]
async fn get_gpus() -> Result<Vec<GpuInfo>, String> {
    Ok(tokio::task::spawn_blocking(gpu::list_gpus)
        .await
        .unwrap_or_default())
}

#[tauri::command]
async fn get_system_sensors(state: State<'_, SensorState>) -> Result<SystemSensors, String> {
    let gpus = state.sample_gpus();
    let cpu = state.cpu.sample();
    Ok(SystemSensors { gpus, cpu })
}

fn detect_cpu_name() -> String {
    if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
        if let Some(name) = text.lines().find_map(|line| {
            line.strip_prefix("model name")
                .and_then(|rest| rest.split_once(':'))
                .map(|(_, name)| name.trim().to_owned())
        }) {
            return name;
        }
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        if let Ok(output) = std::process::Command::new("reg")
            .args([
                "query",
                r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                "/v",
                "ProcessorNameString",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        {
            let text = String::from_utf8_lossy(&output.stdout);
            if let Some(name) = text.lines().find_map(|line| {
                let (_, rest) = line.split_once("REG_SZ")?;
                let trimmed = rest.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_owned())
            }) {
                return name;
            }
        }
    }
    std::env::var("PROCESSOR_IDENTIFIER")
        .unwrap_or_else(|_| format!("{} processor", std::env::consts::ARCH))
}

#[tauri::command]
fn get_cpu_info() -> CpuInfo {
    CpuInfo {
        name: detect_cpu_name(),
        logical_threads: cpu::logical_threads(),
        arch: std::env::consts::ARCH.into(),
    }
}

/// Extra idle time in ms to approximate a duty cycle after `elapsed_ms` of
/// load. Intensity 100% is the uncapped mode and waits zero.
fn duty_cycle_wait_ms(intensity: u64, elapsed_ms: u64) -> u64 {
    if intensity >= 100 {
        return 0;
    }
    (elapsed_ms as f64 * (100 - intensity.min(100)) as f64 / intensity.max(1) as f64) as u64
}

fn require_gpu_telemetry(available: bool) -> Result<(), String> {
    if available {
        Ok(())
    } else {
        Err("GPU temperature telemetry is unavailable; refusing to run an unmonitored GPU stress test.".into())
    }
}

fn begin(state: &TestState) -> Result<Arc<AtomicBool>, String> {
    if state.running.swap(true, Ordering::SeqCst) {
        return Err("A hardware test is already running".into());
    }
    state.stop.store(false, Ordering::SeqCst);
    Ok(state.stop.clone())
}

// Reset both flags after every exit, including panics; cancel any surviving workers.
struct RunGuard {
    running: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
}

impl Drop for RunGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.running.store(false, Ordering::SeqCst);
    }
}

fn launch<F>(app: tauri::AppHandle, state: &TestState, task: F)
where
    F: std::future::Future<Output = Result<Report, String>> + Send + 'static,
{
    let running = state.running.clone();
    let stop = state.stop.clone();
    tokio::spawn(async move {
        let result = {
            let _guard = RunGuard { running, stop };
            tokio::spawn(task).await
        };
        match result {
            Ok(Ok(report)) => {
                let _ = app.emit("test-done", report);
            }
            Ok(Err(error)) => {
                let _ = app.emit("test-error", error);
            }
            Err(error) => {
                let _ = app.emit("test-error", format!("Worker terminated: {error}"));
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
async fn start_certification(
    app: tauri::AppHandle,
    state: State<'_, TestState>,
    duration_secs: Option<u64>,
    workload: Option<String>,
    intensity: Option<u64>,
    temperature_limit: Option<f64>,
    sample_ms: Option<u64>,
    include_cpu: Option<bool>,
    gpu_index: Option<u32>,
) -> Result<(), String> {
    let workload = workload.unwrap_or_else(|| "full".into());
    if !["full", "compute", "vram"].contains(&workload.as_str()) {
        return Err("Unknown GPU workload".into());
    }
    let limit = temperature_limit.unwrap_or(85.0);
    if !limit.is_finite() || !(60.0..=OVERHEAT_C).contains(&limit) {
        return Err("GPU temperature limit must be 60–92°C".into());
    }
    let stop = begin(&state)?;
    launch(
        app.clone(),
        &state,
        run_gpu(
            app,
            stop,
            duration_secs.unwrap_or(300).clamp(60, 3600),
            workload,
            intensity.unwrap_or(80).clamp(10, 100),
            limit,
            sample_ms.unwrap_or(1000).clamp(500, 2000),
            include_cpu.unwrap_or(false),
            gpu_index.unwrap_or(0),
        ),
    );
    Ok(())
}

#[tauri::command]
async fn start_cpu_test(
    app: tauri::AppHandle,
    state: State<'_, TestState>,
    duration_secs: Option<u64>,
    workload: Option<String>,
    intensity: Option<u64>,
    threads: Option<usize>,
    sample_ms: Option<u64>,
) -> Result<(), String> {
    let workload = workload.unwrap_or_else(|| "mixed".into());
    if !["mixed", "integer", "float", "memory"].contains(&workload.as_str()) {
        return Err("Unknown CPU workload".into());
    }
    let max_threads = cpu::logical_threads();
    let stop = begin(&state)?;
    launch(
        app.clone(),
        &state,
        run_cpu(
            app,
            stop,
            duration_secs.unwrap_or(300).clamp(60, 3600),
            workload,
            intensity.unwrap_or(80).clamp(10, 100),
            threads.unwrap_or(max_threads).clamp(1, max_threads),
            sample_ms.unwrap_or(1000).clamp(500, 2000),
        ),
    );
    Ok(())
}

#[tauri::command]
async fn stop_certification(state: State<'_, TestState>) -> Result<(), String> {
    state.stop.store(true, Ordering::SeqCst);
    Ok(())
}

fn spawn_cpu_workers(
    threads: usize,
    stop: &Arc<AtomicBool>,
    batches: &Arc<AtomicU64>,
    errors: &Arc<AtomicU64>,
    workload: &str,
    intensity: u64,
    deadline: Instant,
) -> Vec<std::thread::JoinHandle<()>> {
    // Dedicated OS threads prevent CPU stress loops from starving Tokio's
    // spawn_blocking pool or GPU dispatch/telemetry tasks.
    (0..threads)
        .map(|index| {
            let (stop, batches, errors, workload) = (
                stop.clone(),
                batches.clone(),
                errors.clone(),
                workload.to_owned(),
            );
            std::thread::Builder::new()
                .name(format!("certigpu-cpu-{index}"))
                .spawn(move || {
                    cpu::run_worker(stop, batches, errors, workload, intensity, deadline)
                })
                .expect("failed to spawn CPU worker thread")
        })
        .collect()
}

async fn run_cpu(
    app: tauri::AppHandle,
    stop: Arc<AtomicBool>,
    seconds: u64,
    workload: String,
    intensity: u64,
    threads: usize,
    sample_ms: u64,
) -> Result<Report, String> {
    let cpu_monitor = CpuMonitor::default();
    let mode = if intensity >= 100 {
        "MAX (uncapped)".to_owned()
    } else {
        format!("{intensity}% duty cycle")
    };
    let _ = app.emit(
        "test-log",
        format!("CPU {workload}: {threads} threads at {mode}. Polling CPU utilization and thermal sensors."),
    );
    let batches = Arc::new(AtomicU64::new(0));
    let errors = Arc::new(AtomicU64::new(0));
    let mut temps = Vec::new();
    let mut peak_temp = 0.0f64;
    let mut temp_source = String::from("Unavailable");
    let start = Instant::now();
    let deadline = start + Duration::from_secs(seconds);
    let handles = spawn_cpu_workers(threads, &stop, &batches, &errors, &workload, intensity, deadline);
    let mut ticker = tokio::time::interval(Duration::from_millis(sample_ms));
    while Instant::now() < deadline && !stop.load(Ordering::SeqCst) {
        ticker.tick().await;
        let snap = cpu_monitor.sample();
        if let Some(t) = snap.temp_c {
            temps.push(t);
            peak_temp = peak_temp.max(t);
            temp_source = snap.temp_source.clone();
        }
        let _ = app.emit(
            "telemetry",
            serde_json::json!({
                "progress": (start.elapsed().as_secs_f64() / seconds as f64 * 100.0).min(100.0),
                "cpu_ops": batches.load(Ordering::Relaxed),
                "cpu_util": snap.utilization_pct,
                "cpu_temp": snap.temp_c,
                "cpu_temp_source": snap.temp_source,
                "cpu_clock_mhz": snap.clock_mhz,
            }),
        );
        if handles.iter().any(|h| h.is_finished()) && Instant::now() < deadline {
            stop.store(true, Ordering::SeqCst);
        }
    }
    let stopped = stop.load(Ordering::SeqCst);
    stop.store(true, Ordering::SeqCst);
    let mut worker_error = None;
    for handle in handles {
        if handle.join().is_err() {
            worker_error.get_or_insert_with(|| "CPU worker thread panicked".to_owned());
        }
    }
    if let Some(error) = worker_error {
        return Err(error);
    }
    let errors = errors.load(Ordering::Relaxed);
    let avg_temp = (!temps.is_empty()).then(|| temps.iter().sum::<f64>() / temps.len() as f64);
    let max_hotspot = (!temps.is_empty()).then_some(peak_temp);
    let temp_note = if avg_temp.is_some() {
        format!("Peak temperature: {peak_temp:.1}°C ({temp_source}).")
    } else {
        "CPU temperature sensor unavailable; monitor externally.".to_owned()
    };
    let verdict = if errors > 0 {
        "FAILED — CPU ERRORS"
    } else if stopped {
        "STOPPED BY USER"
    } else {
        "COMPLETED"
    };
    let _ = app.emit(
        "test-log",
        format!(
            "{verdict}: {} verified batches, {errors} errors. {temp_note}",
            batches.load(Ordering::Relaxed)
        ),
    );
    Ok(Report {
        health_score: 0,
        verdict: verdict.into(),
        summary: format!(
            "{threads} threads; {} verified batches; {errors} errors. {temp_note}",
            batches.load(Ordering::Relaxed)
        ),
        verify_url: String::new(),
        cert_id: format!("CPU-{:016X}", rand::random::<u64>()),
        avg_temp,
        max_hotspot,
        vram_errors: None,
        cpu_errors: Some(errors),
        perf_vs_avg: format!(
            "{:.0} batches/s",
            batches.load(Ordering::Relaxed) as f64 / start.elapsed().as_secs_f64().max(0.001)
        ),
    })
}

#[allow(clippy::too_many_arguments)]
async fn run_gpu(
    app: tauri::AppHandle,
    stop: Arc<AtomicBool>,
    seconds: u64,
    workload: String,
    intensity: u64,
    limit: f64,
    sample_ms: u64,
    include_cpu: bool,
    gpu_index: u32,
) -> Result<Report, String> {
    let uncapped = intensity >= 100;
    let mut gpu = Gpu::detect_index(gpu_index);
    let telemetry_ok = gpu.is_real();
    require_gpu_telemetry(telemetry_ok)?;
    let cpu_monitor = CpuMonitor::default();
    let gpu_info = gpu.info();
    let free_vram_mb = gpu.free_vram_mb();
    let ctx = stress::GpuContext::new_with_vram_hint(&gpu_info.name, free_vram_mb).await?;
    let adapter = ctx.adapter_info();
    let vram_test_bytes = stress::recommended_vram_bytes(free_vram_mb);
    let vram_test_mib = vram_test_bytes / (1024 * 1024);
    let start = Instant::now();
    let deadline = start + Duration::from_secs(seconds);
    let mut temps = Vec::new();
    let mut peak = 0.0f64;
    let mut peak_power = 0.0f64;
    let mut clock_sum = 0.0;
    let mut vram_errors = None;
    let mut overheated = false;
    let mut compute_dispatches = 0u64;
    let mut run_error = None;
    let cpu_batches = Arc::new(AtomicU64::new(0));
    let cpu_errors = Arc::new(AtomicU64::new(0));
    let cpu_threads = if include_cpu {
        cpu::logical_threads()
    } else {
        0
    };
    let cpu_handles = if include_cpu {
        spawn_cpu_workers(
            cpu_threads,
            &stop,
            &cpu_batches,
            &cpu_errors,
            "mixed",
            intensity,
            deadline,
        )
    } else {
        Vec::new()
    };
    let mode_note = if uncapped {
        "sustained MAX load; no software temperature cutoff".to_owned()
    } else {
        format!("{intensity}% duty cycle; thermal cutoff {limit:.0}°C")
    };
    let cpu_note = if include_cpu {
        format!("Combined CPU load on {cpu_threads} threads.")
    } else {
        "GPU-only mode (CPU unloaded).".to_owned()
    };
    let _ = app.emit(
        "test-log",
        format!(
            "Target GPU #{gpu_index}: {} | Adapter: {} ({}, {}).",
            gpu_info.name, adapter.name, adapter.backend, adapter.device_type
        ),
    );
    let _ = app.emit(
        "test-log",
        format!("GPU {workload}: {seconds}s, {mode_note}. {cpu_note}"),
    );
    let mut next_sample = start;
    while Instant::now() < deadline && !stop.load(Ordering::SeqCst) {
        if Instant::now() >= next_sample {
            if telemetry_ok {
                let mut sample = match gpu
                    .sample((start.elapsed().as_secs_f64() / seconds as f64 * 100.0).min(100.0))
                {
                    Ok(sample) => sample,
                    Err(error) => {
                        run_error = Some(error.to_string());
                        break;
                    }
                };
                if sample.gpu_temp <= 0.0 {
                    run_error = Some("GPU temperature sensor unavailable; test aborted.".into());
                    break;
                }
                let cpu_snap = cpu_monitor.sample();
                sample.cpu_temp = cpu_snap.temp_c;
                sample.cpu_temp_source = cpu_snap.temp_source;
                sample.cpu_util = cpu_snap.utilization_pct;
                sample.cpu_clock_mhz = cpu_snap.clock_mhz;
                peak = peak.max(sample.gpu_temp);
                peak_power = peak_power.max(sample.power_draw);
                temps.push(sample.gpu_temp);
                clock_sum += sample.clock_mhz;
                let _ = app.emit("telemetry", &sample);
                if !uncapped && sample.gpu_temp >= limit {
                    overheated = true;
                    break;
                }
            }
            next_sample = Instant::now() + Duration::from_millis(sample_ms);
        }
        if stop.load(Ordering::SeqCst) || Instant::now() >= deadline {
            break;
        }
        let dispatch_start = Instant::now();
        if workload == "vram" || (workload == "full" && vram_errors.is_none()) {
            let _ = app.emit(
                "test-log",
                format!(
                    "Verifying VRAM: zero, all-one, alternating and address patterns ({vram_test_mib} MiB in 32 MiB chunks)."
                ),
            );
            let result = ctx
                .vram_pattern_test(vram_test_bytes, &stop, deadline, || {
                    let sample = gpu.sample(0.0)?;
                    if sample.gpu_temp <= 0.0 {
                        return Err("GPU temperature sensor lost".into());
                    }
                    peak = peak.max(sample.gpu_temp);
                    peak_power = peak_power.max(sample.power_draw);
                    if !uncapped && sample.gpu_temp >= limit {
                        overheated = true;
                        return Err("GPU temperature limit reached".into());
                    }
                    Ok(())
                })
                .await;
            let interrupted = stop.load(Ordering::SeqCst) || Instant::now() >= deadline;
            match handle_vram_result(result, overheated, interrupted) {
                Err(error) => {
                    run_error = Some(error);
                    break;
                }
                Ok(Some(n)) => {
                    vram_errors = Some(vram_errors.unwrap_or(0u32).saturating_add(n));
                    if interrupted {
                        break;
                    }
                }
                Ok(None) => break,
            }
            if vram_errors.unwrap_or(0) > 0 {
                break;
            }
            let _ = app.emit(
                "test-log",
                format!("VRAM pass complete ({vram_test_mib} MiB): 0 errors."),
            );
        } else if uncapped {
            ctx.burn_burst();
            compute_dispatches += 1;
        } else {
            ctx.burn_once();
            compute_dispatches += 1;
        }
        if !uncapped {
            let idle_until = dispatch_start
                + Duration::from_millis(duty_cycle_wait_ms(
                    intensity,
                    dispatch_start.elapsed().as_millis() as u64,
                ));
            while Instant::now() < idle_until
                && Instant::now() < deadline
                && !stop.load(Ordering::SeqCst)
            {
                tokio::time::sleep(
                    idle_until
                        .saturating_duration_since(Instant::now())
                        .min(Duration::from_millis(100)),
                )
                .await;
            }
        }
        tokio::task::yield_now().await;
    }
    ctx.wait_idle();
    let stopped = stop.load(Ordering::SeqCst);
    stop.store(true, Ordering::SeqCst);
    let mut worker_error = None;
    for handle in cpu_handles {
        if handle.join().is_err() {
            worker_error.get_or_insert_with(|| "CPU worker thread panicked".to_owned());
        }
    }
    if let Some(error) = run_error.or(worker_error) {
        return Err(error);
    }
    let cpu_err_count = cpu_errors.load(Ordering::Relaxed);
    let cpu_batch_count = cpu_batches.load(Ordering::Relaxed);
    if telemetry_ok && temps.is_empty() {
        return Err("No telemetry collected".into());
    }
    let avg = if temps.is_empty() {
        0.0
    } else {
        temps.iter().sum::<f64>() / temps.len() as f64
    };
    let (mut score, mut verdict, mut summary) = health_assessment(
        vram_errors.unwrap_or(0),
        overheated,
        stopped,
        avg,
        peak,
        false,
    );
    if overheated {
        summary =
            format!("GPU reached {peak:.0}°C. Configured limit: {limit:.0}°C. Test aborted.");
    }
    if !stopped
        && !overheated
        && vram_errors.unwrap_or(0) == 0
        && (workload != "full" || vram_errors.is_none() || compute_dispatches == 0)
    {
        score = 0;
        verdict = "COMPLETED — LIMITED SCOPE".into();
        summary = format!("{workload} workload completed. A full compute and VRAM run is required for certification.");
    }
    if gpu_info.is_fake {
        score = 0;
        verdict = "IDENTITY CHECK FAILED".into();
        summary = gpu_info.fake_reason;
    }
    if include_cpu && cpu_err_count > 0 {
        score = 0;
        verdict = "FAILED — CPU ERRORS".into();
        summary = format!("{cpu_err_count} CPU verification errors during the combined GPU + CPU run ({cpu_batch_count} batches). The GPU load stopped with it.");
    }
    let _ = app.emit(
        "test-log",
        if include_cpu {
            format!("{verdict}. Peak {peak:.1}°C, {peak_power:.1} W, {cpu_batch_count} CPU batches.")
        } else {
            format!("{verdict}. Peak {peak:.1}°C, {peak_power:.1} W, {compute_dispatches} compute bursts.")
        },
    );
    Ok(Report {
        health_score: score,
        verdict,
        summary,
        verify_url: String::new(),
        cert_id: format!("CG-{:016X}", rand::random::<u64>()),
        avg_temp: Some(avg),
        max_hotspot: Some(peak),
        vram_errors,
        cpu_errors: if include_cpu {
            Some(cpu_err_count)
        } else {
            None
        },
        perf_vs_avg: format!(
            "{:.0} MHz avg clock · {:.1} W peak",
            clock_sum / temps.len() as f64,
            peak_power
        ),
    })
}

fn health_assessment(
    vram_errors: u32,
    overheated: bool,
    stopped: bool,
    avg_temp: f64,
    max_temp: f64,
    simulated: bool,
) -> (u32, String, String) {
    let suffix = if simulated { " (SIMULATED)" } else { "" };
    if stopped {
        return (
            0,
            format!("STOPPED BY USER{}", suffix),
            "Certification was stopped before completion \u{2014} no verdict.".to_string(),
        );
    }
    if overheated {
        return (
            45,
            format!("ABORTED \u{2014} OVERHEAT{}", suffix),
            format!(
                "GPU hit {:.0}°C (limit {:.0}°C). Check cooling, airflow and fan curves before re-running.",
                max_temp, OVERHEAT_C
            ),
        );
    }
    if vram_errors > 0 {
        return (
            40,
            format!("FAILED \u{2014} VRAM ERRORS{}", suffix),
            format!(
                "{} VRAM word errors detected during the pattern test. The card is unstable.",
                vram_errors
            ),
        );
    }
    let mut score: u32 = 100;
    let mut notes = Vec::new();
    if max_temp > 87.0 {
        score = score.saturating_sub(15);
        notes.push(format!("peak {:.0}°C is hot", max_temp));
    } else if max_temp > 83.0 {
        score = score.saturating_sub(10);
        notes.push(format!("peak {:.0}°C is warm", max_temp));
    }
    if avg_temp > 80.0 {
        score = score.saturating_sub(5);
        notes.push(format!("avg {:.0}°C under sustained load", avg_temp));
    }
    let verdict = if score >= 90 {
        "CERTIFIED"
    } else {
        "NEEDS ATTENTION"
    };
    let summary = if notes.is_empty() {
        "Thermals, VRAM and clocks all within healthy ranges.".to_string()
    } else {
        format!("Passed, but note: {}.", notes.join("; "))
    };
    (score, format!("{}{}", verdict, suffix), summary)
}

fn main() {
    tauri::Builder::default()
        .manage(TestState::default())
        .manage(SensorState::default())
        .invoke_handler(tauri::generate_handler![
            get_gpu_info,
            get_gpus,
            get_cpu_info,
            get_system_sensors,
            start_certification,
            start_cpu_test,
            stop_certification
        ])
        .run(tauri::generate_context!())
        .expect("failed to run CertiGPU");
}

fn handle_vram_result(
    result: Result<u32, stress::VramTestError>,
    overheated: bool,
    interrupted: bool,
) -> Result<Option<u32>, String> {
    match result {
        Ok(n) => Ok(Some(n)),
        Err(_) if overheated => Ok(None),
        Err(stress::VramTestError::SafetyCheck(e)) => Err(e),
        Err(stress::VramTestError::Interrupted(errors)) => Ok(Some(errors)),
        Err(stress::VramTestError::Readback { errors, .. }) if interrupted => Ok(Some(errors)),
        Err(stress::VramTestError::Readback { message, .. }) => Err(message),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_safety_error_survives_interruption() {
        let error = stress::VramTestError::SafetyCheck("GPU temperature sensor lost".into());
        assert_eq!(
            handle_vram_result(Err(error), false, true),
            Err("GPU temperature sensor lost".into())
        );
    }

    #[test]
    fn vram_result_preserves_interruption_and_overheat_behavior() {
        use stress::VramTestError::*;
        assert_eq!(handle_vram_result(Ok(3), false, true), Ok(Some(3)));
        assert_eq!(
            handle_vram_result(Err(Interrupted(3)), false, true),
            Ok(Some(3))
        );
        assert_eq!(
            handle_vram_result(Err(SafetyCheck("limit".into())), true, true),
            Ok(None)
        );
        assert_eq!(
            handle_vram_result(
                Err(Readback {
                    errors: 4,
                    message: "readback".into()
                }),
                false,
                true
            ),
            Ok(Some(4))
        );
        assert_eq!(
            handle_vram_result(
                Err(Readback {
                    errors: 4,
                    message: "readback".into()
                }),
                false,
                false
            ),
            Err("readback".into())
        );
    }

    #[test]
    fn gpu_run_requires_temperature_telemetry() {
        assert!(require_gpu_telemetry(true).is_ok());
        assert!(require_gpu_telemetry(false)
            .unwrap_err()
            .contains("telemetry"));
    }

    #[test]
    fn test_health_assessment_stopped() {
        let (score, verdict, _) = health_assessment(0, false, true, 50.0, 60.0, false);
        assert_eq!(score, 0);
        assert_eq!(verdict, "STOPPED BY USER");
    }

    #[test]
    fn test_health_assessment_overheated() {
        let (score, verdict, _) = health_assessment(0, true, false, 80.0, 95.0, false);
        assert_eq!(score, 45);
        assert_eq!(verdict, "ABORTED — OVERHEAT");
    }

    #[test]
    fn test_health_assessment_vram_errors() {
        let (score, verdict, _) = health_assessment(5, false, false, 60.0, 70.0, false);
        assert_eq!(score, 40);
        assert_eq!(verdict, "FAILED — VRAM ERRORS");
    }

    #[test]
    fn test_health_assessment_perfect() {
        let (score, verdict, _) = health_assessment(0, false, false, 60.0, 70.0, false);
        assert_eq!(score, 100);
        assert_eq!(verdict, "CERTIFIED");
    }

    #[test]
    fn test_uncapped_intensity_has_no_duty_idle() {
        assert_eq!(duty_cycle_wait_ms(100, 5), 0);
        assert_eq!(duty_cycle_wait_ms(150, 5), 0);
    }

    #[test]
    fn test_capped_intensity_scales_idle_with_load() {
        assert_eq!(duty_cycle_wait_ms(50, 4), 4);
        assert_eq!(duty_cycle_wait_ms(10, 2), 18);
        assert_eq!(duty_cycle_wait_ms(80, 10), 2);
    }
}
