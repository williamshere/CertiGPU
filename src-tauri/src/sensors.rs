//! Cross-platform CPU sensors: utilization %, clock speed, and temperature.
//!
//! Sources are strictly honest about what they measure:
//! - Utilization: Win32 `GetSystemTimes` (Windows) or `/proc/stat` (Linux).
//! - Temperature: LibreHardwareMonitor / OpenHardwareMonitor WMI when running,
//!   otherwise Windows ACPI thermal zones (labeled explicitly as ACPI TZ) or
//!   Linux `/sys/class/hwmon` / `/sys/class/thermal`.
//!
//! Slow OS sensor probes (e.g., Windows WMI via hidden PowerShell) ALWAYS run on
//! a background thread so [`CpuMonitor::sample`] returns in microseconds and
//! never stalls GPU or UI telemetry loops.

use serde::Serialize;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

const SLOW_SENSOR_TTL: Duration = Duration::from_secs(4);

#[derive(Debug, Clone, Default, Serialize)]
pub struct CpuTelemetry {
    pub utilization_pct: Option<f64>,
    pub temp_c: Option<f64>,
    pub temp_source: String,
    pub clock_mhz: Option<f64>,
}

#[derive(Clone, Copy)]
struct CpuTimes {
    idle: u64,
    total: u64,
}

struct CachedSlowSensors {
    updated_at: Option<Instant>,
    temp_c: Option<f64>,
    temp_source: String,
    clock_mhz: Option<f64>,
}

impl Default for CachedSlowSensors {
    fn default() -> Self {
        Self {
            updated_at: None,
            temp_c: None,
            temp_source: "Unavailable".to_owned(),
            clock_mhz: None,
        }
    }
}

pub struct CpuMonitor {
    prev_times: Mutex<Option<CpuTimes>>,
    slow: Arc<Mutex<CachedSlowSensors>>,
    refreshing: Arc<AtomicBool>,
}

impl Default for CpuMonitor {
    fn default() -> Self {
        Self {
            prev_times: Mutex::new(read_cpu_times()),
            slow: Arc::new(Mutex::new(CachedSlowSensors::default())),
            refreshing: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl CpuMonitor {
    /// Non-blocking CPU telemetry sample. Utilization uses fast OS counters
    /// inline; temperature and clock probes refresh asynchronously in a
    /// background thread when stale so callers are never stalled.
    pub fn sample(&self) -> CpuTelemetry {
        let utilization_pct = self.sample_utilization();
        let (temp_c, temp_source, clock_mhz) = self.sample_slow_nonblocking();
        CpuTelemetry {
            utilization_pct,
            temp_c,
            temp_source,
            clock_mhz,
        }
    }

    fn sample_utilization(&self) -> Option<f64> {
        let current = read_cpu_times()?;
        let mut prev_guard = self.prev_times.lock().ok()?;
        let pct = prev_guard.and_then(|prev| compute_cpu_usage(prev, current));
        *prev_guard = Some(current);
        pct
    }

    fn sample_slow_nonblocking(&self) -> (Option<f64>, String, Option<f64>) {
        let (cached, needs_refresh) = match self.slow.lock() {
            Ok(guard) => {
                let stale = match guard.updated_at {
                    Some(ts) => ts.elapsed() >= SLOW_SENSOR_TTL,
                    None => true,
                };
                (
                    (guard.temp_c, guard.temp_source.clone(), guard.clock_mhz),
                    stale,
                )
            }
            Err(_) => return (None, "Unavailable".to_owned(), None),
        };
        if needs_refresh && !self.refreshing.swap(true, Ordering::AcqRel) {
            let slow = self.slow.clone();
            let refreshing = self.refreshing.clone();
            let _ = std::thread::Builder::new()
                .name("certigpu-cpu-sensors".to_owned())
                .spawn(move || {
                    let fresh = read_slow_cpu_sensors();
                    if let Ok(mut guard) = slow.lock() {
                        guard.updated_at = Some(Instant::now());
                        guard.temp_c = fresh.0;
                        guard.temp_source = fresh.1;
                        guard.clock_mhz = fresh.2;
                    }
                    refreshing.store(false, Ordering::Release);
                });
        }
        cached
    }
}

fn compute_cpu_usage(prev: CpuTimes, cur: CpuTimes) -> Option<f64> {
    let total_delta = cur.total.saturating_sub(prev.total);
    if total_delta == 0 {
        return None;
    }
    let idle_delta = cur.idle.saturating_sub(prev.idle).min(total_delta);
    let busy = total_delta - idle_delta;
    let pct = (busy as f64 / total_delta as f64) * 100.0;
    Some((pct.clamp(0.0, 100.0) * 10.0).round() / 10.0)
}

#[cfg(target_os = "windows")]
fn read_cpu_times() -> Option<CpuTimes> {
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    impl FileTime {
        fn as_u64(&self) -> u64 {
            ((self.high as u64) << 32) | (self.low as u64)
        }
    }
    extern "system" {
        fn GetSystemTimes(
            idle_time: *mut FileTime,
            kernel_time: *mut FileTime,
            user_time: *mut FileTime,
        ) -> i32;
    }
    let mut idle = FileTime::default();
    let mut kernel = FileTime::default();
    let mut user = FileTime::default();
    let ok = unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) };
    if ok == 0 {
        return None;
    }
    let idle_u = idle.as_u64();
    let total_u = kernel.as_u64().saturating_add(user.as_u64());
    Some(CpuTimes {
        idle: idle_u,
        total: total_u,
    })
}

#[cfg(target_os = "linux")]
fn read_cpu_times() -> Option<CpuTimes> {
    let text = std::fs::read_to_string("/proc/stat").ok()?;
    let line = text.lines().find(|l| l.starts_with("cpu "))?;
    let fields: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .filter_map(|v| v.parse::<u64>().ok())
        .collect();
    if fields.len() < 4 {
        return None;
    }
    let idle = fields[3].saturating_add(*fields.get(4).unwrap_or(&0));
    let total: u64 = fields.iter().copied().sum();
    Some(CpuTimes { idle, total })
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn read_cpu_times() -> Option<CpuTimes> {
    None
}

#[cfg(target_os = "windows")]
fn read_slow_cpu_sensors() -> (Option<f64>, String, Option<f64>) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    // Checks LibreHardwareMonitor/OpenHardwareMonitor first for true CPU
    // Package/Core temp, then falls back to ACPI thermal zones (labeled
    // explicitly as ACPI TZ since many motherboards report a static board value).
    let ps = r#"
$ErrorActionPreference = 'SilentlyContinue'
$temp = $null
$src = 'Unavailable'
foreach ($ns in @('root\LibreHardwareMonitor', 'root\OpenHardwareMonitor')) {
  $label = if ($ns -like '*Libre*') { 'LibreHardwareMonitor' } else { 'OpenHardwareMonitor' }
  $sensors = Get-CimInstance -Namespace $ns -ClassName Sensor | Where-Object { $_.SensorType -eq 'Temperature' -and $_.Parent -match 'cpu' }
  if ($sensors) {
    $pick = $sensors | Where-Object { $_.Name -match 'Package|Tctl|Tdie|Core Max|Average' } | Select-Object -First 1
    if (-not $pick) { $pick = $sensors | Select-Object -First 1 }
    if ($pick -and $pick.Value -gt 0 -and $pick.Value -lt 130) {
      $temp = [double]$pick.Value
      $src = "$label ($($pick.Name))"
      break
    }
  }
}
if ($null -eq $temp) {
  $zones = Get-CimInstance -ClassName Win32_PerfFormattedData_Counters_ThermalZoneInformation
  $best = $null
  foreach ($z in $zones) {
    $c = if ($z.HighPrecisionTemperature -gt 0) { ($z.HighPrecisionTemperature / 10.0) - 273.15 } elseif ($z.Temperature -gt 0) { $z.Temperature - 273.15 } else { $null }
    if ($null -ne $c -and $c -gt 0 -and $c -lt 125) {
      if ($null -eq $best -or $c -gt $best.c) { $best = @{ c = $c; name = $z.Name } }
    }
  }
  if ($best) {
    $temp = [Math]::Round($best.c, 1)
    $src = "ACPI TZ ($($best.name))"
  }
}
$clk = (Get-CimInstance -ClassName Win32_Processor | Measure-Object -Property CurrentClockSpeed -Average).Average
@{ temp = $temp; source = $src; clock = $clk } | ConvertTo-Json -Compress
"#;

    let output = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", ps])
        .creation_flags(CREATE_NO_WINDOW)
        .output();

    if let Ok(out) = output {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(text.trim()) {
                let temp = v
                    .get("temp")
                    .and_then(|x| x.as_f64())
                    .filter(|t| t.is_finite() && *t > 0.0 && *t < 130.0)
                    .map(|t| (t * 10.0).round() / 10.0);
                let src = v
                    .get("source")
                    .and_then(|x| x.as_str())
                    .unwrap_or("Unavailable")
                    .to_owned();
                let clock = v
                    .get("clock")
                    .and_then(|x| x.as_f64())
                    .filter(|c| c.is_finite() && *c > 0.0)
                    .map(|c| c.round());
                return (temp, src, clock);
            }
        }
    }
    (None, "Unavailable".to_owned(), None)
}

#[cfg(target_os = "linux")]
fn read_slow_cpu_sensors() -> (Option<f64>, String, Option<f64>) {
    let (temp_c, temp_source) = read_linux_cpu_temp();
    let clock_mhz = read_linux_cpu_clock();
    (temp_c, temp_source, clock_mhz)
}

#[cfg(target_os = "linux")]
fn read_linux_cpu_temp() -> (Option<f64>, String) {
    let preferred = ["coretemp", "k10temp", "zenpower", "cpu_thermal", "soc_thermal"];
    if let Ok(entries) = std::fs::read_dir("/sys/class/hwmon") {
        let mut fallback: Option<(f64, String)> = None;
        for entry in entries.flatten() {
            let path = entry.path();
            let chip = std::fs::read_to_string(path.join("name"))
                .unwrap_or_default()
                .trim()
                .to_owned();
            let is_cpu = preferred.iter().any(|p| chip.contains(p));
            if let Ok(files) = std::fs::read_dir(&path) {
                for file in files.flatten() {
                    let fname = file.file_name().to_string_lossy().to_string();
                    if fname.starts_with("temp") && fname.ends_with("_input") {
                        if let Ok(raw) = std::fs::read_to_string(file.path()) {
                            if let Ok(milli_c) = raw.trim().parse::<f64>() {
                                let c = milli_c / 1000.0;
                                if c > 0.0 && c < 130.0 {
                                    let label = format!("hwmon ({chip})");
                                    if is_cpu {
                                        return (Some((c * 10.0).round() / 10.0), label);
                                    }
                                    if fallback.is_none() {
                                        fallback = Some(((c * 10.0).round() / 10.0, label));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some((c, label)) = fallback {
            return (Some(c), label);
        }
    }
    if let Ok(entries) = std::fs::read_dir("/sys/class/thermal") {
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if !name.starts_with("thermal_zone") {
                continue;
            }
            if let Ok(raw) = std::fs::read_to_string(path.join("temp")) {
                if let Ok(milli_c) = raw.trim().parse::<f64>() {
                    let c = milli_c / 1000.0;
                    if c > 0.0 && c < 130.0 {
                        let ztype = std::fs::read_to_string(path.join("type"))
                            .unwrap_or_default()
                            .trim()
                            .to_owned();
                        return (
                            Some((c * 10.0).round() / 10.0),
                            format!("thermal_zone ({ztype})"),
                        );
                    }
                }
            }
        }
    }
    (None, "Unavailable".to_owned())
}

#[cfg(target_os = "linux")]
fn read_linux_cpu_clock() -> Option<f64> {
    let entries = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
    let mut sum = 0.0;
    let mut count = 0u32;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("cpu") || !name[3..].chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let freq_path = entry.path().join("cpufreq/scaling_cur_freq");
        if let Ok(raw) = std::fs::read_to_string(freq_path) {
            if let Ok(khz) = raw.trim().parse::<f64>() {
                sum += khz / 1000.0;
                count += 1;
            }
        }
    }
    (count > 0).then(|| (sum / count as f64).round())
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn read_slow_cpu_sensors() -> (Option<f64>, String, Option<f64>) {
    (None, "Unavailable".to_owned(), None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_usage_computes_delta_percentage() {
        let p = CpuTimes {
            idle: 100,
            total: 200,
        };
        let c = CpuTimes {
            idle: 125,
            total: 300,
        };
        assert_eq!(compute_cpu_usage(p, c), Some(75.0));
        assert_eq!(compute_cpu_usage(c, c), None);
    }

    #[test]
    fn cpu_monitor_sample_is_non_blocking() {
        let mon = CpuMonitor::default();
        let start = Instant::now();
        let s = mon.sample();
        // Must return immediately even while background slow sensor probe runs.
        assert!(start.elapsed() < Duration::from_millis(100));
        if let Some(u) = s.utilization_pct {
            assert!((0.0..=100.0).contains(&u));
        }
        if let Some(t) = s.temp_c {
            assert!((0.0..=130.0).contains(&t));
        }
    }
}
