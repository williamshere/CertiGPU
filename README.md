# CertiGPU

Free hardware testing and configuration tools built with React, Vite, Tauri 2, Rust and wgpu. All tests, reports, local QR codes, settings and script exports are available without payment, subscriptions, accounts or cloud services.

## Tools

- **GPU tests:** full compute and VRAM run, compute-only stress, or repeated VRAM integrity passes. Four address/XOR patterns are verified using a reusable shader/buffer pipeline across a dynamic window of up to 512 MiB (40% of reported free VRAM, in 32 MiB chunks; not a full-capacity VRAM test). GPU compute uses a mixed INT32 + FP32 FMA shader and runs **GPU-only by default** so the CPU stays unloaded and the GPU can reach ~100% utilization; enable **Also load CPU (combined test)** on the Stress tests page to run both together.

NVIDIA NVML supplies live telemetry (temperature, GPU utilization %, power draw, clocks, fan %, free/used VRAM); wgpu selects the matching discrete NVIDIA GPU (preferring Vulkan/DX12 and rejecting CPU/software adapters). GPU stress tests require live NVIDIA temperature telemetry and stop before loading when it is unavailable. Native testing supports one NVIDIA GPU; multiple NVIDIA devices are unsupported.

Missing compute contexts or sensors produce errors rather than certification.
- **CPU tests:** mixed, integer hash, floating-point arithmetic and memory verification workloads. Choose up to the machine's logical thread count (defaults to all logical threads when no saved preference exists, editable right on the Stress tests page), 10–100% duty cycle and 1–60 minutes. 100% intensity is uncapped: no duty-cycle idling, and GPU runs at 100% additionally drop the temperature auto-stop. CPU workers run on dedicated OS threads so they do not starve Tokio or GPU dispatch. Memory use is bounded to 1 MiB per worker. Live CPU utilization, clock speed, and best-effort temperature telemetry are polled asynchronously via `sensors.rs` (using LibreHardwareMonitor/OpenHardwareMonitor WMI when running, Windows ACPI thermal zones, or Linux hwmon/thermal), labeled explicitly by source. CPU reports describe verified workloads, not thermal health certification.
- **Settings:** persistent duration, intensity, CPU workers, GPU temperature cutoff (60–92°C), telemetry interval, temperature units, appearance and local report saving. Defaults apply to new sessions.
- **Reports:** keep up to 50 reports locally, inspect results and export JSON and local QR payloads for free. QR codes contain an ID and verdict, not a digital signature or online verification link. Stopped, demo, failed and limited-scope runs are labeled explicitly.
- **Optimization:** customize and export Windows PowerShell power-plan scripts or Linux CPU governor scripts. Templates save previous state before writing and include restore commands. They never change voltage or clock offsets. Higher performance can increase heat and power use; gains depend on hardware and workloads. Linux requires cpufreq policy support and sudo; Windows power plans must exist on the target system.

The browser preview uses explicitly labeled sample devices and simulated sessions. It does not detect or stress local hardware. The desktop app uses real workloads; GPU testing requires live NVIDIA telemetry, while CPU testing remains available without it. No results are uploaded.

## Development

Node 18+ and npm are required for the web interface:

```bash
npm ci
npm run dev -- --host 0.0.0.0
npm run build
npm test
```

Vite listens on port 1420. For the desktop app, install Rust and the [Tauri platform prerequisites](https://v2.tauri.app/start/prerequisites/). Windows requires C++ Build Tools and WebView2; Linux requires GTK3 and WebKitGTK 4.1 development packages.

```bash
python src-tauri/icons/generate_icons.py
npm run tauri dev
cargo test --manifest-path src-tauri/Cargo.toml
npm run tauri build
```

Keep `@tauri-apps/api`, `@tauri-apps/cli`, and the `tauri` Rust crate on the same major/minor version (currently `2.13.x`) to avoid Tauri CLI version-mismatch errors. For GPU verification on a real NVIDIA card, run:

```bash
cargo test --manifest-path src-tauri/Cargo.toml real_gpu_burn_and_vram_probe -- --ignored --nocapture
```

## Hardware behavior

Stress tests generate sustained load. Keep vents clear and monitor cooling. GPU workloads abort at the selected edge-temperature limit (never above 92°C), except at 100% intensity, which runs uncapped with no software auto-stop; stop requests are checked between bounded GPU dispatches and VRAM readbacks. CPU cancellation is checked between verified batches. Long driver calls can delay cancellation. Hotspot and memory junction sensors are not separately measured.

This release expands the previous observation-only contract: users may now export scripts that change OS power policy. Scripts are editable and executed manually, outside the application. Review edits and keep saved state until rollback succeeds. Templates refuse to overwrite a previous rollback snapshot. CertiGPU does not execute arbitrary scripts or silently apply tuning.

Power-policy references: [Microsoft powercfg](https://learn.microsoft.com/en-us/windows-hardware/design/device-experiences/powercfg-command-line-options), [Linux CPU frequency governors](https://docs.kernel.org/admin-guide/pm/cpufreq.html).

## Layout

- `src/App.jsx`, `src/styles.css`: dashboard, tests, settings, reports and script builder
- `src/hardware.js`: settings normalization, persistence and script templates
- `src-tauri/src/main.rs`: commands, shared session lock and result orchestration
- `src-tauri/src/cpu.rs`: cancellable CPU verification workloads
- `src-tauri/src/sensors.rs`: non-blocking cross-platform CPU utilization, clock, and temperature sensors (LibreHardwareMonitor/OpenHardwareMonitor WMI, Windows ACPI TZ, or Linux hwmon/thermal)
- `src-tauri/src/gpu.rs`: NVIDIA detection and telemetry
- `src-tauri/src/stress.rs`: GPU compute and VRAM readback

## License

Copyright (c) 2026 Erik Williams. All rights reserved. Proprietary — see [LICENSE](LICENSE) for details.

## Code signing policy

Free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

- Committers and reviewers: [@williamshere](https://github.com/williamshere)
- Approvers: [@williamshere](https://github.com/williamshere)

This program will not transfer any information to other networked systems unless specifically requested by the user or the person installing or operating it.