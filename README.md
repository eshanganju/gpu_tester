# GPU Stress Center

A lightweight, zero-dependency **NVIDIA GPU Telemetry Dashboard & Multi-Workload Stress Test Suite** for Windows, packaged as both a browser dashboard and a standalone desktop app.

Built directly on Python's standard library + native Windows `nvml.dll` and `OpenCL.dll` bindings (`ctypes`) — no CUDA Toolkit, PyTorch, or Node.js required.

<p align="left">
  <img src="static/icon.png" width="96" alt="GPU Stress Center Icon" />
</p>

## Features

### Real-Time Hardware Telemetry (4 Hz via NVML)
- **Live Gauges & 2-Minute Time-Series Charts:** GPU core utilization, memory controller load, VRAM usage, temperature, board power draw vs. TDP limit, Graphics/SM/Memory/Video clocks, fan speeds, and PCIe TX/RX throughput.
- **Hardware Diagnostics:** Performance state (`P0`–`P8`), active PCIe link generation & lane width, NVENC/NVDEC utilization, active clock throttle/event reasons, session peak tracking, and active GPU processes.

### 6 Native OpenCL GPU Stress Workloads
All workloads are compiled at runtime directly for your GPU via NVIDIA's OpenCL JIT compiler and dispatched in WDDM-safe batches (<80 ms) to prevent driver timeouts and keep emergency stop instantaneous:
1. **FP32 Compute Fury** — 8-way unrolled `float4` FMA chains saturating FP32 ALUs (`TFLOP/s`).
2. **Matrix Multiply (Tiled SGEMM)** — Shared-memory tiled `C = A × B` simulating AI/HPC power & thermal loads (`TFLOP/s`).
3. **SFU + FP64 Torture** — Transcendentals (`sin`, `cos`, `exp`, `log`, `rsqrt`) + IEEE-754 double-precision math (`GOps/s`).
4. **VRAM Bandwidth & Integrity** — Multi-GB chunked GDDR STREAM Triad (`GB/s`) paired with rotating bit-pattern write/verify checks and an atomic bit-error counter.
5. **PCIe DMA Bus Stress** — 128 MiB bidirectional Host↔GPU memory transfers (`H2D` / `D2H GB/s`).
6. **Combined Full Torture ("Max Burn")** — Pipelines SGEMM + FP32 FMA + SFU + VRAM Triad simultaneously for maximum sustained power and thermal load.

### Interactive WebGL2 3D Graphics Stress
- Real-time procedural **3D Raymarching** viewport inside the dashboard (**Mandelbulb Fractal**, **Infinite Neon Gyroid**, and **Hyper-Voronoi Plasma**) with adjustable raymarch steps (32–256), supersampling scale (`0.5×–3×`), and multi-pass overdraw (`1×–6×`).

### Safety & Controls
- **Automatic Thermal Safety Cutoff** (default **85°C**, adjustable 68°C–89°C in the UI) halts any running test and releases VRAM immediately if reached.
- **Configurable Intensity (20%–100%)**, duration timer (15s–5m or Continuous), and VRAM target (2 GB–14 GB).
- **Emergency STOP ALL** button and `Esc` keyboard shortcut.

---

## Requirements
- Windows 10/11 with an NVIDIA GPU (uses system `nvml.dll` & `OpenCL.dll` from NVIDIA drivers)
- Python 3.10+ (standard library only; Pillow is only needed if regenerating icons via `build_icon.py`)
- Microsoft Edge or Google Chrome (for standalone desktop app mode; falls back to default browser otherwise)

---

## Quick Start

### Option 1: Standalone Desktop App (Recommended)
Create the Desktop shortcut with the custom sweating-PC icon:
```powershell
powershell -ExecutionPolicy Bypass -File .\create_shortcut.ps1
```
Then double-click **GPU Stress Center** on your Desktop. Closing the app window automatically stops any running stress test and shuts down the background server.

### Option 2: Browser Mode
Double-click `start_dashboard.bat` or run:
```powershell
python server.py --port 8765 --open
```
Then open `http://127.0.0.1:8765`.

---

## Project Structure

| File | Description |
| --- | --- |
| `gpu_telemetry.py` | Direct `nvml.dll` (`ctypes`) hardware telemetry collector & 4 Hz poller |
| `stress_engine.py` | Native `OpenCL.dll` (`ctypes`) stress kernels, safety monitor, and run history |
| `server.py` | Threaded HTTP + Server-Sent Events (`/api/stream`) backend |
| `static/` | Browser UI (`index.html`, `styles.css`, `app.js`, `manifest.json`, icons) |
| `app_launcher.pyw` | Windowless desktop app launcher (Edge/Chrome `--app` mode + lifecycle cleanup) |
| `create_shortcut.ps1` | Creates the Windows Desktop shortcut with `assets/sweating_pc.ico` |
| `build_icon.py` | Converts artwork into multi-resolution `.ico` and PNG favicons |
| `launch.ps1` / `start_dashboard.bat` | One-click browser launchers |
