"""Real-time NVIDIA GPU telemetry using direct NVML (nvml.dll) C API via ctypes."""

from __future__ import annotations

import collections
import ctypes as C
import os
import threading
import time
from typing import Any, Callable


ARCH_MAP = {
    2: "Kepler",
    3: "Maxwell",
    4: "Pascal",
    5: "Volta",
    6: "Turing",
    7: "Ampere",
    8: "Hopper",
    9: "Ada Lovelace",
    10: "Blackwell",
}

THROTTLE_BITS = [
    (0x0000000000000001, "GPU Idle"),
    (0x0000000000000002, "App Clocks Setting"),
    (0x0000000000000004, "SW Power Cap"),
    (0x0000000000000008, "HW Slowdown"),
    (0x0000000000000010, "Sync Boost"),
    (0x0000000000000020, "SW Thermal Slowdown"),
    (0x0000000000000040, "HW Thermal Slowdown"),
    (0x0000000000000080, "HW Power Brake"),
    (0x0000000000000100, "Display Clock Setting"),
]

NVML_VALUE_NOT_AVAILABLE_U64 = 0xFFFFFFFFFFFFFFFF


class _NvmlUtilization(C.Structure):
    _fields_ = [("gpu", C.c_uint), ("memory", C.c_uint)]


class _NvmlMemory(C.Structure):
    _fields_ = [
        ("total", C.c_ulonglong),
        ("free", C.c_ulonglong),
        ("used", C.c_ulonglong),
    ]


class _NvmlPciInfo(C.Structure):
    _fields_ = [
        ("busIdLegacy", C.c_char * 16),
        ("domain", C.c_uint),
        ("bus", C.c_uint),
        ("device", C.c_uint),
        ("pciDeviceId", C.c_uint),
        ("pciSubSystemId", C.c_uint),
        ("busId", C.c_char * 32),
    ]


class _NvmlProcessInfo(C.Structure):
    _fields_ = [
        ("pid", C.c_uint),
        ("usedGpuMemory", C.c_ulonglong),
        ("gpuInstanceId", C.c_uint),
        ("computeInstanceId", C.c_uint),
    ]


def _decode_throttle_reasons(mask: int) -> list[str]:
    if mask == 0:
        return ["None"]
    reasons = [label for bit, label in THROTTLE_BITS if mask & bit]
    return reasons or [f"0x{mask:x}"]


class GPUCollector:
    """Polls NVML at high frequency and maintains rolling history & peaks."""

    def __init__(self, device_index: int = 0, poll_interval: float = 0.25, history_len: int = 480):
        self.device_index = device_index
        self.poll_interval = poll_interval
        self.history: collections.deque[dict[str, Any]] = collections.deque(maxlen=history_len)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._listeners: list[Callable[[dict[str, Any]], None]] = []

        self._nvml = C.WinDLL("nvml.dll")
        self._setup_signatures()
        rc = self._nvml.nvmlInit_v2()
        if rc != 0:
            raise RuntimeError(f"nvmlInit_v2 failed with error code {rc}")

        self._handle = C.c_void_p()
        rc = self._nvml.nvmlDeviceGetHandleByIndex_v2(device_index, C.byref(self._handle))
        if rc != 0:
            self._nvml.nvmlShutdown()
            raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2({device_index}) failed: {rc}")

        self._static_info = self._query_static_info()
        self._cached_processes: list[dict[str, Any]] = []
        self._last_proc_poll = 0.0
        self._peaks = self._empty_peaks()
        self._latest: dict[str, Any] = self.sample_once()

    def _setup_signatures(self) -> None:
        nv = self._nvml
        nv.nvmlInit_v2.argtypes = []
        nv.nvmlInit_v2.restype = C.c_int
        nv.nvmlShutdown.argtypes = []
        nv.nvmlShutdown.restype = C.c_int
        nv.nvmlDeviceGetHandleByIndex_v2.argtypes = [C.c_uint, C.POINTER(C.c_void_p)]
        nv.nvmlDeviceGetHandleByIndex_v2.restype = C.c_int
        nv.nvmlDeviceGetName.argtypes = [C.c_void_p, C.c_char_p, C.c_uint]
        nv.nvmlDeviceGetName.restype = C.c_int
        nv.nvmlDeviceGetVbiosVersion.argtypes = [C.c_void_p, C.c_char_p, C.c_uint]
        nv.nvmlDeviceGetVbiosVersion.restype = C.c_int
        nv.nvmlDeviceGetUUID.argtypes = [C.c_void_p, C.c_char_p, C.c_uint]
        nv.nvmlDeviceGetUUID.restype = C.c_int
        nv.nvmlSystemGetDriverVersion.argtypes = [C.c_char_p, C.c_uint]
        nv.nvmlSystemGetDriverVersion.restype = C.c_int
        nv.nvmlSystemGetCudaDriverVersion_v2.argtypes = [C.POINTER(C.c_int)]
        nv.nvmlSystemGetCudaDriverVersion_v2.restype = C.c_int
        nv.nvmlDeviceGetArchitecture.argtypes = [C.c_void_p, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetArchitecture.restype = C.c_int
        nv.nvmlDeviceGetPciInfo_v3.argtypes = [C.c_void_p, C.POINTER(_NvmlPciInfo)]
        nv.nvmlDeviceGetPciInfo_v3.restype = C.c_int
        nv.nvmlDeviceGetUtilizationRates.argtypes = [C.c_void_p, C.POINTER(_NvmlUtilization)]
        nv.nvmlDeviceGetUtilizationRates.restype = C.c_int
        nv.nvmlDeviceGetMemoryInfo.argtypes = [C.c_void_p, C.POINTER(_NvmlMemory)]
        nv.nvmlDeviceGetMemoryInfo.restype = C.c_int
        nv.nvmlDeviceGetTemperature.argtypes = [C.c_void_p, C.c_uint, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetTemperature.restype = C.c_int
        nv.nvmlDeviceGetTemperatureThreshold.argtypes = [C.c_void_p, C.c_uint, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetTemperatureThreshold.restype = C.c_int
        nv.nvmlDeviceGetPowerUsage.argtypes = [C.c_void_p, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetPowerUsage.restype = C.c_int
        nv.nvmlDeviceGetEnforcedPowerLimit.argtypes = [C.c_void_p, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetEnforcedPowerLimit.restype = C.c_int
        nv.nvmlDeviceGetPowerManagementLimitConstraints.argtypes = [
            C.c_void_p,
            C.POINTER(C.c_uint),
            C.POINTER(C.c_uint),
        ]
        nv.nvmlDeviceGetPowerManagementLimitConstraints.restype = C.c_int
        nv.nvmlDeviceGetNumFans.argtypes = [C.c_void_p, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetNumFans.restype = C.c_int
        nv.nvmlDeviceGetFanSpeed.argtypes = [C.c_void_p, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetFanSpeed.restype = C.c_int
        nv.nvmlDeviceGetFanSpeed_v2.argtypes = [C.c_void_p, C.c_uint, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetFanSpeed_v2.restype = C.c_int
        nv.nvmlDeviceGetClockInfo.argtypes = [C.c_void_p, C.c_uint, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetClockInfo.restype = C.c_int
        nv.nvmlDeviceGetMaxClockInfo.argtypes = [C.c_void_p, C.c_uint, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetMaxClockInfo.restype = C.c_int
        nv.nvmlDeviceGetPerformanceState.argtypes = [C.c_void_p, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetPerformanceState.restype = C.c_int
        nv.nvmlDeviceGetCurrPcieLinkGeneration.argtypes = [C.c_void_p, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetCurrPcieLinkGeneration.restype = C.c_int
        nv.nvmlDeviceGetCurrPcieLinkWidth.argtypes = [C.c_void_p, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetCurrPcieLinkWidth.restype = C.c_int
        nv.nvmlDeviceGetMaxPcieLinkGeneration.argtypes = [C.c_void_p, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetMaxPcieLinkGeneration.restype = C.c_int
        nv.nvmlDeviceGetMaxPcieLinkWidth.argtypes = [C.c_void_p, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetMaxPcieLinkWidth.restype = C.c_int
        nv.nvmlDeviceGetPcieThroughput.argtypes = [C.c_void_p, C.c_uint, C.POINTER(C.c_uint)]
        nv.nvmlDeviceGetPcieThroughput.restype = C.c_int
        nv.nvmlDeviceGetEncoderUtilization.argtypes = [
            C.c_void_p,
            C.POINTER(C.c_uint),
            C.POINTER(C.c_uint),
        ]
        nv.nvmlDeviceGetEncoderUtilization.restype = C.c_int
        nv.nvmlDeviceGetDecoderUtilization.argtypes = [
            C.c_void_p,
            C.POINTER(C.c_uint),
            C.POINTER(C.c_uint),
        ]
        nv.nvmlDeviceGetDecoderUtilization.restype = C.c_int
        nv.nvmlDeviceGetCurrentClocksEventReasons.argtypes = [
            C.c_void_p,
            C.POINTER(C.c_ulonglong),
        ]
        nv.nvmlDeviceGetCurrentClocksEventReasons.restype = C.c_int
        nv.nvmlDeviceGetGraphicsRunningProcesses_v3.argtypes = [
            C.c_void_p,
            C.POINTER(C.c_uint),
            C.POINTER(_NvmlProcessInfo),
        ]
        nv.nvmlDeviceGetGraphicsRunningProcesses_v3.restype = C.c_int
        nv.nvmlDeviceGetComputeRunningProcesses_v3.argtypes = [
            C.c_void_p,
            C.POINTER(C.c_uint),
            C.POINTER(_NvmlProcessInfo),
        ]
        nv.nvmlDeviceGetComputeRunningProcesses_v3.restype = C.c_int
        nv.nvmlSystemGetProcessName.argtypes = [C.c_uint, C.c_char_p, C.c_uint]
        nv.nvmlSystemGetProcessName.restype = C.c_int

    @staticmethod
    def _empty_peaks() -> dict[str, Any]:
        return {
            "temp_c": 0,
            "power_w": 0.0,
            "gpu_util": 0,
            "mem_util": 0,
            "vram_used_mb": 0.0,
            "clock_graphics_mhz": 0,
            "clock_memory_mhz": 0,
            "fan_pct": 0,
            "pcie_total_mbs": 0.0,
        }

    def _query_static_info(self) -> dict[str, Any]:
        nv = self._nvml
        h = self._handle

        name = C.create_string_buffer(96)
        nv.nvmlDeviceGetName(h, name, 96)

        vbios = C.create_string_buffer(32)
        nv.nvmlDeviceGetVbiosVersion(h, vbios, 32)

        uuid = C.create_string_buffer(96)
        nv.nvmlDeviceGetUUID(h, uuid, 96)

        drv = C.create_string_buffer(80)
        nv.nvmlSystemGetDriverVersion(drv, 80)

        cuda_v = C.c_int(0)
        cuda_str = "N/A"
        if nv.nvmlSystemGetCudaDriverVersion_v2(C.byref(cuda_v)) == 0:
            cuda_str = f"{cuda_v.value // 1000}.{(cuda_v.value % 1000) // 10}"

        arch = C.c_uint(0)
        arch_name = "Unknown"
        if nv.nvmlDeviceGetArchitecture(h, C.byref(arch)) == 0:
            arch_name = ARCH_MAP.get(arch.value, f"Arch-{arch.value}")

        pci = _NvmlPciInfo()
        bus_id = ""
        if nv.nvmlDeviceGetPciInfo_v3(h, C.byref(pci)) == 0:
            bus_id = pci.busId.decode(errors="replace")

        mem = _NvmlMemory()
        nv.nvmlDeviceGetMemoryInfo(h, C.byref(mem))

        mgclk = C.c_uint(0)
        nv.nvmlDeviceGetMaxClockInfo(h, 0, C.byref(mgclk))
        mmclk = C.c_uint(0)
        nv.nvmlDeviceGetMaxClockInfo(h, 2, C.byref(mmclk))

        plim = C.c_uint(0)
        nv.nvmlDeviceGetEnforcedPowerLimit(h, C.byref(plim))
        pmin = C.c_uint(0)
        pmax = C.c_uint(0)
        nv.nvmlDeviceGetPowerManagementLimitConstraints(h, C.byref(pmin), C.byref(pmax))

        tslow = C.c_uint(90)
        nv.nvmlDeviceGetTemperatureThreshold(h, 1, C.byref(tslow))
        tshut = C.c_uint(93)
        nv.nvmlDeviceGetTemperatureThreshold(h, 0, C.byref(tshut))

        nfans = C.c_uint(1)
        if nv.nvmlDeviceGetNumFans(h, C.byref(nfans)) != 0:
            nfans.value = 1

        max_gen = C.c_uint(0)
        nv.nvmlDeviceGetMaxPcieLinkGeneration(h, C.byref(max_gen))
        max_wid = C.c_uint(0)
        nv.nvmlDeviceGetMaxPcieLinkWidth(h, C.byref(max_wid))

        return {
            "name": name.value.decode(errors="replace"),
            "architecture": arch_name,
            "driver_version": drv.value.decode(errors="replace"),
            "cuda_version": cuda_str,
            "vbios_version": vbios.value.decode(errors="replace"),
            "uuid": uuid.value.decode(errors="replace"),
            "pci_bus_id": bus_id,
            "vram_total_mb": round(mem.total / (1024 * 1024), 1),
            "vram_total_gb": round(mem.total / (1024**3), 2),
            "max_graphics_clock_mhz": mgclk.value,
            "max_memory_clock_mhz": mmclk.value,
            "power_limit_w": round(plim.value / 1000.0, 1),
            "power_min_limit_w": round(pmin.value / 1000.0, 1),
            "power_max_limit_w": round(pmax.value / 1000.0, 1),
            "temp_slowdown_c": tslow.value,
            "temp_shutdown_c": tshut.value,
            "num_fans": nfans.value,
            "pcie_max_gen": max_gen.value,
            "pcie_max_width": max_wid.value,
            "sm_count": None,  # Populated by OpenCL engine if available
        }

    def set_sm_count(self, sm_count: int) -> None:
        with self._lock:
            self._static_info["sm_count"] = sm_count

    def _query_processes(self) -> list[dict[str, Any]]:
        nv = self._nvml
        h = self._handle
        procs: dict[int, dict[str, Any]] = {}
        name_buf = C.create_string_buffer(260)

        for kind, fn in (
            ("Graphics", nv.nvmlDeviceGetGraphicsRunningProcesses_v3),
            ("Compute", nv.nvmlDeviceGetComputeRunningProcesses_v3),
        ):
            cnt = C.c_uint(48)
            arr = (_NvmlProcessInfo * 48)()
            rc = fn(h, C.byref(cnt), arr)
            if rc != 0:
                continue
            for i in range(min(cnt.value, 48)):
                pid = int(arr[i].pid)
                raw_mem = int(arr[i].usedGpuMemory)
                vram_mb = None if raw_mem == NVML_VALUE_NOT_AVAILABLE_U64 else round(raw_mem / 1048576.0, 1)
                if pid in procs:
                    if kind not in procs[pid]["types"]:
                        procs[pid]["types"].append(kind)
                    if vram_mb is not None and (procs[pid]["vram_mb"] is None or vram_mb > procs[pid]["vram_mb"]):
                        procs[pid]["vram_mb"] = vram_mb
                else:
                    pname = f"PID {pid}"
                    if nv.nvmlSystemGetProcessName(pid, name_buf, 260) == 0:
                        raw = name_buf.value.decode(errors="replace").strip()
                        if raw:
                            pname = os.path.basename(raw)
                    procs[pid] = {
                        "pid": pid,
                        "name": pname,
                        "types": [kind],
                        "vram_mb": vram_mb,
                    }

        result = list(procs.values())
        result.sort(key=lambda p: (-(p["vram_mb"] or -1), p["name"].lower()))
        return result[:16]

    def sample_once(self) -> dict[str, Any]:
        nv = self._nvml
        h = self._handle
        now = time.time()

        util = _NvmlUtilization()
        nv.nvmlDeviceGetUtilizationRates(h, C.byref(util))

        mem = _NvmlMemory()
        nv.nvmlDeviceGetMemoryInfo(h, C.byref(mem))

        temp = C.c_uint(0)
        nv.nvmlDeviceGetTemperature(h, 0, C.byref(temp))

        pwr = C.c_uint(0)
        nv.nvmlDeviceGetPowerUsage(h, C.byref(pwr))
        plim = C.c_uint(0)
        nv.nvmlDeviceGetEnforcedPowerLimit(h, C.byref(plim))

        fans: list[int] = []
        nfans = max(1, int(self._static_info.get("num_fans", 1)))
        for idx in range(nfans):
            spd = C.c_uint(0)
            if nv.nvmlDeviceGetFanSpeed_v2(h, idx, C.byref(spd)) == 0:
                fans.append(int(spd.value))
        if not fans:
            spd = C.c_uint(0)
            if nv.nvmlDeviceGetFanSpeed(h, C.byref(spd)) == 0:
                fans.append(int(spd.value))
        fan_avg = round(sum(fans) / len(fans), 1) if fans else 0.0

        gclk = C.c_uint(0)
        nv.nvmlDeviceGetClockInfo(h, 0, C.byref(gclk))
        sclk = C.c_uint(0)
        nv.nvmlDeviceGetClockInfo(h, 1, C.byref(sclk))
        mclk = C.c_uint(0)
        nv.nvmlDeviceGetClockInfo(h, 2, C.byref(mclk))
        vclk = C.c_uint(0)
        nv.nvmlDeviceGetClockInfo(h, 3, C.byref(vclk))

        pstate = C.c_uint(0)
        nv.nvmlDeviceGetPerformanceState(h, C.byref(pstate))

        pgen = C.c_uint(0)
        nv.nvmlDeviceGetCurrPcieLinkGeneration(h, C.byref(pgen))
        pwid = C.c_uint(0)
        nv.nvmlDeviceGetCurrPcieLinkWidth(h, C.byref(pwid))

        tx_kb = C.c_uint(0)
        nv.nvmlDeviceGetPcieThroughput(h, 0, C.byref(tx_kb))
        rx_kb = C.c_uint(0)
        nv.nvmlDeviceGetPcieThroughput(h, 1, C.byref(rx_kb))
        tx_mbs = round(tx_kb.value / 1024.0, 2)
        rx_mbs = round(rx_kb.value / 1024.0, 2)

        enc = C.c_uint(0)
        esamp = C.c_uint(0)
        nv.nvmlDeviceGetEncoderUtilization(h, C.byref(enc), C.byref(esamp))
        dec = C.c_uint(0)
        dsamp = C.c_uint(0)
        nv.nvmlDeviceGetDecoderUtilization(h, C.byref(dec), C.byref(dsamp))

        throt = C.c_ulonglong(0)
        nv.nvmlDeviceGetCurrentClocksEventReasons(h, C.byref(throt))

        if now - self._last_proc_poll >= 2.0:
            self._cached_processes = self._query_processes()
            self._last_proc_poll = now

        vram_used_mb = round(mem.used / 1048576.0, 1)
        vram_free_mb = round(mem.free / 1048576.0, 1)
        vram_total_mb = round(mem.total / 1048576.0, 1)
        vram_pct = round((mem.used / mem.total) * 100.0, 1) if mem.total else 0.0

        power_w = round(pwr.value / 1000.0, 2)
        power_limit_w = round(plim.value / 1000.0, 1)
        power_pct = round((power_w / power_limit_w) * 100.0, 1) if power_limit_w else 0.0

        sample = {
            "ts": round(now, 3),
            "gpu_util": int(util.gpu),
            "mem_util": int(util.memory),
            "vram_used_mb": vram_used_mb,
            "vram_free_mb": vram_free_mb,
            "vram_total_mb": vram_total_mb,
            "vram_pct": vram_pct,
            "temp_c": int(temp.value),
            "power_w": power_w,
            "power_limit_w": power_limit_w,
            "power_pct": power_pct,
            "fans": fans,
            "fan_avg": fan_avg,
            "clock_graphics_mhz": int(gclk.value),
            "clock_sm_mhz": int(sclk.value),
            "clock_memory_mhz": int(mclk.value),
            "clock_video_mhz": int(vclk.value),
            "pstate": f"P{pstate.value}",
            "pcie_gen": int(pgen.value),
            "pcie_width": int(pwid.value),
            "pcie_tx_mbs": tx_mbs,
            "pcie_rx_mbs": rx_mbs,
            "encoder_util": int(enc.value),
            "decoder_util": int(dec.value),
            "throttle_mask": hex(throt.value),
            "throttle_reasons": _decode_throttle_reasons(int(throt.value)),
            "processes": self._cached_processes,
        }

        with self._lock:
            p = self._peaks
            p["temp_c"] = max(p["temp_c"], sample["temp_c"])
            p["power_w"] = max(p["power_w"], sample["power_w"])
            p["gpu_util"] = max(p["gpu_util"], sample["gpu_util"])
            p["mem_util"] = max(p["mem_util"], sample["mem_util"])
            p["vram_used_mb"] = max(p["vram_used_mb"], sample["vram_used_mb"])
            p["clock_graphics_mhz"] = max(p["clock_graphics_mhz"], sample["clock_graphics_mhz"])
            p["clock_memory_mhz"] = max(p["clock_memory_mhz"], sample["clock_memory_mhz"])
            p["fan_pct"] = max(p["fan_pct"], int(max(fans) if fans else 0))
            p["pcie_total_mbs"] = round(max(p["pcie_total_mbs"], tx_mbs + rx_mbs), 2)
            sample["peaks"] = dict(p)
            self._latest = sample
            self.history.append(
                {
                    "ts": sample["ts"],
                    "gpu_util": sample["gpu_util"],
                    "mem_util": sample["mem_util"],
                    "vram_pct": sample["vram_pct"],
                    "vram_used_mb": sample["vram_used_mb"],
                    "temp_c": sample["temp_c"],
                    "power_w": sample["power_w"],
                    "clock_graphics_mhz": sample["clock_graphics_mhz"],
                    "clock_memory_mhz": sample["clock_memory_mhz"],
                    "fan_avg": sample["fan_avg"],
                    "pcie_tx_mbs": sample["pcie_tx_mbs"],
                    "pcie_rx_mbs": sample["pcie_rx_mbs"],
                }
            )
        return sample

    def add_listener(self, cb: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            self._listeners.append(cb)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="nvml-poller", daemon=True)
        self._thread.start()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            try:
                sample = self.sample_once()
                with self._lock:
                    listeners = list(self._listeners)
                for cb in listeners:
                    try:
                        cb(sample)
                    except Exception:
                        pass
            except Exception:
                pass
            dt = time.perf_counter() - t0
            sleep_for = max(0.02, self.poll_interval - dt)
            self._stop_event.wait(sleep_for)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            pass

    def get_static_info(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._static_info)

    def get_latest(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest)

    def get_history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.history)

    def reset_peaks(self) -> dict[str, Any]:
        with self._lock:
            self._peaks = self._empty_peaks()
            return dict(self._peaks)
