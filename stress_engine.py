"""Native OpenCL (OpenCL.dll) GPU Stress Test Engine via ctypes — zero external dependencies."""

from __future__ import annotations

import collections
import ctypes as C
import math
import threading
import time
from typing import Any

from gpu_telemetry import GPUCollector

# OpenCL constants
CL_DEVICE_TYPE_GPU = 1 << 2
CL_PLATFORM_NAME = 0x0902
CL_DEVICE_NAME = 0x102B
CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002
CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F
CL_DEVICE_MAX_MEM_ALLOC_SIZE = 0x1010
CL_PROGRAM_BUILD_LOG = 0x1183

CL_MEM_READ_WRITE = 1 << 0
CL_MEM_WRITE_ONLY = 1 << 1
CL_MEM_READ_ONLY = 1 << 2
CL_MEM_ALLOC_HOST_PTR = 1 << 4
CL_TRUE = 1


OPENCL_KERNELS_SOURCE = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// 1. FP32 Compute Fury: 8 independent float4 accumulators -> max FMA throughput per SM
__kernel void stress_fp32_fma(__global float4 *out, int iters, float seed) {
    int id = get_global_id(0);
    float s = seed + (float)(id & 1023) * 1.1920929e-5f;

    float4 a0 = (float4)(1.00001f + s, 0.99997f - s, 1.00003f + s, 0.99995f);
    float4 a1 = (float4)(0.99993f, 1.00005f + s, 0.99991f - s, 1.00007f);
    float4 a2 = (float4)(1.00002f, 0.99998f, 1.00004f + s, 0.99996f - s);
    float4 a3 = (float4)(0.99994f - s, 1.00006f, 0.99992f, 1.00008f + s);
    float4 a4 = (float4)(1.00009f, 0.99989f, 1.00011f, 0.99987f);
    float4 a5 = (float4)(0.99985f, 1.00013f, 0.99983f, 1.00015f);
    float4 a6 = (float4)(1.00017f, 0.99981f, 1.00019f, 0.99979f);
    float4 a7 = (float4)(0.99977f, 1.00021f, 0.99975f, 1.00023f);

    const float4 m = (float4)(0.999993f, 0.999991f, 0.999989f, 0.999987f);
    const float4 k = (float4)(0.000011f, 0.000013f, 0.000017f, 0.000019f);

    for (int i = 0; i < iters; i++) {
        a0 = fma(a0, m, k);
        a1 = fma(a1, m, k);
        a2 = fma(a2, m, k);
        a3 = fma(a3, m, k);
        a4 = fma(a4, m, k);
        a5 = fma(a5, m, k);
        a6 = fma(a6, m, k);
        a7 = fma(a7, m, k);

        a0 = fma(a0, m, a1 * 1e-6f + k);
        a1 = fma(a1, m, a2 * 1e-6f + k);
        a2 = fma(a2, m, a3 * 1e-6f + k);
        a3 = fma(a3, m, a4 * 1e-6f + k);
        a4 = fma(a4, m, a5 * 1e-6f + k);
        a5 = fma(a5, m, a6 * 1e-6f + k);
        a6 = fma(a6, m, a7 * 1e-6f + k);
        a7 = fma(a7, m, a0 * 1e-6f + k);
    }

    out[id] = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
}

// 2. Matrix Initialization
__kernel void init_matrix(__global float *mat, int n, float offset) {
    int idx = get_global_id(0);
    if (idx < n) {
        mat[idx] = native_sin((float)(idx & 4095) * 0.013f + offset) * 0.5f + 0.5f;
    }
}

// 3. Tiled SGEMM (C = A * B) with 16x16 local shared memory tiles + 4x1 register blocking
// Local work size: (16, 16). Each work-item computes 4 output elements along row (M).
#define TS 16
#define WPT 4
__kernel void stress_sgemm(
    __global const float *A,
    __global const float *B,
    __global float *C,
    int M
) {
    int col = get_group_id(0) * TS + get_local_id(0);
    int rowBase = get_group_id(1) * (TS * WPT) + get_local_id(1);
    int lx = get_local_id(0);
    int ly = get_local_id(1);

    __local float Asub[WPT][TS][TS];
    __local float Bsub[TS][TS];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    int numTiles = M / TS;
    for (int t = 0; t < numTiles; t++) {
        int tiledCol = t * TS + lx;
        int tiledRow = t * TS + ly;

        Asub[0][ly][lx] = A[(rowBase + 0 * TS) * M + tiledCol];
        Asub[1][ly][lx] = A[(rowBase + 1 * TS) * M + tiledCol];
        Asub[2][ly][lx] = A[(rowBase + 2 * TS) * M + tiledCol];
        Asub[3][ly][lx] = A[(rowBase + 3 * TS) * M + tiledCol];
        Bsub[ly][lx] = B[tiledRow * M + col];

        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int k = 0; k < TS; k++) {
            float bVal = Bsub[k][lx];
            acc0 = fma(Asub[0][ly][k], bVal, acc0);
            acc1 = fma(Asub[1][ly][k], bVal, acc1);
            acc2 = fma(Asub[2][ly][k], bVal, acc2);
            acc3 = fma(Asub[3][ly][k], bVal, acc3);
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    C[(rowBase + 0 * TS) * M + col] = acc0;
    C[(rowBase + 1 * TS) * M + col] = acc1;
    C[(rowBase + 2 * TS) * M + col] = acc2;
    C[(rowBase + 3 * TS) * M + col] = acc3;
}

// 4. SFU Transcendentals + FP64 Torture
__kernel void stress_sfu_fp64(__global float *out, int iters, float seed) {
    int id = get_global_id(0);
    float x = 0.25f + (float)(id & 511) * 0.001f + seed * 0.01f;
    float y = 1.15f + (float)(id & 255) * 0.002f;
    double d0 = 1.0000001 + (double)(id & 1023) * 1e-7;
    double d1 = 0.9999999 - (double)(id & 511) * 1e-7;
    double d2 = 0.5000003;

    for (int i = 0; i < iters; i++) {
        // SFU transcendentals (6 ops)
        float s = native_sin(x);
        float c = native_cos(y);
        float e = native_exp(s * 0.25f);
        float l = native_log(fabs(c) + 1.1f);
        float r = native_rsqrt(e * e + l * l + 0.5f);
        x = fma(r, 0.7f, s * 0.3f);
        y = fma(l, 0.4f, c * 0.6f);

        // FP64 chains (4 FMAs = 8 ops)
        d0 = fma(d0, 0.99999997, d2 * 1e-7);
        d1 = fma(d1, 0.99999993, d0 * 1e-7);
        d2 = fma(d2, 0.99999991, d1 * 1e-7);
        d0 = fma(d0, 1.00000001, -d1 * 1e-7);
    }

    out[id] = x + y + (float)(d0 + d1 + d2);
}

// 5. VRAM Bandwidth STREAM Triad (float4 coalesced = 16 bytes read + 16 bytes read + 16 bytes write = 48 B/item)
__kernel void vram_stream_triad(
    __global const float4 *A,
    __global const float4 *B,
    __global float4 *C,
    float scalar,
    uint count
) {
    uint id = get_global_id(0);
    if (id < count) {
        C[id] = fma(A[id], (float4)(scalar), B[id]);
    }
}

// 6. VRAM Integrity Pattern Write
__kernel void vram_pattern_write(__global uint4 *buf, uint count, uint pattern, uint salt) {
    uint id = get_global_id(0);
    if (id < count) {
        uint h0 = (id * 2654435761u) ^ salt;
        uint4 val = (uint4)(
            pattern ^ h0,
            (~pattern) ^ (h0 + 0x9E3779B9u),
            pattern ^ (h0 ^ 0xA5A5A5A5u),
            (~pattern) ^ (h0 ^ 0x5A5A5A5Au)
        );
        buf[id] = val;
    }
}

// 7. VRAM Integrity Pattern Verify (atomic error counter)
__kernel void vram_pattern_verify(
    __global const uint4 *buf,
    uint count,
    uint pattern,
    uint salt,
    __global volatile uint *errCount
) {
    uint id = get_global_id(0);
    if (id < count) {
        uint h0 = (id * 2654435761u) ^ salt;
        uint4 expected = (uint4)(
            pattern ^ h0,
            (~pattern) ^ (h0 + 0x9E3779B9u),
            pattern ^ (h0 ^ 0xA5A5A5A5u),
            (~pattern) ^ (h0 ^ 0x5A5A5A5Au)
        );
        uint4 actual = buf[id];
        if (actual.x != expected.x || actual.y != expected.y || actual.z != expected.z || actual.w != expected.w) {
            atomic_inc(errCount);
        }
    }
}
"""


STRESS_TEST_CATALOG = [
    {
        "id": "fp32_fma",
        "name": "FP32 Compute Fury",
        "short_name": "FP32 FMA",
        "category": "Compute",
        "description": "Saturates all CUDA/FP32 ALU pipelines with 8-way unrolled float4 FMA chains. Pushes GPU utilization to 100% and maximizes boost clocks.",
        "metric_unit": "TFLOP/s",
        "supports_vram_gb": False,
        "accent": "#00e5ff",
    },
    {
        "id": "gemm_matrix",
        "name": "Matrix Multiply (SGEMM)",
        "short_name": "Tiled SGEMM",
        "category": "AI / HPC",
        "description": "Dense tiled matrix multiplication (C = A × B) using on-chip shared memory and register blocking. Simulates heavy AI/HPC power & thermal loads.",
        "metric_unit": "TFLOP/s",
        "supports_vram_gb": False,
        "accent": "#a855f7",
    },
    {
        "id": "sfu_fp64",
        "name": "SFU + FP64 Torture",
        "short_name": "SFU / FP64",
        "category": "Special Math",
        "description": "Hammers Special Function Units (sin, cos, exp, log, rsqrt) alongside IEEE-754 double-precision (FP64) math pipelines.",
        "metric_unit": "GOps/s",
        "supports_vram_gb": False,
        "accent": "#f59e0b",
    },
    {
        "id": "vram_torture",
        "name": "VRAM Bandwidth & Integrity",
        "short_name": "VRAM + MemTest",
        "category": "Memory",
        "description": "Allocates multi-GB GDDR7 chunks, blasts STREAM Triad for peak memory bandwidth (GB/s), and runs rotating bit-pattern verification to catch VRAM bit errors.",
        "metric_unit": "GB/s",
        "supports_vram_gb": True,
        "accent": "#10b981",
    },
    {
        "id": "pcie_bandwidth",
        "name": "PCIe DMA Bus Stress",
        "short_name": "PCIe H2D/D2H",
        "category": "Interconnect",
        "description": "Rapidly transfers 128 MiB blocks Host→GPU and GPU→Host across the PCIe x16 link to measure and stress interconnect throughput.",
        "metric_unit": "GB/s",
        "supports_vram_gb": False,
        "accent": "#38bdf8",
    },
    {
        "id": "power_virus",
        "name": "Combined Full Torture",
        "short_name": "Max Thermal Burn",
        "category": "Thermal / TDP",
        "description": "Simultaneously allocates heavy VRAM and pipelines SGEMM + FP32 FMA + SFU + GDDR7 Triad to push board power and thermals to sustained maximums.",
        "metric_unit": "TFLOP/s",
        "supports_vram_gb": True,
        "accent": "#f43f5e",
    },
]


class _OpenCLBackend:
    """Thin, safe ctypes binding for OpenCL.dll targeting the NVIDIA GPU."""

    def __init__(self) -> None:
        self.ocl = C.WinDLL("OpenCL.dll")
        self._bind()
        self.platform, self.device, self.device_info = self._pick_nvidia_device()

        err = C.c_int(0)
        self.ctx = self.ocl.clCreateContext(None, 1, C.byref(self.device), None, None, C.byref(err))
        if err.value != 0 or not self.ctx:
            raise RuntimeError(f"clCreateContext failed: {err.value}")

        self.queue = self.ocl.clCreateCommandQueue(self.ctx, self.device, 0, C.byref(err))
        if err.value != 0 or not self.queue:
            raise RuntimeError(f"clCreateCommandQueue failed: {err.value}")

        self.program = self._compile_program(OPENCL_KERNELS_SOURCE)
        self.kernels: dict[str, C.c_void_p] = {}
        for kname in (
            "stress_fp32_fma",
            "init_matrix",
            "stress_sgemm",
            "stress_sfu_fp64",
            "vram_stream_triad",
            "vram_pattern_write",
            "vram_pattern_verify",
        ):
            k = self.ocl.clCreateKernel(self.program, kname.encode(), C.byref(err))
            if err.value != 0 or not k:
                raise RuntimeError(f"clCreateKernel({kname}) failed: {err.value}")
            self.kernels[kname] = C.c_void_p(k)

    def _bind(self) -> None:
        o = self.ocl
        o.clGetPlatformIDs.argtypes = [C.c_uint, C.POINTER(C.c_void_p), C.POINTER(C.c_uint)]
        o.clGetPlatformInfo.argtypes = [C.c_void_p, C.c_uint, C.c_size_t, C.c_void_p, C.POINTER(C.c_size_t)]
        o.clGetDeviceIDs.argtypes = [C.c_void_p, C.c_ulonglong, C.c_uint, C.POINTER(C.c_void_p), C.POINTER(C.c_uint)]
        o.clGetDeviceInfo.argtypes = [C.c_void_p, C.c_uint, C.c_size_t, C.c_void_p, C.POINTER(C.c_size_t)]

        o.clCreateContext.argtypes = [C.c_void_p, C.c_uint, C.POINTER(C.c_void_p), C.c_void_p, C.c_void_p, C.POINTER(C.c_int)]
        o.clCreateContext.restype = C.c_void_p

        o.clCreateCommandQueue.argtypes = [C.c_void_p, C.c_void_p, C.c_ulonglong, C.POINTER(C.c_int)]
        o.clCreateCommandQueue.restype = C.c_void_p

        o.clCreateProgramWithSource.argtypes = [C.c_void_p, C.c_uint, C.POINTER(C.c_char_p), C.POINTER(C.c_size_t), C.POINTER(C.c_int)]
        o.clCreateProgramWithSource.restype = C.c_void_p

        o.clBuildProgram.argtypes = [C.c_void_p, C.c_uint, C.POINTER(C.c_void_p), C.c_char_p, C.c_void_p, C.c_void_p]
        o.clGetProgramBuildInfo.argtypes = [C.c_void_p, C.c_void_p, C.c_uint, C.c_size_t, C.c_void_p, C.POINTER(C.c_size_t)]

        o.clCreateKernel.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(C.c_int)]
        o.clCreateKernel.restype = C.c_void_p

        o.clCreateBuffer.argtypes = [C.c_void_p, C.c_ulonglong, C.c_size_t, C.c_void_p, C.POINTER(C.c_int)]
        o.clCreateBuffer.restype = C.c_void_p

        o.clReleaseMemObject.argtypes = [C.c_void_p]
        o.clSetKernelArg.argtypes = [C.c_void_p, C.c_uint, C.c_size_t, C.c_void_p]
        o.clEnqueueNDRangeKernel.argtypes = [
            C.c_void_p,
            C.c_void_p,
            C.c_uint,
            C.c_void_p,
            C.POINTER(C.c_size_t),
            C.POINTER(C.c_size_t),
            C.c_uint,
            C.c_void_p,
            C.c_void_p,
        ]
        o.clEnqueueWriteBuffer.argtypes = [
            C.c_void_p,
            C.c_void_p,
            C.c_uint,
            C.c_size_t,
            C.c_size_t,
            C.c_void_p,
            C.c_uint,
            C.c_void_p,
            C.c_void_p,
        ]
        o.clEnqueueReadBuffer.argtypes = [
            C.c_void_p,
            C.c_void_p,
            C.c_uint,
            C.c_size_t,
            C.c_size_t,
            C.c_void_p,
            C.c_uint,
            C.c_void_p,
            C.c_void_p,
        ]
        o.clFinish.argtypes = [C.c_void_p]

    def _pick_nvidia_device(self) -> tuple[C.c_void_p, C.c_void_p, dict[str, Any]]:
        o = self.ocl
        n_plat = C.c_uint(0)
        rc = o.clGetPlatformIDs(0, None, C.byref(n_plat))
        if rc != 0 or n_plat.value == 0:
            raise RuntimeError("No OpenCL platforms found")
        plats = (C.c_void_p * n_plat.value)()
        o.clGetPlatformIDs(n_plat.value, plats, None)

        chosen_plat = None
        chosen_dev = None
        buf = C.create_string_buffer(256)

        # Prefer NVIDIA platform
        for p in plats:
            o.clGetPlatformInfo(p, CL_PLATFORM_NAME, 256, buf, None)
            pname = buf.value.decode(errors="replace")
            n_dev = C.c_uint(0)
            if o.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, None, C.byref(n_dev)) != 0 or n_dev.value == 0:
                continue
            devs = (C.c_void_p * n_dev.value)()
            o.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, n_dev.value, devs, None)
            if "NVIDIA" in pname.upper():
                chosen_plat = C.c_void_p(p)
                chosen_dev = C.c_void_p(devs[0])
                break
            if chosen_dev is None:
                chosen_plat = C.c_void_p(p)
                chosen_dev = C.c_void_p(devs[0])

        if chosen_dev is None or chosen_plat is None:
            raise RuntimeError("No OpenCL GPU device found")

        o.clGetDeviceInfo(chosen_dev, CL_DEVICE_NAME, 256, buf, None)
        dname = buf.value.decode(errors="replace")
        cu = C.c_uint(0)
        o.clGetDeviceInfo(chosen_dev, CL_DEVICE_MAX_COMPUTE_UNITS, 4, C.byref(cu), None)
        gmem = C.c_ulonglong(0)
        o.clGetDeviceInfo(chosen_dev, CL_DEVICE_GLOBAL_MEM_SIZE, 8, C.byref(gmem), None)
        malloc_sz = C.c_ulonglong(0)
        o.clGetDeviceInfo(chosen_dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, 8, C.byref(malloc_sz), None)

        return chosen_plat, chosen_dev, {
            "name": dname,
            "compute_units": int(cu.value),
            "global_mem_bytes": int(gmem.value),
            "max_alloc_bytes": int(malloc_sz.value),
        }

    def _compile_program(self, source: str) -> C.c_void_p:
        o = self.ocl
        err = C.c_int(0)
        src_bytes = source.encode("utf-8")
        src_arr = (C.c_char_p * 1)(src_bytes)
        prog = o.clCreateProgramWithSource(self.ctx, 1, src_arr, None, C.byref(err))
        if err.value != 0 or not prog:
            raise RuntimeError(f"clCreateProgramWithSource failed: {err.value}")
        rc = o.clBuildProgram(prog, 1, C.byref(self.device), b"-cl-mad-enable", None, None)
        if rc != 0:
            log_sz = C.c_size_t(0)
            o.clGetProgramBuildInfo(prog, self.device, CL_PROGRAM_BUILD_LOG, 0, None, C.byref(log_sz))
            log_buf = C.create_string_buffer(max(1, log_sz.value))
            o.clGetProgramBuildInfo(prog, self.device, CL_PROGRAM_BUILD_LOG, log_sz.value, log_buf, None)
            raise RuntimeError(f"OpenCL build failed ({rc}):\n{log_buf.value.decode(errors='replace')}")
        return C.c_void_p(prog)

    def create_buffer(self, size_bytes: int, flags: int = CL_MEM_READ_WRITE) -> C.c_void_p:
        err = C.c_int(0)
        buf = self.ocl.clCreateBuffer(self.ctx, flags, size_bytes, None, C.byref(err))
        if err.value != 0 or not buf:
            raise RuntimeError(f"clCreateBuffer({size_bytes} bytes) failed: {err.value}")
        return C.c_void_p(buf)

    def release_buffer(self, buf: C.c_void_p | None) -> None:
        if buf and buf.value:
            self.ocl.clReleaseMemObject(buf)

    def set_arg(self, kernel: C.c_void_p, idx: int, val: Any) -> None:
        rc = self.ocl.clSetKernelArg(kernel, idx, C.sizeof(val), C.byref(val))
        if rc != 0:
            raise RuntimeError(f"clSetKernelArg(idx={idx}) failed: {rc}")

    def enqueue_1d(self, kernel: C.c_void_p, global_size: int, local_size: int = 256) -> None:
        gs = ((global_size + local_size - 1) // local_size) * local_size
        g = C.c_size_t(gs)
        l = C.c_size_t(local_size)
        rc = self.ocl.clEnqueueNDRangeKernel(self.queue, kernel, 1, None, C.byref(g), C.byref(l), 0, None, None)
        if rc != 0:
            raise RuntimeError(f"clEnqueueNDRangeKernel(1D) failed: {rc}")

    def enqueue_2d(self, kernel: C.c_void_p, g0: int, g1: int, l0: int = 16, l1: int = 16) -> None:
        g = (C.c_size_t * 2)(g0, g1)
        l = (C.c_size_t * 2)(l0, l1)
        rc = self.ocl.clEnqueueNDRangeKernel(self.queue, kernel, 2, None, g, l, 0, None, None)
        if rc != 0:
            raise RuntimeError(f"clEnqueueNDRangeKernel(2D) failed: {rc}")

    def write_buffer(self, buf: C.c_void_p, host_ptr: C.c_void_p, size_bytes: int) -> None:
        rc = self.ocl.clEnqueueWriteBuffer(self.queue, buf, CL_TRUE, 0, size_bytes, host_ptr, 0, None, None)
        if rc != 0:
            raise RuntimeError(f"clEnqueueWriteBuffer failed: {rc}")

    def read_buffer(self, buf: C.c_void_p, host_ptr: C.c_void_p, size_bytes: int) -> None:
        rc = self.ocl.clEnqueueReadBuffer(self.queue, buf, CL_TRUE, 0, size_bytes, host_ptr, 0, None, None)
        if rc != 0:
            raise RuntimeError(f"clEnqueueReadBuffer failed: {rc}")

    def finish(self) -> None:
        rc = self.ocl.clFinish(self.queue)
        if rc != 0:
            raise RuntimeError(f"clFinish failed: {rc}")


class StressEngine:
    """Manages GPU stress test execution, thermal safety cutoffs, and run history."""

    def __init__(self, collector: GPUCollector, default_thermal_cutoff_c: int = 85):
        self.collector = collector
        self.backend = _OpenCLBackend()
        self.collector.set_sm_count(self.backend.device_info["compute_units"])

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._thermal_cutoff_c = default_thermal_cutoff_c
        self._history: collections.deque[dict[str, Any]] = collections.deque(maxlen=30)

        self._state: dict[str, Any] = self._idle_state()

    def _idle_state(self) -> dict[str, Any]:
        return {
            "running": False,
            "test_id": None,
            "test_name": None,
            "intensity": 100,
            "duration_s": 60,
            "vram_gb": 6.0,
            "elapsed_s": 0.0,
            "remaining_s": None,
            "iterations": 0,
            "metric_value": 0.0,
            "metric_peak": 0.0,
            "metric_unit": "",
            "secondary_metrics": {},
            "vram_errors": 0,
            "vram_allocated_gb": 0.0,
            "efficiency_per_w": 0.0,
            "status_text": "Idle — Ready to run GPU stress tests",
            "last_stop_reason": None,
            "error": None,
            "thermal_cutoff_c": self._thermal_cutoff_c,
        }

    def get_catalog(self) -> list[dict[str, Any]]:
        return list(STRESS_TEST_CATALOG)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            st = dict(self._state)
            st["secondary_metrics"] = dict(self._state.get("secondary_metrics", {}))
            st["thermal_cutoff_c"] = self._thermal_cutoff_c
            return st

    def get_history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history)

    def set_thermal_cutoff(self, temp_c: int) -> int:
        clamped = max(65, min(90, int(temp_c)))
        with self._lock:
            self._thermal_cutoff_c = clamped
            self._state["thermal_cutoff_c"] = clamped
        return clamped

    def start_test(
        self,
        test_id: str,
        intensity: int = 100,
        duration_s: int = 60,
        vram_gb: float = 6.0,
    ) -> dict[str, Any]:
        meta = next((t for t in STRESS_TEST_CATALOG if t["id"] == test_id), None)
        if meta is None:
            raise ValueError(f"Unknown stress test: {test_id}")

        intensity = max(10, min(100, int(intensity)))
        duration_s = max(0, min(3600, int(duration_s)))  # 0 = continuous
        vram_gb = max(1.0, min(14.0, float(vram_gb)))

        # Stop any active test cleanly before starting a new one
        self.stop_test(reason="switched")

        with self._lock:
            self._stop_event.clear()
            self._state = {
                "running": True,
                "test_id": test_id,
                "test_name": meta["name"],
                "intensity": intensity,
                "duration_s": duration_s,
                "vram_gb": vram_gb,
                "elapsed_s": 0.0,
                "remaining_s": float(duration_s) if duration_s > 0 else None,
                "iterations": 0,
                "metric_value": 0.0,
                "metric_peak": 0.0,
                "metric_unit": meta["metric_unit"],
                "secondary_metrics": {},
                "vram_errors": 0,
                "vram_allocated_gb": 0.0,
                "efficiency_per_w": 0.0,
                "status_text": f"Initializing {meta['name']}...",
                "last_stop_reason": None,
                "error": None,
                "thermal_cutoff_c": self._thermal_cutoff_c,
            }
            self._worker = threading.Thread(
                target=self._run_worker,
                args=(meta, intensity, duration_s, vram_gb),
                name=f"stress-{test_id}",
                daemon=True,
            )
            self._worker.start()
            return self.get_status()

    def stop_test(self, reason: str = "user_stopped") -> dict[str, Any]:
        worker = None
        with self._lock:
            if self._worker and self._worker.is_alive():
                self._stop_event.set()
                self._state["status_text"] = "Stopping workload & releasing VRAM..."
                self._pending_stop_reason = reason
                worker = self._worker
        if worker:
            worker.join(timeout=8.0)
        return self.get_status()

    def _should_stop(self, start_t: float, duration_s: int) -> str | None:
        if self._stop_event.is_set():
            return getattr(self, "_pending_stop_reason", "user_stopped")
        if duration_s > 0 and (time.perf_counter() - start_t) >= duration_s:
            return "completed"
        latest = self.collector.get_latest()
        with self._lock:
            cutoff = self._thermal_cutoff_c
        if latest.get("temp_c", 0) >= cutoff:
            return f"thermal_cutoff ({latest['temp_c']}°C >= {cutoff}°C)"
        return None

    def _pace_intensity(self, work_dt: float, intensity: int) -> None:
        if intensity >= 98:
            return
        # Target duty cycle = intensity / 100
        frac = max(0.1, intensity / 100.0)
        sleep_s = work_dt * ((1.0 - frac) / frac)
        sleep_s = min(sleep_s, 0.35)
        if sleep_s > 0.002:
            self._stop_event.wait(sleep_s)

    def _run_worker(self, meta: dict[str, Any], intensity: int, duration_s: int, vram_gb: float) -> None:
        test_id = meta["id"]
        self._pending_stop_reason = "user_stopped"
        start_t = time.perf_counter()
        stop_reason = "completed"
        error_msg: str | None = None

        run_peak_temp = 0
        run_peak_power = 0.0
        run_metric_sum = 0.0
        run_metric_samples = 0

        def update_metrics(
            metric_val: float,
            status_text: str,
            secondary: dict[str, Any] | None = None,
            vram_errors: int | None = None,
            vram_alloc_gb: float | None = None,
        ) -> None:
            nonlocal run_peak_temp, run_peak_power, run_metric_sum, run_metric_samples
            elapsed = time.perf_counter() - start_t
            latest = self.collector.get_latest()
            temp = int(latest.get("temp_c", 0))
            pwr = float(latest.get("power_w", 0.0))
            run_peak_temp = max(run_peak_temp, temp)
            run_peak_power = max(run_peak_power, pwr)
            if metric_val > 0:
                run_metric_sum += metric_val
                run_metric_samples += 1

            eff = 0.0
            if pwr > 5.0 and metric_val > 0:
                if meta["metric_unit"] == "TFLOP/s":
                    eff = round((metric_val * 1000.0) / pwr, 1)  # GFLOP/s per Watt
                else:
                    eff = round(metric_val / pwr, 2)

            with self._lock:
                self._state["elapsed_s"] = round(elapsed, 1)
                self._state["remaining_s"] = round(max(0.0, duration_s - elapsed), 1) if duration_s > 0 else None
                self._state["iterations"] += 1
                self._state["metric_value"] = round(metric_val, 2)
                self._state["metric_peak"] = round(max(self._state["metric_peak"], metric_val), 2)
                self._state["efficiency_per_w"] = eff
                self._state["status_text"] = status_text
                if secondary is not None:
                    self._state["secondary_metrics"] = secondary
                if vram_errors is not None:
                    self._state["vram_errors"] = vram_errors
                if vram_alloc_gb is not None:
                    self._state["vram_allocated_gb"] = round(vram_alloc_gb, 2)

        try:
            if test_id == "fp32_fma":
                stop_reason = self._exec_fp32_fma(start_t, intensity, duration_s, update_metrics)
            elif test_id == "gemm_matrix":
                stop_reason = self._exec_sgemm(start_t, intensity, duration_s, update_metrics)
            elif test_id == "sfu_fp64":
                stop_reason = self._exec_sfu_fp64(start_t, intensity, duration_s, update_metrics)
            elif test_id == "vram_torture":
                stop_reason = self._exec_vram_torture(start_t, intensity, duration_s, vram_gb, update_metrics)
            elif test_id == "pcie_bandwidth":
                stop_reason = self._exec_pcie_bandwidth(start_t, intensity, duration_s, update_metrics)
            elif test_id == "power_virus":
                stop_reason = self._exec_power_virus(start_t, intensity, duration_s, vram_gb, update_metrics)
        except Exception as exc:
            stop_reason = "error"
            error_msg = str(exc)
        finally:
            elapsed_total = round(time.perf_counter() - start_t, 1)
            avg_metric = round(run_metric_sum / run_metric_samples, 2) if run_metric_samples else 0.0
            with self._lock:
                peak_metric = self._state["metric_peak"]
                vram_errs = self._state["vram_errors"]
                iters = self._state["iterations"]

                if stop_reason != "switched" and elapsed_total >= 0.5:
                    self._history.appendleft(
                        {
                            "timestamp": time.strftime("%H:%M:%S"),
                            "test_id": test_id,
                            "test_name": meta["name"],
                            "intensity": intensity,
                            "duration_s": elapsed_total,
                            "avg_metric": avg_metric,
                            "peak_metric": peak_metric,
                            "metric_unit": meta["metric_unit"],
                            "peak_temp_c": run_peak_temp,
                            "peak_power_w": round(run_peak_power, 1),
                            "vram_errors": vram_errs,
                            "iterations": iters,
                            "reason": stop_reason,
                        }
                    )

                final_status = (
                    f"Stopped: {stop_reason}"
                    if stop_reason.startswith("thermal_cutoff")
                    else (f"Error: {error_msg}" if error_msg else f"Finished {meta['short_name']} ({stop_reason})")
                )
                self._state["running"] = False
                self._state["elapsed_s"] = elapsed_total
                self._state["remaining_s"] = 0.0 if duration_s > 0 else None
                self._state["last_stop_reason"] = stop_reason
                self._state["error"] = error_msg
                self._state["vram_allocated_gb"] = 0.0
                self._state["status_text"] = final_status

    # ---------- Individual OpenCL Stress Workloads ----------

    def _exec_fp32_fma(self, start_t: float, intensity: int, duration_s: int, report) -> str:
        b = self.backend
        k = b.kernels["stress_fp32_fma"]
        n_items = 1024 * 1024  # 1M work-items (4M floats = 16 MiB output)
        iters_per_dispatch = 12000 if intensity >= 75 else 6000
        out_buf = b.create_buffer(n_items * 16)
        # 16 float4 FMAs per loop = 16 * 4 * 2 = 128 FLOPs per item per iter
        flops_per_dispatch = n_items * iters_per_dispatch * 128

        try:
            seed = 0.001
            # Warmup
            b.set_arg(k, 0, out_buf)
            b.set_arg(k, 1, C.c_int(1024))
            b.set_arg(k, 2, C.c_float(seed))
            b.enqueue_1d(k, n_items, 256)
            b.finish()

            while True:
                reason = self._should_stop(start_t, duration_s)
                if reason:
                    return reason

                seed = (seed + 0.00013) % 1.0
                b.set_arg(k, 0, out_buf)
                b.set_arg(k, 1, C.c_int(iters_per_dispatch))
                b.set_arg(k, 2, C.c_float(seed))

                t0 = time.perf_counter()
                b.enqueue_1d(k, n_items, 256)
                b.finish()
                dt = max(1e-6, time.perf_counter() - t0)

                tflops = (flops_per_dispatch / dt) / 1e12
                report(
                    tflops,
                    f"FP32 FMA Fury running — {tflops:.2f} TFLOP/s ({dt*1000:.1f} ms/batch)",
                    secondary={"Batch Time": f"{dt*1000:.1f} ms", "Threads": f"{n_items:,}"},
                    vram_alloc_gb=0.02,
                )
                self._pace_intensity(dt, intensity)
        finally:
            b.release_buffer(out_buf)

    def _exec_sgemm(self, start_t: float, intensity: int, duration_s: int, report) -> str:
        b = self.backend
        k_init = b.kernels["init_matrix"]
        k_gemm = b.kernels["stress_sgemm"]
        # M must be multiple of 64 (TS * WPT = 16 * 4 = 64)
        M = 4096 if intensity >= 70 else (3072 if intensity >= 40 else 2048)
        elems = M * M
        nbytes = elems * 4
        buf_a = b.create_buffer(nbytes)
        buf_b = b.create_buffer(nbytes)
        buf_c = b.create_buffer(nbytes)
        alloc_gb = (3 * nbytes) / (1024**3)
        flops_per_gemm = 2.0 * (M**3)

        try:
            # Initialize A and B on GPU
            for idx, (buf, off) in enumerate(((buf_a, 0.1), (buf_b, 1.3))):
                b.set_arg(k_init, 0, buf)
                b.set_arg(k_init, 1, C.c_int(elems))
                b.set_arg(k_init, 2, C.c_float(off))
                b.enqueue_1d(k_init, elems, 256)
            b.finish()

            b.set_arg(k_gemm, 0, buf_a)
            b.set_arg(k_gemm, 1, buf_b)
            b.set_arg(k_gemm, 2, buf_c)
            b.set_arg(k_gemm, 3, C.c_int(M))
            g0 = M
            g1 = M // 4

            # Warmup
            b.enqueue_2d(k_gemm, g0, g1, 16, 16)
            b.finish()

            while True:
                reason = self._should_stop(start_t, duration_s)
                if reason:
                    return reason

                t0 = time.perf_counter()
                b.enqueue_2d(k_gemm, g0, g1, 16, 16)
                b.finish()
                dt = max(1e-6, time.perf_counter() - t0)

                tflops = (flops_per_gemm / dt) / 1e12
                report(
                    tflops,
                    f"Tiled SGEMM ({M}×{M}) — {tflops:.2f} TFLOP/s ({dt*1000:.1f} ms/matrix)",
                    secondary={
                        "Matrix Size": f"{M} × {M}",
                        "Matrices/sec": f"{1.0/dt:.1f}",
                        "Batch Time": f"{dt*1000:.1f} ms",
                    },
                    vram_alloc_gb=alloc_gb,
                )
                self._pace_intensity(dt, intensity)
        finally:
            b.release_buffer(buf_a)
            b.release_buffer(buf_b)
            b.release_buffer(buf_c)

    def _exec_sfu_fp64(self, start_t: float, intensity: int, duration_s: int, report) -> str:
        b = self.backend
        k = b.kernels["stress_sfu_fp64"]
        n_items = 1024 * 1024
        iters = 3000 if intensity >= 70 else 1500
        out_buf = b.create_buffer(n_items * 4)
        # 5 transcendentals + 2 FP32 FMAs + 4 FP64 FMAs -> ~17 heavy math ops per iter
        ops_per_dispatch = n_items * iters * 17

        try:
            seed = 0.1
            while True:
                reason = self._should_stop(start_t, duration_s)
                if reason:
                    return reason

                seed = (seed + 0.07) % 10.0
                b.set_arg(k, 0, out_buf)
                b.set_arg(k, 1, C.c_int(iters))
                b.set_arg(k, 2, C.c_float(seed))

                t0 = time.perf_counter()
                b.enqueue_1d(k, n_items, 256)
                b.finish()
                dt = max(1e-6, time.perf_counter() - t0)

                gops = (ops_per_dispatch / dt) / 1e9
                report(
                    gops,
                    f"SFU + FP64 Math Torture — {gops:.0f} GOps/s ({dt*1000:.1f} ms/batch)",
                    secondary={"Pipelines": "SFU + IEEE FP64", "Batch Time": f"{dt*1000:.1f} ms"},
                    vram_alloc_gb=0.01,
                )
                self._pace_intensity(dt, intensity)
        finally:
            b.release_buffer(out_buf)

    def _exec_vram_torture(
        self, start_t: float, intensity: int, duration_s: int, vram_gb: float, report
    ) -> str:
        b = self.backend
        k_triad = b.kernels["vram_stream_triad"]
        k_write = b.kernels["vram_pattern_write"]
        k_verify = b.kernels["vram_pattern_verify"]

        # Clamp safely against currently free VRAM (leave ~1.4 GiB headroom for Windows DWM)
        latest = self.collector.get_latest()
        free_gb = max(1.0, (latest.get("vram_free_mb", 4096) / 1024.0) - 1.4)
        target_gb = min(vram_gb, free_gb)
        chunk_bytes = 256 * 1024 * 1024  # 256 MiB per chunk (clean & safely below 3.98 GiB max alloc)
        num_chunks = max(3, int(round((target_gb * 1024) / 256)))

        chunks: list[C.c_void_p] = []
        err_buf = b.create_buffer(4)
        err_val = C.c_uint(0)
        total_errors = 0
        passes = 0
        patterns = [0xAA55AA55, 0x55AA55AA, 0xFFFFFFFF, 0x00000000, 0xF0F00F0F, 0x33CC33CC]

        try:
            for _ in range(num_chunks):
                chunks.append(b.create_buffer(chunk_bytes))
            alloc_gb = (len(chunks) * chunk_bytes) / (1024**3)
            vec_count = chunk_bytes // 16  # float4 / uint4 elements per chunk

            # Zero error buffer
            b.write_buffer(err_buf, C.byref(err_val), 4)

            # Initialize chunks with pattern 0 so Triad reads valid floats/bits
            for idx, buf in enumerate(chunks):
                b.set_arg(k_write, 0, buf)
                b.set_arg(k_write, 1, C.c_uint(vec_count))
                b.set_arg(k_write, 2, C.c_uint(patterns[0]))
                b.set_arg(k_write, 3, C.c_uint(idx + 1))
                b.enqueue_1d(k_write, vec_count, 256)
            b.finish()

            step = 0
            while True:
                reason = self._should_stop(start_t, duration_s)
                if reason:
                    return reason

                # Phase A: STREAM Triad across sliding triplets of chunks (measures peak GDDR7 GB/s)
                t0 = time.perf_counter()
                triad_dispatches = min(len(chunks), 12)
                for i in range(triad_dispatches):
                    a_buf = chunks[i % len(chunks)]
                    b_buf = chunks[(i + 1) % len(chunks)]
                    c_buf = chunks[(i + 2) % len(chunks)]
                    b.set_arg(k_triad, 0, a_buf)
                    b.set_arg(k_triad, 1, b_buf)
                    b.set_arg(k_triad, 2, c_buf)
                    b.set_arg(k_triad, 3, C.c_float(1.0001))
                    b.set_arg(k_triad, 4, C.c_uint(vec_count))
                    b.enqueue_1d(k_triad, vec_count, 256)
                b.finish()
                dt_triad = max(1e-6, time.perf_counter() - t0)
                # Each Triad reads A + B and writes C = 3 * chunk_bytes
                bytes_moved = triad_dispatches * 3 * chunk_bytes
                bw_gbs = (bytes_moved / dt_triad) / 1e9

                # Phase B: Every 2nd step, run full-VRAM bit-pattern write + verify across ALL chunks!
                if step % 2 == 0:
                    pat = patterns[(passes) % len(patterns)]
                    salt = (passes * 1337 + 17) & 0xFFFFFFFF
                    for idx, buf in enumerate(chunks):
                        b.set_arg(k_write, 0, buf)
                        b.set_arg(k_write, 1, C.c_uint(vec_count))
                        b.set_arg(k_write, 2, C.c_uint(pat))
                        b.set_arg(k_write, 3, C.c_uint((salt + idx) & 0xFFFFFFFF))
                        b.enqueue_1d(k_write, vec_count, 256)
                    for idx, buf in enumerate(chunks):
                        b.set_arg(k_verify, 0, buf)
                        b.set_arg(k_verify, 1, C.c_uint(vec_count))
                        b.set_arg(k_verify, 2, C.c_uint(pat))
                        b.set_arg(k_verify, 3, C.c_uint((salt + idx) & 0xFFFFFFFF))
                        b.set_arg(k_verify, 4, err_buf)
                        b.enqueue_1d(k_verify, vec_count, 256)
                    b.finish()
                    b.read_buffer(err_buf, C.byref(err_val), 4)
                    total_errors = int(err_val.value)
                    passes += 1

                step += 1
                integrity = "PASS (0 errors)" if total_errors == 0 else f"FAIL ({total_errors} errors!)"
                report(
                    bw_gbs,
                    f"VRAM Torture ({alloc_gb:.1f} GiB) — {bw_gbs:.1f} GB/s | {integrity}",
                    secondary={
                        "Allocated": f"{alloc_gb:.2f} GiB ({len(chunks)}×256M)",
                        "Verify Passes": f"{passes}",
                        "Integrity": integrity,
                    },
                    vram_errors=total_errors,
                    vram_alloc_gb=alloc_gb,
                )
                self._pace_intensity(dt_triad, intensity)
        finally:
            for buf in chunks:
                b.release_buffer(buf)
            b.release_buffer(err_buf)

    def _exec_pcie_bandwidth(self, start_t: float, intensity: int, duration_s: int, report) -> str:
        b = self.backend
        xfer_mb = 128 if intensity >= 50 else 64
        nbytes = xfer_mb * 1024 * 1024
        dev_buf = b.create_buffer(nbytes)
        host_src = (C.c_ubyte * nbytes)()
        host_dst = (C.c_ubyte * nbytes)()
        # Touch pages so OS commits physical RAM before timing
        C.memset(host_src, 0x5A, nbytes)
        C.memset(host_dst, 0x00, nbytes)
        src_ptr = C.cast(host_src, C.c_void_p)
        dst_ptr = C.cast(host_dst, C.c_void_p)

        try:
            # Warmup
            b.write_buffer(dev_buf, src_ptr, nbytes)
            b.read_buffer(dev_buf, dst_ptr, nbytes)

            while True:
                reason = self._should_stop(start_t, duration_s)
                if reason:
                    return reason

                t0 = time.perf_counter()
                b.write_buffer(dev_buf, src_ptr, nbytes)
                t1 = time.perf_counter()
                b.read_buffer(dev_buf, dst_ptr, nbytes)
                t2 = time.perf_counter()

                h2d_gbs = (nbytes / max(1e-6, t1 - t0)) / 1e9
                d2h_gbs = (nbytes / max(1e-6, t2 - t1)) / 1e9
                avg_gbs = (2 * nbytes / max(1e-6, t2 - t0)) / 1e9

                report(
                    avg_gbs,
                    f"PCIe DMA Transfer ({xfer_mb} MiB) — H2D {h2d_gbs:.2f} GB/s | D2H {d2h_gbs:.2f} GB/s",
                    secondary={
                        "Host → GPU": f"{h2d_gbs:.2f} GB/s",
                        "GPU → Host": f"{d2h_gbs:.2f} GB/s",
                        "Block Size": f"{xfer_mb} MiB",
                    },
                    vram_alloc_gb=xfer_mb / 1024.0,
                )
                self._pace_intensity(t2 - t0, intensity)
        finally:
            b.release_buffer(dev_buf)

    def _exec_power_virus(
        self, start_t: float, intensity: int, duration_s: int, vram_gb: float, report
    ) -> str:
        """Combined full-system burn: SGEMM + FP32 FMA + SFU + VRAM Triad simultaneously."""
        b = self.backend
        k_init = b.kernels["init_matrix"]
        k_gemm = b.kernels["stress_sgemm"]
        k_fma = b.kernels["stress_fp32_fma"]
        k_sfu = b.kernels["stress_sfu_fp64"]
        k_triad = b.kernels["vram_stream_triad"]

        M = 4096 if intensity >= 65 else 3072
        elems = M * M
        mat_bytes = elems * 4
        buf_a = b.create_buffer(mat_bytes)
        buf_b = b.create_buffer(mat_bytes)
        buf_c = b.create_buffer(mat_bytes)

        n_fma = 1024 * 1024
        fma_buf = b.create_buffer(n_fma * 16)
        sfu_buf = b.create_buffer(n_fma * 4)

        # Extra VRAM chunks for GDDR7 bandwidth load
        latest = self.collector.get_latest()
        free_gb = max(1.0, (latest.get("vram_free_mb", 4096) / 1024.0) - 1.8)
        target_extra_gb = max(0.75, min(vram_gb - 0.5, free_gb))
        chunk_bytes = 256 * 1024 * 1024
        num_chunks = max(3, min(32, int(round((target_extra_gb * 1024) / 256))))
        vram_chunks: list[C.c_void_p] = []

        try:
            for _ in range(num_chunks):
                vram_chunks.append(b.create_buffer(chunk_bytes))

            alloc_gb = (3 * mat_bytes + n_fma * 20 + len(vram_chunks) * chunk_bytes) / (1024**3)
            vec_count = chunk_bytes // 16

            for buf, off in ((buf_a, 0.2), (buf_b, 1.7)):
                b.set_arg(k_init, 0, buf)
                b.set_arg(k_init, 1, C.c_int(elems))
                b.set_arg(k_init, 2, C.c_float(off))
                b.enqueue_1d(k_init, elems, 256)
            b.finish()

            b.set_arg(k_gemm, 0, buf_a)
            b.set_arg(k_gemm, 1, buf_b)
            b.set_arg(k_gemm, 2, buf_c)
            b.set_arg(k_gemm, 3, C.c_int(M))

            fma_iters = 6000 if intensity >= 70 else 3000
            sfu_iters = 1000 if intensity >= 70 else 500
            total_flops = 2.0 * (M**3) + n_fma * fma_iters * 128

            seed = 0.05
            step = 0
            while True:
                reason = self._should_stop(start_t, duration_s)
                if reason:
                    return reason

                seed = (seed + 0.0017) % 1.0
                t0 = time.perf_counter()

                # 1. Tiled SGEMM
                b.enqueue_2d(k_gemm, M, M // 4, 16, 16)

                # 2. FP32 FMA Fury
                b.set_arg(k_fma, 0, fma_buf)
                b.set_arg(k_fma, 1, C.c_int(fma_iters))
                b.set_arg(k_fma, 2, C.c_float(seed))
                b.enqueue_1d(k_fma, n_fma, 256)

                # 3. SFU + FP64 burst
                b.set_arg(k_sfu, 0, sfu_buf)
                b.set_arg(k_sfu, 1, C.c_int(sfu_iters))
                b.set_arg(k_sfu, 2, C.c_float(seed))
                b.enqueue_1d(k_sfu, n_fma, 256)

                # 4. GDDR7 VRAM Triad burst across rotating chunks
                c0 = vram_chunks[step % len(vram_chunks)]
                c1 = vram_chunks[(step + 1) % len(vram_chunks)]
                c2 = vram_chunks[(step + 2) % len(vram_chunks)]
                b.set_arg(k_triad, 0, c0)
                b.set_arg(k_triad, 1, c1)
                b.set_arg(k_triad, 2, c2)
                b.set_arg(k_triad, 3, C.c_float(1.0001))
                b.set_arg(k_triad, 4, C.c_uint(vec_count))
                b.enqueue_1d(k_triad, vec_count, 256)

                b.finish()
                dt = max(1e-6, time.perf_counter() - t0)
                tflops = (total_flops / dt) / 1e12
                step += 1

                report(
                    tflops,
                    f"FULL TORTURE BURN — {tflops:.2f} TFLOP/s + {alloc_gb:.1f} GiB VRAM",
                    secondary={
                        "Workloads": "SGEMM + FMA + SFU + VRAM",
                        "VRAM Load": f"{alloc_gb:.2f} GiB",
                        "Cycle Time": f"{dt*1000:.1f} ms",
                    },
                    vram_alloc_gb=alloc_gb,
                )
                self._pace_intensity(dt, intensity)
        finally:
            b.release_buffer(buf_a)
            b.release_buffer(buf_b)
            b.release_buffer(buf_c)
            b.release_buffer(fma_buf)
            b.release_buffer(sfu_buf)
            for buf in vram_chunks:
                b.release_buffer(buf)
