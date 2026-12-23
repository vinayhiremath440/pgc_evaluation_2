"""
Compile and benchmark Theme 9 CUDA kernels (Scalar CSR & Vector CSR SpMV)
directly on the local NVIDIA GPU using NVRTC + CUDA Driver API (nvcuda.dll)
with real CUDA Events for timing and NumPy float64 CPU reference verification.
"""

import ctypes
import json
import os
import time
import numpy as np
import nvidia.cuda_nvrtc

# ---------------------------------------------------------------------------
# 1. Load NVRTC & CUDA Driver API (nvcuda.dll)
# ---------------------------------------------------------------------------
nvrtc_dir = os.path.join(list(nvidia.cuda_nvrtc.__path__)[0], "bin")
os.environ["PATH"] = nvrtc_dir + os.pathsep + os.environ.get("PATH", "")
os.add_dll_directory(nvrtc_dir)
ctypes.WinDLL(os.path.join(nvrtc_dir, "nvrtc-builtins64_129.dll"))
nvrtc = ctypes.WinDLL(os.path.join(nvrtc_dir, "nvrtc64_120_0.dll"))
cuda = ctypes.WinDLL("nvcuda.dll")


def check_nvrtc(res, msg="NVRTC error"):
    if res != 0:
        raise RuntimeError(f"{msg}: code={res}")


def check_cuda(res, msg="CUDA Driver error"):
    if res != 0:
        raise RuntimeError(f"{msg}: code={res}")


# ---------------------------------------------------------------------------
# 2. CUDA C++ Kernels (identical to spmv_csr.cu)
# ---------------------------------------------------------------------------
CUDA_SOURCE = r"""
extern "C" __global__ void spmv_csr_scalar(
    int num_rows,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const float* __restrict__ values,
    const float* __restrict__ x,
    float* __restrict__ y)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        float sum = 0.0f;
        int row_start = row_ptr[row];
        int row_end   = row_ptr[row + 1];
        for (int j = row_start; j < row_end; ++j) {
            sum += values[j] * x[col_idx[j]];
        }
        y[row] = sum;
    }
}

extern "C" __global__ void spmv_csr_vector(
    int num_rows,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const float* __restrict__ values,
    const float* __restrict__ x,
    float* __restrict__ y)
{
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id    = global_tid >> 5;
    int lane       = threadIdx.x & 31;

    if (warp_id < num_rows) {
        int row_start = row_ptr[warp_id];
        int row_end   = row_ptr[warp_id + 1];

        float sum = 0.0f;
        for (int j = row_start + lane; j < row_end; j += 32) {
            sum += values[j] * x[col_idx[j]];
        }

        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }

        if (lane == 0) {
            y[warp_id] = sum;
        }
    }
}
"""


def compile_ptx(source: str, arch: str = "compute_86") -> bytes:
    prog = ctypes.c_void_p()
    check_nvrtc(
        nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog),
            source.encode("utf-8"),
            b"spmv_csr.cu",
            0,
            None,
            None,
        ),
        "nvrtcCreateProgram",
    )
    opts = (ctypes.c_char_p * 1)(f"--gpu-architecture={arch}".encode("utf-8"))
    res = nvrtc.nvrtcCompileProgram(prog, 1, opts)

    log_size = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
    if log_size.value > 1:
        log_buf = ctypes.create_string_buffer(log_size.value)
        nvrtc.nvrtcGetProgramLog(prog, log_buf)
        log_str = log_buf.value.decode("utf-8", errors="replace").strip()
        if log_str:
            print("NVRTC log:", log_str)
    check_nvrtc(res, "nvrtcCompileProgram")

    ptx_size = ctypes.c_size_t()
    check_nvrtc(nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size)), "nvrtcGetPTXSize")
    ptx_buf = ctypes.create_string_buffer(ptx_size.value)
    check_nvrtc(nvrtc.nvrtcGetPTX(prog, ptx_buf), "nvrtcGetPTX")
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx_buf.raw


# ---------------------------------------------------------------------------
# 3. CSR Generators & CPU Reference
# ---------------------------------------------------------------------------
def make_uniform_csr(rows: int, cols: int, nnz_per_row: int, seed: int):
    rng = np.random.default_rng(seed)
    nnz = rows * nnz_per_row
    row_ptr = np.arange(0, nnz + 1, nnz_per_row, dtype=np.int32)

    # Spread columns across the row with deterministic stride + jitter, sorted per row
    stride = max(1, cols // nnz_per_row)
    base = (np.arange(rows, dtype=np.int64)[:, None] * 7) % cols
    offsets = np.arange(nnz_per_row, dtype=np.int64)[None, :] * stride
    jitter = rng.integers(0, max(1, stride), size=(rows, nnz_per_row), dtype=np.int64)
    col_mat = (base + offsets + jitter) % cols
    col_mat.sort(axis=1)
    col_idx = col_mat.astype(np.int32).ravel()
    values = rng.uniform(-1.0, 1.0, size=nnz).astype(np.float32)
    return rows, cols, row_ptr, col_idx, values


def make_skewed_csr(rows: int, cols: int, seed: int):
    rng = np.random.default_rng(seed)
    # 2% heavy "hub" rows (4096 non-zeros), 98% short rows (8 non-zeros)
    counts = np.where((np.arange(rows) % 50) == 0, 4096, 8).astype(np.int32)
    row_ptr = np.empty(rows + 1, dtype=np.int32)
    row_ptr[0] = 0
    np.cumsum(counts, out=row_ptr[1:])
    nnz = int(row_ptr[-1])

    col_idx = np.empty(nnz, dtype=np.int32)
    # Vectorized fill for short rows and hub rows
    short_rows = np.where((np.arange(rows) % 50) != 0)[0]
    hub_rows = np.where((np.arange(rows) % 50) == 0)[0]

    for r in hub_rows:
        s, e = row_ptr[r], row_ptr[r + 1]
        cols_r = rng.choice(cols, size=4096, replace=False).astype(np.int32)
        cols_r.sort()
        col_idx[s:e] = cols_r

    # Short rows: pick 8 columns quickly via stride + jitter
    s_base = (short_rows[:, None] * 13) % cols
    s_off = np.arange(8)[None, :] * (cols // 8)
    s_jit = rng.integers(0, cols // 8, size=(len(short_rows), 8))
    s_cols = ((s_base + s_off + s_jit) % cols).astype(np.int32)
    s_cols.sort(axis=1)
    for idx, r in enumerate(short_rows):
        col_idx[row_ptr[r]:row_ptr[r + 1]] = s_cols[idx]

    values = rng.uniform(-1.0, 1.0, size=nnz).astype(np.float32)
    return rows, cols, row_ptr, col_idx, values


def cpu_spmv_reference(rows, row_ptr, col_idx, values, x):
    t0 = time.perf_counter()
    prod = values.astype(np.float64) * x[col_idx].astype(np.float64)
    y_cpu = np.add.reduceat(prod, row_ptr[:-1]).astype(np.float32)
    t1 = time.perf_counter()
    return y_cpu, (t1 - t0) * 1000.0


# ---------------------------------------------------------------------------
# 4. Run on GPU with CUDA Events
# ---------------------------------------------------------------------------
def main():
    check_cuda(cuda.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    check_cuda(cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")

    name_buf = ctypes.create_string_buffer(256)
    check_cuda(cuda.cuDeviceGetName(name_buf, 256, dev), "cuDeviceGetName")
    gpu_name = name_buf.value.decode("utf-8").strip()

    cc_maj, cc_min = ctypes.c_int(), ctypes.c_int()
    cuda.cuDeviceGetAttribute(ctypes.byref(cc_maj), 75, dev)  # COMPUTE_CAPABILITY_MAJOR
    cuda.cuDeviceGetAttribute(ctypes.byref(cc_min), 76, dev)  # COMPUTE_CAPABILITY_MINOR
    arch = f"compute_{cc_maj.value}{cc_min.value}"
    print(f"GPU: {gpu_name} (CC {cc_maj.value}.{cc_min.value}, compiling for {arch})")

    ctx = ctypes.c_void_p()
    check_cuda(cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate_v2")

    ptx = compile_ptx(CUDA_SOURCE, arch=arch)
    mod = ctypes.c_void_p()
    check_cuda(cuda.cuModuleLoadData(ctypes.byref(mod), ptx), "cuModuleLoadData")

    fn_scalar = ctypes.c_void_p()
    fn_vector = ctypes.c_void_p()
    check_cuda(cuda.cuModuleGetFunction(ctypes.byref(fn_scalar), mod, b"spmv_csr_scalar"))
    check_cuda(cuda.cuModuleGetFunction(ctypes.byref(fn_vector), mod, b"spmv_csr_vector"))

    # Helper to allocate and copy
    def gpu_alloc_copy(arr: np.ndarray):
        ptr = ctypes.c_uint64()
        nbytes = arr.nbytes
        check_cuda(cuda.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(nbytes)), "cuMemAlloc")
        check_cuda(cuda.cuMemcpyHtoD_v2(ptr, arr.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(nbytes)), "cuMemcpyHtoD")
        return ptr

    def gpu_alloc(nbytes: int):
        ptr = ctypes.c_uint64()
        check_cuda(cuda.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(nbytes)), "cuMemAlloc")
        return ptr

    # Create CUDA events
    ev_start = ctypes.c_void_p()
    ev_stop = ctypes.c_void_p()
    check_cuda(cuda.cuEventCreate(ctypes.byref(ev_start), 0))
    check_cuda(cuda.cuEventCreate(ctypes.byref(ev_stop), 0))

    # First verify the 4x4 slide example!
    ex_rows, ex_cols = 4, 4
    ex_row_ptr = np.array([0, 2, 3, 5, 6], dtype=np.int32)
    ex_col_idx = np.array([0, 2, 1, 0, 3, 2], dtype=np.int32)
    ex_values = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float32)
    ex_x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    ex_y_cpu, _ = cpu_spmv_reference(ex_rows, ex_row_ptr, ex_col_idx, ex_values, ex_x)
    print(f"4x4 Example CPU y = {ex_y_cpu.tolist()} (expected [70.0, 60.0, 240.0, 180.0])")

    datasets = [
        ("Short (8 nnz/row)",    *make_uniform_csr(131072, 131072, 8, 42)),
        ("Medium (64 nnz/row)",  *make_uniform_csr(32768,  32768,  64, 43)),
        ("Long (512 nnz/row)",   *make_uniform_csr(16384,  16384,  512, 44)),
        ("VLong (2048 nnz/row)", *make_uniform_csr(8192,   8192,   2048, 45)),
        ("Skewed (Hubs 4096)",   *make_skewed_csr(32768,   32768,  46)),
    ]

    results = []
    runs = 100
    warmup = 10
    block_size = 256

    for label, rows, cols, row_ptr, col_idx, values in datasets:
        nnz = len(values)
        rng = np.random.default_rng(100)
        x = rng.uniform(0.5, 1.5, size=cols).astype(np.float32)

        y_cpu, cpu_ms = cpu_spmv_reference(rows, row_ptr, col_idx, values, x)

        d_row_ptr = gpu_alloc_copy(row_ptr)
        d_col_idx = gpu_alloc_copy(col_idx)
        d_values = gpu_alloc_copy(values)
        d_x = gpu_alloc_copy(x)
        d_y = gpu_alloc(rows * 4)

        c_rows = ctypes.c_int(rows)
        params = (ctypes.c_void_p * 6)(
            ctypes.cast(ctypes.byref(c_rows), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(d_row_ptr), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(d_col_idx), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(d_values), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(d_x), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(d_y), ctypes.c_void_p),
        )

        # --- Scalar CSR ---
        grid_scalar = (rows + block_size - 1) // block_size
        for _ in range(warmup):
            check_cuda(cuda.cuLaunchKernel(fn_scalar, grid_scalar, 1, 1, block_size, 1, 1, 0, None, params, None))
        check_cuda(cuda.cuCtxSynchronize())

        check_cuda(cuda.cuEventRecord(ev_start, None))
        for _ in range(runs):
            check_cuda(cuda.cuLaunchKernel(fn_scalar, grid_scalar, 1, 1, block_size, 1, 1, 0, None, params, None))
        check_cuda(cuda.cuEventRecord(ev_stop, None))
        check_cuda(cuda.cuEventSynchronize(ev_stop))
        elapsed_scalar = ctypes.c_float()
        check_cuda(cuda.cuEventElapsedTime(ctypes.byref(elapsed_scalar), ev_start, ev_stop))
        scalar_ms = elapsed_scalar.value / runs

        y_scalar = np.empty(rows, dtype=np.float32)
        check_cuda(cuda.cuMemcpyDtoH_v2(y_scalar.ctypes.data_as(ctypes.c_void_p), d_y, ctypes.c_size_t(y_scalar.nbytes)))

        # --- Vector CSR ---
        warps_per_block = block_size // 32
        grid_vector = (rows + warps_per_block - 1) // warps_per_block
        for _ in range(warmup):
            check_cuda(cuda.cuLaunchKernel(fn_vector, grid_vector, 1, 1, block_size, 1, 1, 0, None, params, None))
        check_cuda(cuda.cuCtxSynchronize())

        check_cuda(cuda.cuEventRecord(ev_start, None))
        for _ in range(runs):
            check_cuda(cuda.cuLaunchKernel(fn_vector, grid_vector, 1, 1, block_size, 1, 1, 0, None, params, None))
        check_cuda(cuda.cuEventRecord(ev_stop, None))
        check_cuda(cuda.cuEventSynchronize(ev_stop))
        elapsed_vector = ctypes.c_float()
        check_cuda(cuda.cuEventElapsedTime(ctypes.byref(elapsed_vector), ev_start, ev_stop))
        vector_ms = elapsed_vector.value / runs

        y_vector = np.empty(rows, dtype=np.float32)
        check_cuda(cuda.cuMemcpyDtoH_v2(y_vector.ctypes.data_as(ctypes.c_void_p), d_y, ctypes.c_size_t(y_vector.nbytes)))

        err_scalar = float(np.max(np.abs(y_cpu - y_scalar)))
        err_vector = float(np.max(np.abs(y_cpu - y_vector)))

        # Effective bytes moved in CSR SpMV:
        # values (4*nnz) + col_idx (4*nnz) + x gathers (4*nnz) + row_ptr (4*(rows+1)) + y write (4*rows)
        total_bytes = 12.0 * nnz + 8.0 * rows + 4.0
        flops = 2.0 * nnz

        scalar_gbs = total_bytes / (scalar_ms * 1e6)
        vector_gbs = total_bytes / (vector_ms * 1e6)
        scalar_gflops = flops / (scalar_ms * 1e6)
        vector_gflops = flops / (vector_ms * 1e6)
        speedup = scalar_ms / vector_ms
        sparsity_pct = 100.0 * (1.0 - nnz / (rows * cols))
        avg_nnz_row = nnz / rows

        rec = {
            "label": label,
            "rows": rows,
            "cols": cols,
            "nnz": nnz,
            "avg_nnz_per_row": round(avg_nnz_row, 2),
            "sparsity_pct": round(sparsity_pct, 4),
            "cpu_ms": round(cpu_ms, 4),
            "scalar_ms": round(scalar_ms, 4),
            "scalar_gbs": round(scalar_gbs, 2),
            "scalar_gflops": round(scalar_gflops, 2),
            "scalar_max_err": err_scalar,
            "vector_ms": round(vector_ms, 4),
            "vector_gbs": round(vector_gbs, 2),
            "vector_gflops": round(vector_gflops, 2),
            "vector_max_err": err_vector,
            "vector_vs_scalar_speedup": round(speedup, 2),
        }
        results.append(rec)

        print(
            f"{label:20s} | {rows:6d}x{cols:<6d} | nnz={nnz:8d} | "
            f"CPU={cpu_ms:6.2f} ms | "
            f"Scalar={scalar_ms:7.4f} ms ({scalar_gbs:6.1f} GB/s, {scalar_gflops:5.2f} GF/s, err={err_scalar:.1e}) | "
            f"Vector={vector_ms:7.4f} ms ({vector_gbs:6.1f} GB/s, {vector_gflops:5.2f} GF/s, err={err_vector:.1e}) | "
            f"Vec/Sc={speedup:.2f}x"
        )

        for ptr in (d_row_ptr, d_col_idx, d_values, d_x, d_y):
            cuda.cuMemFree_v2(ptr)

    out_path = os.path.join(os.path.dirname(__file__), "benchmark_results.json")
    payload = {
        "gpu_name": gpu_name,
        "compute_capability": f"{cc_maj.value}.{cc_min.value}",
        "warmup_runs": warmup,
        "timed_runs": runs,
        "block_size": block_size,
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
