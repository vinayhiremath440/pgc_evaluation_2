# Theme 9: Sparse Matrix-Vector Multiplication (CSR) on GPU

CUDA Lab Evaluation project implementing and benchmarking **Scalar CSR** (1 thread/row) and **Vector CSR** (1 warp = 32 threads/row with `__shfl_down_sync`) against a float64 CPU reference on an **NVIDIA GeForce RTX 3050 Laptop GPU** (SM 8.6).

## Repository Contents

- `spmv_csr.cu` — Standalone CUDA C++ implementation (`spmv_csr_scalar`, `spmv_csr_vector`, `spmv_csr_cpu`, CUDA event timing) ready for `nvcc`.
- `run_spmv_benchmark.py` — Runtime NVRTC + CUDA Driver API (`nvcuda.dll`) runner that compiles the CUDA kernels, verifies against CPU, and measures CUDA Event latencies (`10` warm-up + `100` timed runs).
- `benchmark_results.json` — Measured GPU latency, bandwidth (`GB/s`), throughput (`GFLOP/s`), and CPU verification errors.
- `generate_charts.py` & `chart_cp*.png` — High-DPI plots generated from `benchmark_results.json`.
- `build_pptx.py` & `Theme9_SpMV_CSR_Slides.pptx` — 6-slide presentation (Title Slide + 5 Evaluation Checkpoints).

## How to Run

### Using Python + NVRTC (Windows with NVIDIA Driver)
```powershell
python run_spmv_benchmark.py
python generate_charts.py
python build_pptx.py
```

### Using `nvcc` (CUDA Toolkit Workstation / Google Colab)
```bash
nvcc -O3 spmv_csr.cu -o spmv_csr
./spmv_csr
```

## Measured Results (`NVIDIA GeForce RTX 3050 Laptop GPU`, Block Size 256)

| Matrix (Sparsity) | Size | Non-Zeros (`nnz`) | CPU (ms) | Scalar (ms) | Scalar GB/s | Vector (ms) | Vector GB/s | Speedup (`Vec/Sc`) | Max Err vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Short (`8 nnz/row`, `99.99%`) | `131,072²` | `1,048,576` | `12.63` | `0.1347` | `101.2` | `0.3158` | `43.2` | `0.43×` | `9.5e-07` |
| Medium (`64 nnz/row`, `99.80%`) | `32,768²` | `2,097,152` | `19.27` | `0.2904` | `87.6` | `0.1571` | `161.8` | `1.85×` | `7.2e-06` |
| Long (`512 nnz/row`, `96.88%`) | `16,384²` | `8,388,608` | `95.55` | `1.5931` | `63.3` | `0.4401` | `229.0` | `3.62×` | `5.7e-05` |
| VLong (`2048 nnz/row`, `75.00%`) | `8,192²` | `16,777,216` | `195.74` | `2.1595` | `93.3` | `0.8660` | `232.6` | `2.49×` | `1.7e-04` |
| Skewed (`Hubs 4096`, `99.73%`) | `32,768²` | `2,943,872` | `26.29` | `0.8435` | `42.2` | `0.1762` | `201.9` | `4.79×` | `1.9e-04` |
