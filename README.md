```text
 _________
|_________|
 \:::::::/     C H R O N O L O G I C   E N G I N E
  \:::::/      Bare-Metal Multi-Vendor GPU Compute Core
   \:::/       Zero-Copy · Single-Pass · Pure-ISA · ChronoVM
    ):(
   / . \       CUDA (sm_60..sm_120) · ROCm (gfx803..gfx1201) · Metal 3/4
  / .:. \      Zero Hard PyTorch Dependency · MITNC-1.0
 /:::::::\
|_________|
```

# ChronoLogic Engine

**The standalone bare-metal GPU compute engine behind [`phystools/ChronoLogic`](https://github.com/phystools/ChronoLogic) — zero physics simulator bloat, built from first principles for zero-copy memory arenas, single-pass minimal-R/W fused ML/AI kernels, persistent mega-kernel execution, pure-ISA code generation, and lightweight drop-in runtime execution.**

[![Open In Colab: Bare-Metal ML Showcase](https://img.shields.io/badge/Colab-ChronoLogic%20Engine%20Bare--Metal%20ML-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_engine_baremetal_ml_showcase.ipynb)
[![Open In Colab: Isaac Lab & Blackwell Showcase](https://img.shields.io/badge/Colab-Isaac%20Lab%20%26%20Blackwell%20Showcase-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_isaac_lab_benchmark_showcase.ipynb)
[![Docs: ChronoLogic](https://img.shields.io/badge/Docs-phystools.github.io%2FChronoLogic-3b82f6.svg)](https://phystools.github.io/ChronoLogic/)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![Backends: CUDA | ROCm | Metal | Pure-ISA](https://img.shields.io/badge/Backends-CUDA%20%7C%20ROCm%20%7C%20Metal%20%7C%20Pure--ISA-10b981.svg)](#architecture)
[![Kernels: 42/42 Zero-Spill](https://img.shields.io/badge/Compute%20Kernels-42%2F42%20Zero--Spill-6366f1.svg)](#verified-live-silicon-results)
[![ChronoBLAS: 9 Kernels](https://img.shields.io/badge/ChronoBLAS-9%20Zero--Spill%20Kernels-ec4899.svg)](#2-chronoblas--9-zero-spill-gemm--fused-mlp-kernels)
[![Companion Simulator: phystools/ChronoLogic](https://img.shields.io/badge/Physics%20Simulator-phystools%2FChronoLogic-f59e0b.svg)](https://github.com/phystools/ChronoLogic)

---

## Architecture

**ChronoLogic Engine (`v0.2.1`)** extracts the pure general-purpose GPU compute stack from `phystools/ChronoLogic` into five tightly integrated, zero-bloat layers (`42/42` 3-way CUDA/ROCm/Metal ABI parity, **`882/882` AMD HSACO kernel-arch builds = `0 B` spill across 21 architectures from Polaris RX 580 `gfx803` through RDNA4 `gfx1201`**, **8 CUDA 12.8 PTX 8.7 (`r570+`) bundles across `sm_60`/`sm_61`/`sm_75`/`sm_80`**, `389+` pytest PASS, zero eager `torch` import at module load time):

```mermaid
flowchart LR
    PY["Python SDK (chronologic_engine / chrono_engine)\nZero Hard PyTorch Import"] --> BLAS["ChronoBLAS (9 Zero-Spill Kernels)\nSplit-K Skinny · 64x64/128x64 · TC\nFused SwiGLU · Persistent MLP2"]
    PY --> ML["ChronoMLOps (32 Zero-Spill Kernels)\ncond_u8_joint · geodesic_scan_h · 2D RB-SOR\nfused_rgbd_patch_norm · prefix_scan · radix_topk"]
    PY --> VM["ChronoVM v2 (Ops 9/10)\nSingle-Launch Persistent Mega-Kernel\n4,096 B LDS Bytecode + LDS WAVE32_GEMV"]
    PY --> ASM["Chrono-ASM (chronologic_engine.isa)\nPascal sm_60/61 + TC/cp.async PTX 8.x Emitter\nRDNA2 HW Atomics + O(L log L) PTX -> RDNA2"]
    PY --> PIPE["Hybrid & Zero-Stall Pipelines\nChronoHybridAutogradBridge\nDualGpu · AsyncLayer · PinnedRing · MemmapFP16"]
    BLAS & ML & VM & ASM --> RT["Dynamic Pure-Compute Runtime (gpu_runtime.hpp)\nCUDA (sm_60..120) · ROCm (gfx803..1201) · Metal 3/4 · iGPU\nHeader-Verified PTX/HSACO · cuModuleLoadDataEx JIT Logs"]
    PY --> SHIM["Lock-Free Pure-Compute CUDA/HIP Drop-In Shim\ncu* + cuda* + hip* + Mapped Host + Non-Blocking Streams\nZero-Dep C++ ELF64 .hsaco KFD Loader (4.25 us/launch)"]
```

### What's New in `v0.2.1` (NVIDIA Pascal `sm_60/61`, AMD RX 580 `gfx803` → RDNA4 `gfx1201` & Live RTX 4090 `ChronoBLAS vs cuBLAS`)
- **Full NVIDIA Pascal (`sm_60`/`sm_61`, GTX 10-series / P100) Support & Header-Verified PTX Loading (`r570+`):**
  - Ships per-architecture CUDA 12.8 **PTX 8.7** modules (`*_sm_60.ptx`, `*_sm_61.ptx`, `*_sm_75.ptx`, `*_sm_80.ptx`) with **zero** `sm_70+` instructions (`mma.sync`, `cp.async`, `ldmatrix`, `bar.warp.sync`, `mbarrier`, `.bf16`, `.tf32`) in `sm_60`/`sm_61` and Pascal-convergent warp shuffles across all 42 kernels. *(Requires NVIDIA driver `r570+` for PTX 8.7; live-verified across all 4 targets on RTX 4090 — physical GTX 10-series hardware validation welcome.)*
  - `_pick_cuda_module()` parses actual `.target sm_N` and `.version` headers from every `.ptx` (never trusting filenames), picks the highest compatible architecture `<= device_cc`, and raises a clear diagnostic `RuntimeError` naming the GPU, available PTX targets, and driver version when incompatible.
  - Unified `CudaBackend::load_module_data()` calls `cuModuleLoadDataEx` with JIT error log capture (`cblas_last_error()` / `cml_last_error()` / `cvm_last_error()`), surfacing exact CUDA JIT diagnostics in Python exceptions.
  - CI wheel verifier (`scripts/verify_wheel_binaries.py`) validates every bundled `.ptx` header/target/version/entry-set and every AMDGPU ELF64 `.hsaco` machine code & `0 B` spill budget inside the built `.whl`.
- **Full AMD Polaris RX 580 (`gfx803`) → RDNA4 (`gfx1201`) & CDNA Compatibility (`21` Architectures, `882/882` = `0 B` Spills):**
  - Fixed Wave64 `GPU_WAVE_BALLOT_U32` upper-half lane shifting (`threadIdx.x & 32u`), `__GFX8__` LDS barriers, RDNA1 (`gfx101x`) `v_dot2_f32_f16` exclusion, and Vega20/CDNA (`gfx906..gfx942`) `fdot2` unlock.
  - ISA-safe `_pick_rocm_module()` prevents cross-generation HSACO leakage across `gfx803`, `gfx900..gfx942`, `gfx101x`, `gfx103x`, `gfx11xx`, and `gfx12xx`.
  - Added RDNA2 hardware `global_atomic_{s,u}{min,max}` (`0x35–0x38`, `glc`) & VOP2 `v_{min,max}_{i32,u32}` (`0x11–0x14`) in `rdna2_encoder.py`/`ptx_to_rdna2.py` (bit-exact `0` diff live on RX 6800S) and Pascal `sm_60/61` support in `nvidia_isa.py`.
- **Fused RGB-D Vision & Drop-In Runtime Upgrades (`42/42` Zero-Spill Kernels):**
  - **`chrono_ml_aniso_depth_cond_u8_joint_f32`** (direct `uint8` HWC RGB + joint depth-edge conductivity, `0.096 ms` GPU at `480×640` on RX 6800S), **`chrono_ml_geodesic_scan_h_f32`** (coalesced 32-lane Hillis-Steele horizontal scan, `0.133 ms` GPU), **2D `(16×16)` L1-coherent checkerboard `rbsor`** with `lock_valid=True` (`0.0000 mm` valid drift & `s_has_hole` tile skip, including `depth_in != z_meas` + `NaN` healing), and arena-chained `anisotropic_depth_diffuse(..., return_normals=True, rgb_u8=..., lock_valid=True)` (**`1.91×–2.43×` faster wall-clock** on RX 6800S: `3.66–4.63 ms` vs `8.83–8.90 ms`).
  - `ChronoDropInShim` defaults to non-blocking streams (`CU_STREAM_NON_BLOCKING=1`), adds `cuMemHostAlloc(0x02)` / `cuMemHostGetDevicePointer_v2` mapped host memory, `cuCtxSetCurrent`, `backend_info(device_id=...)`, and `CHRONO_STRICT_PARITY=1` (`--fmad=false` / `-ffp-contract=off`).

### 1. Single-Pass, Linearized & RGB-D ML/AI Compute Core (`ChronoMLOps`, 32 Zero-Spill Kernels)
- **Zero-Copy Flat Contiguous VRAM Arena (`ChronoFlatArena`), External Stream Binding (`set_stream` / `reset_stream`), & Bump-Staged Pinned DMA (`ChronoPinnedStagingPool`):** Accepts raw PyTorch CUDA/ROCm `.data_ptr()` zero-copy across ALL 30 ML kernels (including `set_stream(0)` default stream binding).
- **New in `v0.2.0` (`fused_rgbd_patch_norm`, Multi-CTA `prefix_scan_u32`, Batched `O(N)` `radix_topk`, 8-Warp `attention_pool`, GPU RB-SOR Depth Diffusion):**
  - **`chrono_ml_fused_rgbd_patch_norm_f32` (`4,128 B` LDS, `0` NCHW VRAM):** 1-pass `float4` 4-row-unrolled Wave32 RGB-D / VLM ViT patchify + LayerNorm (`B=16, 224×224, P=16, D=768`: **`4.711 ms`** on RX 6800S = **`2.88×` vs scalar v1 / `37.4×` vs NumPy**, `< 1e-5` max abs diff).
  - **Arbitrary-Length Multi-CTA `O(log N)` `prefix_scan_u32` (`block` + `add`):** Removed `N <= 1024` cap via recursive `block → scan(sums) → add` with `0` host syncs (`N=2,000,000` in **`0.2392 ms`**, `66.9 GB/s`, `0` uint32 diff vs `np.cumsum`).
  - **Single-Kernel Batched `O(N)` `radix_topk` (`1,068 B` LDS, `0` DRAM scratch):** 4-pass 8-bit MSB radix narrow-down with monotone IEEE-754 bijection (canonical `-0/+0`, NaNs last) + deterministic ballot compaction (`B=64, N=65,536, K=64` in **`0.5665 ms`** = **`434.8×` vs `np.argsort`**, exact `0.0f` diff).
  - **8-Warp Parallel Online-Softmax `attention_pool` (`4,160 B` LDS):** `2*T → 1` barrier (`B=32, T=512, C=128`: **`2.72×`**; `B=32, T=2048, C=128`: **`4.07×`**; `B=16, T=4096, C=64`: **`0.4239 ms` = `5.90×`**).
  - **GPU Red-Black SOR Anisotropic Depth Diffusion & Outward Pinhole Normals (`0 B` LDS, `12–24` VGPR):** `aniso_depth_cond_f32` (`0.10–0.12 ms`) + `aniso_depth_rbsor_f32` (100%-active packed-parity Wave32, `NaN`/`Inf` guarded, quantization-envelope lock) = **`0.298–0.309 ms`** (`240×320, C=8`, `3,233–3,357 FPS`) / **`0.724–0.731 ms`** (`480×640, C=3/8`, `1,369–1,381 FPS`) for `1` cond + `32` RB-SOR passes with `0` intermediate syncs; `depth_normals_f32` (`(+gx*fx/z, -gy*fy/z, -1)`) in **`0.070–0.099 ms`** (FP64 max err `<= 2.38e-6`).
- **Small-`D` (`D <= 128`) 8-Row/CTA Zero-Barrier Wave32 Fast Paths:** `residual_rmsnorm` (`213.3 GB/s`), `residual_layernorm` (**`2.11×` @ `211.9 GB/s`**), `dwconv1d_ln` (**`2.87×` @ `148.4 GB/s`**).
- **Linear Scans & Single-Pass Suite:** `linear_scan_stateful` (`O(1)` **`79.6 us`**), 2-pass multi-CTA `O(log T)` `linear_scan` (**`2.57×`** @ `T=65,536`, `118.0 GB/s`), `eval_linear_scan_sequence()`, `radix_bucket` (**`276.3×`** @ `1M`), zero-BLAS `wave32_gemv` (`139.3 GB/s`), `bias_act`/`bwd`, `kron_fwht64`, `unperm_bitpack`, `unpack_bitplane_bf16`, `unpack_bitplane_fwht64_bf16` (**`2.13×`**), `scale_orient_1pass`, and true Gauss-Seidel `hcd_full_pass` (`bit_diff = 0`).

### 2. `ChronoBLAS` — 9 Zero-Spill GEMM & Fused-MLP Kernels (`chrono_engine/blas.py`)
Standalone `chrono_blas` module (`9/9` CUDA/ROCm/Metal ABI parity, `0 B` spills across `gfx1032/1035/1103`, static LDS `<= 25,600 B`, `127/127` BLAS parity tests vs FP64):
- **Skinny Split-K GEMV/GEMM (`M=1..64`, `chrono_blas_skinny_splitk_{f32,tc_u16}` + `splitk_reduce_epilogue_f32`):** Zero-atomic `float4` / `ushort4` deterministic reduction with `CBLAS_FLAG_RES_TC` & alignment-safe `CBLAS_FLAG_SCALAR_EPI`. On RX 6800S (`(M, 2048, 6144)` FP32 vs `wave32_gemv`): `M=1` **`0.432 ms` (`1.27×`)**, `M=8` **`0.379 ms` (`5.24×`)**, `M=16` **`0.396 ms` (`9.42×`, `128.6 GB/s`)**.
- **Tiled FP32/TF32 & Tensor-Core FP16/BF16 GEMM (`sgemm_64x64`, `sgemm_128x64`, `hgemm_tc_128x64`):** ViT `(197, 768, 3072)` cold-L2 FP32 **`0.610 ms` (`3.72×` vs `wave32_gemv`)** / warm FP16 **`0.371 ms` (`2.50 TF`)**; dense **`4096³`** FP32 **`26.09 ms` (`5.27 TF`, `44.6%` peak)** & FP16 **`13.74 ms` (`10.00 TF`, `42.4%` peak)** on RX 6800S (`gfx1032`).
- **Single-`X`-Load Fused `SwiGLU` (`fused_swiglu_{f32,tc_u16}`):** Zero intermediate gate/up HBM writes; `(2048, 2048, 5632)` FP32 **`23.38 ms` (`4.04 TF`)**, FP16 **`12.13 ms` (`7.79 TF`, `33.0%` peak)** on RX 6800S (`5.2×` uplift from hoisting `use_bf16` out of `v_dot2c`).
- **Zero-HBM Persistent 2-Layer MLP (`persistent_mlp2_f32`):** Keeps `D_hid <= 256` fully resident in LDS/SMEM (`0 B` mid-layer HBM); `(4096 × 128→256→64)` **`0.272 ms` (`1.48 TF`)** on RX 6800S (`12.61×` @ `M=512` cold-L2 vs CPU PyTorch).
- **Zero-`nvcc` PTX 8.x `nvidia_isa.py` & Live RTX 4090 `bench_vs_cublas.py`:** Pure-Python CUDA `sm_60/61/75/80+` emitters (`148/148` ISA tests PASS) + head-to-head cold/warm-L2 `cuBLAS`/`PyTorch` benchmark verified live on NVIDIA RTX 4090 (`sm_89`): **`248/248` parity PASS**, beating PyTorch/cuBLAS by up to **`12.94×`** on RL decode (`1×256×256`), **`4.93×`** on VLM decode (`1×6144×2048 FP16`, **`1,268 GB/s`**), **`1.73×`** on ViT (`197×3072×768 FP16`), **`3.00×`** on persistent MLP2, **`2.85×`** on fused Linear+SiLU, **`2.38×`** on fused SwiGLU, **`2.37×`** on `512³ FP16`, and **`1.10×` (`69.91 TF`)** cold-L2 on `1024³ FP16`.

### 3. `ChronoVM` v2 — LDS-Hoisted Persistent Mega-Kernel with Ops 9/10 (`chrono_engine/vm.py`)
- Hoists up to `64` 64-byte bytecode instructions (**`4,096 B` LDS**) once per workgroup + **1-warp (`tid < 32`) ballot+`ctz` header pre-scan** (`256×` redundant scan eliminated), **`CVM_OP_LINEAR_SCAN_STEP = 9u`**, and **`float4`-vectorized LDS-staged `CVM_OP_WAVE32_GEMV = 10u`**: **`1.61×` faster** than v1 (`0.0839 ms` on 8-op chains, `0.0` bit diff) and **`1.34×`** on 5-op SSM+GEMV chains (`0.1358 → 0.1014 ms`, `M=64, D=128`).

### 4. `Chrono-ASM` — `O(L log L)` + `O(1)` Bitmask PTX -> RDNA2 Compiler & Pure-ISA Emitters (`chrono_engine/isa/`)
- **Clean-Room `ptx_to_rdna2.py` (`v0.2.0`):** Replaced iterative `while changed:` in `_compute_last_use` with **`O(L log L)` laminar loop-interval merge + binary lifting** (`4.787 → 1.475 ms` = **`3.2×`** at `L=40`, 40/40 differential fuzz exact match) and replaced `sorted(free_set)` in `_alloc_vgpr` with a strict **`O(1)` 128-bit `_free_v_mask`** aligned 1/2/4-VGPR allocator — cutting 2D 16×16 tiled LDS GEMM VGPRs **`80 → 32` (`-60%`, `0 B` spills, `797.25 GFLOPS`)**.
- **Zero-`nvcc` PTX 8.x `nvidia_isa.py` + CUDA 12.9 `nvidia_sass_probe.py` & `ptx_emitter.py`:** `5` silicon-tuned PTX 8.x kernels verified `0 B` spills across `sm_75..sm_120`, plus new TC/`cp.async` emitters (`f16`/`bf16`/`tf32`) ready for CUDA GPUs.
- **In-Process Windows ROCm `hiprtc` Build Fallback (`build_rocm.ps1`)** + **Pure-Python RDNA2 Binary Assembler (`rdna2_encoder.py`)**.

### 5. Lock-Free Pure-Compute Drop-In CUDA/HIP Replacement & Linux Bare-Metal KFD ELF64 Loader
- **`chrono_dropin_shim` (`135 KB` Linux `.so` / `276 KB` static-CRT Windows `.dll`):** UAF-safe lock-free `fast_backend` CUDA Driver (`cu*`, **`4.25 us/launch`**), CUDA Runtime (`cuda*`), HIP (`hip*`), CUDA Graphs (`cuGraphLaunch`), and `cu_module_load_ptx()` + zero-dep C++ ELF64 `.hsaco` KFD loader (`chrono_baremetal_linux.hpp`).

---

## Verified Live Silicon Results (`v0.2.1`)

| Test / Benchmark | Hardware | Verified Result |
|---|---|---|
| **Static ABI, 21-Arch Spill, Wheel & Test Gates** | AMD (`gfx803..gfx1201`) / NVIDIA (`sm_60..sm_120`) / Metal | **`42/42`** exact 3-way ABI parity, **`882/882` HSACOs = `0 B` spill**, **`8` PTX 8.7 (`sm_60/61/75/80`, `0` `sm_70+` ops in Pascal)**, **`verify_wheel_binaries.py --require-rocm` PASS**, **`389+` pytest PASS**, zero eager `torch` |
| **Live 4-Target PTX 8.7 Parity (`sm_60`, `sm_61`, `sm_75`, `sm_80`)** | NVIDIA RTX 4090 (`sm_89`, CUDA) | `ChronoBLAS` FP64 `rel_l2 <= 4.81e-7`; `ChronoMLOps` `<= 5.72e-6` (`lock_valid` drift **`0.0000 mm`** across all 4 targets, including `depth_in != z_meas` + `NaN`) |
| **`ChronoBLAS` vs `PyTorch`/`cuBLAS` — Warm-L2 (`248/248` PASS)** | NVIDIA RTX 4090 (`sm_89`, CUDA) | RL `1×256×256` **`0.0051 ms` (`12.94×`)**; VLM `1×6144×2048 FP16` **`0.0199 ms` (`1,268 GB/s`, `4.93×`)**; ViT `197×3072×768 FP16` **`0.0430 ms` (`1.73×`)**; MLP2 **`3.00×`**; Linear+SiLU **`2.85×`**; SwiGLU **`2.38×`**; `512³ FP16` **`2.37×`** |
| **`ChronoBLAS` vs `PyTorch`/`cuBLAS` — Cold-L2 (`248/248` PASS)** | NVIDIA RTX 4090 (`sm_89`, CUDA) | `4×12×512 FP16` **`0.0061 ms` (`1.51×`)**; `8×6144×2048 FP32` **`0.0850 ms` (`1.12×`)**; `1024³ FP16` `chrono_ptx_tc_cpasync` **`0.0307 ms` (`69.91 TF`, `1.10×`)** |
| **Fused RGB-D `cond_u8_joint` + `geodesic_scan_h` + Arena `diffuse16+normals`** | AMD RX 6800S (`gfx1032`) & Radeon 680M (`gfx1035`) | `cond_u8_joint` **`0.096 ms`** GPU; `geodesic_scan_h` **`0.133 ms`** GPU; `480×640` arena-chained **`3.66–4.63 ms`** vs `8.83–8.90 ms` old FP32 (**`1.91×–2.43×`**, **`0.0000 mm`** valid drift); Radeon 680M iGPU PASS (`rel_l2=1.14e-7`) |
| **`ChronoBLAS` Skinny Split-K FP32 `(M, 2048, 6144)` vs `wave32_gemv`** | AMD RX 6800S (`gfx1032`, ROCm) | `M=1` **`0.432 ms` (`1.27×`)**, `M=8` **`0.379 ms` (`5.24×`, `133.6 GB/s`)**, `M=16` **`0.396 ms` (`9.42×`, `128.6 GB/s`)** |
| **`ChronoBLAS` ViT `(197, 768, 3072)` & Dense `4096³`** | AMD RX 6800S (`gfx1032`, ROCm) | ViT FP32 **`0.610 ms` (`3.72×`)** / FP16 **`0.371 ms` (`2.50 TF`)**; **`4096³`** FP32 **`26.09 ms` (`5.27 TF`)** / FP16 **`13.74 ms` (`10.00 TF`)** |
| **`ChronoBLAS` Fused `SwiGLU` & Persistent `MLP2`** | AMD RX 6800S (`gfx1032`, ROCm) | SwiGLU `(2048, 2048, 5632)` FP16 **`12.13 ms` (`7.79 TF`)** / FP32 **`23.38 ms` (`4.04 TF`)**; MLP2 `(4096×128→256→64)` **`0.272 ms` (`1.48 TF`)** |
| **`fused_rgbd_patch_norm` (`B=16, 224×224, P=16, D=768`)** | AMD RX 6800S (`gfx1032`, ROCm) | **`4.7112 ms`** (`0` NCHW VRAM, `<1e-5` err) — **`2.88×` vs scalar GPU v1 / `37.4×` vs NumPy** |
| **Multi-CTA `prefix_scan_u32` & Batched `O(N)` `radix_topk`** | AMD RX 6800S (`gfx1032`, ROCm) | `prefix_scan` `N=2M` **`0.2392 ms`** (`66.9 GB/s`, `0` diff); `radix_topk` `(64, 65536, 64)` **`0.5665 ms`** (**`434.8×`** vs `np.argsort`, `0.0f` diff) |
| **8-Warp `attention_pool` & `ChronoVM` Ops 9/10 & `ptx_to_rdna2`** | AMD RX 6800S (`gfx1032`, ROCm) | `attention_pool` **`5.90×`** (`0.424 ms`); `ChronoVM` 5-op SSM+GEMV **`0.1014 ms` (`1.34×`)**; RDNA2 HW atomics `0` diff; `512²` GEMM **`797.25 GFLOPS`** (`-60%` VGPRs) |
| **Prior `v0.1.x` Baseline (Blackwell `sm_120` & RX 6800S)** | RTX PRO 6000 / RX 6800S | `unpack_bitplane_bf16` **`13.82×`**, `scale_orient` **`6.35×`**, `dwconv1d_ln` `2.87×`, `radix_bucket` **`276.3×`**, `ChronoDropInShim` **`4.25 us/launch`** |

---

## Quickstart

```bash
pip install chronologic-engine
```

Or build from source:

```bash
git clone https://github.com/phystools/ChronoLogicEngine.git
cd ChronoLogicEngine
pip install -e .
chronologic-engine-build --backend auto
```

```python
import numpy as np
import chronologic_engine as ce

# 1. Single-pass zero-copy ML/AI kernels
with ce.ChronoMLOps() as ops:
    x = np.random.randn(16, 256).astype(np.float32)
    res = np.random.randn(16, 256).astype(np.float32)
    y = ops.residual_rmsnorm(x, res)

# 2. ChronoBLAS — 9 zero-spill GEMM, fused SwiGLU & persistent zero-HBM MLP2 kernels
with ce.ChronoBLAS() as blas:
    a = np.random.randn(16, 2048).astype(np.float32)
    b = np.random.randn(6144, 2048).astype(np.float32)
    c = blas.linear(a, b, act="gelu", dtype="fp32")        # Skinny Split-K, 9.42x vs wave32_gemv!

# 3. Zero-compiler pure-Python RDNA2 binary machine code
hsaco_bytes = ce.emit_rdna2_suite_hsaco()  # Raw ELF64 RDNA2 binary, 0 B spills!

# 4. Single-launch persistent bytecode mega-kernel
with ce.ChronoVM() as vm:
    ...
```

> **Backwards Compatibility:** `import chrono_engine` (all `chrono_engine.*` submodules, plus the `chrono-engine-build` and `chrono-engine-bench` CLI entrypoints) remains 100% supported. `chronologic_engine` aliases `chrono_engine` with strict single-module identity, a single native runtime/DLL handle, and zero eager `torch` import.

## License

Licensed under **[MITNC-1.0](LICENSE)** (MIT Non-Commercial License 1.0).
For the full GPU rigid-body, soft-body, cloth, and Render2Sim2Real physics simulator powered by ChronoLogic Engine, see **[`phystools/ChronoLogic`](https://github.com/phystools/ChronoLogic)** and the **[ChronoLogic Documentation](https://phystools.github.io/ChronoLogic/)**.
