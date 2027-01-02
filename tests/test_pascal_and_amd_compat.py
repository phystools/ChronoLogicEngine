"""Unit & Hygiene Tests for Pascal (sm_60/61), AMD RX 580 (gfx803)->RDNA4 (gfx1201),
Header-Parsing Module Selectors, Wheel Binary Verification, Drop-In Shim APIs & Depth Refs.
"""

from __future__ import annotations

import inspect
from pathlib import Path
import struct
import subprocess
import sys
import zipfile

import numpy as np
import pytest

import chrono_engine.autotune as autotune
from chrono_engine.autotune import (
    GpuProfile,
    _pick_cuda_module,
    _pick_rocm_module,
    get_recommended_gemm_tile,
    has_fast_fp64,
    resolve_cuda_ptx_fallback_arch,
)
from chrono_engine.dropin import (
    CU_MEMHOSTALLOC_DEVICEMAP,
    CU_STREAM_NON_BLOCKING,
    ChronoDropInShim,
)
from chrono_engine.ml_ops import (
    ref_aniso_depth_cond_u8_joint,
    ref_aniso_depth_rbsor_step,
    ref_anisotropic_depth_diffuse,
    ref_depth_normals,
    ref_geodesic_scan_h,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_wheel_binaries  # noqa: E402


def _make_profile(
    backend: str,
    arch_name: str,
    cc_major: int = 0,
    cc_minor: int = 0,
    device_name: str = "",
) -> GpuProfile:
    return GpuProfile(
        backend=backend,
        device_name=device_name or f"Test {backend.upper()} {arch_name}",
        arch_name=arch_name,
        blas_name="test",
        cc_major=cc_major,
        cc_minor=cc_minor,
        num_multiprocessors=32,
        wave_size=32,
        shared_mem_per_blk=49152,
        clock_khz=1500000,
        total_vram_bytes=8 * 1024**3,
        has_fp16_tc=False,
        has_bf16_tc=False,
        has_vendor_blas=False,
        unified_memory=False,
        phys_block_size=64,
        env_block_size=64,
        target_split_blocks=128,
        recommended_max_mb=8192,
        recommended_num_envs=4096,
    )


def _fake_ptx(target_sm: int, version: str = "8.5", entries: tuple[str, ...] = ("k_a", "k_b")) -> str:
    body = "\n".join(f".visible .entry {e}() {{ ret; }}" for e in entries)
    return f".version {version}\n.target sm_{target_sm}\n.address_size 64\n\n{body}\n"


def _fake_amdgpu_elf(ef_mach: int) -> bytes:
    """Construct a minimal 64-byte valid AMDGPU ELF64 header with given EF_AMDGPU_MACH."""
    hdr = bytearray(64)
    hdr[0:4] = b"\x7fELF"
    hdr[4] = 2  # ELFCLASS64
    hdr[5] = 1  # ELFDATA2LSB
    hdr[6] = 1  # EV_CURRENT
    struct.pack_into("<H", hdr, 16, 3)       # ET_DYN
    struct.pack_into("<H", hdr, 18, 0xE0)    # EM_AMDGPU
    struct.pack_into("<I", hdr, 20, 1)       # EV_CURRENT
    struct.pack_into("<I", hdr, 48, ef_mach) # e_flags
    return bytes(hdr) + b"\x00" * 512


# ---------------------------------------------------------------------------
# 1. Header-Parsing CUDA Module Selector (`_pick_cuda_module`)
# ---------------------------------------------------------------------------

def test_pick_cuda_module_selects_highest_compatible_ptx_for_pascal_to_blackwell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(autotune, "NATIVE_DIR", tmp_path)
    for sm in (60, 61, 75, 80):
        (tmp_path / f"chrono_blas_sm_{sm}.ptx").write_text(_fake_ptx(sm, "8.5"), encoding="utf-8")

    # Exact & forward-JIT selection across Pascal (60/61), Volta (70), Turing (75), Ampere (86), Blackwell (120)
    cases = [
        (6, 0, "sm_60", "chrono_blas_sm_60.ptx"),
        (6, 1, "sm_61", "chrono_blas_sm_61.ptx"),
        (7, 0, "sm_70", "chrono_blas_sm_61.ptx"),
        (7, 5, "sm_75", "chrono_blas_sm_75.ptx"),
        (8, 6, "sm_86", "chrono_blas_sm_80.ptx"),
        (12, 0, "sm_120", "chrono_blas_sm_80.ptx"),
    ]
    for maj, min_, arch, expected in cases:
        prof = _make_profile("cuda", arch, cc_major=maj, cc_minor=min_)
        picked = _pick_cuda_module("blas", profile=prof, arch_name=arch)
        assert picked.name == expected, f"For {arch}, expected {expected}, got {picked.name}"


def test_pick_cuda_module_trusts_ptx_header_never_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(autotune, "NATIVE_DIR", tmp_path)
    # Deliberately misnamed: filename says sm_61, actual PTX header says .target sm_80!
    (tmp_path / "chrono_blas_sm_61.ptx").write_text(_fake_ptx(80, "8.5"), encoding="utf-8")
    # Misnamed low-target file: filename says custom, header says .target sm_60!
    (tmp_path / "chrono_blas_custom.ptx").write_text(_fake_ptx(60, "8.0"), encoding="utf-8")

    prof_61 = _make_profile("cuda", "sm_61", cc_major=6, cc_minor=1, device_name="NVIDIA GeForce GTX 1080 Ti")
    picked = _pick_cuda_module("blas", profile=prof_61, arch_name="sm_61")
    assert picked.name == "chrono_blas_custom.ptx"

    # Remove the valid sm_60 PTX -> sm_61 MUST reject the lying sm_61.ptx (header sm_80) with exact error!
    (tmp_path / "chrono_blas_custom.ptx").unlink()
    (tmp_path / "chrono_blas_sm_75.ptx").write_text(_fake_ptx(75, "8.2"), encoding="utf-8")
    monkeypatch.setattr(autotune, "_query_cuda_driver_version", lambda: "12.6")

    with pytest.raises(RuntimeError) as exc_info:
        _pick_cuda_module("blas", profile=prof_61, arch_name="sm_61")
    msg = str(exc_info.value)
    assert (
        msg == "No ChronoLogic kernels for NVIDIA GeForce GTX 1080 Ti (sm_61). "
        "This build has sm_75, sm_80 (PTX 8.5). "
        "Driver: 12.6. "
        "Install chronologic-engine 0.2.1 or newer."
    ), f"Unexpected error text: {msg}"


def test_pick_cuda_module_cubin_exact_only_fatbin_guard_and_no_arch_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(autotune, "NATIVE_DIR", tmp_path)

    # Empty dir no-arch probe does not raise and returns non-existent Path
    empty_probe = _pick_cuda_module("all")
    assert not empty_probe.exists()

    # Exact .cubin matches ONLY its own arch
    (tmp_path / "chrono_engine_all_sm_61.cubin").write_bytes(b"\x7fELFcubin61")
    (tmp_path / "chrono_engine_all_sm_75.ptx").write_text(_fake_ptx(75, "8.5"), encoding="utf-8")
    # Unverified generic fatbin must NOT satisfy sm_60
    (tmp_path / "chrono_engine_all_cuda.fatbin").write_bytes(b"opaque_fatbin_sm80_only")

    assert _pick_cuda_module("all", arch_name="sm_61").name == "chrono_engine_all_sm_61.cubin"
    assert _pick_cuda_module("all", arch_name="sm_86").name == "chrono_engine_all_sm_75.ptx"
    with pytest.raises(RuntimeError, match=r"No ChronoLogic kernels for .* \(sm_60\)"):
        _pick_cuda_module("all", arch_name="sm_60")

    # No-arch probe returns existing CUDA module cleanly
    probe = _pick_cuda_module("all")
    assert probe.exists()


# ---------------------------------------------------------------------------
# 2. `resolve_cuda_ptx_fallback_arch` (Never defaults to 80 or exceeds device!)
# ---------------------------------------------------------------------------

def test_resolve_cuda_ptx_fallback_arch_never_exceeds_device() -> None:
    assert resolve_cuda_ptx_fallback_arch("sm_60", ["sm_60", "sm_75", "sm_80"]) == "sm_60"
    assert resolve_cuda_ptx_fallback_arch("sm_61", ["sm_60", "sm_75", "sm_80"]) == "compute_60"
    assert resolve_cuda_ptx_fallback_arch("sm_70", ["sm_61", "sm_75", "sm_80"]) == "compute_61"
    assert resolve_cuda_ptx_fallback_arch("sm_120", ["sm_61", "sm_75", "sm_80", "sm_90"]) == "compute_90"
    assert resolve_cuda_ptx_fallback_arch("sm_120", ["sm_80", "sm_90", "sm_120"]) == "sm_120"

    with pytest.raises(ValueError, match="sm_61"):
        resolve_cuda_ptx_fallback_arch("sm_61", ["sm_75", "sm_80", "sm_89"])
    with pytest.raises(ValueError, match="sm_52"):
        resolve_cuda_ptx_fallback_arch("sm_52", ["sm_60", "sm_61"])


# ---------------------------------------------------------------------------
# 3. ISA-Safe AMD ROCm Selector (`_pick_rocm_module`, gfx803 -> gfx1201)
# ---------------------------------------------------------------------------

def test_pick_rocm_module_exact_same_family_and_strict_cross_gen_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(autotune, "NATIVE_DIR", tmp_path)

    full_archs = ("gfx803", "gfx900", "gfx906", "gfx1010", "gfx1032", "gfx1100", "gfx1200", "gfx1201")
    for a in full_archs:
        (tmp_path / f"chrono_engine_all_{a}.hsaco").write_bytes(_fake_amdgpu_elf(0x38))

    # Exact match for every generation from Polaris RX 580 through RDNA4
    for a in full_archs:
        prof = _make_profile("rocm", a, device_name=f"AMD Radeon ({a})")
        assert _pick_rocm_module("all", profile=prof, arch_name=a).name == f"chrono_engine_all_{a}.hsaco"

    # Target feature suffix stripping (e.g. gfx1032:sramecc-:xnack-)
    assert _pick_rocm_module("all", arch_name="gfx1032:sramecc-:xnack-").name == "chrono_engine_all_gfx1032.hsaco"

    # Strict same-family generic fallback ONLY
    (tmp_path / "chrono_engine_all_gfx10-3-generic.hsaco").write_bytes(b"g103")
    (tmp_path / "chrono_engine_all_gfx11-generic.hsaco").write_bytes(b"g11")
    assert _pick_rocm_module("all", arch_name="gfx1031").name == "chrono_engine_all_gfx10-3-generic.hsaco"
    assert _pick_rocm_module("all", arch_name="gfx1102").name == "chrono_engine_all_gfx11-generic.hsaco"

    # Cross-generation refusal: remove gfx803, gfx900, gfx1010, gfx1200 -> MUST raise RuntimeError!
    for removed in ("gfx803", "gfx900", "gfx1010", "gfx1200"):
        (tmp_path / f"chrono_engine_all_{removed}.hsaco").unlink()
        prof = _make_profile("rocm", removed, device_name=f"AMD {removed}")
        with pytest.raises(RuntimeError) as exc_info:
            _pick_rocm_module("all", profile=prof, arch_name=removed)
        msg = str(exc_info.value)
        assert removed in msg
        assert "CHRONO_ROCM_ARCHS" in msg
        assert "gfx1032" in msg

    # No-arch probe still returns an existing HSACO without raising
    assert _pick_rocm_module("all").exists()


# ---------------------------------------------------------------------------
# 4. Precision & GEMM Tile Profiles for Pascal + AMD RX 580..RDNA4
# ---------------------------------------------------------------------------

def test_pascal_and_amd_fp64_and_gemm_tile_profiles() -> None:
    assert has_fast_fp64(_make_profile("cuda", "sm_60", 6, 0)) is True
    assert has_fast_fp64(_make_profile("cuda", "sm_61", 6, 1)) is False
    assert has_fast_fp64(_make_profile("rocm", "gfx803")) is False
    assert has_fast_fp64(_make_profile("rocm", "gfx900")) is False
    assert has_fast_fp64(_make_profile("rocm", "gfx906")) is True
    assert has_fast_fp64(_make_profile("rocm", "gfx942")) is True
    assert has_fast_fp64(_make_profile("rocm", "gfx1010")) is False
    assert has_fast_fp64(_make_profile("rocm", "gfx1032")) is False
    assert has_fast_fp64(_make_profile("rocm", "gfx1100")) is False
    assert has_fast_fp64(_make_profile("rocm", "gfx1201")) is False

    for fp32_arch in ("sm_60", "sm_61", "gfx803", "gfx900", "gfx1010", "gfx1012"):
        assert get_recommended_gemm_tile(fp32_arch, 256, 256, 256).isa_path == "fp32"
    assert get_recommended_gemm_tile("gfx906", 256, 256, 256).isa_path == "v_dot2c_f32_f16"
    assert get_recommended_gemm_tile("gfx1032", 256, 256, 256).isa_path == "v_dot2c_f32_f16"
    assert get_recommended_gemm_tile("gfx1201", 256, 256, 256).isa_path == "wmma_f16"


# ---------------------------------------------------------------------------
# 5. Wheel Binary Verifier (`scripts/verify_wheel_binaries.py`)
# ---------------------------------------------------------------------------

def _write_test_wheel(whl_path: Path, files: dict[str, bytes | str]) -> None:
    with zipfile.ZipFile(whl_path, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data.encode("utf-8") if isinstance(data, str) else data)


def test_verify_wheel_binaries_pass_and_failure_modes(tmp_path: Path) -> None:
    all_entries = ("chrono_ml_bias_act_f32", "chrono_ml_geodesic_scan_h_f32")
    blas_entries = ("chrono_blas_sgemm_64x64_f32", "chrono_blas_skinny_splitk_f32")

    good_files: dict[str, bytes | str] = {}
    for sm in (60, 61, 75, 80):
        good_files[f"chrono_engine/native/chrono_engine_all_sm_{sm}.ptx"] = _fake_ptx(sm, "8.5", all_entries)
        good_files[f"chrono_engine/native/chrono_blas_sm_{sm}.ptx"] = _fake_ptx(sm, "8.5", blas_entries)
    good_files["chrono_engine/native/chrono_blas_gfx803.hsaco"] = _fake_amdgpu_elf(0x2A)
    good_files["chrono_engine/native/chrono_blas_gfx1032.hsaco"] = _fake_amdgpu_elf(0x38)
    good_files["chrono_engine/native/chrono_blas_gfx1201.hsaco"] = _fake_amdgpu_elf(0x4E)

    good_whl = tmp_path / "good.whl"
    _write_test_wheel(good_whl, good_files)
    errs, summary = verify_wheel_binaries.verify_wheel(good_whl)
    assert errs == [], f"Expected valid wheel to pass, got: {errs}"
    assert summary["hsaco_count"] == 3
    assert verify_wheel_binaries.main([str(good_whl)]) == 0

    # Failure 1: Missing sm_61
    no_pascal = {k: v for k, v in good_files.items() if "_sm_61." not in k}
    whl_no_pascal = tmp_path / "no_pascal.whl"
    _write_test_wheel(whl_no_pascal, no_pascal)
    errs, _ = verify_wheel_binaries.verify_wheel(whl_no_pascal)
    assert any("sm_61" in e for e in errs)

    # Failure 2: Filename vs .target mismatch
    bad_tgt = dict(good_files)
    bad_tgt["chrono_engine/native/chrono_blas_sm_61.ptx"] = _fake_ptx(80, "8.5", blas_entries)
    whl_bad_tgt = tmp_path / "bad_tgt.whl"
    _write_test_wheel(whl_bad_tgt, bad_tgt)
    errs, _ = verify_wheel_binaries.verify_wheel(whl_bad_tgt)
    assert any("sm_61" in e and "sm_80" in e for e in errs)

    # Failure 3: PTX version > 8.7 (e.g. CUDA 13 PTX 9.0)
    bad_ver = dict(good_files)
    bad_ver["chrono_engine/native/chrono_blas_sm_80.ptx"] = _fake_ptx(80, "9.0", blas_entries)
    whl_bad_ver = tmp_path / "bad_ver.whl"
    _write_test_wheel(whl_bad_ver, bad_ver)
    errs, _ = verify_wheel_binaries.verify_wheel(whl_bad_ver)
    assert any("9.0" in e for e in errs)

    # Failure 4: Mismatched .entry symbol set
    bad_entry = dict(good_files)
    bad_entry["chrono_engine/native/chrono_engine_all_sm_61.ptx"] = _fake_ptx(61, "8.5", ("chrono_ml_bias_act_f32",))
    whl_bad_entry = tmp_path / "bad_entry.whl"
    _write_test_wheel(whl_bad_entry, bad_entry)
    errs, _ = verify_wheel_binaries.verify_wheel(whl_bad_entry)
    assert any(".entry mismatch" in e for e in errs)

    # Failure 5: Misnamed HSACO (gfx803 filename carrying gfx1032 machine flag)
    bad_hsaco = dict(good_files)
    bad_hsaco["chrono_engine/native/chrono_blas_gfx803.hsaco"] = _fake_amdgpu_elf(0x38)
    whl_bad_hsaco = tmp_path / "bad_hsaco.whl"
    _write_test_wheel(whl_bad_hsaco, bad_hsaco)
    errs, _ = verify_wheel_binaries.verify_wheel(whl_bad_hsaco)
    assert any("gfx803" in e and "0x38" in e for e in errs)


# ---------------------------------------------------------------------------
# 6. Drop-In Shim API Defaults & Pass 57/58/120-122 FP64 CPU References
# ---------------------------------------------------------------------------

def test_dropin_api_signatures_and_defaults() -> None:
    sig_stream = inspect.signature(ChronoDropInShim.cu_stream_create)
    assert sig_stream.parameters["flags"].default == CU_STREAM_NON_BLOCKING == 1

    sig_alloc = inspect.signature(ChronoDropInShim.cu_mem_host_alloc)
    assert sig_alloc.parameters["flags"].default == CU_MEMHOSTALLOC_DEVICEMAP == 0x02

    assert hasattr(ChronoDropInShim, "cu_mem_host_get_device_pointer")
    assert hasattr(ChronoDropInShim, "cu_ctx_set_current")

    sig_info = inspect.signature(ChronoDropInShim.backend_info)
    assert "device_id" in sig_info.parameters
    assert sig_info.parameters["device_id"].default is None


def test_new_rgbd_depth_fp64_references() -> None:
    rng = np.random.default_rng(2026122)
    H, W = 12, 16
    rgb = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    depth = np.full((H, W), 2.0, dtype=np.float32)
    depth[:, W // 2 :] = 3.5
    valid = np.ones((H, W), dtype=np.float32)
    valid[3:6, 5:9] = 0.0
    depth_holes = np.where(valid >= 0.5, depth, 0.0).astype(np.float32)

    # 1. Joint uint8-RGB + depth conductivity: exact symmetry, zero borders, edge drop across depth cliff
    cond = ref_aniso_depth_cond_u8_joint(rgb, depth_holes, valid, sigma=0.2, d_abs_m=0.05, d_rel=0.02, min_cond=1e-4)
    assert cond.shape == (4, H, W) and cond.dtype == np.float32
    assert float(np.max(np.abs(cond[0, 0, :]))) == 0.0
    assert float(np.max(np.abs(cond[1, -1, :]))) == 0.0
    assert float(np.max(np.abs(cond[2, :, -1]))) == 0.0
    assert float(np.max(np.abs(cond[3, :, 0]))) == 0.0
    assert np.array_equal(cond[0, 1:, :], cond[1, :-1, :])
    assert np.array_equal(cond[2, :, :-1], cond[3, :, 1:])
    # Depth cliff at x=W//2 - 1 -> W//2 (1.5 m jump / 0.05 m -> huge penalty -> clamped to min_cond!)
    assert float(cond[2, 0, W // 2 - 1]) == pytest.approx(1e-4, rel=1e-5)

    # 2. Bidirectional geodesic horizontal scan
    d_scan = np.zeros((3, 8), dtype=np.float32)
    d_scan[0, 1] = 1.5
    d_scan[0, 6] = 3.0
    # Row 1: completely invalid -> fallback 0.0 and cost 1e30
    d_scan[2, 4] = 2.25
    rgb_scan = np.zeros((3, 8, 3), dtype=np.uint8)
    rgb_scan[0, 4:, :] = 255  # sharp color edge between x=3 and x=4
    out_d, out_c = ref_geodesic_scan_h(d_scan, rgb_scan, rgb_weight=4.0, spatial_step=0.01, return_cost=True)
    assert out_d.shape == (3, 8) and out_c.shape == (3, 8)
    assert float(out_d[0, 1]) == 1.5 and float(out_c[0, 1]) == 0.0
    assert float(out_d[0, 6]) == 3.0 and float(out_c[0, 6]) == 0.0
    # x=3 is on left side of color edge -> strongly prefers 1.5 over 3.0!
    assert float(out_d[0, 3]) == 1.5
    # x=4 is on right side of color edge -> prefers 3.0 over crossing color cliff to 1.5!
    assert float(out_d[0, 4]) == 3.0
    # All-invalid row 1 fallback
    assert np.all(out_d[1] == 0.0)
    assert np.all(out_c[1] == np.float32(1e30))
    # Single valid pixel row 2 fills entire row
    assert np.all(out_d[2] == 2.25)

    # 3. lock_valid + return_normals in ref_anisotropic_depth_diffuse
    d_out, nrm = ref_anisotropic_depth_diffuse(
        depth_holes,
        z_meas=depth_holes,
        valid_mask=valid,
        iters=6,
        sigma=0.2,
        rgb_u8=rgb,
        d_abs_m=0.05,
        d_rel=0.02,
        lock_valid=True,
        return_normals=True,
        fx=525.0,
    )
    assert d_out.shape == (H, W) and nrm.shape == (3, H, W)
    # Valid measured pixels must have 0.0000 mm drift under lock_valid=True!
    v_mask = valid >= 0.5
    assert np.array_equal(d_out[v_mask], depth_holes[v_mask])
    assert np.allclose(nrm, ref_depth_normals(d_out, fx=525.0), atol=1e-6)

    # Step-level lock_valid check
    step0 = ref_aniso_depth_rbsor_step(depth_holes, cond, depth_holes, valid, parity=0, lambda_data=-1.0)
    assert np.array_equal(step0[v_mask], depth_holes[v_mask])


# ---------------------------------------------------------------------------
# 7. Hygiene: Zero Eager `torch`, Pure LF, Zero Confidential Leaks
# ---------------------------------------------------------------------------

def test_zero_eager_torch_and_pure_lf_hygiene() -> None:
    code = (
        "import sys\n"
        "import chrono_engine.autotune\n"
        "import chrono_engine.dropin\n"
        "import chrono_engine.blas\n"
        "import chrono_engine.ml_ops\n"
        "import chrono_engine.vm\n"
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stdout}\n{proc.stderr}"

    owned_files = [
        REPO_ROOT / "chrono_engine/native/gpu_runtime.hpp",
        REPO_ROOT / "chrono_engine/native/chrono_blas_host.hpp",
        REPO_ROOT / "chrono_engine/native/chrono_ml_host.hpp",
        REPO_ROOT / "chrono_engine/native/chrono_vm_host.hpp",
        REPO_ROOT / "chrono_engine/native/chrono_dropin_shim.cpp",
        REPO_ROOT / "chrono_engine/native/build_cuda.sh",
        REPO_ROOT / "chrono_engine/native/build_rocm.sh",
        REPO_ROOT / "chrono_engine/native/build_rocm.ps1",
        REPO_ROOT / "chrono_engine/autotune.py",
        REPO_ROOT / "chrono_engine/dropin.py",
        REPO_ROOT / "chrono_engine/blas.py",
        REPO_ROOT / "chrono_engine/ml_ops.py",
        REPO_ROOT / "chrono_engine/vm.py",
        REPO_ROOT / "scripts/verify_wheel_binaries.py",
        REPO_ROOT / "tests/test_pascal_and_amd_compat.py",
        REPO_ROOT / ".github/workflows/ci.yml",
    ]
    for p in owned_files:
        raw = p.read_bytes()
        if p.suffix != ".ps1":  # .gitattributes enforces eol=crlf for Windows PowerShell .ps1
            assert b"\r\n" not in raw, f"CRLF line ending detected in {p}"
        if p.resolve() != Path(__file__).resolve():
            non_cmt = "\n".join(
                ln for ln in raw.decode("utf-8", errors="replace").splitlines()
                if not ln.lstrip().startswith(("//", "#"))
            )
            assert "amdhip64_7" + ".dll" not in non_cmt, f"Forbidden ROCm 7 DLL load in {p}"
