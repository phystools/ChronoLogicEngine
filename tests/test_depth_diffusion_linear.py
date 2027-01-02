"""Parity, Convergence, Quantization-Envelope & Geometry Tests for O(HW) RGB-D Depth Diffusion & Normals.

Verifies all 3 zero-spill O(HW) ChronoEngine RGB-D kernels:
  1. `chrono_ml_aniso_depth_cond_f32`  — 4-neighbor Perona-Malik conductivities (`N, S, E, W`) in VRAM
  2. `chrono_ml_aniso_depth_rbsor_f32` — Checkerboard Red-Black SOR diffusion + quadratic envelope lock
  3. `chrono_ml_depth_normals_f32`     — Outward unit pinhole surface normals `(+gx*fx/z, -gy*fy/z, -1)`
"""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

from chrono_engine.ml_ops import (
    ChronoMLOps,
    ref_aniso_depth_cond,
    ref_aniso_depth_cond_u8_joint,
    ref_aniso_depth_rbsor_step,
    ref_anisotropic_depth_diffuse,
    ref_depth_normals,
    ref_geodesic_scan_h,
)


def _try_open_ml_ops(arena_mb: float = 48.0) -> ChronoMLOps:
    try:
        return ChronoMLOps(backend="auto", arena_mb=arena_mb)
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"ChronoEngine GPU backend unavailable: {exc}")


# ---------------------------------------------------------------------------
# 1. Perona-Malik Edge Conductivity Kernel (`chrono_ml_aniso_depth_cond_f32`)
# ---------------------------------------------------------------------------

def test_aniso_depth_cond_fp64_parity_and_invariants() -> None:
    """Verify < 1e-5 parity vs FP64 CPU reference, border clamping == 0, floor, and exact N/S + E/W symmetry."""
    ops = _try_open_ml_ops(arena_mb=48.0)
    rng = np.random.default_rng(202643)
    try:
        configs = [
            # (shape, with_weights, sigma, min_cond)
            ((1, 1, 1), False, 0.1, 0.0),
            ((1, 17, 23), False, 0.12, 0.0),
            ((3, 48, 64), False, 0.10, 1e-4),
            ((3, 65, 97), True, 0.15, 5e-4),
            ((8, 120, 160), False, 0.25, 1e-5),
            ((2, 8, 64, 80), True, 0.20, 1e-3),  # batched [B, C, H, W]
        ]
        for shape, with_w, sigma, min_cond in configs:
            guide = rng.standard_normal(shape).astype(np.float32) * 0.5
            C = shape[1] if len(shape) == 4 else shape[0]
            cw = rng.uniform(0.2, 2.5, size=(C,)).astype(np.float32) if with_w else None

            got = ops.aniso_depth_cond(guide, cw, sigma=sigma, min_cond=min_cond)
            ref = ref_aniso_depth_cond(guide, cw, sigma=sigma, min_cond=min_cond)

            assert got.shape == ref.shape
            assert got.dtype == np.float32
            assert np.all(np.isfinite(got))
            max_diff = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64))))
            assert max_diff < 1e-5, f"cond diff={max_diff:.3e} on shape={shape}"

            # Check strict 0.0f out-of-bounds Neumann border clamping & exact interior symmetry
            c4 = got[None, ...] if got.ndim == 3 else got
            assert float(np.max(np.abs(c4[:, 0, 0, :]))) == 0.0
            assert float(np.max(np.abs(c4[:, 1, -1, :]))) == 0.0
            assert float(np.max(np.abs(c4[:, 2, :, -1]))) == 0.0
            assert float(np.max(np.abs(c4[:, 3, :, 0]))) == 0.0
            H, W = c4.shape[2], c4.shape[3]
            if H > 1:
                assert np.array_equal(c4[:, 0, 1:, :], c4[:, 1, :-1, :])
                assert float(np.min(c4[:, 0, 1:, :])) >= min_cond - 1e-7
            if W > 1:
                assert np.array_equal(c4[:, 2, :, :-1], c4[:, 3, :, 1:])
                assert float(np.min(c4[:, 2, :, :-1])) >= min_cond - 1e-7
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 2. Single-Pass RB-SOR Parity (In-Place Packed vs Out-of-Place, Even & Odd W)
# ---------------------------------------------------------------------------

def test_aniso_depth_rbsor_step_parity_even_odd_and_inplace() -> None:
    """Verify exact FP64 parity for parity 0/1, even/odd widths, in-place vs out-of-place, and NaN guards."""
    ops = _try_open_ml_ops(arena_mb=48.0)
    rng = np.random.default_rng(202644)
    try:
        for shape in ((1, 1), (1, 9), (9, 1), (17, 23), (32, 48), (2, 33, 47), (2, 40, 64)):
            depth = rng.uniform(0.5, 4.5, size=shape).astype(np.float32)
            g_shape = (shape[0], 3, shape[1], shape[2]) if len(shape) == 3 else (3, shape[0], shape[1])
            guide = rng.standard_normal(g_shape).astype(np.float32) * 0.3
            cond = ref_aniso_depth_cond(guide, sigma=0.15, min_cond=1e-4)

            z_meas = rng.uniform(0.6, 4.2, size=shape).astype(np.float32)
            valid_mask = (rng.random(size=shape) > 0.25).astype(np.float32)
            # Inject adversarial NaN / Inf / negative values in masked-out slots of z_meas
            if z_meas.size >= 4:
                flat_z = z_meas.ravel()
                flat_v = valid_mask.ravel()
                flat_v[0] = 0.0
                flat_z[0] = np.nan
                flat_v[1] = 0.0
                flat_z[1] = np.inf
                flat_v[2] = 1.0
                flat_z[2] = -1.0

            for parity in (0, 1):
                for in_place in (False, True):
                    got = ops.aniso_depth_rbsor_step(
                        depth, cond, z_meas, valid_mask,
                        parity=parity, omega=1.65, lambda_data=0.35,
                        env_abs=0.015, env_quad=0.004, in_place=in_place,
                    )
                    ref = ref_aniso_depth_rbsor_step(
                        depth, cond, z_meas, valid_mask,
                        parity=parity, omega=1.65, lambda_data=0.35,
                        env_abs=0.015, env_quad=0.004,
                    )
                    assert got.shape == ref.shape
                    assert np.all(np.isfinite(got))
                    max_diff = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64))))
                    assert max_diff < 1e-5, (
                        f"rbsor step diff={max_diff:.3e} on shape={shape}, parity={parity}, in_place={in_place}"
                    )
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 3. Fused 16-Iter Diffusion FP64 Parity, Convergence & Cross-Edge Isolation
# ---------------------------------------------------------------------------

def test_anisotropic_depth_diffuse_fp64_parity() -> None:
    """Verify fused 1-call `anisotropic_depth_diffuse` (`1 cond + 32 RB-SOR`) matches FP64 reference < 1e-5."""
    ops = _try_open_ml_ops(arena_mb=64.0)
    rng = np.random.default_rng(202645)
    try:
        cases = [
            # (depth_shape, C, iters, use_zmeas, use_mask, env_abs, env_quad)
            ((48, 64), 3, 16, True, True, 0.0, 0.0),
            ((48, 64), 8, 16, True, True, 0.014, 0.0038),
            ((35, 51), 3, 12, True, False, 0.02, 0.002),
            ((32, 48), 4, 8, False, False, 0.0, 0.0),
            ((2, 40, 56), 8, 16, True, True, 0.01, 0.003),
        ]
        for d_shape, C, iters, use_zm, use_vm, env_abs, env_quad in cases:
            H, W = d_shape[-2], d_shape[-1]
            yy, xx = np.indices((H, W), dtype=np.float32)
            # Structured multi-channel guide (piecewise-smooth surfaces + sharp edges + mild noise)
            g_shape = (d_shape[0], C, H, W) if len(d_shape) == 3 else (C, H, W)
            guide = rng.standard_normal(g_shape).astype(np.float32) * 0.03
            base_x = (xx / float(W)) * 0.4 + 0.5 * (xx >= W // 2).astype(np.float32)
            base_y = (yy / float(H)) * 0.4 + 0.3 * np.sin(yy * 0.15)
            for c_i in range(C):
                pat = base_x if (c_i % 2 == 0) else base_y
                if len(d_shape) == 3:
                    guide[:, c_i, :, :] += pat[None, :, :]
                else:
                    guide[c_i, :, :] += pat

            depth = (1.2 + 1.8 * (xx >= W // 2).astype(np.float32) + 0.3 * np.sin(xx * 0.1) * np.cos(yy * 0.1))
            if len(d_shape) == 3:
                depth = np.broadcast_to(depth[None, :, :], d_shape).copy()
            depth = (depth + rng.normal(0.0, 0.15, size=d_shape)).astype(np.float32)
            z_meas = (depth + rng.normal(0.0, 0.08, size=d_shape)).astype(np.float32) if use_zm else None
            valid_mask = (rng.random(size=d_shape) > 0.3).astype(np.float32) if (use_zm and use_vm) else None
            if z_meas is not None and valid_mask is None:
                # Zero out 20% to exercise `z_meas > 0` implicit validity path
                z_meas = np.where(rng.random(size=d_shape) > 0.2, np.maximum(z_meas, 0.2), 0.0).astype(np.float32)

            got = ops.anisotropic_depth_diffuse(
                depth, guide, z_meas=z_meas, valid_mask=valid_mask,
                iters=iters, omega=1.65, sigma=0.15, lambda_data=0.25,
                env_abs=env_abs, env_quad=env_quad,
            )
            ref = ref_anisotropic_depth_diffuse(
                depth, guide, z_meas=z_meas, valid_mask=valid_mask,
                iters=iters, omega=1.65, sigma=0.15, lambda_data=0.25,
                env_abs=env_abs, env_quad=env_quad,
            )
            assert got.shape == ref.shape
            assert np.all(np.isfinite(got))
            max_diff = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64))))
            assert max_diff < 1e-5, f"diffuse diff={max_diff:.3e} on d_shape={d_shape}, C={C}"

        # Adversarial pure white-noise guide stress test: strict relative parity < 1e-5 even on isolated dimers
        d_adv = rng.uniform(0.8, 3.8, size=(48, 64)).astype(np.float32)
        g_adv = rng.standard_normal((3, 48, 64)).astype(np.float32) * 0.25
        zm_adv = (d_adv + rng.normal(0.0, 0.08, size=(48, 64))).astype(np.float32)
        vm_adv = (rng.random(size=(48, 64)) > 0.3).astype(np.float32)
        got_adv = ops.anisotropic_depth_diffuse(
            d_adv, g_adv, z_meas=zm_adv, valid_mask=vm_adv,
            iters=16, omega=1.65, sigma=0.15, lambda_data=0.25,
        )
        ref_adv = ref_anisotropic_depth_diffuse(
            d_adv, g_adv, z_meas=zm_adv, valid_mask=vm_adv,
            iters=16, omega=1.65, sigma=0.15, lambda_data=0.25,
        )
        abs_adv = np.abs(got_adv.astype(np.float64) - ref_adv.astype(np.float64))
        rel_adv = abs_adv / np.maximum(np.abs(ref_adv.astype(np.float64)), 1.0)
        assert float(np.max(rel_adv)) < 1e-5, f"white-noise rel diff={float(np.max(rel_adv)):.3e}"
        assert float(np.percentile(abs_adv, 99)) < 1e-5
    finally:
        ops.close()


def test_rbsor_16iter_convergence_and_edge_preservation() -> None:
    """Verify 16-iter RB-SOR (omega=1.65) fills an interior void smoothly without bleeding across a sharp edge."""
    ops = _try_open_ml_ops(arena_mb=48.0)
    try:
        H, W = 64, 96
        # Left half: foreground plane at z=1.2 m (guide=0.0); Right half: background wall at z=3.6 m (guide=1.0)
        guide = np.zeros((3, H, W), dtype=np.float32)
        guide[:, :, W // 2 :] = 1.0

        z_true = np.full((H, W), 1.2, dtype=np.float32)
        z_true[:, W // 2 :] = 3.6

        # Carve a 10x10 void hole in the foreground right up against the sharp edge (x = W//2 - 10 .. W//2 - 1)
        valid = np.ones((H, W), dtype=np.float32)
        y0, y1 = 27, 37
        x0, x1 = W // 2 - 10, W // 2
        valid[y0:y1, x0:x1] = 0.0

        z_meas = np.where(valid > 0.5, z_true, 0.0).astype(np.float32)
        # Initialize depth with corrupted zero hole
        d_init = z_meas.copy()

        d_sor = ops.anisotropic_depth_diffuse(
            d_init, guide, z_meas=z_meas, valid_mask=valid,
            iters=16, omega=1.65, sigma=0.08, lambda_data=4.0,
        )
        d_gs = ops.anisotropic_depth_diffuse(
            d_init, guide, z_meas=z_meas, valid_mask=valid,
            iters=16, omega=1.0, sigma=0.08, lambda_data=4.0,
        )

        hole = valid < 0.5
        err_init = float(np.mean(np.abs(d_init[hole] - z_true[hole])))
        err_gs = float(np.mean(np.abs(d_gs[hole] - z_true[hole])))
        err_sor = float(np.mean(np.abs(d_sor[hole] - z_true[hole])))

        # 16-iter RB-SOR with omega=1.65 must dramatically converge AND outperform omega=1.0 Gauss-Seidel!
        assert err_sor < 0.02 * err_init, f"RB-SOR failed to fill void: err_sor={err_sor:.4f}, err_init={err_init:.4f}"
        assert err_sor < 0.25 * err_gs, f"omega=1.65 ({err_sor:.5f}) did not beat omega=1.0 ({err_gs:.5f})"

        # Zero cross-edge bleed from background (3.6 m) into foreground void (1.2 m)
        edge_col_max = float(np.max(d_sor[y0:y1, W // 2 - 1]))
        assert edge_col_max < 1.25, f"Cross-edge bleed detected at foreground edge: max={edge_col_max:.4f} m"
        # Background side remains locked at ~3.6 m
        bg_min = float(np.min(d_sor[:, W // 2 :]))
        assert bg_min > 3.55, f"Foreground bled into background: min={bg_min:.4f} m"
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 4. Strict Quantization-Envelope Lock Invariant
# ---------------------------------------------------------------------------

def test_quantization_envelope_strict_lock_invariant() -> None:
    """Verify 100% of valid pixels obey |d - z_meas| <= env_abs + env_quad * z_meas^2 while voids diffuse freely."""
    ops = _try_open_ml_ops(arena_mb=48.0)
    rng = np.random.default_rng(202646)
    try:
        H, W = 64, 80
        yy, xx = np.indices((H, W), dtype=np.float32)
        z_meas = (1.0 + 2.5 * (xx / float(W)) + 0.8 * np.sin(yy * 0.08)).astype(np.float32)
        guide = np.ones((3, H, W), dtype=np.float32) * 0.5  # uniform guide -> maximal diffusion pull!

        valid = np.ones((H, W), dtype=np.float32)
        valid[24:40, 32:48] = 0.0  # 16x16 central void
        # Adversarial strongly warped initial depth (+0.75 m offset + high-freq noise)
        d_init = (z_meas + 0.75 + rng.normal(0.0, 0.3, size=(H, W))).astype(np.float32)
        d_init[valid < 0.5] = 0.2

        env_abs = 0.014
        env_quad = 0.00385
        d_out = ops.anisotropic_depth_diffuse(
            d_init, guide, z_meas=z_meas, valid_mask=valid,
            iters=16, omega=1.65, sigma=0.2, lambda_data=0.05,
            env_abs=env_abs, env_quad=env_quad,
        )

        # Strict quantization-envelope lock on 100% of valid pixels
        v_idx = valid >= 0.5
        allowed = env_abs + env_quad * (z_meas[v_idx] ** 2)
        actual_dev = np.abs(d_out[v_idx] - z_meas[v_idx])
        max_violation = float(np.max(actual_dev - allowed))
        assert max_violation <= 1e-6, f"Quantization envelope violated by {max_violation:.3e} m!"

        # Voids must NOT be clamped to z_meas and must smoothly diffuse well above initial 0.2 m
        void_mean = float(np.mean(d_out[~v_idx]))
        assert void_mean > 1.8, f"Void region failed to diffuse smoothly: mean={void_mean:.3f} m"
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 5. Outward Pinhole Surface Normals (`chrono_ml_depth_normals_f32`)
# ---------------------------------------------------------------------------

def test_depth_normals_sign_unit_norm_and_fp64_parity() -> None:
    """Verify exact outward pinhole sign `(+gx*fx/z, -gy*fy/z, -1)`, unit norm, fallbacks, and FP64 parity."""
    ops = _try_open_ml_ops(arena_mb=48.0)
    rng = np.random.default_rng(202647)
    try:
        H, W = 64, 80
        fx, fy = 525.0, 520.0
        yy, xx = np.indices((H, W), dtype=np.float32)

        # (a) Flat fronto-parallel plane -> exact (0, 0, -1)
        d_flat = np.full((H, W), 2.5, dtype=np.float32)
        n_flat = ops.depth_normals(d_flat, fx=fx, fy=fy, z_min=0.05)
        assert n_flat.shape == (3, H, W)
        assert float(np.max(np.abs(n_flat[0]))) < 1e-6
        assert float(np.max(np.abs(n_flat[1]))) < 1e-6
        assert float(np.max(np.abs(n_flat[2] + 1.0))) < 1e-6

        # (b) X-sloped plane: z increases with +x (gx > 0) -> nx > 0, ny == 0, nz < 0
        gx_slope = 0.008
        d_xslope = (2.0 + gx_slope * xx).astype(np.float32)
        n_x = ops.depth_normals(d_xslope, fx=fx, fy=fy, z_min=0.05)
        ref_x = ref_depth_normals(d_xslope, fx=fx, fy=fy, z_min=0.05)
        assert float(np.max(np.abs(n_x - ref_x))) < 1e-5
        assert float(np.min(n_x[0])) > 0.0, "Positive gx must yield positive nx!"
        assert float(np.max(np.abs(n_x[1]))) < 1e-6
        assert float(np.max(n_x[2])) < 0.0

        # (c) Floor-like Y-sloped plane: z decreases downward (gy < 0) -> ny > 0 (+Y up!), nz < 0
        gy_slope = -0.010
        d_floor = (3.0 + gy_slope * yy).astype(np.float32)
        n_y = ops.depth_normals(d_floor, fx=fx, fy=fy, z_min=0.05)
        ref_y = ref_depth_normals(d_floor, fx=fx, fy=fy, z_min=0.05)
        assert float(np.max(np.abs(n_y - ref_y))) < 1e-5
        assert float(np.max(np.abs(n_y[0]))) < 1e-6
        assert float(np.min(n_y[1])) > 0.0, "Negative gy (floor closer at bottom) must yield positive ny (+Y up)!"
        assert float(np.max(n_y[2])) < 0.0

        # (d) Curved surface with voids, NaN, Inf, <= z_min, and batched [B, H, W]
        d_curv = (2.2 + 0.4 * np.sin(xx * 0.12) * np.cos(yy * 0.15) + rng.normal(0.0, 0.01, (H, W))).astype(np.float32)
        d_curv[10:15, 20:28] = 0.0
        d_curv[30, 40] = -0.5
        d_curv[31, 41] = np.nan
        d_curv[32, 42] = np.inf
        d_curv[0, 0] = 0.01  # <= z_min=0.05
        d_batch = np.stack([d_curv, d_xslope], axis=0)

        got = ops.depth_normals(d_batch, fx=fx, fy=fy, z_min=0.05)
        ref = ref_depth_normals(d_batch, fx=fx, fy=fy, z_min=0.05)
        assert got.shape == (2, 3, H, W)
        assert np.all(np.isfinite(got))
        max_diff = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64))))
        assert max_diff < 1e-5, f"depth_normals FP64 diff={max_diff:.3e}"

        # Exact unit norm everywhere (valid + boundary + fallback!)
        norms = np.sqrt(np.sum(got.astype(np.float64) ** 2, axis=1))
        assert float(np.max(np.abs(norms - 1.0))) < 1e-5

        # Exact (0, 0, -1) fallback on all invalid / <= z_min pixels
        invalid = (~np.isfinite(d_batch)) | (d_batch <= 0.05)
        assert float(np.max(np.abs(got[:, 0][invalid]))) == 0.0
        assert float(np.max(np.abs(got[:, 1][invalid]))) == 0.0
        assert float(np.max(np.abs(got[:, 2][invalid] + 1.0))) == 0.0

        # Degenerate tiny shapes (1x1, 1x7, 7x1)
        for tiny_shape in ((1, 1), (1, 7), (7, 1)):
            dt = rng.uniform(0.5, 3.0, size=tiny_shape).astype(np.float32)
            gn = ops.depth_normals(dt, fx=fx, fy=fy, z_min=0.05)
            rn = ref_depth_normals(dt, fx=fx, fy=fy, z_min=0.05)
            assert float(np.max(np.abs(gn - rn))) < 1e-6
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 6. Zero Eager PyTorch Import Hygiene
# ---------------------------------------------------------------------------

def test_zero_eager_torch_import() -> None:
    """Confirm importing `chrono_engine.ml_ops` and running CPU refs never imports `torch`."""
    code = (
        "import sys, numpy as np\n"
        "from chrono_engine.ml_ops import (\n"
        "    ref_aniso_depth_cond, ref_aniso_depth_cond_u8_joint,\n"
        "    ref_aniso_depth_rbsor_step, ref_anisotropic_depth_diffuse,\n"
        "    ref_depth_normals, ref_geodesic_scan_h,\n"
        ")\n"
        "d = np.ones((8, 8), dtype=np.float32)\n"
        "g = np.zeros((3, 8, 8), dtype=np.float32)\n"
        "rgb = np.zeros((8, 8, 3), dtype=np.uint8)\n"
        "_ = ref_anisotropic_depth_diffuse(d, g, iters=2)\n"
        "_ = ref_aniso_depth_cond_u8_joint(rgb, d, d_abs_m=0.05, d_rel=0.02)\n"
        "_ = ref_geodesic_scan_h(d, rgb, return_cost=True)\n"
        "_ = ref_depth_normals(d, fx=500.0)\n"
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 7. Pass 57/58/120-122 Vision Kernels: u8 Joint Cond, Geodesic Scan, 2D Lock & Arena Chain
# ---------------------------------------------------------------------------

def test_aniso_depth_cond_u8_joint_fp64_parity_and_invariants() -> None:
    """Live GPU FP64-parity, Neumann border, N/S+E/W symmetry & depth-cliff stopping for `aniso_depth_cond_u8_joint`."""
    ops = _try_open_ml_ops(arena_mb=48.0)
    rng = np.random.default_rng(2026120)
    try:
        configs = [
            # (rgb_shape, use_depth, use_valid, sigma, d_abs_m, d_rel, min_cond)
            ((1, 1, 3), False, False, 0.12, 0.0, 0.0, 0.0),
            ((17, 23, 3), False, False, 0.15, 0.0, 0.0, 1e-4),
            ((48, 64, 3), True, False, 0.12, 0.05, 0.02, 1e-4),
            ((65, 97, 3), True, True, 0.18, 0.04, 0.03, 5e-4),
            ((2, 40, 56, 3), True, True, 0.20, 0.06, 0.025, 1e-3),
        ]
        for shape, use_d, use_vm, sigma, d_abs_m, d_rel, min_cond in configs:
            rgb = rng.integers(0, 256, size=shape, dtype=np.uint8)
            d_shape = shape[:-1]
            depth_in = None
            valid_m = None
            if use_d:
                depth_in = rng.uniform(0.4, 4.5, size=d_shape).astype(np.float32)
                if use_vm:
                    valid_m = (rng.random(size=d_shape) > 0.25).astype(np.float32)
                    if depth_in.size >= 4:
                        flat_d = depth_in.ravel()
                        flat_v = valid_m.ravel()
                        flat_v[0] = 0.0
                        flat_d[0] = np.nan
                        flat_v[1] = 0.0
                        flat_d[1] = np.inf
                        flat_v[2] = 1.0
                        flat_d[2] = -0.5
                else:
                    # Exercise implicit validity (depth > 0 && isfinite)
                    depth_in = np.where(rng.random(size=d_shape) > 0.2, depth_in, 0.0).astype(np.float32)

            got = ops.aniso_depth_cond_u8_joint(
                rgb, depth_in, valid_m,
                sigma=sigma, d_abs_m=d_abs_m, d_rel=d_rel, min_cond=min_cond,
            )
            ref = ref_aniso_depth_cond_u8_joint(
                rgb, depth_in, valid_m,
                sigma=sigma, d_abs_m=d_abs_m, d_rel=d_rel, min_cond=min_cond,
            )
            assert got.shape == ref.shape
            assert got.dtype == np.float32
            assert np.all(np.isfinite(got))
            max_diff = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64))))
            assert max_diff < 1e-5, f"cond_u8_joint diff={max_diff:.3e} on shape={shape}"

            # Strict Neumann border 0.0f and exact N/S + E/W symmetry
            c4 = got[None, ...] if got.ndim == 3 else got
            assert float(np.max(np.abs(c4[:, 0, 0, :]))) == 0.0
            assert float(np.max(np.abs(c4[:, 1, -1, :]))) == 0.0
            assert float(np.max(np.abs(c4[:, 2, :, -1]))) == 0.0
            assert float(np.max(np.abs(c4[:, 3, :, 0]))) == 0.0
            H, W = c4.shape[2], c4.shape[3]
            if H > 1:
                assert np.array_equal(c4[:, 0, 1:, :], c4[:, 1, :-1, :])
                assert float(np.min(c4[:, 0, 1:, :])) >= min_cond - 1e-7
            if W > 1:
                assert np.array_equal(c4[:, 2, :, :-1], c4[:, 3, :, 1:])
                assert float(np.min(c4[:, 2, :, :-1])) >= min_cond - 1e-7

        # Uniform RGB + sharp 1.5 m depth cliff must still drop conductivity to min_cond across cliff
        rgb_uni = np.full((32, 48, 3), 128, dtype=np.uint8)
        d_cliff = np.full((32, 48), 1.5, dtype=np.float32)
        d_cliff[:, 24:] = 3.0
        cond_cliff = ops.aniso_depth_cond_u8_joint(
            rgb_uni, d_cliff, sigma=0.1, d_abs_m=0.05, d_rel=0.02, min_cond=1e-4,
        )
        assert float(np.max(cond_cliff[2, :, 23])) == pytest.approx(1e-4, rel=1e-4)
        assert float(np.min(cond_cliff[2, :, 10])) > 0.999
    finally:
        ops.close()


def test_geodesic_scan_h_fp64_parity_and_wide_rows() -> None:
    """Live GPU FP64-parity for `geodesic_scan_h` across small, odd, batched, and >1024 wide rows."""
    ops = _try_open_ml_ops(arena_mb=64.0)
    rng = np.random.default_rng(2026121)
    try:
        # Structured edge-aware fill + all-valid + all-invalid + single-valid rows
        H_s, W_s = 6, 40
        d_s = np.zeros((H_s, W_s), dtype=np.float32)
        d_s[0, 5] = 1.25
        d_s[0, 34] = 3.75
        # Row 1: completely invalid -> out_depth=0.0, out_cost=1e30
        # Row 2: single valid pixel -> fills whole row
        d_s[2, 19] = 2.40
        # Row 3: all valid -> exact bit-identical copy, cost == 0.0
        d_s[3, :] = np.linspace(0.8, 3.2, W_s, dtype=np.float32)
        # Row 4: sparse valid with NaN/Inf in invalid entries
        d_s[4, 2] = 1.1
        d_s[4, 15] = np.nan
        d_s[4, 20] = np.inf
        d_s[4, 37] = 2.9
        # Row 5: negative depth treated as invalid
        d_s[5, 8] = -1.0
        d_s[5, 25] = 1.8

        rgb_s = np.zeros((H_s, W_s, 3), dtype=np.uint8)
        rgb_s[0, 20:, :] = 255  # sharp color wall between x=19 and x=20
        rgb_s[4, :, :] = rng.integers(0, 256, size=(W_s, 3), dtype=np.uint8)

        got_d, got_c = ops.geodesic_scan_h(d_s, rgb_s, rgb_weight=4.0, spatial_step=0.01, return_cost=True)
        ref_d, ref_c = ref_geodesic_scan_h(d_s, rgb_s, rgb_weight=4.0, spatial_step=0.01, return_cost=True)

        assert got_d.shape == (H_s, W_s) and got_c.shape == (H_s, W_s)
        assert np.all(np.isfinite(got_d)) and np.all(np.isfinite(got_c))
        assert float(np.max(np.abs(got_d.astype(np.float64) - ref_d.astype(np.float64)))) < 1e-5
        assert np.array_equal(got_d[3], d_s[3])
        assert float(np.max(np.abs(got_c[3]))) == 0.0
        assert float(got_d[0, 19]) == pytest.approx(1.25, abs=1e-6)
        assert float(got_d[0, 20]) == pytest.approx(3.75, abs=1e-6)
        assert np.all(got_d[1] == 0.0) and np.all(got_c[1] == np.float32(1e30))
        assert np.allclose(got_d[2], 2.40, atol=1e-6)

        # General shapes including non-power-of-two, batched, and W=1280 (>1024 macro chunk!)
        for shape, with_rgb, with_vm in (
            ((1, 1), False, False),
            ((17, 31), True, False),
            ((16, 33), True, True),
            ((2, 24, 97), True, True),
            ((8, 1280), True, True),
        ):
            d_in = rng.uniform(0.5, 4.5, size=shape).astype(np.float32)
            mask = (rng.random(size=shape) > 0.65).astype(np.float32)
            if not with_vm:
                d_in = np.where(mask >= 0.5, d_in, 0.0).astype(np.float32)
            rgb_in = rng.integers(0, 256, size=shape + (3,), dtype=np.uint8) if with_rgb else None
            vm_in = mask if with_vm else None

            gd, gc = ops.geodesic_scan_h(
                d_in, rgb_in, vm_in, rgb_weight=3.5, spatial_step=0.01, return_cost=True,
            )
            rd, rc = ref_geodesic_scan_h(
                d_in, rgb_in, vm_in, rgb_weight=3.5, spatial_step=0.01, return_cost=True,
            )
            assert gd.shape == rd.shape and gc.shape == rc.shape
            assert np.all(np.isfinite(gd)) and np.all(np.isfinite(gc))
            d_err = float(np.max(np.abs(gd.astype(np.float64) - rd.astype(np.float64))))
            fin_c = rc < 1e20
            c_rel = float(
                np.max(
                    np.abs(gc[fin_c].astype(np.float64) - rc[fin_c].astype(np.float64))
                    / np.maximum(np.abs(rc[fin_c].astype(np.float64)), 1.0)
                )
            ) if np.any(fin_c) else 0.0
            assert d_err < 1e-5, f"geodesic depth diff={d_err:.3e} on shape={shape}"
            assert c_rel < 1e-4, f"geodesic cost rel diff={c_rel:.3e} on shape={shape}"
            if np.any(~fin_c):
                assert np.all(gc[~fin_c] == np.float32(1e30))

        # return_cost=False nullable out_cost path
        gd_only = ops.geodesic_scan_h(d_s, rgb_s, return_cost=False)
        assert np.array_equal(gd_only, got_d)
    finally:
        ops.close()


def test_rbsor_2d_lock_valid_zero_drift_and_tile_skip() -> None:
    """Live GPU test of 2D (16x16) RB-SOR `lock_valid=True`: exact 0.0000 mm valid drift & hole-free tile skip."""
    ops = _try_open_ml_ops(arena_mb=64.0)
    rng = np.random.default_rng(2026122)
    try:
        for shape in ((64, 96), (65, 97), (2, 48, 80)):
            H, W = shape[-2], shape[-1]
            yy, xx = np.indices((H, W), dtype=np.float32)
            base_z = (1.1 + 1.8 * (xx >= W // 2).astype(np.float32) + 0.15 * np.sin(yy * 0.1)).astype(np.float32)
            z_meas = np.broadcast_to(base_z, shape).copy() if len(shape) == 3 else base_z.copy()
            # Carve localized hole so most 16x16 tiles are 100% hole-free (triggers `s_has_hole == 0` fast skip!)
            valid = np.ones(shape, dtype=np.float32)
            if len(shape) == 3:
                valid[:, 20:30, W // 2 - 8 : W // 2] = 0.0
            else:
                valid[20:30, W // 2 - 8 : W // 2] = 0.0
            z_meas = np.where(valid >= 0.5, z_meas, 0.0).astype(np.float32)
            d_init = z_meas.copy()

            rgb_shape = shape + (3,)
            rgb_u8 = np.full(rgb_shape, 40, dtype=np.uint8)
            if len(shape) == 3:
                rgb_u8[:, :, W // 2 :, :] = 220
            else:
                rgb_u8[:, W // 2 :, :] = 220
            rgb_u8 = np.clip(rgb_u8.astype(np.int32) + rng.integers(-4, 5, size=rgb_shape), 0, 255).astype(np.uint8)

            # Single-step 2D RB-SOR parity (in-place and out-of-place) under lock_valid (lambda_data=-1.0)
            cond = ops.aniso_depth_cond_u8_joint(rgb_u8, z_meas, valid, sigma=0.12, d_abs_m=0.05, d_rel=0.02)
            for parity in (0, 1):
                for in_place in (False, True):
                    step_got = ops.aniso_depth_rbsor_step(
                        d_init, cond, z_meas, valid,
                        parity=parity, omega=1.65, lambda_data=-1.0, in_place=in_place,
                    )
                    step_ref = ref_aniso_depth_rbsor_step(
                        d_init, cond, z_meas, valid,
                        parity=parity, omega=1.65, lambda_data=-1.0, lock_valid=True,
                    )
                    v_mask = valid >= 0.5
                    assert np.array_equal(step_got[v_mask], z_meas[v_mask]), "Non-zero valid drift on single RB-SOR step!"
                    diff_s = float(np.max(np.abs(step_got.astype(np.float64) - step_ref.astype(np.float64))))
                    assert diff_s < 1e-5, f"2D lock_valid step diff={diff_s:.3e} shape={shape} p={parity} ip={in_place}"

            # Full 16-iter diffusion under lock_valid=True
            got = ops.anisotropic_depth_diffuse(
                d_init, z_meas=z_meas, valid_mask=valid,
                iters=16, omega=1.65, sigma=0.12,
                rgb_u8=rgb_u8, d_abs_m=0.05, d_rel=0.02, lock_valid=True,
            )
            ref = ref_anisotropic_depth_diffuse(
                d_init, z_meas=z_meas, valid_mask=valid,
                iters=16, omega=1.65, sigma=0.12,
                rgb_u8=rgb_u8, d_abs_m=0.05, d_rel=0.02, lock_valid=True,
            )
            v_mask = valid >= 0.5
            max_valid_drift = float(np.max(np.abs(got[v_mask] - z_meas[v_mask])))
            assert max_valid_drift == 0.0, f"Expected 0.0000 mm valid drift, got {max_valid_drift:.6e} m"
            assert np.array_equal(got[v_mask], z_meas[v_mask])
            max_diff = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64))))
            assert max_diff < 1e-5, f"lock_valid diffuse FP64 diff={max_diff:.3e} on shape={shape}"
            # Hole filled cleanly from foreground side without bleeding background (~2.9 m)
            hole_vals = got[~v_mask]
            assert float(np.min(hole_vals)) > 0.90 and float(np.max(hole_vals)) < 1.40
    finally:
        ops.close()


def test_arena_chained_u8_joint_diffuse_normals_parity_and_timing() -> None:
    """Live GPU parity & wall-clock speedup of arena-chained u8-joint diffuse+normals+lock_valid vs FP32 unchained."""
    ops = _try_open_ml_ops(arena_mb=64.0)
    rng = np.random.default_rng(2026123)
    try:
        # 1. Exact FP64 parity on 64x96 with return_normals=True, rgb_u8, joint depth cliff, lock_valid=True
        H, W = 64, 96
        fx, fy = 525.0, 520.0
        yy, xx = np.indices((H, W), dtype=np.float32)
        z_true = (1.5 + 1.4 * (xx >= W // 2).astype(np.float32) + 0.006 * xx - 0.004 * yy).astype(np.float32)
        valid = np.ones((H, W), dtype=np.float32)
        valid[22:34, 34:46] = 0.0
        z_meas = np.where(valid >= 0.5, z_true, 0.0).astype(np.float32)
        rgb_u8 = np.zeros((H, W, 3), dtype=np.uint8)
        rgb_u8[:, : W // 2, :] = [50, 90, 140]
        rgb_u8[:, W // 2 :, :] = [210, 180, 70]
        rgb_u8 = np.clip(rgb_u8.astype(np.int32) + rng.integers(-6, 7, size=(H, W, 3)), 0, 255).astype(np.uint8)

        d_got, n_got = ops.anisotropic_depth_diffuse(
            z_meas, z_meas=z_meas, valid_mask=valid,
            iters=16, omega=1.65, sigma=0.12,
            rgb_u8=rgb_u8, d_abs_m=0.05, d_rel=0.02,
            lock_valid=True, return_normals=True, fx=fx, fy=fy, z_min=0.05,
        )
        d_ref, n_ref = ref_anisotropic_depth_diffuse(
            z_meas, z_meas=z_meas, valid_mask=valid,
            iters=16, omega=1.65, sigma=0.12,
            rgb_u8=rgb_u8, d_abs_m=0.05, d_rel=0.02,
            lock_valid=True, return_normals=True, fx=fx, fy=fy, z_min=0.05,
        )
        assert d_got.shape == (H, W) and n_got.shape == (3, H, W)
        assert np.all(np.isfinite(d_got)) and np.all(np.isfinite(n_got))
        assert np.array_equal(d_got[valid >= 0.5], z_meas[valid >= 0.5])
        assert float(np.max(np.abs(d_got.astype(np.float64) - d_ref.astype(np.float64)))) < 1e-5
        n_from_dgot = ref_depth_normals(d_got, fx=fx, fy=fy, z_min=0.05)
        assert float(np.max(np.abs(n_got.astype(np.float64) - n_from_dgot.astype(np.float64)))) < 1e-5
        assert float(np.max(np.abs(n_got.astype(np.float64) - n_ref.astype(np.float64)))) < 1e-4
        norms = np.sqrt(np.sum(n_got.astype(np.float64) ** 2, axis=0))
        assert float(np.max(np.abs(norms - 1.0))) < 1e-5

        # 2. Live GPU wall-clock benchmark at 480x640 (arena-chained u8+lock+normals vs old FP32 unchained)
        HB, WB = 480, 640
        rgb_b = rng.integers(0, 256, size=(HB, WB, 3), dtype=np.uint8)
        valid_b = np.ones((HB, WB), dtype=np.float32)
        valid_b[180:260, 240:340] = 0.0  # ~2.6% void region (realistic RGB-D missing holes)
        d_b = np.where(valid_b >= 0.5, rng.uniform(0.8, 3.8, size=(HB, WB)).astype(np.float32), 0.0).astype(np.float32)

        # Warmup both paths (3x to stabilize GPU clocks / WDDM queues)
        for _ in range(3):
            guide_f32_w = (rgb_b.astype(np.float32).transpose(2, 0, 1) * np.float32(1.0 / 255.0))
            _d0 = ops.anisotropic_depth_diffuse(d_b, guide_f32_w, z_meas=d_b, valid_mask=valid_b, iters=16)
            _n0 = ops.depth_normals(_d0, fx=fx, fy=fy)
            _d1, _n1 = ops.anisotropic_depth_diffuse(
                d_b, z_meas=d_b, valid_mask=valid_b, iters=16,
                rgb_u8=rgb_b, d_abs_m=0.05, d_rel=0.02, lock_valid=True,
                return_normals=True, fx=fx, fy=fy,
            )
        assert np.all(np.isfinite(_d1)) and np.all(np.isfinite(_n1))
        assert np.array_equal(_d1[valid_b >= 0.5], d_b[valid_b >= 0.5])

        # Interleaved median timing (immune to single-frame WDDM/OS preemption spikes & clock drift)
        n_runs = 11
        old_times: list[float] = []
        new_times: list[float] = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            g_f32 = np.ascontiguousarray(rgb_b.transpose(2, 0, 1), dtype=np.float32) * np.float32(1.0 / 255.0)
            dd = ops.anisotropic_depth_diffuse(d_b, g_f32, z_meas=d_b, valid_mask=valid_b, iters=16)
            _ = ops.depth_normals(dd, fx=fx, fy=fy)
            old_times.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            _, _ = ops.anisotropic_depth_diffuse(
                d_b, z_meas=d_b, valid_mask=valid_b, iters=16,
                rgb_u8=rgb_b, d_abs_m=0.05, d_rel=0.02, lock_valid=True,
                return_normals=True, fx=fx, fy=fy,
            )
            new_times.append((time.perf_counter() - t1) * 1000.0)
        old_ms = float(np.median(old_times))
        new_ms = float(np.median(new_times))
        speedup = old_ms / max(new_ms, 1e-6)
        print(
            f"\n[BENCH RGB-D {HB}x{WB}] old_fp32_unchained={old_ms:.2f} ms (median) | "
            f"new_arena_u8_joint_lock_normals={new_ms:.2f} ms (median) | speedup={speedup:.2f}x"
        )
        assert new_ms < old_ms, (
            f"Expected arena-chained u8+lock+normals ({new_ms:.2f} ms) faster than "
            f"FP32 unchained ({old_ms:.2f} ms)!"
        )
    finally:
        ops.close()


def test_rbsor_nan_inf_in_depth_in_heals_without_poisoning() -> None:
    """Regression (#455 2A): NaN/+Inf/-Inf in depth_in must never poison neighbors and must heal cleanly."""
    ops = _try_open_ml_ops(arena_mb=32.0)
    try:
        H, W = 16, 16
        guide = np.zeros((3, H, W), dtype=np.float32)
        depth_in = np.full((H, W), 2.0, dtype=np.float32)
        depth_in[8, 8] = np.nan
        depth_in[4, 4] = np.inf
        depth_in[4, 5] = -np.inf  # adjacent opposite-parity Inf pair!
        valid_mask = np.ones((H, W), dtype=np.float32)
        valid_mask[8, 8] = 0.0
        valid_mask[4, 4] = 0.0
        valid_mask[4, 5] = 0.0
        z_meas = np.where(valid_mask > 0.5, 2.0, 0.0).astype(np.float32)

        got = ops.anisotropic_depth_diffuse(
            depth_in, guide, z_meas=z_meas, valid_mask=valid_mask,
            iters=4, omega=1.65, sigma=0.1, lambda_data=0.25,
        )
        ref = ref_anisotropic_depth_diffuse(
            depth_in, guide, z_meas=z_meas, valid_mask=valid_mask,
            iters=4, omega=1.65, sigma=0.1, lambda_data=0.25,
        )
        assert np.all(np.isfinite(got)), f"Non-finite pixels leaked: {int(np.sum(~np.isfinite(got)))}/{got.size}"
        assert float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64)))) < 1e-5
        assert float(np.max(np.abs(got - 2.0))) < 1e-5

        # Completely isolated 1x1 NaN (den == 0) must heal cleanly to 0.0f
        d_iso = np.array([[np.nan]], dtype=np.float32)
        g_iso = np.zeros((3, 1, 1), dtype=np.float32)
        got_iso = ops.anisotropic_depth_diffuse(d_iso, g_iso, iters=1)
        ref_iso = ref_anisotropic_depth_diffuse(d_iso, g_iso, iters=1)
        assert np.all(np.isfinite(got_iso))
        assert float(got_iso[0, 0]) == 0.0 and float(ref_iso[0, 0]) == 0.0

        # Single out-of-place parity=0 step must also match FP64 ref on active pixels and keep all active finite
        cond = ref_aniso_depth_cond(guide, sigma=0.1)
        s0_got = ops.aniso_depth_rbsor_step(depth_in, cond, z_meas, valid_mask, parity=0, in_place=False)
        s0_ref = ref_aniso_depth_rbsor_step(depth_in, cond, z_meas, valid_mask, parity=0)
        yy, xx = np.indices((H, W))
        act0 = ((yy + xx) & 1) == 0
        assert np.all(np.isfinite(s0_got[act0]))
        assert float(np.max(np.abs(s0_got[act0].astype(np.float64) - s0_ref[act0].astype(np.float64)))) < 1e-5
    finally:
        ops.close()


def test_rbsor_lock_valid_hole_free_tile_depth_ne_zmeas() -> None:
    """Regression (#510): lock_valid=True in-place tile skip must still lock valid pixels when depth_in != z_meas."""
    ops = _try_open_ml_ops(arena_mb=32.0)
    rng = np.random.default_rng(2026510)
    try:
        B, H, W = 2, 19, 33  # odd W + mix of hole-free 16x16 tiles and holey tiles
        z_meas = rng.uniform(0.8, 3.6, size=(B, H, W)).astype(np.float32)
        rgb_u8 = rng.integers(0, 256, size=(B, H, W, 3), dtype=np.uint8)
        vmask = np.ones((B, H, W), dtype=np.float32)
        vmask[0, 17, 32] = 0.0        # batch 0 tiles [0:16, 0:32] are completely hole-free!
        vmask[1, 5:10, 5:15] = 0.0    # batch 1 has holes inside tile [0:16, 0:16]
        depth_in = (z_meas + 0.123).astype(np.float32)
        depth_in[0, 2, 3] = np.nan    # NaN on valid pixel inside a hole-free tile must also lock to z_meas!

        got = ops.anisotropic_depth_diffuse(
            depth_in,
            rgb_u8=rgb_u8,
            z_meas=z_meas,
            valid_mask=vmask,
            iters=8,
            omega=1.65,
            sigma=0.15,
            d_abs_m=0.05,
            d_rel=0.02,
            lock_valid=True,
        )
        ref = ref_anisotropic_depth_diffuse(
            depth_in,
            rgb_u8=rgb_u8,
            z_meas=z_meas,
            valid_mask=vmask,
            iters=8,
            omega=1.65,
            sigma=0.15,
            d_abs_m=0.05,
            d_rel=0.02,
            lock_valid=True,
        )
        assert np.all(np.isfinite(got))
        valid_bool = vmask >= 0.5
        assert np.array_equal(got[valid_bool], z_meas[valid_bool]), (
            f"Valid pixel drift when depth_in != z_meas: "
            f"{float(np.max(np.abs(got[valid_bool] - z_meas[valid_bool]))):.6e}"
        )
        max_diff = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64))))
        assert max_diff < 1e-5, f"lock_valid depth_in != z_meas parity diff={max_diff:.3e}"
    finally:
        ops.close()
