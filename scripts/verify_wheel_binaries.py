#!/usr/bin/env python3
"""Verify bundled CUDA PTX & AMD ROCm HSACO binaries inside a built ChronoLogic Engine `.whl`.

Checks (zero GPU required):
  1. CUDA PTX bundles (`chrono_engine/native/*_sm_<N>.ptx`):
     - Required architectures `sm_61`, `sm_75`, `sm_80` present for each kernel family
       (`chrono_engine_all` and `chrono_blas`); `sm_60` verified identically when present.
     - Actual `.target sm_<actual>` in each PTX header matches the filename `<N>`.
     - Actual `.version M.m` in each PTX header is <= `--max-ptx-version` (default `8.7`, CUDA 12.x).
     - Exact identical `.entry` kernel symbol set across every architecture within a family.
  2. AMD ROCm HSACO bundles (`chrono_engine/native/*_gfx*.hsaco`, checked whenever present):
     - Valid AMDGPU ELF64 (`e_machine == 224` / `0xE0`, handles raw ELF and Clang Offload Bundle).
     - `EF_AMDGPU_MACH` (`e_flags & 0xFF`) matches the filename `gfx*` architecture.
     - Zero register spills (`private_segment_fixed_size == 0`) when AMDHSA MsgPack metadata is present.
     - Identical kernel `.name` set across architectures of each family when metadata is present.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import struct
import sys
from typing import Any
import zipfile

_PTX_FILE_RE = re.compile(r"^(?P<family>chrono_[a-z0-9_]+)_sm_(?P<sm>\d+)\.ptx$")
_PTX_TARGET_RE = re.compile(r"^\s*\.target\s+sm_(\d+)", re.MULTILINE)
_PTX_VERSION_RE = re.compile(r"^\s*\.version\s+(\d+)\.(\d+)", re.MULTILINE)
_PTX_ENTRY_RE = re.compile(r"\.entry\s+([A-Za-z0-9_]+)\s*\(")
_HSACO_FILE_RE = re.compile(r"^(?P<family>chrono_[a-z0-9_]+)_(?P<arch>gfx[0-9a-z-]+)\.hsaco$")

REQUIRED_PTX_FAMILIES = ("chrono_engine_all", "chrono_blas")
REQUIRED_PTX_TARGETS = (61, 75, 80)

# Standard LLVM ELF EF_AMDGPU_MACH_AMDGCN_* machine codes (lower byte of ELF64 e_flags)
AMDGPU_EF_MACH_BY_ARCH: dict[str, int] = {
    "gfx803": 0x2A,
    "gfx900": 0x2C,
    "gfx906": 0x2F,
    "gfx908": 0x30,
    "gfx90a": 0x3F,
    "gfx942": 0x4C,
    "gfx1010": 0x33,
    "gfx1012": 0x35,
    "gfx1030": 0x36,
    "gfx1031": 0x37,
    "gfx1032": 0x38,
    "gfx1035": 0x3D,
    "gfx1036": 0x45,
    "gfx1100": 0x41,
    "gfx1101": 0x46,
    "gfx1102": 0x47,
    "gfx1103": 0x44,
    "gfx1150": 0x43,
    "gfx1151": 0x4A,
    "gfx1200": 0x48,
    "gfx1201": 0x4E,
    "gfx10-1-generic": 0x51,
    "gfx10-3-generic": 0x52,
    "gfx11-generic": 0x53,
    "gfx12-generic": 0x59,
}


def _decode_msgpack(buf: bytes, pos: int = 0) -> tuple[Any, int]:
    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 256, pos
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        return buf[pos : pos + n].decode("utf-8", errors="replace"), pos + n
    if 0x90 <= b <= 0x9F:
        n = b & 0x0F
        out = []
        for _ in range(n):
            v, pos = _decode_msgpack(buf, pos)
            out.append(v)
        return out, pos
    if 0x80 <= b <= 0x8F:
        n = b & 0x0F
        out_d = {}
        for _ in range(n):
            k, pos = _decode_msgpack(buf, pos)
            v, pos = _decode_msgpack(buf, pos)
            out_d[k] = v
        return out_d, pos
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b == 0xC4:
        n = buf[pos]
        return buf[pos + 1 : pos + 1 + n], pos + 1 + n
    if b == 0xC5:
        n = struct.unpack_from(">H", buf, pos)[0]
        return buf[pos + 2 : pos + 2 + n], pos + 2 + n
    if b == 0xC6:
        n = struct.unpack_from(">I", buf, pos)[0]
        return buf[pos + 4 : pos + 4 + n], pos + 4 + n
    if b == 0xCA:
        return struct.unpack_from(">f", buf, pos)[0], pos + 4
    if b == 0xCB:
        return struct.unpack_from(">d", buf, pos)[0], pos + 8
    if b == 0xCC:
        return buf[pos], pos + 1
    if b == 0xCD:
        return struct.unpack_from(">H", buf, pos)[0], pos + 2
    if b == 0xCE:
        return struct.unpack_from(">I", buf, pos)[0], pos + 4
    if b == 0xCF:
        return struct.unpack_from(">Q", buf, pos)[0], pos + 8
    if b == 0xD0:
        return struct.unpack_from(">b", buf, pos)[0], pos + 1
    if b == 0xD1:
        return struct.unpack_from(">h", buf, pos)[0], pos + 2
    if b == 0xD2:
        return struct.unpack_from(">i", buf, pos)[0], pos + 4
    if b == 0xD3:
        return struct.unpack_from(">q", buf, pos)[0], pos + 8
    if b == 0xD9:
        n = buf[pos]
        return buf[pos + 1 : pos + 1 + n].decode("utf-8", errors="replace"), pos + 1 + n
    if b == 0xDA:
        n = struct.unpack_from(">H", buf, pos)[0]
        return buf[pos + 2 : pos + 2 + n].decode("utf-8", errors="replace"), pos + 2 + n
    if b == 0xDB:
        n = struct.unpack_from(">I", buf, pos)[0]
        return buf[pos + 4 : pos + 4 + n].decode("utf-8", errors="replace"), pos + 4 + n
    if b == 0xDC:
        n = struct.unpack_from(">H", buf, pos)[0]
        pos += 2
        out = []
        for _ in range(n):
            v, pos = _decode_msgpack(buf, pos)
            out.append(v)
        return out, pos
    if b == 0xDD:
        n = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        out = []
        for _ in range(n):
            v, pos = _decode_msgpack(buf, pos)
            out.append(v)
        return out, pos
    if b == 0xDE:
        n = struct.unpack_from(">H", buf, pos)[0]
        pos += 2
        out_d = {}
        for _ in range(n):
            k, pos = _decode_msgpack(buf, pos)
            v, pos = _decode_msgpack(buf, pos)
            out_d[k] = v
        return out_d, pos
    if b == 0xDF:
        n = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        out_d = {}
        for _ in range(n):
            k, pos = _decode_msgpack(buf, pos)
            v, pos = _decode_msgpack(buf, pos)
            out_d[k] = v
        return out_d, pos
    raise ValueError(f"Unsupported msgpack tag 0x{b:02x}")


def _extract_amdgpu_metadata(raw: bytes) -> dict[str, Any] | None:
    needle = b"AMDGPU\x00"
    idx = 0
    while True:
        p = raw.find(needle, idx)
        if p < 0:
            break
        if p >= 12:
            namesz, descsz, ntype = struct.unpack_from("<III", raw, p - 12)
            if namesz == 7 and ntype == 32 and descsz > 0 and p + 8 + descsz <= len(raw):
                desc = raw[p + 8 : p + 8 + descsz]
                try:
                    val, _ = _decode_msgpack(desc, 0)
                except Exception:
                    val = None
                if isinstance(val, dict) and "amdhsa.kernels" in val:
                    return val
        idx = p + 1
    return None


def _parse_amdgpu_elf_header(raw: bytes) -> tuple[int, int] | None:
    """Locate AMDGPU ELF64 header (raw or inside Clang offload bundle) and return `(e_machine, e_flags)`."""
    off = 0
    while True:
        p = raw.find(b"\x7fELF", off)
        if p < 0 or p + 64 > len(raw):
            return None
        ei_class = raw[p + 4]
        ei_data = raw[p + 5]
        if ei_class == 2 and ei_data == 1:
            e_machine = struct.unpack_from("<H", raw, p + 18)[0]
            e_flags = struct.unpack_from("<I", raw, p + 48)[0]
            if e_machine == 0xE0:
                return e_machine, e_flags
        off = p + 4


def _parse_version_tuple(spec: str) -> tuple[int, int]:
    parts = spec.strip().split(".")
    if len(parts) != 2:
        raise ValueError(f"Expected MAJOR.MINOR PTX version, got {spec!r}")
    return int(parts[0]), int(parts[1])


def verify_wheel(
    wheel_path: Path,
    *,
    max_ptx_version: tuple[int, int] = (8, 7),
    require_cuda_ptx: bool = True,
    require_rocm_hsaco: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """Inspect a `.whl` archive and return `(errors, summary)`."""
    errors: list[str] = []
    ptx_entries: dict[str, dict[int, set[str]]] = {}
    ptx_versions: dict[str, dict[int, tuple[int, int]]] = {}
    hsaco_kernels: dict[str, dict[str, set[str]]] = {}
    hsaco_checked: list[str] = []

    if not wheel_path.is_file():
        return [f"Wheel file not found: {wheel_path}"], {}

    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = zf.namelist()
        native_ptx = [n for n in names if n.startswith("chrono_engine/native/") and n.endswith(".ptx")]
        native_hsaco = [n for n in names if n.startswith("chrono_engine/native/") and n.endswith(".hsaco")]

        # 1. Verify bundled CUDA PTX files
        for member in sorted(native_ptx):
            base = Path(member).name
            text = zf.read(member).decode("utf-8", errors="replace")
            m_fn = _PTX_FILE_RE.match(base)
            m_tgt = _PTX_TARGET_RE.search(text)
            m_ver = _PTX_VERSION_RE.search(text)
            entries = set(_PTX_ENTRY_RE.findall(text))

            if not m_tgt:
                errors.append(f"{member}: missing `.target sm_<N>` directive in PTX header")
                continue
            actual_sm = int(m_tgt.group(1))

            if not m_ver:
                errors.append(f"{member}: missing `.version M.m` directive in PTX header")
                continue
            ver = (int(m_ver.group(1)), int(m_ver.group(2)))
            if ver > max_ptx_version:
                errors.append(
                    f"{member}: PTX version {ver[0]}.{ver[1]} exceeds max allowed "
                    f"{max_ptx_version[0]}.{max_ptx_version[1]}"
                )

            if not entries:
                errors.append(f"{member}: no `.entry` kernel definitions found")

            if m_fn:
                family = m_fn.group("family")
                expected_sm = int(m_fn.group("sm"))
                if actual_sm != expected_sm:
                    errors.append(
                        f"{member}: filename declares sm_{expected_sm} but PTX header has .target sm_{actual_sm}"
                    )
                ptx_entries.setdefault(family, {})[expected_sm] = entries
                ptx_versions.setdefault(family, {})[expected_sm] = ver

        if native_ptx or require_cuda_ptx:
            if not native_ptx:
                errors.append("No CUDA PTX binaries found under chrono_engine/native/*.ptx")
            else:
                for family in REQUIRED_PTX_FAMILIES:
                    fam_map = ptx_entries.get(family, {})
                    missing_t = [t for t in REQUIRED_PTX_TARGETS if t not in fam_map]
                    if missing_t:
                        errors.append(
                            f"Family '{family}' missing required PTX targets: "
                            + ", ".join(f"sm_{t}" for t in missing_t)
                        )
                for family, fam_map in sorted(ptx_entries.items()):
                    if len(fam_map) >= 2:
                        ref_sm = sorted(fam_map.keys())[0]
                        ref_set = fam_map[ref_sm]
                        for sm, cur_set in sorted(fam_map.items()):
                            if cur_set != ref_set:
                                missing = sorted(ref_set - cur_set)
                                extra = sorted(cur_set - ref_set)
                                errors.append(
                                    f"Family '{family}' .entry mismatch between sm_{ref_sm} and sm_{sm}: "
                                    f"missing={missing}, extra={extra}"
                                )

        # 2. Verify bundled AMD ROCm HSACO files (whenever present or explicitly required)
        if require_rocm_hsaco and not native_hsaco:
            errors.append("No AMD ROCm HSACO binaries found under chrono_engine/native/*.hsaco")

        for member in sorted(native_hsaco):
            base = Path(member).name
            raw = zf.read(member)
            hsaco_checked.append(base)
            hdr = _parse_amdgpu_elf_header(raw)
            if hdr is None:
                errors.append(f"{member}: invalid or missing AMDGPU ELF64 header (e_machine=0xE0)")
                continue
            _, e_flags = hdr
            mach_code = e_flags & 0xFF
            m_hs = _HSACO_FILE_RE.match(base)
            if m_hs:
                family = m_hs.group("family")
                arch = m_hs.group("arch").lower()
                exp_mach = AMDGPU_EF_MACH_BY_ARCH.get(arch)
                if exp_mach is not None and mach_code != exp_mach:
                    errors.append(
                        f"{member}: filename declares {arch} (EF_AMDGPU_MACH=0x{exp_mach:02x}) "
                        f"but ELF e_flags has 0x{mach_code:02x}"
                    )
                meta = _extract_amdgpu_metadata(raw)
                if meta is not None:
                    klist = meta.get("amdhsa.kernels", [])
                    knames: set[str] = set()
                    for k in klist:
                        kname = str(k.get(".name", "?"))
                        knames.add(kname)
                        spill = int(k.get(".private_segment_fixed_size", 0))
                        if spill > 0:
                            errors.append(
                                f"{member}: kernel '{kname}' has non-zero register spill ({spill} B)"
                            )
                    if not knames:
                        errors.append(f"{member}: AMDHSA metadata lists zero kernels")
                    hsaco_kernels.setdefault(family, {})[arch] = knames

        for family, fam_map in sorted(hsaco_kernels.items()):
            if len(fam_map) >= 2:
                ref_arch = sorted(fam_map.keys())[0]
                ref_set = fam_map[ref_arch]
                for arch, cur_set in sorted(fam_map.items()):
                    if cur_set != ref_set:
                        missing = sorted(ref_set - cur_set)
                        extra = sorted(cur_set - ref_set)
                        errors.append(
                            f"HSACO family '{family}' kernel mismatch between {ref_arch} and {arch}: "
                            f"missing={missing}, extra={extra}"
                        )

    summary = {
        "wheel": str(wheel_path),
        "ptx_families": {
            fam: {f"sm_{sm}": len(ents) for sm, ents in sorted(fmap.items())}
            for fam, fmap in sorted(ptx_entries.items())
        },
        "ptx_versions": {
            fam: {f"sm_{sm}": f"{v[0]}.{v[1]}" for sm, v in sorted(vmap.items())}
            for fam, vmap in sorted(ptx_versions.items())
        },
        "hsaco_count": len(hsaco_checked),
        "hsaco_families": {
            fam: {arch: len(ents) for arch, ents in sorted(fmap.items())}
            for fam, fmap in sorted(hsaco_kernels.items())
        },
    }
    return errors, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify CUDA PTX & AMD ROCm HSACO binaries inside a .whl")
    ap.add_argument("wheels", nargs="+", type=Path, help="Path(s) to .whl file(s) to verify")
    ap.add_argument("--max-ptx-version", default="8.7", help="Maximum allowed PTX version (default: 8.7)")
    ap.add_argument(
        "--allow-no-cuda",
        action="store_true",
        help="Allow wheels without bundled CUDA PTX (still strictly validates any PTX files if present)",
    )
    ap.add_argument("--require-rocm", action="store_true", help="Fail if no ROCm .hsaco files are bundled")
    args = ap.parse_args(argv)

    max_ver = _parse_version_tuple(args.max_ptx_version)
    all_ok = True
    for whl in args.wheels:
        errs, summary = verify_wheel(
            whl,
            max_ptx_version=max_ver,
            require_cuda_ptx=not args.allow_no_cuda,
            require_rocm_hsaco=args.require_rocm,
        )
        if errs:
            all_ok = False
            print(f"[WHEEL VERIFY FAILED] {whl}:")
            for e in errs:
                print(f"  ERROR: {e}")
        else:
            print(
                f"[WHEEL VERIFY PASSED] {whl.name}: "
                f"ptx={summary.get('ptx_families', {})}, hsacos={summary.get('hsaco_count', 0)}"
            )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
