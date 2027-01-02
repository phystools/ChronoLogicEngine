#!/usr/bin/env bash
# Turnkey Linux NVIDIA CUDA build for ChronoEngine (sm_60..sm_120)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found in PATH." >&2
    exit 1
fi

SUPPORTED_ARCHS="$(nvcc --list-gpu-code 2>/dev/null || true)"
has_arch() {
    [ -n "$SUPPORTED_ARCHS" ] && echo "$SUPPORTED_ARCHS" | grep -qx "$1"
}

if ! has_arch "sm_61"; then
    if [ "${CHRONO_ALLOW_NO_PASCAL:-0}" = "1" ]; then
        echo "WARNING: nvcc --list-gpu-code does not contain sm_61 (Pascal); proceeding because CHRONO_ALLOW_NO_PASCAL=1." >&2
    else
        echo "ERROR: nvcc --list-gpu-code does not contain sm_61 (Pascal)." >&2
        echo "CUDA 12.x is required to build Pascal (sm_60/sm_61) binaries (CUDA 13 dropped sm_61)." >&2
        echo "Set CHRONO_ALLOW_NO_PASCAL=1 only for CI/dev builds on CUDA 13+." >&2
        exit 1
    fi
fi

NVCC_EXTRA=()
if [ "${CHRONO_STRICT_PARITY:-0}" = "1" ]; then
    NVCC_EXTRA+=(--fmad=false)
fi

LIVE_CAP=""
if [ -z "${CUDA_ARCH:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
    LIVE_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .')"
fi

GENCODES=()
if [ -n "${CUDA_ARCH:-}" ] && [ "${CUDA_ARCH}" != "all" ] && [ "${CUDA_ARCH}" != "ALL" ]; then
    CAP_NUM="${CUDA_ARCH#sm_}"; CAP_NUM="${CAP_NUM#compute_}"
    if has_arch "sm_${CAP_NUM}"; then
        GENCODES+=(-gencode "arch=compute_${CAP_NUM},code=sm_${CAP_NUM}" -gencode "arch=compute_${CAP_NUM},code=compute_${CAP_NUM}")
    fi
fi
if [ ${#GENCODES[@]} -eq 0 ]; then
    if [ -n "$LIVE_CAP" ] && has_arch "sm_${LIVE_CAP}"; then
        GENCODES+=(-gencode "arch=compute_${LIVE_CAP},code=sm_${LIVE_CAP}" -gencode "arch=compute_${LIVE_CAP},code=compute_${LIVE_CAP}")
    else
        HIGHEST=""
        for cap in 60 61 70 75 80 86 89 90 100 103 120; do
            if has_arch "sm_${cap}"; then
                GENCODES+=(-gencode "arch=compute_${cap},code=sm_${cap}")
                HIGHEST="$cap"
            fi
        done
        if [ ${#GENCODES[@]} -eq 0 ]; then
            GENCODES+=(-gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86)
            HIGHEST="86"
        fi
        GENCODES+=(-gencode "arch=compute_${HIGHEST},code=compute_${HIGHEST}")
    fi
fi

echo "Building ChronoEngine CUDA (${GENCODES[*]})..."
PIDS=()
nvcc -x cu -std=c++17 --fatbin -O3 ${NVCC_EXTRA[@]+"${NVCC_EXTRA[@]}"} "${GENCODES[@]}" \
    "$DIR/chrono_engine_all.gpu" -o "$DIR/chrono_engine_all_cuda.fatbin" &
PIDS+=($!)
nvcc -x cu -std=c++17 --fatbin -O3 ${NVCC_EXTRA[@]+"${NVCC_EXTRA[@]}"} "${GENCODES[@]}" \
    "$DIR/gpu_blas.gpu" -o "$DIR/chrono_blas_cuda.fatbin" &
PIDS+=($!)

for cap in 60 61 75 80; do
    if has_arch "sm_${cap}"; then
        nvcc -x cu -std=c++17 --ptx -O3 ${NVCC_EXTRA[@]+"${NVCC_EXTRA[@]}"} -arch="compute_${cap}" \
            "$DIR/chrono_engine_all.gpu" -o "$DIR/chrono_engine_all_sm_${cap}.ptx" &
        PIDS+=($!)
        nvcc -x cu -std=c++17 --ptx -O3 ${NVCC_EXTRA[@]+"${NVCC_EXTRA[@]}"} -arch="compute_${cap}" \
            "$DIR/gpu_blas.gpu" -o "$DIR/chrono_blas_sm_${cap}.ptx" &
        PIDS+=($!)
    fi
done

g++ -shared -fPIC -O3 -march=native -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    "$DIR/chrono_engine_host.cpp" -ldl -o "$DIR/libchrono_engine_host.so" &
PIDS+=($!)
g++ -shared -fPIC -O3 -march=native -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    "$DIR/chrono_dropin_shim.cpp" -ldl -o "$DIR/libchrono_dropin_shim.so" &
PIDS+=($!)

BUILD_STATUS=0
for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
        BUILD_STATUS=1
    fi
done
if [ "$BUILD_STATUS" -ne 0 ]; then
    echo "ERROR: One or more ChronoEngine CUDA build jobs failed." >&2
    exit "$BUILD_STATUS"
fi
echo "Linux CUDA ChronoEngine build complete."
