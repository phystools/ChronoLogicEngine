#!/usr/bin/env bash
# Turnkey Linux AMD ROCm build for ChronoEngine (RX 580 gfx803 -> RDNA4 gfx1201, CDNA, APUs)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLANG="${ROCM_CLANG:-/opt/rocm/llvm/bin/clang++}"
if [ ! -x "$CLANG" ]; then CLANG="$(command -v clang++)"; fi

ALL_ROCM_ARCHS="gfx803 gfx900 gfx906 gfx908 gfx90a gfx942 gfx1010 gfx1012 gfx1030 gfx1031 gfx1032 gfx1035 gfx1036 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1200 gfx1201"
RAW_ARCHS="${CHRONO_ROCM_ARCHS:-gfx1032 gfx1035 gfx1100 gfx1103 gfx1200 gfx942}"
if [ "$RAW_ARCHS" = "all" ] || [ "$RAW_ARCHS" = "ALL" ]; then
    ARCHS="$ALL_ROCM_ARCHS"
else
    ARCHS="$(echo "$RAW_ARCHS" | tr ',' ' ')"
fi

FP_CONTRACT="-ffp-contract=fast"
if [ "${CHRONO_STRICT_PARITY:-0}" = "1" ]; then
    FP_CONTRACT="-ffp-contract=off"
fi

for arch in $ARCHS; do
    echo "Compiling chrono_engine_all.gpu -> chrono_engine_all_${arch}.hsaco ($FP_CONTRACT) ..."
    "$CLANG" -x hip -std=c++17 --cuda-device-only -O3 "$FP_CONTRACT" -fno-fast-math --offload-arch="$arch" \
        -Wall -Wextra -Wno-unused-parameter \
        "$DIR/chrono_engine_all.gpu" -o "$DIR/chrono_engine_all_${arch}.hsaco"
    echo "Compiling gpu_blas.gpu -> chrono_blas_${arch}.hsaco ($FP_CONTRACT) ..."
    "$CLANG" -x hip -std=c++17 --cuda-device-only -O3 "$FP_CONTRACT" -fno-fast-math --offload-arch="$arch" \
        -Wall -Wextra -Wno-unused-parameter \
        "$DIR/gpu_blas.gpu" -o "$DIR/chrono_blas_${arch}.hsaco"
done

g++ -shared -fPIC -O3 -march=native -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    "$DIR/chrono_engine_host.cpp" -ldl -o "$DIR/libchrono_engine_host.so"
g++ -shared -fPIC -O3 -march=native -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    "$DIR/chrono_dropin_shim.cpp" -ldl -o "$DIR/libchrono_dropin_shim.so"
echo "Linux ROCm ChronoEngine build complete."
