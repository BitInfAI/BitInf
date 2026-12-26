#!/usr/bin/env bash
# Build BitInf CUDA/HIP launcher shared libraries and device module images.
#
# CUDA (nvcc from a CUDA toolkit; base GPU arch is overridable):
#   nvcc -arch=sm_80 -O2 -shared -Xcompiler -fPIC kernels.cu \
#        [-L$CUDA_HOME/lib64/stubs] -lcuda -o libbitinf_cuda_launch.so
#   nvcc -arch=sm_80 -ptx kernels.cu -o kernels.ptx
#   nvcc -arch=sm_80 -cubin kernels.cu -o kernels.cubin
#
# HIP (hipcc from a ROCm installation):
#   hipcc --offload-arch=gfx90a -O2 -shared -fPIC kernels.hip \
#         -o libbitinf_hip_launch.so
#   hipcc --offload-arch=gfx90a -O2 --genco kernels.hip -o kernels.hsaco
#   hipcc --offload-arch=gfx90a -c kernels.hip -o kernels_hip.o
#
# The launcher shared libraries export the bi_cuda_* / bi_hip_* C ABI
# functions consumed by the Rust dynamic loader. Pass the resulting paths to
# BITINF_CUDA_LAUNCHER + BITINF_CUDA_MODULE (PTX or cubin) and
# BITINF_HIP_LAUNCHER + BITINF_HIP_MODULE (HSACO), respectively.
#
# Usage: scripts/build-gpu-launchers.sh [--dry-run] [--out-dir DIR]
#                                       [--cuda-arch ARCH] [--hip-arch ARCH]
#                                       [--cuda-only | --hip-only]
# Env:   NVCC, HIPCC, CUDA_ARCH, HIP_ARCH, OUT_DIR, CUDA_STUB_DIR
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_SRC="$ROOT/crates/bitinf-engine/cuda/kernels.cu"
HIP_SRC="$ROOT/crates/bitinf-engine/hip/kernels.hip"

DRY_RUN=0
BUILD_CUDA=1
BUILD_HIP=1
OUT_DIR="${OUT_DIR:-$ROOT/target/gpu-launchers}"
CUDA_ARCH="${CUDA_ARCH:-sm_80}"
HIP_ARCH="${HIP_ARCH:-gfx90a}"
NVCC="${NVCC:-nvcc}"
HIPCC="${HIPCC:-hipcc}"
CUDA_STUB_DIR="${CUDA_STUB_DIR:-}"

usage() {
    sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        --out-dir)
            [[ $# -ge 2 ]] || { echo "error: --out-dir requires a value" >&2; exit 2; }
            OUT_DIR="$2"; shift ;;
        --cuda-arch)
            [[ $# -ge 2 ]] || { echo "error: --cuda-arch requires a value" >&2; exit 2; }
            CUDA_ARCH="$2"; shift ;;
        --hip-arch)
            [[ $# -ge 2 ]] || { echo "error: --hip-arch requires a value" >&2; exit 2; }
            HIP_ARCH="$2"; shift ;;
        --cuda-only) BUILD_HIP=0 ;;
        --hip-only) BUILD_CUDA=0 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

if [[ $BUILD_CUDA -eq 0 && $BUILD_HIP -eq 0 ]]; then
    echo "error: at least one of --cuda-only/--hip-only must leave a target enabled" >&2
    exit 2
fi
[[ -f "$CUDA_SRC" ]] || { echo "error: missing $CUDA_SRC" >&2; exit 1; }
[[ -f "$HIP_SRC" ]] || { echo "error: missing $HIP_SRC" >&2; exit 1; }

if [[ $DRY_RUN -eq 0 ]]; then
    if [[ $BUILD_CUDA -eq 1 ]] && ! command -v "$NVCC" >/dev/null 2>&1; then
        echo "error: nvcc not found (set NVCC or pass --hip-only)" >&2
        exit 127
    fi
    if [[ $BUILD_HIP -eq 1 ]] && ! command -v "$HIPCC" >/dev/null 2>&1; then
        echo "error: hipcc not found (set HIPCC or pass --cuda-only)" >&2
        exit 127
    fi
    mkdir -p "$OUT_DIR"
else
    printf 'mkdir -p %q\n' "$OUT_DIR"
fi

run() {
    if [[ $DRY_RUN -eq 1 ]]; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

if [[ -n "$CUDA_STUB_DIR" ]]; then
    CUDA_LINK_FLAGS=(-L"$CUDA_STUB_DIR" -lcuda)
elif [[ -d "${CUDA_HOME:-${CUDA_PATH:-/usr/local/cuda}}/lib64/stubs" ]]; then
    CUDA_STUB_DIR="${CUDA_HOME:-${CUDA_PATH:-/usr/local/cuda}}/lib64/stubs"
    CUDA_LINK_FLAGS=(-L"$CUDA_STUB_DIR" -lcuda)
else
    CUDA_LINK_FLAGS=(-lcuda)
fi

if [[ $BUILD_CUDA -eq 1 ]]; then
    echo "== CUDA build ($CUDA_ARCH)"
    run "$NVCC" -arch="$CUDA_ARCH" -O2 -shared -Xcompiler -fPIC \
        "$CUDA_SRC" "${CUDA_LINK_FLAGS[@]}" -o "$OUT_DIR/libbitinf_cuda_launch.so"
    run "$NVCC" -arch="$CUDA_ARCH" -ptx "$CUDA_SRC" -o "$OUT_DIR/kernels.ptx"
    run "$NVCC" -arch="$CUDA_ARCH" -cubin "$CUDA_SRC" -o "$OUT_DIR/kernels.cubin"
fi

if [[ $BUILD_HIP -eq 1 ]]; then
    echo "== HIP build ($HIP_ARCH)"
    run "$HIPCC" --offload-arch="$HIP_ARCH" -O2 -shared -fPIC \
        "$HIP_SRC" -o "$OUT_DIR/libbitinf_hip_launch.so"
    run "$HIPCC" --offload-arch="$HIP_ARCH" -O2 --genco \
        "$HIP_SRC" -o "$OUT_DIR/kernels.hsaco"
    run "$HIPCC" --offload-arch="$HIP_ARCH" -c \
        "$HIP_SRC" -o "$OUT_DIR/kernels_hip.o"
fi

if [[ $DRY_RUN -eq 1 ]]; then
    echo "dry-run complete; no files were written"
    exit 0
fi

if [[ $BUILD_CUDA -eq 1 ]]; then
    for output in libbitinf_cuda_launch.so kernels.ptx kernels.cubin; do
        [[ -s "$OUT_DIR/$output" ]] || { echo "error: missing CUDA output $OUT_DIR/$output" >&2; exit 1; }
    done
fi
if [[ $BUILD_HIP -eq 1 ]]; then
    for output in libbitinf_hip_launch.so kernels.hsaco kernels_hip.o; do
        [[ -s "$OUT_DIR/$output" ]] || { echo "error: missing HIP output $OUT_DIR/$output" >&2; exit 1; }
    done
fi
echo "built launcher artifacts in $OUT_DIR"
ls -l "$OUT_DIR"
if [[ $BUILD_CUDA -eq 1 ]]; then
    echo "loader env: BITINF_CUDA_LAUNCHER=$OUT_DIR/libbitinf_cuda_launch.so BITINF_CUDA_MODULE=$OUT_DIR/kernels.cubin"
fi
if [[ $BUILD_HIP -eq 1 ]]; then
    echo "loader env: BITINF_HIP_LAUNCHER=$OUT_DIR/libbitinf_hip_launch.so BITINF_HIP_MODULE=$OUT_DIR/kernels.hsaco"
fi
