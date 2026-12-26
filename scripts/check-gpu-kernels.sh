#!/usr/bin/env bash
# Static CUDA/HIP kernel validation without a GPU or vendor toolkit.
#
# Uses clang's CUDA/HIP frontends with minimal stub runtime headers to check
# syntax and generate device code (PTX for CUDA, AMDGPU assembly for HIP). For
# real nvcc/hipcc launcher + module builds see scripts/build-gpu-launchers.sh.
# The
# stubs only declare thread-index builtins and device math functions needed for
# parsing; they are not a runtime and do not replace nvcc/hipcc for production.
#
# Usage: scripts/check-gpu-kernels.sh [OUT_DIR]
# Env:   CLANGXX, CUDA_ARCH (default sm_80), HIP_ARCH (default gfx90a)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_SRC="$ROOT/crates/bitinf-engine/cuda/kernels.cu"
HIP_SRC="$ROOT/crates/bitinf-engine/hip/kernels.hip"
KERNELS=(
    bi_gemv_f32
    bi_matmul_f32
    bi_softmax_f32
    bi_attention_scores_softmax_f32
    bi_attention_weighted_sum_f32
    bi_rmsnorm_f32
)

CLANG="${CLANGXX:-}"
if [[ -z "$CLANG" ]]; then
    for candidate in \
        /opt/homebrew/opt/llvm/bin/clang++ \
        /opt/homebrew/opt/llvm@20/bin/clang++ \
        /opt/homebrew/opt/llvm@19/bin/clang++ \
        /usr/bin/clang++ \
        clang++; do
        if command -v "$candidate" >/dev/null 2>&1; then
            CLANG="$candidate"
            break
        fi
    done
fi
if [[ -z "$CLANG" ]]; then
    echo "error: no clang++ found (set CLANGXX)" >&2
    exit 1
fi

OUT_DIR="${1:-}"
if [[ -n "$OUT_DIR" ]]; then
    mkdir -p "$OUT_DIR"
    WORK="$OUT_DIR"
else
    WORK="$(mktemp -d)"
    trap 'rm -rf "$WORK"' EXIT
fi
STUBS="$WORK/stubs"
mkdir -p "$STUBS/hip"

cat > "$STUBS/cuda_runtime.h" <<'HEADER'
#ifndef BITINF_STUB_CUDA_RUNTIME_H
#define BITINF_STUB_CUDA_RUNTIME_H
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
struct dim3 { unsigned int x, y, z; };
extern __device__ const dim3 threadIdx;
extern __device__ const dim3 blockIdx;
extern __device__ const dim3 blockDim;
extern "C" __device__ float fmaxf(float, float);
extern "C" __device__ float expf(float);
extern "C" __device__ float rsqrtf(float);
extern "C" __device__ float sqrtf(float);
extern "C" __device__ unsigned int __float_as_uint(float);
extern "C" __device__ float __uint_as_float(unsigned int);
extern "C" __device__ float __fadd_rn(float, float);
extern "C" __device__ float __fmul_rn(float, float);
extern "C" __device__ int isfinite(float);
extern "C" __device__ int __syncthreads_or(int);
extern "C" __device__ int __shfl_down_sync(unsigned, int, int);
#endif
HEADER

cat > "$STUBS/cuda.h" <<'HEADER'
#ifndef BITINF_STUB_CUDA_H
#define BITINF_STUB_CUDA_H
#include <stddef.h>
typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef unsigned long long CUdeviceptr;
#define CUDA_SUCCESS 0
extern "C" {
CUresult cuInit(unsigned int flags);
CUresult cuDeviceGet(CUdevice *device, int ordinal);
CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev);
CUresult cuDevicePrimaryCtxRelease(CUdevice dev);
CUresult cuCtxSetCurrent(CUcontext ctx);
CUresult cuCtxSynchronize(void);
CUresult cuModuleLoadData(CUmodule *module, const void *image);
CUresult cuModuleUnload(CUmodule hmod);
CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name);
CUresult cuMemAlloc(CUdeviceptr *dptr, size_t bytesize);
CUresult cuMemFree(CUdeviceptr dptr);
CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount);
CUresult cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount);
CUresult cuLaunchKernel(CUfunction f, unsigned int gridDimX, unsigned int gridDimY,
                        unsigned int gridDimZ, unsigned int blockDimX,
                        unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int sharedMemBytes, void *hStream,
                        void **kernelParams, void **extra);
CUresult cuGetErrorString(CUresult error, const char **pStr);
}
#endif
HEADER

cat > "$STUBS/hip/hip_runtime.h" <<'HEADER'
#ifndef BITINF_STUB_HIP_RUNTIME_H
#define BITINF_STUB_HIP_RUNTIME_H
#include <stddef.h>
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
struct dim3 { unsigned int x, y, z; };
extern __device__ const dim3 threadIdx;
extern __device__ const dim3 blockIdx;
extern __device__ const dim3 blockDim;
typedef int hipError_t;
typedef void *hipModule_t;
typedef void *hipFunction_t;
typedef void *hipStream_t;
#define hipSuccess 0
typedef enum hipMemcpyKind {
    hipMemcpyHostToHost = 0,
    hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2,
    hipMemcpyDeviceToDevice = 3,
    hipMemcpyDefault = 4
} hipMemcpyKind;
extern "C" {
hipError_t hipInit(unsigned int flags);
hipError_t hipModuleLoadData(hipModule_t *module, const void *image);
hipError_t hipModuleUnload(hipModule_t module);
hipError_t hipModuleGetFunction(hipFunction_t *function, hipModule_t module,
                                const char *kernName);
hipError_t hipMalloc(void **ptr, size_t size);
hipError_t hipFree(void *ptr);
hipError_t hipMemcpy(void *dst, const void *src, size_t sizeBytes,
                     hipMemcpyKind kind);
hipError_t hipModuleLaunchKernel(hipFunction_t f, unsigned int gridDimX,
                                 unsigned int gridDimY, unsigned int gridDimZ,
                                 unsigned int blockDimX, unsigned int blockDimY,
                                 unsigned int blockDimZ, unsigned int sharedMemBytes,
                                 hipStream_t stream, void **kernelParams, void **extra);
hipError_t hipDeviceSynchronize(void);
const char *hipGetErrorString(hipError_t error);
}
extern "C" __device__ void __syncthreads(void);
extern "C" __device__ float fmaxf(float, float);
extern "C" __device__ float expf(float);
extern "C" __device__ float rsqrtf(float);
extern "C" __device__ float sqrtf(float);
extern "C" __device__ unsigned int __float_as_uint(float);
extern "C" __device__ float __uint_as_float(unsigned int);
extern "C" __device__ float __fadd_rn(float, float);
extern "C" __device__ float __fmul_rn(float, float);
extern "C" __device__ int isfinite(float);
extern "C" __device__ int __syncthreads_or(int);
extern "C" __device__ int __shfl_down_sync(unsigned, int, int);
#endif
HEADER

CUDA_ARCH="${CUDA_ARCH:-sm_80}"
HIP_ARCH="${HIP_ARCH:-gfx90a}"
echo "clang++: $("$CLANG" --version | head -1)"
echo "CUDA_ARCH=$CUDA_ARCH HIP_ARCH=$HIP_ARCH OUT_DIR=$WORK"

echo "== CUDA host syntax"
"$CLANG" -x cuda --cuda-host-only -nocudainc -nocudalib \
    -I "$STUBS" -fsyntax-only "$CUDA_SRC"

echo "== CUDA device PTX"
"$CLANG" -x cuda --cuda-device-only --cuda-gpu-arch="$CUDA_ARCH" \
    -nocudainc -nocudalib -I "$STUBS" -S -o "$WORK/kernels.ptx" "$CUDA_SRC"

echo "== HIP host syntax"
"$CLANG" -x hip -nogpuinc -nogpulib \
    -I "$STUBS" -fsyntax-only "$HIP_SRC"

echo "== HIP device assembly"
"$CLANG" -x hip --cuda-device-only --offload-arch="$HIP_ARCH" \
    -nogpuinc -nogpulib -I "$STUBS" -S -o "$WORK/kernels.hip.s" "$HIP_SRC"

for name in "${KERNELS[@]}"; do
    grep -qE "\.visible \.entry ${name}\(" "$WORK/kernels.ptx" \
        || { echo "error: $name missing from PTX" >&2; exit 1; }
    grep -qE "\.globl[[:space:]]+${name}\b" "$WORK/kernels.hip.s" \
        || { echo "error: $name missing from HIP assembly" >&2; exit 1; }
done
echo "validated ${#KERNELS[@]} CUDA PTX entries and ${#KERNELS[@]} HIP assembly symbols"
ls -l "$WORK/kernels.ptx" "$WORK/kernels.hip.s"

if command -v nvcc >/dev/null 2>&1; then
    echo "== optional real nvcc compile"
    nvcc -arch="$CUDA_ARCH" -ptx "$CUDA_SRC" -o "$WORK/kernels_nvcc.ptx"
    nvcc -arch="$CUDA_ARCH" -c "$CUDA_SRC" -o "$WORK/kernels_nvcc.o"
    if [[ -d /usr/local/cuda/lib64/stubs ]]; then
        nvcc -arch="$CUDA_ARCH" -shared -Xcompiler -fPIC "$CUDA_SRC" \
            -L/usr/local/cuda/lib64/stubs -lcuda -o "$WORK/libbitinf_cuda_launch.so"
    else
        nvcc -arch="$CUDA_ARCH" -shared -Xcompiler -fPIC "$CUDA_SRC" \
            -lcuda -o "$WORK/libbitinf_cuda_launch.so"
    fi
fi
if command -v hipcc >/dev/null 2>&1; then
    echo "== optional real hipcc compile"
    hipcc --offload-arch="$HIP_ARCH" -c "$HIP_SRC" -o "$WORK/kernels_hipcc.o"
    hipcc --offload-arch="$HIP_ARCH" -shared -fPIC "$HIP_SRC" \
        -o "$WORK/libbitinf_hip_launch.so"
fi
