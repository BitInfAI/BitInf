// BitInf HIP kernel groundwork.
//
// Status: device kernels are statically compile-checked with clang 19 in HIP
// device mode (`--cuda-device-only --offload-arch=gfx90a`) to AMDGPU assembly
// using minimal stub runtime headers (see scripts/check-gpu-kernels.sh).
// Host-side C ABI launchers below use the HIP runtime/module API to load an
// HSACO module, allocate device memory, copy buffers, launch each kernel, and
// copy results back; they are syntax-checked with stub HIP headers and were not
// built/run with hipcc or a GPU on the development host (macOS arm64). Build
// them with scripts/build-gpu-launchers.sh (hipcc -shared, --genco HSACO, and
// object output).
//
// Conventions:
// * Dense row-major contiguous F32 buffers; shapes are validated on the host.
// * GEMV: one thread per matrix row, ascending column accumulation.
// * Matmul: 16x16 threadgroups, shared-memory tiling, ascending k accumulation.
// * Softmax: one block per vector, launch with a power-of-two blockDim.x
//   (recommended 256) and dynamic shared memory blockDim.x * sizeof(float).
// * Attention: single-head scaled dot product over query [Q, D], key/value
//   [K, D], output [Q, D]. Causal mode requires Q <= K; query q attends keys
//   0..=(K - Q + q) (same past-offset rule used by the Rust CPU reference).
//   Launch scores kernel with one thread per query row, then weighted-sum
//   kernel with one thread per output element; softmax itself runs inside the
//   scores kernel (one thread per query row), using a scores scratch buffer.
// * RMSNorm: one block per vector, power-of-two blockDim.x (recommended 256)
//   and dynamic shared memory blockDim.x * sizeof(float).

#include <hip/hip_runtime.h>

extern "C" __global__ void bi_gemv_f32(
    const float *matrix,
    const float *vector,
    float *out,
    int rows,
    int cols)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    float acc = 0.0f;
    const float *row_values = matrix + (long long)row * cols;
    for (int col = 0; col < cols; ++col) {
        acc += row_values[col] * vector[col];
    }
    out[row] = acc;
}

extern "C" __global__ void bi_matmul_f32(
    const float *lhs,
    const float *rhs,
    float *out,
    int rows,
    int inner,
    int cols)
{
    __shared__ float tile_lhs[16][16];
    __shared__ float tile_rhs[16][16];
    int local_x = threadIdx.x;
    int local_y = threadIdx.y;
    int row = blockIdx.y * 16 + local_y;
    int col = blockIdx.x * 16 + local_x;
    float acc = 0.0f;
    for (int k_base = 0; k_base < inner; k_base += 16) {
        int lhs_col = k_base + local_x;
        tile_lhs[local_y][local_x] = (row < rows && lhs_col < inner)
            ? lhs[(long long)row * inner + lhs_col]
            : 0.0f;
        int rhs_row = k_base + local_y;
        tile_rhs[local_y][local_x] = (rhs_row < inner && col < cols)
            ? rhs[(long long)rhs_row * cols + col]
            : 0.0f;
        __syncthreads();
        for (int kk = 0; kk < 16; ++kk) {
            acc += tile_lhs[local_y][kk] * tile_rhs[kk][local_x];
        }
        __syncthreads();
    }
    if (row < rows && col < cols) {
        out[(long long)row * cols + col] = acc;
    }
}

extern "C" __global__ void bi_softmax_f32(
    const float *input,
    float *out,
    int n)
{
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    float local_max = -3.402823466e+38F;
    for (int i = tid; i < n; i += blockDim.x) {
        local_max = fmaxf(local_max, input[i]);
    }
    shared[tid] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] = fmaxf(shared[tid], shared[tid + stride]);
        }
        __syncthreads();
    }
    float max_value = shared[0];
    float local_sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        local_sum += expf(input[i] - max_value);
    }
    shared[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    float inv_sum = 1.0f / shared[0];
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = expf(input[i] - max_value) * inv_sum;
    }
}

extern "C" __global__ void bi_attention_scores_softmax_f32(
    const float *query,
    const float *key,
    float *scores,
    int n_queries,
    int n_keys,
    int head_dim,
    float scale,
    int causal)
{
    int qi = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= n_queries) {
        return;
    }
    const float *qrow = query + (long long)qi * head_dim;
    float *srow = scores + (long long)qi * n_keys;
    int allowed = causal ? (n_keys - n_queries + qi + 1) : n_keys;
    float max_score = -3.402823466e+38F;
    for (int k = 0; k < allowed; ++k) {
        const float *krow = key + (long long)k * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += qrow[d] * krow[d];
        }
        float score = dot * scale;
        srow[k] = score;
        max_score = fmaxf(max_score, score);
    }
    float sum = 0.0f;
    for (int k = 0; k < allowed; ++k) {
        float e = expf(srow[k] - max_score);
        srow[k] = e;
        sum += e;
    }
    float inv_sum = 1.0f / sum;
    for (int k = 0; k < allowed; ++k) {
        srow[k] *= inv_sum;
    }
    for (int k = allowed; k < n_keys; ++k) {
        srow[k] = 0.0f;
    }
}

extern "C" __global__ void bi_attention_weighted_sum_f32(
    const float *scores,
    const float *value,
    float *out,
    int n_queries,
    int n_keys,
    int head_dim)
{
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n_queries * head_dim;
    if (gid >= total) {
        return;
    }
    int qi = (int)(gid / head_dim);
    int d = (int)(gid % head_dim);
    const float *srow = scores + (long long)qi * n_keys;
    float acc = 0.0f;
    for (int k = 0; k < n_keys; ++k) {
        acc += srow[k] * value[(long long)k * head_dim + d];
    }
    out[gid] = acc;
}

extern "C" __global__ void bi_rmsnorm_f32(
    const float *input,
    const float *weight,
    float *out,
    int n,
    float eps)
{
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    float local_sum_sq = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float value = input[i];
        local_sum_sq += value * value;
    }
    shared[tid] = local_sum_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    float inv_rms = rsqrtf(shared[0] / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = input[i] * inv_rms * weight[i];
    }
}

#if !defined(__HIP_DEVICE_COMPILE__)
// Host-side C ABI launchers (HIP runtime/module API).
//
// Build a shared library from this file with ROCm (for example
// `hipcc -shared -fPIC kernels.hip -o libbitinf_hip_launch.so`) and compile the
// device code to an HSACO code object. The Rust dynamic loader dlopens
// libamdhip64 and the launcher library, reads the HSACO image, calls
// bi_hip_load_module once, then invokes the per-operation functions below.
// Every function returns 0 on success or a negative BI_LAUNCH_ERR_* code and
// writes a NUL-terminated diagnostic into errbuf. State is process-global;
// callers serialize load/unload with launches.

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define BI_LAUNCH_OK 0
#define BI_LAUNCH_ERR_INVALID -1
#define BI_LAUNCH_ERR_NOT_LOADED -2
#define BI_LAUNCH_ERR_DRIVER -3
#define BI_LAUNCH_ERR_ALLOC -4
#define BI_LAUNCH_ERR_SHAPE -5

namespace {
struct BiHipState {
    hipModule_t module;
    hipFunction_t gemv;
    hipFunction_t matmul;
    hipFunction_t softmax;
    hipFunction_t attention_scores;
    hipFunction_t attention_weighted;
    hipFunction_t rmsnorm;
};

BiHipState bi_hip_state = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};

int bi_hip_message(char *errbuf, size_t errlen, int code, const char *message) {
    if (errbuf != nullptr && errlen > 0) {
        snprintf(errbuf, errlen, "%s", message);
    }
    return code;
}

int bi_hip_driver_error(char *errbuf, size_t errlen, int code, const char *what, hipError_t result) {
    const char *message = hipGetErrorString(result);
    if (message == nullptr) {
        message = "unknown HIP error";
    }
    if (errbuf != nullptr && errlen > 0) {
        snprintf(errbuf, errlen, "%s: %s (code %d)", what, message, (int)result);
    }
    return code;
}

void bi_hip_reset_functions() {
    bi_hip_state.gemv = nullptr;
    bi_hip_state.matmul = nullptr;
    bi_hip_state.softmax = nullptr;
    bi_hip_state.attention_scores = nullptr;
    bi_hip_state.attention_weighted = nullptr;
    bi_hip_state.rmsnorm = nullptr;
}

int bi_hip_alloc_and_copy(void **device_ptr, const void *host_ptr, size_t bytes,
                          const char *what, char *errbuf, size_t errlen) {
    hipError_t result = hipMalloc(device_ptr, bytes);
    if (result != hipSuccess) {
        return bi_hip_driver_error(errbuf, errlen, BI_LAUNCH_ERR_ALLOC, what, result);
    }
    result = hipMemcpy(*device_ptr, host_ptr, bytes, hipMemcpyHostToDevice);
    if (result != hipSuccess) {
        hipFree(*device_ptr);
        *device_ptr = nullptr;
        return bi_hip_driver_error(errbuf, errlen, BI_LAUNCH_ERR_DRIVER, what, result);
    }
    return BI_LAUNCH_OK;
}

int bi_hip_alloc_device(void **device_ptr, size_t bytes, const char *what,
                        char *errbuf, size_t errlen) {
    hipError_t result = hipMalloc(device_ptr, bytes);
    if (result != hipSuccess) {
        return bi_hip_driver_error(errbuf, errlen, BI_LAUNCH_ERR_ALLOC, what, result);
    }
    return BI_LAUNCH_OK;
}

int bi_hip_sync_and_read(void *device_ptr, void *host_ptr, size_t bytes,
                         const char *what, char *errbuf, size_t errlen) {
    hipError_t result = hipDeviceSynchronize();
    if (result != hipSuccess) {
        return bi_hip_driver_error(errbuf, errlen, BI_LAUNCH_ERR_DRIVER, what, result);
    }
    result = hipMemcpy(host_ptr, device_ptr, bytes, hipMemcpyDeviceToHost);
    if (result != hipSuccess) {
        return bi_hip_driver_error(errbuf, errlen, BI_LAUNCH_ERR_DRIVER, what, result);
    }
    return BI_LAUNCH_OK;
}
}  // namespace

extern "C" void bi_hip_unload_module(void);

extern "C" int bi_hip_load_module(const void *image, char *errbuf, size_t errlen) {
    if (image == nullptr) {
        return bi_hip_message(errbuf, errlen, BI_LAUNCH_ERR_INVALID, "bi_hip_load_module: null image");
    }
    if (bi_hip_state.module != nullptr) {
        bi_hip_unload_module();
    }
    hipError_t result = hipInit(0);
    if (result != hipSuccess) {
        return bi_hip_driver_error(errbuf, errlen, BI_LAUNCH_ERR_DRIVER, "hipInit", result);
    }
    result = hipModuleLoadData(&bi_hip_state.module, image);
    if (result != hipSuccess) {
        bi_hip_state.module = nullptr;
        return bi_hip_driver_error(errbuf, errlen, BI_LAUNCH_ERR_DRIVER, "hipModuleLoadData", result);
    }
    const char *names[6] = {
        "bi_gemv_f32",
        "bi_matmul_f32",
        "bi_softmax_f32",
        "bi_attention_scores_softmax_f32",
        "bi_attention_weighted_sum_f32",
        "bi_rmsnorm_f32",
    };
    hipFunction_t *slots[6] = {
        &bi_hip_state.gemv,
        &bi_hip_state.matmul,
        &bi_hip_state.softmax,
        &bi_hip_state.attention_scores,
        &bi_hip_state.attention_weighted,
        &bi_hip_state.rmsnorm,
    };
    for (int i = 0; i < 6; ++i) {
        result = hipModuleGetFunction(slots[i], bi_hip_state.module, names[i]);
        if (result != hipSuccess) {
            for (int j = 0; j < 6; ++j) {
                *slots[j] = nullptr;
            }
            hipModuleUnload(bi_hip_state.module);
            bi_hip_state.module = nullptr;
            return bi_hip_driver_error(errbuf, errlen, BI_LAUNCH_ERR_DRIVER, names[i], result);
        }
    }
    return BI_LAUNCH_OK;
}

extern "C" void bi_hip_unload_module(void) {
    if (bi_hip_state.module != nullptr) {
        hipModuleUnload(bi_hip_state.module);
        bi_hip_state.module = nullptr;
    }
    bi_hip_reset_functions();
}

extern "C" int bi_hip_gemv_f32(const float *matrix, const float *vector, float *out,
                               int rows, int cols, char *errbuf, size_t errlen) {
    if (bi_hip_state.gemv == nullptr) {
        return bi_hip_message(errbuf, errlen, BI_LAUNCH_ERR_NOT_LOADED, "HIP module is not loaded");
    }
    if (matrix == nullptr || vector == nullptr || out == nullptr || rows <= 0 || cols <= 0) {
        return bi_hip_message(errbuf, errlen, BI_LAUNCH_ERR_INVALID, "bi_hip_gemv_f32: invalid buffer or shape");
    }
    const size_t matrix_bytes = (size_t)rows * (size_t)cols * sizeof(float);
    const size_t vector_bytes = (size_t)cols * sizeof(float);
    const size_t out_bytes = (size_t)rows * sizeof(float);
    void *d_matrix = nullptr, *d_vector = nullptr, *d_out = nullptr;
    int status = bi_hip_alloc_and_copy(&d_matrix, matrix, matrix_bytes, "hipMemcpy(matrix)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) return status;
    status = bi_hip_alloc_and_copy(&d_vector, vector, vector_bytes, "hipMemcpy(vector)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) { hipFree(d_matrix); return status; }
    status = bi_hip_alloc_and_copy(&d_out, out, out_bytes, "hipMemcpy(out)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) { hipFree(d_matrix); hipFree(d_vector); return status; }
    void *params[] = {&d_matrix, &d_vector, &d_out, &rows, &cols};
    hipError_t result = hipModuleLaunchKernel(bi_hip_state.gemv,
                                              (unsigned int)(((long long)rows + 255) / 256), 1, 1,
                                              256, 1, 1, 0, nullptr, params, nullptr);
    if (result != hipSuccess) {
        status = bi_hip_driver_error(errbuf, errlen, BI_LAUNCH_ERR_DRIVER, "hipModuleLaunchKernel(gemv)", result);
    } else {
        status = bi_hip_sync_and_read(d_out, out, out_bytes, "gemv", errbuf, errlen);
    }
    hipFree(d_matrix);
    hipFree(d_vector);
    hipFree(d_out);
    return status;
}

extern "C" int bi_hip_matmul_f32(const float *lhs, const float *rhs, float *out,
                                 int rows, int inner, int cols, char *errbuf, size_t errlen) {
    if (bi_hip_state.matmul == nullptr) {
        return bi_hip_message(errbuf, errlen, BI_LAUNCH_ERR_NOT_LOADED, "HIP module is not loaded");
    }
    if (lhs == nullptr || rhs == nullptr || out == nullptr || rows <= 0 || inner <= 0 || cols <= 0) {
        return bi_hip_message(errbuf, errlen, BI_LAUNCH_ERR_INVALID, "bi_hip_matmul_f32: invalid buffer or shape");
    }
    const size_t lhs_bytes = (size_t)rows * (size_t)inner * sizeof(float);
    const size_t rhs_bytes = (size_t)inner * (size_t)cols * sizeof(float);
    const size_t out_bytes = (size_t)rows * (size_t)cols * sizeof(float);
    void *d_lhs = nullptr, *d_rhs = nullptr, *d_out = nullptr;
    int status = bi_hip_alloc_and_copy(&d_lhs, lhs, lhs_bytes, "hipMemcpy(lhs)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) return status;
    status = bi_hip_alloc_and_copy(&d_rhs, rhs, rhs_bytes, "hipMemcpy(rhs)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) { hipFree(d_lhs); return status; }
    status = bi_hip_alloc_and_copy(&d_out, out, out_bytes, "hipMemcpy(out)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) { hipFree(d_lhs); hipFree(d_rhs); return status; }
    void *params[] = {&d_lhs, &d_rhs, &d_out, &rows, &inner, &cols};
    unsigned int grid_x = (unsigned int)(((long long)cols + 15) / 16);
    unsigned int grid_y = (unsigned int)(((long long)rows + 15) / 16);
    hipError_t result = hipModuleLaunchKernel(bi_hip_state.matmul, grid_x, grid_y, 1, 16, 16, 1, 0, nullptr, params, nullptr);
    if (result != hipSuccess) {
        status = bi_hip_driver_error(errbuf, errlen, BI_LAUNCH_ERR_DRIVER, "hipModuleLaunchKernel(matmul)", result);
    } else {
        status = bi_hip_sync_and_read(d_out, out, out_bytes, "matmul", errbuf, errlen);
    }
    hipFree(d_lhs);
    hipFree(d_rhs);
    hipFree(d_out);
    return status;
}

extern "C" int bi_hip_softmax_f32(const float *input, float *out, int n, char *errbuf, size_t errlen) {
    if (bi_hip_state.softmax == nullptr) {
        return bi_hip_message(errbuf, errlen, BI_LAUNCH_ERR_NOT_LOADED, "HIP module is not loaded");
    }
    if (input == nullptr || out == nullptr || n <= 0) {
        return bi_hip_message(errbuf, errlen, BI_LAUNCH_ERR_INVALID, "bi_hip_softmax_f32: invalid buffer or shape");
    }
    const size_t bytes = (size_t)n * sizeof(float);
    void *d_input = nullptr, *d_out = nullptr;
    int status = bi_hip_alloc_and_copy(&d_input, input, bytes, "hipMemcpy(input)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) return status;
    status = bi_hip_alloc_and_copy(&d_out, out, bytes, "hipMemcpy(out)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) { hipFree(d_input); return status; }
    void *params[] = {&d_input, &d_out, &n};
    hipError_t result = hipModuleLaunchKernel(bi_hip_state.softmax, 1, 1, 1, 256, 1, 1, 256 * sizeof(float), nullptr, params, nullptr);
    if (result != hipSuccess) {
        status = bi_hip_driver_error(errbuf, errlen, BI_LAUNCH_ERR_DRIVER, "hipModuleLaunchKernel(softmax)", result);
    } else {
        status = bi_hip_sync_and_read(d_out, out, bytes, "softmax", errbuf, errlen);
    }
    hipFree(d_input);
    hipFree(d_out);
    return status;
}

extern "C" int bi_hip_attention_f32(const float *query, const float *key, const float *value,
                                    float *out, int n_queries, int n_keys, int head_dim,
                                    float scale, int causal, char *errbuf, size_t errlen) {
    if (bi_hip_state.attention_scores == nullptr || bi_hip_state.attention_weighted == nullptr) {
        return bi_hip_message(errbuf, errlen, BI_LAUNCH_ERR_NOT_LOADED, "HIP module is not loaded");
    }
    if (query == nullptr || key == nullptr || value == nullptr || out == nullptr ||
        n_queries <= 0 || n_keys <= 0 || head_dim <= 0 || (causal != 0 && n_queries > n_keys)) {
        return bi_hip_message(errbuf, errlen, BI_LAUNCH_ERR_INVALID, "bi_hip_attention_f32: invalid buffer or shape");
    }
    const size_t q_bytes = (size_t)n_queries * (size_t)head_dim * sizeof(float);
    const size_t kv_bytes = (size_t)n_keys * (size_t)head_dim * sizeof(float);
    const size_t scores_bytes = (size_t)n_queries * (size_t)n_keys * sizeof(float);
    void *d_query = nullptr, *d_key = nullptr, *d_value = nullptr, *d_scores = nullptr, *d_out = nullptr;
    int status = bi_hip_alloc_and_copy(&d_query, query, q_bytes, "hipMemcpy(query)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) return status;
    status = bi_hip_alloc_and_copy(&d_key, key, kv_bytes, "hipMemcpy(key)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) { hipFree(d_query); return status; }
    status = bi_hip_alloc_and_copy(&d_value, value, kv_bytes, "hipMemcpy(value)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) { hipFree(d_query); hipFree(d_key); return status; }
    status = bi_hip_alloc_device(&d_scores, scores_bytes, "hipMalloc(scores)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) { hipFree(d_query); hipFree(d_key); hipFree(d_value); return status; }
    status = bi_hip_alloc_and_copy(&d_out, out, q_bytes, "hipMemcpy(out)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) { hipFree(d_query); hipFree(d_key); hipFree(d_value); hipFree(d_scores); return status; }
    void *scores_params[] = {&d_query, &d_key, &d_scores, &n_queries, &n_keys, &head_dim, &scale, &causal};
    hipError_t result = hipModuleLaunchKernel(bi_hip_state.attention_scores,
                                              (unsigned int)(((long long)n_queries + 255) / 256), 1, 1,
                                              256, 1, 1, 0, nullptr, scores_params, nullptr);
    if (result != hipSuccess) {
        status = bi_hip_driver_error(errbuf, errlen, BI_LAUNCH_ERR_DRIVER, "hipModuleLaunchKernel(attention_scores)", result);
    } else {
        const long long out_elements = (long long)n_queries * (long long)head_dim;
        void *weighted_params[] = {&d_scores, &d_value, &d_out, &n_queries, &n_keys, &head_dim};
        result = hipModuleLaunchKernel(bi_hip_state.attention_weighted,
                                       (unsigned int)((out_elements + 255) / 256), 1, 1,
                                       256, 1, 1, 0, nullptr, weighted_params, nullptr);
        if (result != hipSuccess) {
            status = bi_hip_driver_error(errbuf, errlen, BI_LAUNCH_ERR_DRIVER, "hipModuleLaunchKernel(attention_weighted)", result);
        } else {
            status = bi_hip_sync_and_read(d_out, out, q_bytes, "attention", errbuf, errlen);
        }
    }
    hipFree(d_query);
    hipFree(d_key);
    hipFree(d_value);
    hipFree(d_scores);
    hipFree(d_out);
    return status;
}

extern "C" int bi_hip_rms_norm_f32(const float *input, const float *weight, float *out,
                                   int n, float eps, char *errbuf, size_t errlen) {
    if (bi_hip_state.rmsnorm == nullptr) {
        return bi_hip_message(errbuf, errlen, BI_LAUNCH_ERR_NOT_LOADED, "HIP module is not loaded");
    }
    if (input == nullptr || weight == nullptr || out == nullptr || n <= 0) {
        return bi_hip_message(errbuf, errlen, BI_LAUNCH_ERR_INVALID, "bi_hip_rms_norm_f32: invalid buffer or shape");
    }
    const size_t bytes = (size_t)n * sizeof(float);
    void *d_input = nullptr, *d_weight = nullptr, *d_out = nullptr;
    int status = bi_hip_alloc_and_copy(&d_input, input, bytes, "hipMemcpy(input)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) return status;
    status = bi_hip_alloc_and_copy(&d_weight, weight, bytes, "hipMemcpy(weight)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) { hipFree(d_input); return status; }
    status = bi_hip_alloc_and_copy(&d_out, out, bytes, "hipMemcpy(out)", errbuf, errlen);
    if (status != BI_LAUNCH_OK) { hipFree(d_input); hipFree(d_weight); return status; }
    void *params[] = {&d_input, &d_weight, &d_out, &n, &eps};
    hipError_t result = hipModuleLaunchKernel(bi_hip_state.rmsnorm, 1, 1, 1, 256, 1, 1, 256 * sizeof(float), nullptr, params, nullptr);
    if (result != hipSuccess) {
        status = bi_hip_driver_error(errbuf, errlen, BI_LAUNCH_ERR_DRIVER, "hipModuleLaunchKernel(rmsnorm)", result);
    } else {
        status = bi_hip_sync_and_read(d_out, out, bytes, "rmsnorm", errbuf, errlen);
    }
    hipFree(d_input);
    hipFree(d_weight);
    hipFree(d_out);
    return status;
}
#endif  // __HIP_DEVICE_COMPILE__
