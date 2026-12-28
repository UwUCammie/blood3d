// Native AMD RDNA 3 (gfx1100, Wave32) Pure-ROCm GPU Inference Runtime & Kernels
// Replaces Python + PyTorch + CUDA + cuDNN + Triton completely for Blood3D!
// Compiled with:
//   hipcc --offload-arch=gfx1100 -O3 -fPIC -shared rocm_infer_runtime.hip \
//     -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lhipblas -o libblood_rocm_infer.so

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hipblas/hipblas.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <mutex>

static std::mutex g_rt_mu;
static bool g_inited = false;
static hipStream_t g_compute_stream = nullptr;
static hipStream_t g_copy_stream = nullptr;
static hipblasHandle_t g_hipblas = nullptr;
static void* g_scratch_buf = nullptr;
static size_t g_scratch_bytes = 0;
static void* g_lora_scratch = nullptr;
static size_t g_lora_scratch_bytes = 0;
static void* g_sage_scratch = nullptr;
static size_t g_sage_scratch_bytes = 0;
static bool g_sage_logged = false;
static hipEvent_t g_slot_copy_done[2] = { nullptr, nullptr };
static hipEvent_t g_slot_comp_done[2] = { nullptr, nullptr };
static int32_t g_debug_flags = 0;

static void* ensure_sage_scratch(size_t need) {
    if (need <= g_sage_scratch_bytes && g_sage_scratch != nullptr) return g_sage_scratch;
    // Protect at least 1.0 GB free before allocating the ~200 MB SageAttention scratch
    // (the >= 3 GB desktop headroom floor is enforced cleanly by Flux2 single-block streaming!)
    size_t free_b = 0, tot_b = 0;
    if (hipMemGetInfo(&free_b, &tot_b) == hipSuccess) {
        size_t delta = (need > g_sage_scratch_bytes) ? (need - g_sage_scratch_bytes) : 0u;
        if (free_b < delta + 1024ull * 1024ull * 1024ull) return nullptr;
    }
    if (g_sage_scratch != nullptr) {
        (void)hipFree(g_sage_scratch);
        g_sage_scratch = nullptr;
        g_sage_scratch_bytes = 0;
    }
    if (hipMalloc(&g_sage_scratch, need) != hipSuccess) return nullptr;
    g_sage_scratch_bytes = need;
    fprintf(stderr, "[blood3d sage] Wave32 FULL-INT8 WMMA SageAttention active (scratch=%.1f MB)\n", (double)need / 1048576.0);
    return g_sage_scratch;
}

static void* ensure_scratch(size_t need) {
    if (need <= g_scratch_bytes && g_scratch_buf != nullptr) return g_scratch_buf;
    if (g_scratch_buf != nullptr) {
        (void)hipFree(g_scratch_buf);
        g_scratch_buf = nullptr;
        g_scratch_bytes = 0;
    }
    if (hipMalloc(&g_scratch_buf, need) != hipSuccess) return nullptr;
    g_scratch_bytes = need;
    return g_scratch_buf;
}

static inline void ensure_init_unlocked() {
    if (g_inited) return;
    (void)hipSetDevice(0);
    (void)hipStreamCreateWithFlags(&g_compute_stream, hipStreamNonBlocking);
    (void)hipStreamCreateWithFlags(&g_copy_stream, hipStreamNonBlocking);
    for (int i = 0; i < 2; ++i) {
        (void)hipEventCreateWithFlags(&g_slot_copy_done[i], hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g_slot_comp_done[i], hipEventDisableTiming);
    }
    (void)hipblasCreate(&g_hipblas);
    (void)hipblasSetStream(g_hipblas, g_compute_stream);
    const char* dbg = getenv("BLOOD3D_DEBUG_FLAGS");
    if (dbg) g_debug_flags = atoi(dbg);
    g_inited = true;
}

// ---------------------------------------------------------------------------
// Device conversion helpers (BF16 / FP16 / FP8 E4M3FN)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_dev(float v) {
    uint32_t bits = __float_as_uint(v);
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return (uint16_t)((bits + bias) >> 16);
}

__device__ __forceinline__ float f16_to_f32_dev(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

__device__ __forceinline__ uint16_t f32_to_f16_dev(float v) {
    __half h = __float2half_rn(v);
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

// Exact IEEE FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mantissa, no Inf, 0x7F/0xFF=NaN)
__device__ __forceinline__ float fp8_e4m3fn_to_f32_dev(uint8_t b) {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp = (b >> 3) & 0xFu;
    uint32_t man = b & 0x7u;
    if (exp == 0u) {
        if (man == 0u) return sign ? -0.0f : 0.0f;
        // Subnormal: (-1)^s * 2^(-6) * (man / 8) = man * 2^(-9)
        float v = ldexpf((float)man, -9);
        return sign ? -v : v;
    }
    if (exp == 15u && man == 7u) return 0.0f; // NaN -> 0 safe guard
    float v = ldexpf(1.0f + (float)man * 0.125f, (int)exp - 7);
    return sign ? -v : v;
}

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_tanh_dev(float x) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const float k = 0.7978845608028654f;
    float t = tanhf(k * (x + 0.044715f * x * x * x));
    return 0.5f * x * (1.0f + t);
}

// Regular Radix-4 Hadamard H_256 = H_4^{\otimes 4} / 16 (256 threads/block, Wave32 register butterflies!).
// Stages 0 (stride=1) & 1 (stride=4) execute 100% in Wave32 VGPR shuffles (0 LDS, 0 barriers);
// Stages 2 (stride=16) & 3 (stride=64) use 1 KB LDS -> 3x fewer barriers, bit-exact to comfy_kitchen!
__device__ __forceinline__ float hadamard_256_w32(float v, float* smem, int tid) {
    // Stage 0 (stride = 1, intra-wave): out[d] = 0.5*(x0+x1+x2+x3) - x[d^3]
    {
        float p = v + __shfl_xor(v, 1, 32);
        float s4 = p + __shfl_xor(p, 2, 32);
        v = 0.5f * s4 - __shfl_xor(v, 3, 32);
    }
    // Stage 1 (stride = 4, intra-wave): out[d] = 0.5*(x0+x1+x2+x3) - x[d^3]
    {
        float p = v + __shfl_xor(v, 4, 32);
        float s4 = p + __shfl_xor(p, 8, 32);
        v = 0.5f * s4 - __shfl_xor(v, 12, 32);
    }
    // Stage 2 (stride = 16, cross-wave via 1 KB LDS)
    smem[tid] = v;
    __syncthreads();
    {
        int d = (tid >> 4) & 3;
        int base = tid - (d << 4);
        float x0 = smem[base];
        float x1 = smem[base + 16];
        float x2 = smem[base + 32];
        float x3 = smem[base + 48];
        float s = 0.5f * (x0 + x1 + x2 + x3);
        v = (d == 0) ? (s - x3) : (d == 1) ? (s - x2) : (d == 2) ? (s - x1) : (s - x0);
    }
    __syncthreads();
    // Stage 3 (stride = 64, cross-wave via 1 KB LDS -> return in VGPR!)
    smem[tid] = v;
    __syncthreads();
    {
        int d = (tid >> 6) & 3;
        int base = tid - (d << 6);
        float x0 = smem[base];
        float x1 = smem[base + 64];
        float x2 = smem[base + 128];
        float x3 = smem[base + 192];
        float s = 0.5f * (x0 + x1 + x2 + x3);
        v = (d == 0) ? (s - x3) : (d == 1) ? (s - x2) : (d == 2) ? (s - x1) : (s - x0);
    }
    __syncthreads();
    return v;
}

__device__ __forceinline__ void hadamard_256_smem(float* smem, int tid) {
    smem[tid] = hadamard_256_w32(smem[tid], smem, tid);
}

// Block-wide sum/max reductions for 256 threads (8 Wave32s on gfx1100)
__device__ __forceinline__ float block_reduce_sum_256(float val, float* red_smem) {
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor(val, off, 32);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) red_smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? red_smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) wv += __shfl_xor(wv, off, 32);
        if (lane == 0) red_smem[0] = wv;
    }
    __syncthreads();
    return red_smem[0];
}

__device__ __forceinline__ float block_reduce_max_256(float val, float* red_smem) {
    for (int off = 16; off > 0; off >>= 1) val = fmaxf(val, __shfl_xor(val, off, 32));
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) red_smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? red_smem[lane] : -1e38f;
        for (int off = 4; off > 0; off >>= 1) wv = fmaxf(wv, __shfl_xor(wv, off, 32));
        if (lane == 0) red_smem[0] = wv;
    }
    __syncthreads();
    return red_smem[0];
}

// ---------------------------------------------------------------------------
// Elementwise, Cast & Conversion Kernels
// ---------------------------------------------------------------------------

__global__ void k_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_dev(src[i]);
}

__global__ void k_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_to_f32_dev(src[i]);
}

__global__ void k_f32_to_f16(const float* __restrict__ src, uint16_t* __restrict__ dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_f16_dev(src[i]);
}

__global__ void k_bf16_to_f16(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_f16_dev(bf16_to_f32_dev(src[i]));
}

__global__ void k_f16_to_bf16(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_dev(f16_to_f32_dev(src[i]));
}

__global__ void k_fp8_to_bf16_scaled(const uint8_t* __restrict__ src, uint16_t* __restrict__ dst, uint64_t n, float scale) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_dev(fp8_e4m3fn_to_f32_dev(src[i]) * scale);
}

__global__ void k_fill_f32(float* dst, uint64_t n, float val) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void k_fill_f16(uint16_t* dst, uint64_t n, uint16_t val) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void k_add_bias_bf16_simple(uint16_t* __restrict__ y, const uint16_t* __restrict__ bias, int32_t m, int32_t n) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)m * (uint64_t)n;
    if (idx < tot) {
        int32_t col = (int32_t)(idx % (uint64_t)n);
        y[idx] = f32_to_bf16_dev(bf16_to_f32_dev(y[idx]) + bf16_to_f32_dev(bias[col]));
    }
}

__global__ void k_add_bias_residual_bf16(
    uint16_t* __restrict__ y,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ res,
    const uint16_t* __restrict__ gate,
    int32_t rows, int32_t d
) {
    int32_t row = (int32_t)blockIdx.x;
    int32_t col = (int32_t)(blockIdx.y * blockDim.x + threadIdx.x);
    if (row >= rows || col >= d) return;
    uint64_t idx = (uint64_t)row * (uint64_t)d + (uint64_t)col;
    float v = bf16_to_f32_dev(y[idx]);
    if (bias != nullptr) v += bf16_to_f32_dev(bias[col]);
    if (gate != nullptr) v *= bf16_to_f32_dev(gate[col]);
    if (res != nullptr) v += bf16_to_f32_dev(res[idx]);
    y[idx] = f32_to_bf16_dev(v);
}

__global__ void k_add_bias_residual_f16(
    uint16_t* __restrict__ y,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ res,
    int64_t rows, int32_t d
) {
    int64_t row = (int64_t)blockIdx.x;
    int32_t col = (int32_t)(blockIdx.y * blockDim.x + threadIdx.x);
    if (row >= rows || col >= d) return;
    uint64_t idx = (uint64_t)row * (uint64_t)d + (uint64_t)col;
    float v = f16_to_f32_dev(y[idx]);
    if (bias != nullptr) v += f16_to_f32_dev(bias[col]);
    if (res != nullptr) v += f16_to_f32_dev(res[idx]);
    y[idx] = f32_to_f16_dev(v);
}

__global__ void k_gated_res_inplace_bf16(
    uint16_t* __restrict__ x,
    const uint16_t* __restrict__ y,
    const uint16_t* __restrict__ gate,
    int32_t rows, int32_t d
) {
    int32_t row = (int32_t)blockIdx.x;
    int32_t col = (int32_t)(blockIdx.y * blockDim.x + threadIdx.x);
    if (row >= rows || col >= d) return;
    uint64_t idx = (uint64_t)row * (uint64_t)d + (uint64_t)col;
    float g = (gate != nullptr) ? bf16_to_f32_dev(gate[col]) : 1.0f;
    x[idx] = f32_to_bf16_dev(bf16_to_f32_dev(x[idx]) + g * bf16_to_f32_dev(y[idx]));
}

__global__ void k_silu_mul_bf16(const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up, uint16_t* __restrict__ out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = bf16_to_f32_dev(gate[i]);
        float u = bf16_to_f32_dev(up[i]);
        out[i] = f32_to_bf16_dev(silu_dev(g) * u);
    }
}

__global__ void k_gelu_bf16(const uint16_t* __restrict__ x, uint16_t* __restrict__ out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_bf16_dev(gelu_tanh_dev(bf16_to_f32_dev(x[i])));
}

__global__ void k_silu_or_add_bcast_bf16(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ dst,
    int32_t rows, int32_t d, int32_t flags
) {
    int32_t row = (int32_t)blockIdx.x;
    int32_t col = (int32_t)(blockIdx.y * blockDim.x + threadIdx.x);
    if (row >= rows || col >= d) return;
    uint64_t idx = (uint64_t)row * (uint64_t)d + (uint64_t)col;
    float v = bf16_to_f32_dev(a[idx]);
    if (b != nullptr) {
        v += (flags & 2) ? bf16_to_f32_dev(b[col]) : bf16_to_f32_dev(b[idx]);
    }
    if (flags & 1) v = silu_dev(v);
    dst[idx] = f32_to_bf16_dev(v);
}

__global__ void k_embed_lookup_bf16(
    const int32_t* __restrict__ ids,
    const uint8_t* __restrict__ tbl,
    uint16_t* __restrict__ out,
    int32_t seq, int32_t d, int32_t is_fp8, float fp8_scale
) {
    int32_t s = (int32_t)blockIdx.x;
    int32_t col = (int32_t)(blockIdx.y * blockDim.x + threadIdx.x);
    if (s >= seq || col >= d) return;
    int64_t tok = (int64_t)ids[s];
    if (tok < 0) tok = 0;
    uint64_t dst_idx = (uint64_t)s * (uint64_t)d + (uint64_t)col;
    if (is_fp8) {
        uint8_t b = tbl[(uint64_t)tok * (uint64_t)d + (uint64_t)col];
        out[dst_idx] = f32_to_bf16_dev(fp8_e4m3fn_to_f32_dev(b) * fp8_scale);
    } else {
        const uint16_t* t16 = (const uint16_t*)tbl;
        out[dst_idx] = t16[(uint64_t)tok * (uint64_t)d + (uint64_t)col];
    }
}

__global__ void k_qwen_tap_pack_bf16(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int32_t seq, int32_t d, int32_t n_taps, int32_t tap_idx, int32_t interleave
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)seq * (uint64_t)d;
    if (idx >= tot) return;
    int32_t s = (int32_t)(idx / (uint64_t)d);
    int32_t h = (int32_t)(idx % (uint64_t)d);
    uint64_t out_idx;
    if (interleave) {
        out_idx = ((uint64_t)s * (uint64_t)d + (uint64_t)h) * (uint64_t)n_taps + (uint64_t)tap_idx;
    } else {
        out_idx = (uint64_t)s * (uint64_t)(d * n_taps) + (uint64_t)(tap_idx * d + h);
    }
    dst[out_idx] = src[idx];
}

// ---------------------------------------------------------------------------
// Norms: RMSNorm, LayerNorm, AdaLN, GroupNorm+SiLU
// ---------------------------------------------------------------------------

__global__ void k_rmsnorm_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ mod_scale,
    const uint16_t* __restrict__ mod_shift,
    uint16_t* __restrict__ out,
    int32_t rows, int32_t d, float eps
) {
    int32_t row = (int32_t)blockIdx.x;
    if (row >= rows) return;
    __shared__ float red[8];
    const uint16_t* xr = x + (uint64_t)row * (uint64_t)d;
    uint16_t* yr = out + (uint64_t)row * (uint64_t)d;
    float ss = 0.0f;
    for (int32_t c = threadIdx.x; c < d; c += blockDim.x) {
        float v = bf16_to_f32_dev(xr[c]);
        ss += v * v;
    }
    float total_ss = block_reduce_sum_256(ss, red);
    float rstd = rsqrtf(total_ss / (float)d + eps);
    for (int32_t c = threadIdx.x; c < d; c += blockDim.x) {
        float v = bf16_to_f32_dev(xr[c]) * rstd;
        if (w != nullptr) v *= bf16_to_f32_dev(w[c]);
        if (mod_scale != nullptr) v *= (1.0f + bf16_to_f32_dev(mod_scale[c]));
        if (mod_shift != nullptr) v += bf16_to_f32_dev(mod_shift[c]);
        yr[c] = f32_to_bf16_dev(v);
    }
}

__global__ void k_adaln_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ scale,
    const uint16_t* __restrict__ shift,
    uint16_t* __restrict__ out,
    int32_t rows, int32_t d, float eps
) {
    int32_t row = (int32_t)blockIdx.x;
    if (row >= rows) return;
    __shared__ float red[8];
    const uint16_t* xr = x + (uint64_t)row * (uint64_t)d;
    uint16_t* yr = out + (uint64_t)row * (uint64_t)d;
    float sum = 0.0f;
    for (int32_t c = threadIdx.x; c < d; c += blockDim.x) sum += bf16_to_f32_dev(xr[c]);
    float mean = block_reduce_sum_256(sum, red) / (float)d;
    float var_s = 0.0f;
    for (int32_t c = threadIdx.x; c < d; c += blockDim.x) {
        float diff = bf16_to_f32_dev(xr[c]) - mean;
        var_s += diff * diff;
    }
    float rstd = rsqrtf(block_reduce_sum_256(var_s, red) / (float)d + eps);
    for (int32_t c = threadIdx.x; c < d; c += blockDim.x) {
        float v = (bf16_to_f32_dev(xr[c]) - mean) * rstd;
        float sc = (scale != nullptr) ? (1.0f + bf16_to_f32_dev(scale[c])) : 1.0f;
        float sh = (shift != nullptr) ? bf16_to_f32_dev(shift[c]) : 0.0f;
        yr[c] = f32_to_bf16_dev(v * sc + sh);
    }
}

__global__ void k_groupnorm_silu_nhwc_f16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ gamma,
    const uint16_t* __restrict__ beta,
    uint16_t* __restrict__ out,
    int32_t batch, int32_t hw, int32_t c, int32_t groups, float eps, int32_t apply_silu
) {
    int32_t bg = (int32_t)blockIdx.x;
    int32_t b = bg / groups;
    int32_t g = bg % groups;
    if (b >= batch) return;
    int32_t cpg = c / groups;
    int32_t c0 = g * cpg;
    int64_t n_elems = (int64_t)hw * (int64_t)cpg;
    const uint16_t* xb = x + (uint64_t)b * (uint64_t)hw * (uint64_t)c;
    uint16_t* yb = out + (uint64_t)b * (uint64_t)hw * (uint64_t)c;
    __shared__ float red[8];

    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < n_elems; i += blockDim.x) {
        int32_t p = (int32_t)(i / cpg);
        int32_t lc = (int32_t)(i % cpg);
        sum += f16_to_f32_dev(xb[(uint64_t)p * c + c0 + lc]);
    }
    float mean = block_reduce_sum_256(sum, red) / (float)n_elems;

    float var_s = 0.0f;
    for (int64_t i = threadIdx.x; i < n_elems; i += blockDim.x) {
        int32_t p = (int32_t)(i / cpg);
        int32_t lc = (int32_t)(i % cpg);
        float diff = f16_to_f32_dev(xb[(uint64_t)p * c + c0 + lc]) - mean;
        var_s += diff * diff;
    }
    float rstd = rsqrtf(block_reduce_sum_256(var_s, red) / (float)n_elems + eps);

    for (int64_t i = threadIdx.x; i < n_elems; i += blockDim.x) {
        int32_t p = (int32_t)(i / cpg);
        int32_t lc = (int32_t)(i % cpg);
        int32_t ch = c0 + lc;
        uint64_t off = (uint64_t)p * c + ch;
        float v = (f16_to_f32_dev(xb[off]) - mean) * rstd;
        if (gamma != nullptr) v *= f16_to_f32_dev(gamma[ch]);
        if (beta != nullptr) v += f16_to_f32_dev(beta[ch]);
        if (apply_silu) v = silu_dev(v);
        yb[off] = f32_to_f16_dev(v);
    }
}

__global__ void k_groupnorm_silu_nhwc_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ gamma,
    const uint16_t* __restrict__ beta,
    uint16_t* __restrict__ out,
    int32_t batch, int32_t hw, int32_t c, int32_t groups, float eps, int32_t apply_silu
) {
    int32_t bg = (int32_t)blockIdx.x;
    int32_t b = bg / groups;
    int32_t g = bg % groups;
    if (b >= batch) return;
    int32_t cpg = c / groups;
    int32_t c0 = g * cpg;
    int64_t n_elems = (int64_t)hw * (int64_t)cpg;
    const uint16_t* xb = x + (uint64_t)b * (uint64_t)hw * (uint64_t)c;
    uint16_t* yb = out + (uint64_t)b * (uint64_t)hw * (uint64_t)c;
    __shared__ float red[8];

    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < n_elems; i += blockDim.x) {
        int32_t p = (int32_t)(i / cpg);
        int32_t lc = (int32_t)(i % cpg);
        sum += bf16_to_f32_dev(xb[(uint64_t)p * c + c0 + lc]);
    }
    float mean = block_reduce_sum_256(sum, red) / (float)n_elems;

    float var_s = 0.0f;
    for (int64_t i = threadIdx.x; i < n_elems; i += blockDim.x) {
        int32_t p = (int32_t)(i / cpg);
        int32_t lc = (int32_t)(i % cpg);
        float diff = bf16_to_f32_dev(xb[(uint64_t)p * c + c0 + lc]) - mean;
        var_s += diff * diff;
    }
    float rstd = rsqrtf(block_reduce_sum_256(var_s, red) / (float)n_elems + eps);

    for (int64_t i = threadIdx.x; i < n_elems; i += blockDim.x) {
        int32_t p = (int32_t)(i / cpg);
        int32_t lc = (int32_t)(i % cpg);
        int32_t ch = c0 + lc;
        uint64_t off = (uint64_t)p * c + ch;
        float v = (bf16_to_f32_dev(xb[off]) - mean) * rstd;
        if (gamma != nullptr) v *= bf16_to_f32_dev(gamma[ch]);
        if (beta != nullptr) v += bf16_to_f32_dev(beta[ch]);
        if (apply_silu) v = silu_dev(v);
        yb[off] = f32_to_bf16_dev(v);
    }
}

// ---------------------------------------------------------------------------
// Quantization: Rowwise INT8 + Fused ConvRot-256 Regular Radix-4 Hadamard INT8
// ---------------------------------------------------------------------------

__global__ void k_quant_bf16_to_i8_rowwise(
    const uint16_t* __restrict__ x,
    int8_t* __restrict__ q,
    float* __restrict__ row_scale,
    int32_t m, int32_t k, int32_t do_convrot
) {
    int32_t row = (int32_t)blockIdx.x;
    if (row >= m) return;
    const uint16_t* xr = x + (uint64_t)row * (uint64_t)k;
    int8_t* qr = q + (uint64_t)row * (uint64_t)k;
    __shared__ float smem[256];
    __shared__ float red[8];
    int tid = threadIdx.x;

    if (!do_convrot || (k & 255) != 0 || k > 16384) {
        float amax = 0.0f;
        for (int32_t c = tid; c < k; c += 256) amax = fmaxf(amax, fabsf(bf16_to_f32_dev(xr[c])));
        float rmax = block_reduce_max_256(amax, red);
        float sc = fmaxf(rmax / 127.0f, 1e-30f);
        if (tid == 0) row_scale[row] = sc;
        float inv = 1.0f / sc;
        for (int32_t c = tid; c < k; c += 256) {
            float v = bf16_to_f32_dev(xr[c]) * inv;
            qr[c] = (int8_t)lrintf(fmaxf(-127.0f, fminf(127.0f, v)));
        }
        return;
    }

    int ng = k >> 8;
    float reg[64];
    float amax = 0.0f;
    for (int g = 0; g < ng; ++g) {
        float v = hadamard_256_w32(bf16_to_f32_dev(xr[(g << 8) + tid]), smem, tid);
        reg[g] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    float rmax = block_reduce_max_256(amax, red);
    float sc = fmaxf(rmax / 127.0f, 1e-30f);
    if (tid == 0) row_scale[row] = sc;
    float inv = 1.0f / sc;
    for (int g = 0; g < ng; ++g) {
        float v = reg[g] * inv;
        qr[(g << 8) + tid] = (int8_t)lrintf(fmaxf(-127.0f, fminf(127.0f, v)));
    }
}

__global__ void k_adaln_to_i8_rowwise(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ scale,
    const uint16_t* __restrict__ shift,
    int8_t* __restrict__ q,
    float* __restrict__ row_scale,
    int32_t m, int32_t d, float eps, int32_t do_convrot
) {
    int32_t row = (int32_t)blockIdx.x;
    if (row >= m) return;
    const uint16_t* xr = x + (uint64_t)row * (uint64_t)d;
    int8_t* qr = q + (uint64_t)row * (uint64_t)d;
    __shared__ float smem[256];
    __shared__ float red[8];
    int tid = threadIdx.x;

    float sum = 0.0f;
    for (int32_t c = tid; c < d; c += 256) sum += bf16_to_f32_dev(xr[c]);
    float mean = block_reduce_sum_256(sum, red) / (float)d;
    float var_s = 0.0f;
    for (int32_t c = tid; c < d; c += 256) {
        float diff = bf16_to_f32_dev(xr[c]) - mean;
        var_s += diff * diff;
    }
    float rstd = rsqrtf(block_reduce_sum_256(var_s, red) / (float)d + eps);

    if (!do_convrot || (d & 255) != 0 || d > 16384) {
        float amax = 0.0f;
        for (int32_t c = tid; c < d; c += 256) {
            float v = (bf16_to_f32_dev(xr[c]) - mean) * rstd;
            if (scale != nullptr) v *= (1.0f + bf16_to_f32_dev(scale[c]));
            if (shift != nullptr) v += bf16_to_f32_dev(shift[c]);
            amax = fmaxf(amax, fabsf(v));
        }
        float rmax = block_reduce_max_256(amax, red);
        float sc = fmaxf(rmax / 127.0f, 1e-30f);
        if (tid == 0) row_scale[row] = sc;
        float inv = 1.0f / sc;
        for (int32_t c = tid; c < d; c += 256) {
            float v = (bf16_to_f32_dev(xr[c]) - mean) * rstd;
            if (scale != nullptr) v *= (1.0f + bf16_to_f32_dev(scale[c]));
            if (shift != nullptr) v += bf16_to_f32_dev(shift[c]);
            qr[c] = (int8_t)lrintf(fmaxf(-127.0f, fminf(127.0f, v * inv)));
        }
        return;
    }

    int ng = d >> 8;
    float reg[64];
    float amax = 0.0f;
    for (int g = 0; g < ng; ++g) {
        int c = (g << 8) + tid;
        float v = (bf16_to_f32_dev(xr[c]) - mean) * rstd;
        if (scale != nullptr) v *= (1.0f + bf16_to_f32_dev(scale[c]));
        if (shift != nullptr) v += bf16_to_f32_dev(shift[c]);
        float rv = hadamard_256_w32(v, smem, tid);
        reg[g] = rv;
        amax = fmaxf(amax, fabsf(rv));
    }
    float rmax = block_reduce_max_256(amax, red);
    float sc = fmaxf(rmax / 127.0f, 1e-30f);
    if (tid == 0) row_scale[row] = sc;
    float inv = 1.0f / sc;
    for (int g = 0; g < ng; ++g) {
        qr[(g << 8) + tid] = (int8_t)lrintf(fmaxf(-127.0f, fminf(127.0f, reg[g] * inv)));
    }
}

__global__ void k_swiglu_to_bf16(
    const uint16_t* __restrict__ attn,
    const uint16_t* __restrict__ mlp,
    uint16_t* __restrict__ out,
    int32_t m, int32_t d_attn, int32_t d_mlp, int32_t mlp_stride
) {
    int32_t row = (int32_t)blockIdx.x;
    int32_t col = (int32_t)(blockIdx.y * blockDim.x + threadIdx.x);
    int32_t tot = d_attn + d_mlp;
    if (row >= m || col >= tot) return;
    uint16_t* yr = out + (uint64_t)row * (uint64_t)tot;
    if (col < d_attn) {
        yr[col] = attn[(uint64_t)row * (uint64_t)d_attn + (uint64_t)col];
    } else {
        int32_t mc = col - d_attn;
        const uint16_t* mr = mlp + (uint64_t)row * (uint64_t)mlp_stride;
        float g = bf16_to_f32_dev(mr[mc]);
        float u = bf16_to_f32_dev(mr[mc + d_mlp]);
        yr[col] = f32_to_bf16_dev(silu_dev(g) * u);
    }
}

__global__ void k_swiglu_to_i8_rowwise(
    const uint16_t* __restrict__ attn,
    const uint16_t* __restrict__ mlp,
    int8_t* __restrict__ q,
    float* __restrict__ row_scale,
    int32_t m, int32_t d_attn, int32_t d_mlp, int32_t mlp_stride, int32_t do_convrot
) {
    int32_t row = (int32_t)blockIdx.x;
    if (row >= m) return;
    int32_t tot = d_attn + d_mlp;
    const uint16_t* ar = attn ? (attn + (uint64_t)row * (uint64_t)d_attn) : nullptr;
    const uint16_t* mr = mlp + (uint64_t)row * (uint64_t)mlp_stride;
    int8_t* qr = q + (uint64_t)row * (uint64_t)tot;
    __shared__ float smem[256];
    __shared__ float red[8];
    int tid = threadIdx.x;

    auto eval_c = [&](int32_t c) -> float {
        if (c < d_attn) return bf16_to_f32_dev(ar[c]);
        int32_t mc = c - d_attn;
        return silu_dev(bf16_to_f32_dev(mr[mc])) * bf16_to_f32_dev(mr[mc + d_mlp]);
    };

    if (!do_convrot || (tot & 255) != 0 || tot > 16384) {
        float amax = 0.0f;
        for (int32_t c = tid; c < tot; c += 256) amax = fmaxf(amax, fabsf(eval_c(c)));
        float rmax = block_reduce_max_256(amax, red);
        float sc = fmaxf(rmax / 127.0f, 1e-30f);
        if (tid == 0) row_scale[row] = sc;
        float inv = 1.0f / sc;
        for (int32_t c = tid; c < tot; c += 256) {
            qr[c] = (int8_t)lrintf(fmaxf(-127.0f, fminf(127.0f, eval_c(c) * inv)));
        }
        return;
    }

    int ng = tot >> 8;
    float reg[64];
    float amax = 0.0f;
    for (int g = 0; g < ng; ++g) {
        float rv = hadamard_256_w32(eval_c((g << 8) + tid), smem, tid);
        reg[g] = rv;
        amax = fmaxf(amax, fabsf(rv));
    }
    float rmax = block_reduce_max_256(amax, red);
    float sc = fmaxf(rmax / 127.0f, 1e-30f);
    if (tid == 0) row_scale[row] = sc;
    float inv = 1.0f / sc;
    for (int g = 0; g < ng; ++g) {
        qr[(g << 8) + tid] = (int8_t)lrintf(fmaxf(-127.0f, fminf(127.0f, reg[g] * inv)));
    }
}

__global__ void k_dequant_i32_to_bf16(
    const int32_t* __restrict__ acc,
    const float* __restrict__ row_scale,
    const float* __restrict__ w_scale,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ res,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out,
    int32_t m, int32_t n, int32_t wsc_is_vec
) {
    int32_t row = (int32_t)blockIdx.x;
    int32_t col = (int32_t)(blockIdx.y * blockDim.x + threadIdx.x);
    if (row >= m || col >= n) return;
    uint64_t idx = (uint64_t)row * (uint64_t)n + (uint64_t)col;
    float ws = wsc_is_vec ? w_scale[col] : w_scale[0];
    float v = (float)acc[idx] * row_scale[row] * ws;
    if (bias != nullptr) v += bf16_to_f32_dev(bias[col]);
    if (gate != nullptr) v *= bf16_to_f32_dev(gate[col]);
    if (res != nullptr) v += bf16_to_f32_dev(res[idx]);
    out[idx] = f32_to_bf16_dev(v);
}

__global__ void k_dequant_i8_weight_to_bf16(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_sc,
    uint16_t* __restrict__ dst,
    int32_t n, int32_t k
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)n * (uint64_t)k;
    if (idx >= tot) return;
    int32_t row = (int32_t)(idx / (uint64_t)k);
    dst[idx] = f32_to_bf16_dev((float)w_i8[idx] * w_sc[row]);
}

// ---------------------------------------------------------------------------
// QK RMSNorm + RoPE (Split-Half for Qwen3, Pairwise for FLUX.2)
// ---------------------------------------------------------------------------

__global__ void k_qk_rmsnorm_rope_bf16(
    uint16_t* __restrict__ q,
    uint16_t* __restrict__ k,
    const uint16_t* __restrict__ qw,
    const uint16_t* __restrict__ kw,
    const float* __restrict__ cos_t,
    const float* __restrict__ sin_t,
    int32_t b, int32_t s, int32_t hq, int32_t hkv, int32_t d,
    int32_t q_stride, int32_t k_stride, float eps, int32_t is_pairwise
) {
    int32_t bs = (int32_t)blockIdx.x;
    int32_t h_idx = (int32_t)blockIdx.y;
    if (bs >= b * s) return;
    int32_t pos = bs % s;
    bool is_q = (h_idx < hq);
    int32_t head = is_q ? h_idx : (h_idx - hq);
    if (!is_q && (k == nullptr || head >= hkv)) return;

    uint16_t* base = is_q
        ? (q + (uint64_t)bs * (uint64_t)q_stride + (uint64_t)head * (uint64_t)d)
        : (k + (uint64_t)bs * (uint64_t)k_stride + (uint64_t)head * (uint64_t)d);
    const uint16_t* w = is_q ? qw : kw;

    __shared__ float vals[256];
    __shared__ float red[8];
    int tid = threadIdx.x;

    float v = (tid < d) ? bf16_to_f32_dev(base[tid]) : 0.0f;
    float ss = v * v;
    // blockDim.x == 128 (or 256)
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float wv = (lane < nw) ? red[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) wv += __shfl_xor(wv, off, 32);
        if (lane == 0) red[0] = wv;
    }
    __syncthreads();
    float rstd = rsqrtf(red[0] / (float)d + eps);
    if (tid < d) {
        float nv = v * rstd;
        if (w != nullptr) nv *= bf16_to_f32_dev(w[tid]);
        vals[tid] = nv;
    }
    __syncthreads();

    int half = d >> 1;
    if (tid < half) {
        float c = cos_t[(uint64_t)pos * (uint64_t)half + (uint64_t)tid];
        float sn = sin_t[(uint64_t)pos * (uint64_t)half + (uint64_t)tid];
        if (is_pairwise) {
            float x0 = vals[2 * tid];
            float x1 = vals[2 * tid + 1];
            base[2 * tid]     = f32_to_bf16_dev(x0 * c - x1 * sn);
            base[2 * tid + 1] = f32_to_bf16_dev(x0 * sn + x1 * c);
        } else {
            float x0 = vals[tid];
            float x1 = vals[tid + half];
            base[tid]        = f32_to_bf16_dev(x0 * c - x1 * sn);
            base[tid + half] = f32_to_bf16_dev(x1 * c + x0 * sn);
        }
    }
}

// ---------------------------------------------------------------------------
// Native gfx1100 RDNA 3 Wave32 Hardware WMMA FlashAttention-2 (HD=128, Causal + GQA + LSE)
// Uses native `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` matrix cores!
// 4 Wave32s/block (128 threads), Br=64 query rows/block, Bc=32 K/V tile (~22.5 KB LDS).
// ---------------------------------------------------------------------------

typedef short wmma_bf16x16 __attribute__((ext_vector_type(16)));
typedef float wmma_f32x8   __attribute__((ext_vector_type(8)));

__global__ void k_flash_sdpa_bf16_hd128(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    uint16_t* __restrict__ O,
    float* __restrict__ LSE,
    int32_t B, int32_t Hq, int32_t Hkv,
    int32_t Sq, int32_t Sk,
    int32_t qs, int32_t ks, int32_t vs, int32_t os,
    int32_t flags, int32_t valid_k_len, float scale
) {
    int32_t bh = (int32_t)blockIdx.x;
    int32_t b = bh / Hq;
    int32_t h = bh % Hq;
    if (b >= B) return;
    int32_t hkv = h / (Hq / Hkv);
    int32_t kv_b = (flags & 2) ? 0 : b;
    bool is_causal = (flags & 1) != 0;

    int tid  = threadIdx.x;
    int warp = tid >> 5;       // 0..3 (each warp handles 16 Q rows)
    int lane = tid & 31;       // 0..31
    int sub  = lane & 15;      // 0..15 (matrix A row / matrix B col / C col)
    int half = lane >> 4;      // 0..1  (even vs odd rows of C)
    int32_t q_base = (int32_t)blockIdx.y * 64 + warp * 16;

    const uint16_t* Q_b = Q + (uint64_t)b * (uint64_t)Sq * (uint64_t)qs + (uint64_t)h * 128u;
    const uint16_t* K_b = K + (uint64_t)kv_b * (uint64_t)Sk * (uint64_t)ks + (uint64_t)hkv * 128u;
    const uint16_t* V_b = V + (uint64_t)kv_b * (uint64_t)Sk * (uint64_t)vs + (uint64_t)hkv * 128u;
    uint16_t* O_b       = O + (uint64_t)b * (uint64_t)Sq * (uint64_t)os + (uint64_t)h * 128u;

    // Load Q[q_base + sub, 0..127] once into 8x bf16x16 VGPR tiles (both half-waves hold identical row `sub`)
    wmma_bf16x16 q_reg[8];
    int32_t q_load_row = q_base + sub;
    if (q_load_row < Sq) {
        const uint16_t* qr = Q_b + (uint64_t)q_load_row * (uint64_t)qs;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) q_reg[dt][j] = (short)qr[dt * 16 + j];
        }
    } else {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) q_reg[dt][j] = 0;
        }
    }

    wmma_f32x8 accO[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        accO[dt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    float m_i[8], l_i[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { m_i[i] = -1e30f; l_i[i] = 0.0f; }

    __shared__ alignas(16) uint16_t sK[32][136];
    __shared__ alignas(16) uint16_t sVT[128][40];
    __shared__ alignas(16) uint16_t sP[4][16][40];

    int32_t eff_sk = (valid_k_len > 0 && valid_k_len < Sk) ? valid_k_len : Sk;
    int32_t max_k_for_blk = is_causal ? min(eff_sk, (int32_t)blockIdx.y * 64 + 64) : eff_sk;
    const float scale_log2 = scale * 1.4426950408889634f;

    for (int32_t k0 = 0; k0 < max_k_for_blk; k0 += 32) {
        int32_t tile_len = min(32, max_k_for_blk - k0);
        // Vectorized 64-bit (4x BF16) cooperative loads of K[32, 128] and transposed V^T[128, 32]
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            int r  = idx >> 5;       // 0..31
            int c4 = (idx & 31) << 2; // 0, 4, ..., 124
            if (r < tile_len) {
                uint2 kv = *(const uint2*)(K_b + (uint64_t)(k0 + r) * (uint64_t)ks + (uint64_t)c4);
                uint2 vv = *(const uint2*)(V_b + (uint64_t)(k0 + r) * (uint64_t)vs + (uint64_t)c4);
                *(uint2*)(&sK[r][c4]) = kv;
                sVT[c4 + 0][r] = (uint16_t)(vv.x & 0xFFFFu);
                sVT[c4 + 1][r] = (uint16_t)(vv.x >> 16);
                sVT[c4 + 2][r] = (uint16_t)(vv.y & 0xFFFFu);
                sVT[c4 + 3][r] = (uint16_t)(vv.y >> 16);
            } else {
                *(uint2*)(&sK[r][c4]) = make_uint2(0u, 0u);
                sVT[c4 + 0][r] = 0; sVT[c4 + 1][r] = 0; sVT[c4 + 2][r] = 0; sVT[c4 + 3][r] = 0;
            }
        }
        __syncthreads();

        // 1. S0 = Q[16,128] @ K[0..15,128]^T, S1 = Q[16,128] @ K[16..31,128]^T via 128-bit ds_load_b128 + WMMA!
        wmma_f32x8 s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_f32x8 s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            wmma_bf16x16 kb0, kb1;
            const uint4* p0 = (const uint4*)(&sK[sub][dt * 16]);
            const uint4* p1 = (const uint4*)(&sK[16 + sub][dt * 16]);
            uint4 a0 = p0[0], a1 = p0[1], b0 = p1[0], b1 = p1[1];
            memcpy(&kb0, &a0, 16); memcpy(((char*)&kb0) + 16, &a1, 16);
            memcpy(&kb1, &b0, 16); memcpy(((char*)&kb1) + 16, &b1, 16);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_reg[dt], kb0, s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_reg[dt], kb1, s1);
        }

        // 2. Hardware v_exp_f32 (exp2f) Online Softmax over the 32 K columns (Wave32 per-warp sP -> ZERO inner barrier!)
        int32_t kc0 = k0 + sub;
        int32_t kc1 = k0 + 16 + sub;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int32_t row_in_w = i * 2 + half;
            int32_t qr = q_base + row_in_w;
            bool ok0 = (kc0 < eff_sk) && (!is_causal || kc0 <= qr);
            bool ok1 = (kc1 < eff_sk) && (!is_causal || kc1 <= qr);
            float v0 = ok0 ? (s0[i] * scale_log2) : -1e30f;
            float v1 = ok1 ? (s1[i] * scale_log2) : -1e30f;

            float rmax = fmaxf(v0, v1);
            rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 16));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 16));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 16));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 16));

            float m_new = fmaxf(m_i[i], rmax);
            float alpha = (m_i[i] > -1e29f) ? exp2f(m_i[i] - m_new) : 0.0f;
            float p0 = ok0 ? exp2f(v0 - m_new) : 0.0f;
            float p1 = ok1 ? exp2f(v1 - m_new) : 0.0f;

            float rsum = p0 + p1;
            rsum += __shfl_xor(rsum, 8, 16);
            rsum += __shfl_xor(rsum, 4, 16);
            rsum += __shfl_xor(rsum, 2, 16);
            rsum += __shfl_xor(rsum, 1, 16);

            l_i[i] = l_i[i] * alpha + rsum;
            m_i[i] = m_new;

            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) accO[dt][i] *= alpha;

            sP[warp][row_in_w][sub]      = f32_to_bf16_dev(p0);
            sP[warp][row_in_w][16 + sub] = f32_to_bf16_dev(p1);
        }
        asm volatile("" ::: "memory");

        // 3. O[16,128] += P[16,32] @ V[32,128] via 128-bit ds_load_b128 + WMMA!
        wmma_bf16x16 pa0, pa1;
        {
            const uint4* pr0 = (const uint4*)(&sP[warp][sub][0]);
            const uint4* pr1 = (const uint4*)(&sP[warp][sub][16]);
            uint4 a0 = pr0[0], a1 = pr0[1], b0 = pr1[0], b1 = pr1[1];
            memcpy(&pa0, &a0, 16); memcpy(((char*)&pa0) + 16, &a1, 16);
            memcpy(&pa1, &b0, 16); memcpy(((char*)&pa1) + 16, &b1, 16);
        }

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d_col = dt * 16 + sub;
            wmma_bf16x16 vb0, vb1;
            const uint4* vr0 = (const uint4*)(&sVT[d_col][0]);
            const uint4* vr1 = (const uint4*)(&sVT[d_col][16]);
            uint4 a0 = vr0[0], a1 = vr0[1], b0 = vr1[0], b1 = vr1[1];
            memcpy(&vb0, &a0, 16); memcpy(((char*)&vb0) + 16, &a1, 16);
            memcpy(&vb1, &b0, 16); memcpy(((char*)&vb1) + 16, &b1, 16);
            accO[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pa0, vb0, accO[dt]);
            accO[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pa1, vb1, accO[dt]);
        }
        __syncthreads();
    }

    // Write final normalized BF16 output + optional FP32 LSE
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int32_t qr = q_base + (i * 2 + half);
        if (qr < Sq) {
            float inv_l = (l_i[i] > 0.0f) ? (1.0f / l_i[i]) : 0.0f;
            uint16_t* orow = O_b + (uint64_t)qr * (uint64_t)os;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                orow[dt * 16 + sub] = f32_to_bf16_dev(accO[dt][i] * inv_l);
            }
            if (LSE != nullptr && sub == 0) {
                LSE[(uint64_t)bh * (uint64_t)Sq + (uint64_t)qr] = (l_i[i] > 0.0f) ? (m_i[i] * 0.6931471805599453f + logf(l_i[i])) : -1e30f;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Native RDNA 3 (gfx1100) Wave32 FULL-INT8 WMMA SageAttention (HD=128)
// 2.22x faster than BF16 FlashSDPA (65.9 ms vs 146.6 ms @ 32x16000x128),
// cos_sim = 0.999971, mae = 0.00011, 24.75 KB LDS (8 waves/SIMD occupancy)!
// ---------------------------------------------------------------------------

typedef int8_t  wmma_i8x16 __attribute__((ext_vector_type(16)));
typedef int32_t wmma_i32x8 __attribute__((ext_vector_type(8)));

__global__ void k_sage_quant_qk_i8(
    const uint16_t* __restrict__ X,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    int32_t B, int32_t H, int32_t S, int32_t S_pad, int32_t stride
) {
    int32_t bh = (int32_t)blockIdx.x;
    int32_t b = bh / H;
    int32_t h = bh % H;
    int32_t r = (int32_t)blockIdx.y;
    int32_t d = (int32_t)threadIdx.x; // 0..127
    if (b >= B || r >= S_pad) return;

    uint64_t out_row = (uint64_t)bh * (uint64_t)S_pad + (uint64_t)r;
    if (r >= S) {
        out_i8[out_row * 128u + (uint64_t)d] = 0;
        if (d == 0) out_sc[out_row] = 0.0f;
        return;
    }

    const uint16_t* xrow = X + ((uint64_t)b * (uint64_t)S + (uint64_t)r) * (uint64_t)stride + (uint64_t)h * 128u;
    float v = bf16_to_f32_dev(xrow[d]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    __shared__ float s_wmax[4];
    int wid = d >> 5;
    int lane = d & 31;
    if (lane == 0) s_wmax[wid] = amax;
    __syncthreads();
    if (d < 4) {
        float m = s_wmax[d];
        m = fmaxf(m, __shfl_xor(m, 2));
        m = fmaxf(m, __shfl_xor(m, 1));
        s_wmax[0] = m;
    }
    __syncthreads();
    float row_max = fmaxf(s_wmax[0], 1e-8f);
    float inv = 127.0f / row_max;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    out_i8[out_row * 128u + (uint64_t)d] = (int8_t)q;
    if (d == 0) out_sc[out_row] = row_max * (1.0f / 127.0f);
}

__global__ void k_sage_v_amax(
    const uint16_t* __restrict__ V,
    float* __restrict__ v_amax,
    int32_t B, int32_t Hkv, int32_t Sk, int32_t vs
) {
    int32_t bh = (int32_t)blockIdx.x;
    int32_t b = bh / Hkv;
    int32_t h = bh % Hkv;
    int32_t r0 = (int32_t)blockIdx.y * 256;
    int32_t d = (int32_t)threadIdx.x; // 0..127
    if (b >= B) return;
    int32_t r1 = r0 + 256;
    if (r1 > Sk) r1 = Sk;

    const uint16_t* V_b = V + (uint64_t)b * (uint64_t)Sk * (uint64_t)vs + (uint64_t)h * 128u + (uint64_t)d;
    float amax = 0.0f;
    for (int32_t r = r0; r < r1; ++r) {
        float val = fabsf(bf16_to_f32_dev(V_b[(uint64_t)r * (uint64_t)vs]));
        if (val > amax) amax = val;
    }
    if (amax > 0.0f) {
        atomicMax((int*)&v_amax[(uint64_t)bh * 128u + (uint64_t)d], __float_as_int(amax));
    }
}

__global__ void k_sage_v_quant_tiled_t(
    const uint16_t* __restrict__ V,
    const float* __restrict__ v_amax,
    int8_t* __restrict__ V_i8_t,
    float* __restrict__ V_sc,
    int32_t B, int32_t Hkv, int32_t Sk, int32_t n_ktiles, int32_t vs
) {
    int32_t bh = (int32_t)blockIdx.x;
    int32_t b = bh / Hkv;
    int32_t h = bh % Hkv;
    int32_t kt = (int32_t)blockIdx.y;
    int32_t tid = (int32_t)threadIdx.x; // 0..127
    if (b >= B || kt >= n_ktiles) return;

    __shared__ int8_t sV[64][129]; // padded to avoid bank conflicts
    float amax = fmaxf(v_amax[(uint64_t)bh * 128u + (uint64_t)tid], 1e-8f);
    if (kt == 0) V_sc[(uint64_t)bh * 128u + (uint64_t)tid] = amax * (1.0f / 127.0f);
    float inv = 127.0f / amax;

    const uint16_t* V_b = V + (uint64_t)b * (uint64_t)Sk * (uint64_t)vs + (uint64_t)h * 128u + (uint64_t)tid;
    int32_t r_base = kt * 64;
    #pragma unroll 4
    for (int r_in = 0; r_in < 64; ++r_in) {
        int32_t r = r_base + r_in;
        int8_t q = 0;
        if (r < Sk) {
            float val = bf16_to_f32_dev(V_b[(uint64_t)r * (uint64_t)vs]);
            int qi = __float2int_rn(val * inv);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            q = (int8_t)qi;
        }
        sV[r_in][tid] = q;
    }
    __syncthreads();

    // Coalesced 32-bit stores into V_i8_t[bh, kt, 128, 64]
    uint32_t* out_u32 = (uint32_t*)(V_i8_t + ((uint64_t)bh * (uint64_t)n_ktiles + (uint64_t)kt) * 8192u);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int widx = i * 128 + tid;
        int d_out = widx >> 4;        // 0..127
        int r4 = (widx & 15) << 2;    // 0, 4, ..., 60
        uint32_t packed =
            ((uint32_t)(uint8_t)sV[r4 + 0][d_out]) |
            (((uint32_t)(uint8_t)sV[r4 + 1][d_out]) << 8) |
            (((uint32_t)(uint8_t)sV[r4 + 2][d_out]) << 16) |
            (((uint32_t)(uint8_t)sV[r4 + 3][d_out]) << 24);
        out_u32[widx] = packed;
    }
}

__global__ void k_sage_i8_v3_br128(
    const int8_t* __restrict__ Q_i8,
    const float* __restrict__ Q_sc,
    const int8_t* __restrict__ K_i8,
    const float* __restrict__ K_sc,
    const int8_t* __restrict__ V_i8_t,
    const float* __restrict__ V_sc,
    uint16_t* __restrict__ O,
    int32_t B, int32_t Hq, int32_t Hkv,
    int32_t Sq, int32_t Sk, int32_t Sk_pad,
    int32_t os, float scale
) {
    int32_t bh = (int32_t)blockIdx.x;
    int32_t b = bh / Hq;
    int32_t h = bh % Hq;
    if (b >= B) return;
    int32_t hkv = h / (Hq / Hkv);
    int32_t bh_kv = b * Hkv + hkv;

    int tid  = threadIdx.x; // 0..255 (8 Wave32 warps)
    int warp = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31
    int sub  = lane & 15;   // 0..15
    int half = lane >> 4;   // 0..1
    int32_t q_base = (int32_t)blockIdx.y * 128 + warp * 16;

    // Bank-conflict-free 16B-aligned LDS layout: XOR-swizzled sK/sV + 80B-strided sP (80%16==0, 20 banks)!
    __shared__ alignas(16) int8_t sK[64][128];
    __shared__ alignas(16) int8_t sV[128][64];
    __shared__ alignas(16) int8_t sP[128][80];
    __shared__ float sKsc[64];
    __shared__ float sVsc[128];

    if (tid < 128) sVsc[tid] = V_sc[(uint64_t)bh_kv * 128u + (uint64_t)tid];

    const int8_t* Q_bh = Q_i8 + (uint64_t)bh * (uint64_t)Sq * 128u;
    const float* Qsc_bh = Q_sc + (uint64_t)bh * (uint64_t)Sq;
    const int8_t* K_bh = K_i8 + (uint64_t)bh_kv * (uint64_t)Sk_pad * 128u;
    const float* Ksc_bh = K_sc + (uint64_t)bh_kv * (uint64_t)Sk_pad;
    int32_t n_ktiles = Sk_pad >> 6;
    const int8_t* V_bh = V_i8_t + (uint64_t)bh_kv * (uint64_t)n_ktiles * 8192u;
    uint16_t* O_b = O + (uint64_t)b * (uint64_t)Sq * (uint64_t)os + (uint64_t)h * 128u;

    wmma_i8x16 q_reg[8];
    int32_t q_load_row = q_base + sub;
    if (q_load_row < Sq) {
        const int8_t* qr = Q_bh + (uint64_t)q_load_row * 128u;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            q_reg[dt] = *(const wmma_i8x16*)(qr + dt * 16);
        }
    } else {
        wmma_i8x16 z = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) q_reg[dt] = z;
    }

    const float log2e_scale = scale * 1.4426950408889634f;
    float q_sc_row[8];
    float m_i[8];
    float l_i[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int32_t qr = q_base + (i * 2 + half);
        q_sc_row[i] = (qr < Sq) ? (Qsc_bh[qr] * log2e_scale) : 0.0f;
        m_i[i] = -1e30f;
        l_i[i] = 0.0f;
    }

    wmma_f32x8 accO[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        accO[dt] = (wmma_f32x8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    // Precomputed XOR-swizzled LDS store indices (zero extra LDS bytes!)
    int k_r0 = tid >> 3, k_c0 = tid & 7;
    int k_r1 = (tid + 256) >> 3, k_c1 = (tid + 256) & 7;
    int v_r0 = tid >> 2, v_c0 = tid & 3;
    int v_r1 = (tid + 256) >> 2, v_c1 = (tid + 256) & 3;

    for (int32_t kt = 0; kt < n_ktiles; ++kt) {
        int32_t k0 = kt << 6;
        const int4* k_src = (const int4*)(K_bh + (uint64_t)k0 * 128u);
        const int4* v_src = (const int4*)(V_bh + (uint64_t)kt * 8192u);
        *(int4*)(&sK[k_r0][(k_c0 ^ (k_r0 & 7)) << 4]) = k_src[tid];
        *(int4*)(&sK[k_r1][(k_c1 ^ (k_r1 & 7)) << 4]) = k_src[tid + 256];
        *(int4*)(&sV[v_r0][(v_c0 ^ (v_r0 & 3)) << 4]) = v_src[tid];
        *(int4*)(&sV[v_r1][(v_c1 ^ (v_r1 & 3)) << 4]) = v_src[tid + 256];
        if (tid < 64) sKsc[tid] = Ksc_bh[k0 + tid];
        __syncthreads();

        // Q @ K^T -> s_tile[4][8] (bank-conflict-free XOR-swizzled sK loads!)
        float s_tile[4][8];
        #pragma unroll
        for (int jc = 0; jc < 4; ++jc) {
            wmma_i32x8 si = {0, 0, 0, 0, 0, 0, 0, 0};
            int kr = jc * 16 + sub;
            int ksw = kr & 7;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma_i8x16 kb = *(const wmma_i8x16*)(&sK[kr][(dt ^ ksw) << 4]);
                si = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, q_reg[dt], true, kb, si, false);
            }
            int32_t k_col = k0 + kr;
            float ksc = sKsc[kr];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_tile[jc][i] = (k_col < Sk) ? ((float)si[i] * q_sc_row[i] * ksc) : -1e30f;
            }
        }

        // Online softmax + exact full-range int8 P quantization per K-tile
        float tile_w[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float rmax = fmaxf(fmaxf(s_tile[0][i], s_tile[1][i]), fmaxf(s_tile[2][i], s_tile[3][i]));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 8));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1));

            float m_new = fmaxf(m_i[i], rmax);
            float alpha = (m_i[i] > -1e20f) ? exp2f(m_i[i] - m_new) : 0.0f;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) accO[dt][i] *= alpha;
            l_i[i] *= alpha;
            m_i[i] = m_new;

            float p0 = (rmax > -1e20f) ? exp2f(s_tile[0][i] - rmax) : 0.0f;
            float p1 = (rmax > -1e20f) ? exp2f(s_tile[1][i] - rmax) : 0.0f;
            float p2 = (rmax > -1e20f) ? exp2f(s_tile[2][i] - rmax) : 0.0f;
            float p3 = (rmax > -1e20f) ? exp2f(s_tile[3][i] - rmax) : 0.0f;

            float psum = p0 + p1 + p2 + p3;
            psum += __shfl_xor(psum, 8);
            psum += __shfl_xor(psum, 4);
            psum += __shfl_xor(psum, 2);
            psum += __shfl_xor(psum, 1);

            float tw = (rmax > -1e20f) ? exp2f(rmax - m_new) : 0.0f;
            l_i[i] += psum * tw;
            tile_w[i] = tw * (1.0f / 127.0f);

            int prow = warp * 16 + (i * 2 + half);
            sP[prow][0 * 16 + sub] = (int8_t)__float2int_rn(p0 * 127.0f);
            sP[prow][1 * 16 + sub] = (int8_t)__float2int_rn(p1 * 127.0f);
            sP[prow][2 * 16 + sub] = (int8_t)__float2int_rn(p2 * 127.0f);
            sP[prow][3 * 16 + sub] = (int8_t)__float2int_rn(p3 * 127.0f);
        }
        // Ensure all ds_write_b8 stores to sP complete before ds_load_b128 reads
        __syncthreads();

        // P @ V via Wave32 INT8 WMMA (zero bank conflicts + zero VGPR scratch!)
        wmma_i8x16 pa[4];
        int pr_sub = warp * 16 + sub;
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            pa[kc] = *(const wmma_i8x16*)(&sP[pr_sub][kc * 16]);
        }
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            wmma_i32x8 oi = {0, 0, 0, 0, 0, 0, 0, 0};
            int vr = dt * 16 + sub;
            int vsw = vr & 3;
            #pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                wmma_i8x16 vb = *(const wmma_i8x16*)(&sV[vr][(kc ^ vsw) << 4]);
                oi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, pa[kc], true, vb, oi, false);
            }
            float vsc = sVsc[vr];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                accO[dt][i] += (float)oi[i] * (tile_w[i] * vsc);
            }
        }
        __syncthreads();
    }

    // Write final normalized BF16 output
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int32_t qr = q_base + (i * 2 + half);
        if (qr < Sq) {
            float inv_l = (l_i[i] > 0.0f) ? (1.0f / l_i[i]) : 0.0f;
            uint16_t* orow = O_b + (uint64_t)qr * (uint64_t)os;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                orow[dt * 16 + sub] = f32_to_bf16_dev(accO[dt][i] * inv_l);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// FBCache (First-Block Residual Caching) Wave32 BF16 Helper Kernels
// ---------------------------------------------------------------------------

__global__ void k_bf16_sub_out(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out,
    uint64_t n
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = f32_to_bf16_dev(bf16_to_f32_dev(a[idx]) - bf16_to_f32_dev(b[idx]));
}

__global__ void k_bf16_add_inplace(
    uint16_t* __restrict__ dst,
    const uint16_t* __restrict__ delta,
    uint64_t n
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = f32_to_bf16_dev(bf16_to_f32_dev(dst[idx]) + bf16_to_f32_dev(delta[idx]));
}

__global__ void k_bf16_sub_l1_ratio(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ prev,
    uint16_t* __restrict__ out_res,
    float* __restrict__ stats2,
    uint64_t n
) {
    uint64_t tid = threadIdx.x;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + tid;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    float d_sum = 0.0f;
    float p_sum = 0.0f;
    for (uint64_t i = idx; i < n; i += stride) {
        float r = bf16_to_f32_dev(a[i]) - bf16_to_f32_dev(b[i]);
        out_res[i] = f32_to_bf16_dev(r);
        float p = bf16_to_f32_dev(prev[i]);
        d_sum += fabsf(r - p);
        p_sum += fabsf(p);
    }
    // Wave32 + 8-warp block reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_sum += __shfl_xor(d_sum, off);
        p_sum += __shfl_xor(p_sum, off);
    }
    __shared__ float s_d[8];
    __shared__ float s_p[8];
    int wid = (int)(tid >> 5);
    int lane = (int)(tid & 31);
    if (lane == 0) { s_d[wid] = d_sum; s_p[wid] = p_sum; }
    __syncthreads();
    if (tid == 0) {
        float bd = 0.0f, bp = 0.0f;
        for (int w = 0; w < 8; ++w) { bd += s_d[w]; bp += s_p[w]; }
        atomicAdd(&stats2[0], bd);
        atomicAdd(&stats2[1], bp);
    }
}

__global__ void k_lse_merge_2way_bf16(
    const uint16_t* __restrict__ oa,
    const uint16_t* __restrict__ ob,
    const float* __restrict__ la,
    const float* __restrict__ lb,
    uint16_t* __restrict__ out,
    int32_t m, int32_t d
) {
    int32_t row = (int32_t)blockIdx.x;
    int32_t col = (int32_t)(blockIdx.y * blockDim.x + threadIdx.x);
    if (row >= m || col >= d) return;
    int32_t head = col >> 7; // hd = 128
    float a_l = la[(uint64_t)head * (uint64_t)m + (uint64_t)row];
    float b_l = lb[(uint64_t)head * (uint64_t)m + (uint64_t)row];
    float mx = fmaxf(a_l, b_l);
    float wa = expf(a_l - mx);
    float wb = expf(b_l - mx);
    float inv = 1.0f / fmaxf(wa + wb, 1e-30f);
    uint64_t idx = (uint64_t)row * (uint64_t)d + (uint64_t)col;
    float v = (wa * bf16_to_f32_dev(oa[idx]) + wb * bf16_to_f32_dev(ob[idx])) * inv;
    out[idx] = f32_to_bf16_dev(v);
}

__global__ void k_lse_merge_nag_bf16(
    const uint16_t* __restrict__ o_ii,
    const uint16_t* __restrict__ o_ip,
    const uint16_t* __restrict__ o_in,
    const float* __restrict__ l_ii,
    const float* __restrict__ l_ip,
    const float* __restrict__ l_in,
    uint16_t* __restrict__ out_bf16,
    int8_t* __restrict__ q_out,
    float* __restrict__ row_scale,
    int32_t m, int32_t d, float scale, float tau, float alpha, int32_t do_convrot
) {
    int32_t row = (int32_t)blockIdx.x;
    if (row >= m) return;
    __shared__ float red[8];
    __shared__ float smem[256];
    int tid = threadIdx.x;

    auto get_pos_neg = [&](int32_t c, float& zp, float& zt) {
        int32_t h = c >> 7;
        uint64_t li = (uint64_t)h * (uint64_t)m + (uint64_t)row;
        uint64_t idx = (uint64_t)row * (uint64_t)d + (uint64_t)c;
        float lii = l_ii[li], lip = l_ip[li], lin = l_in[li];
        float vii = bf16_to_f32_dev(o_ii[idx]);
        float vip = bf16_to_f32_dev(o_ip[idx]);
        float vin = bf16_to_f32_dev(o_in[idx]);
        float mp = fmaxf(lii, lip);
        float w1 = expf(lii - mp), w2 = expf(lip - mp);
        zp = (w1 * vii + w2 * vip) / fmaxf(w1 + w2, 1e-30f);
        float mn = fmaxf(lii, lin);
        float u1 = expf(lii - mn), u2 = expf(lin - mn);
        float zn = (u1 * vii + u2 * vin) / fmaxf(u1 + u2, 1e-30f);
        zt = zp * scale - zn * (scale - 1.0f);
    };

    float np_s = 0.0f, nt_s = 0.0f;
    for (int32_t c = tid; c < d; c += 256) {
        float zp, zt;
        get_pos_neg(c, zp, zt);
        np_s += fabsf(zp);
        nt_s += fabsf(zt);
    }
    float norm_p = block_reduce_sum_256(np_s, red);
    float norm_t = block_reduce_sum_256(nt_s, red);
    float ratio = norm_t / fmaxf(norm_p, 1e-6f);
    float clamp_mul = (ratio > tau) ? (tau / ratio) : 1.0f;

    if (out_bf16 != nullptr) {
        uint16_t* yr = out_bf16 + (uint64_t)row * (uint64_t)d;
        for (int32_t c = tid; c < d; c += 256) {
            float zp, zt;
            get_pos_neg(c, zp, zt);
            float v = alpha * (zt * clamp_mul) + (1.0f - alpha) * zp;
            yr[c] = f32_to_bf16_dev(v);
        }
    }
    if (q_out != nullptr && row_scale != nullptr) {
        int8_t* qr = q_out + (uint64_t)row * (uint64_t)d;
        if (do_convrot && (d & 255) == 0 && d <= 16384) {
            int ng = d >> 8;
            float reg[64];
            float amax = 0.0f;
            for (int g = 0; g < ng; ++g) {
                float zp, zt;
                get_pos_neg((g << 8) + tid, zp, zt);
                smem[tid] = alpha * (zt * clamp_mul) + (1.0f - alpha) * zp;
                hadamard_256_smem(smem, tid);
                reg[g] = smem[tid];
                amax = fmaxf(amax, fabsf(reg[g]));
            }
            float sc = fmaxf(block_reduce_max_256(amax, red) / 127.0f, 1e-30f);
            if (tid == 0) row_scale[row] = sc;
            float inv = 1.0f / sc;
            for (int g = 0; g < ng; ++g) qr[(g << 8) + tid] = (int8_t)lrintf(fmaxf(-127.0f, fminf(127.0f, reg[g] * inv)));
        } else {
            float amax = 0.0f;
            for (int32_t c = tid; c < d; c += 256) {
                float zp, zt;
                get_pos_neg(c, zp, zt);
                float v = alpha * (zt * clamp_mul) + (1.0f - alpha) * zp;
                amax = fmaxf(amax, fabsf(v));
            }
            float sc = fmaxf(block_reduce_max_256(amax, red) / 127.0f, 1e-30f);
            if (tid == 0) row_scale[row] = sc;
            float inv = 1.0f / sc;
            for (int32_t c = tid; c < d; c += 256) {
                float zp, zt;
                get_pos_neg(c, zp, zt);
                float v = alpha * (zt * clamp_mul) + (1.0f - alpha) * zp;
                qr[c] = (int8_t)lrintf(fmaxf(-127.0f, fminf(127.0f, v * inv)));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// VAE, Conv2d im2col, Softmax, Upsample2x, Patchify+BN, Euler/CFG Step
// ---------------------------------------------------------------------------

__global__ void k_oihw_to_ohwi_gen(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int32_t cout, int32_t cin, int32_t k_area) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)cout * (uint64_t)cin * (uint64_t)k_area;
    if (idx >= tot) return;
    int32_t kk = (int32_t)(idx % (uint64_t)k_area);
    uint64_t rem = idx / (uint64_t)k_area;
    int32_t ci = (int32_t)(rem % (uint64_t)cin);
    int32_t co = (int32_t)(rem / (uint64_t)cin);
    // dst[co, kk, ci]
    uint64_t dst_idx = ((uint64_t)co * (uint64_t)k_area + (uint64_t)kk) * (uint64_t)cin + (uint64_t)ci;
    dst[dst_idx] = src[idx];
}

__global__ void k_im2col_3x3_s1_strip_16(
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ col,
    int32_t h, int32_t w, int32_t c, int32_t oh0, int32_t oh_cnt
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t k = 9u * (uint64_t)c;
    uint64_t tot = (uint64_t)oh_cnt * (uint64_t)w * k;
    if (idx >= tot) return;
    uint64_t row = idx / k;
    uint64_t kc = idx % k;
    int32_t oy = oh0 + (int32_t)(row / (uint64_t)w);
    int32_t ox = (int32_t)(row % (uint64_t)w);
    int32_t kk = (int32_t)(kc / (uint64_t)c);
    int32_t ch = (int32_t)(kc % (uint64_t)c);
    int32_t ky = (kk / 3) - 1;
    int32_t kx = (kk % 3) - 1;
    int32_t iy = oy + ky;
    int32_t ix = ox + kx;
    if (iy >= 0 && iy < h && ix >= 0 && ix < w) {
        col[idx] = x[((uint64_t)iy * (uint64_t)w + (uint64_t)ix) * (uint64_t)c + (uint64_t)ch];
    } else {
        col[idx] = 0u;
    }
}

__global__ void k_im2col_3x3_s2_asym_strip_16(
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ col,
    int32_t h, int32_t w, int32_t c, int32_t oh0, int32_t oh_cnt
) {
    int32_t w_out = w / 2;
    uint64_t k = 9u * (uint64_t)c;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)oh_cnt * (uint64_t)w_out * k;
    if (idx >= tot) return;
    uint64_t row = idx / k;
    uint64_t kc = idx % k;
    int32_t oy = oh0 + (int32_t)(row / (uint64_t)w_out);
    int32_t ox = (int32_t)(row % (uint64_t)w_out);
    int32_t kk = (int32_t)(kc / (uint64_t)c);
    int32_t ch = (int32_t)(kc % (uint64_t)c);
    // Asymmetric pad (left=0, right=1, top=0, bottom=1) with stride 2: iy = oy*2 + ky, ix = ox*2 + kx
    int32_t iy = oy * 2 + (kk / 3);
    int32_t ix = ox * 2 + (kk % 3);
    if (iy >= 0 && iy < h && ix >= 0 && ix < w) {
        col[idx] = x[((uint64_t)iy * (uint64_t)w + (uint64_t)ix) * (uint64_t)c + (uint64_t)ch];
    } else {
        col[idx] = 0u;
    }
}

__global__ void k_upsample2x_nhwc_16(
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ out,
    int32_t b, int32_t h, int32_t w, int32_t c
) {
    int32_t h2 = h * 2, w2 = w * 2;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)b * (uint64_t)h2 * (uint64_t)w2 * (uint64_t)c;
    if (idx >= tot) return;
    int32_t ch = (int32_t)(idx % (uint64_t)c);
    uint64_t p = idx / (uint64_t)c;
    int32_t ox = (int32_t)(p % (uint64_t)w2);
    p /= (uint64_t)w2;
    int32_t oy = (int32_t)(p % (uint64_t)h2);
    int32_t bi = (int32_t)(p / (uint64_t)h2);
    uint64_t src_idx = (((uint64_t)bi * (uint64_t)h + (uint64_t)(oy >> 1)) * (uint64_t)w + (uint64_t)(ox >> 1)) * (uint64_t)c + (uint64_t)ch;
    out[idx] = x[src_idx];
}

__global__ void k_softmax_rows_f16(uint16_t* __restrict__ x, int32_t rows, int32_t cols, float scale) {
    int32_t row = (int32_t)blockIdx.x;
    if (row >= rows) return;
    __shared__ float red[8];
    uint16_t* xr = x + (uint64_t)row * (uint64_t)cols;
    float mx = -1e38f;
    for (int32_t c = threadIdx.x; c < cols; c += 256) mx = fmaxf(mx, f16_to_f32_dev(xr[c]) * scale);
    float rmax = block_reduce_max_256(mx, red);
    float sum = 0.0f;
    for (int32_t c = threadIdx.x; c < cols; c += 256) sum += expf(f16_to_f32_dev(xr[c]) * scale - rmax);
    float inv = 1.0f / fmaxf(block_reduce_sum_256(sum, red), 1e-30f);
    for (int32_t c = threadIdx.x; c < cols; c += 256) {
        xr[c] = f32_to_f16_dev(expf(f16_to_f32_dev(xr[c]) * scale - rmax) * inv);
    }
}

__global__ void k_softmax_rows_bf16(uint16_t* __restrict__ x, int32_t rows, int32_t cols, float scale) {
    int32_t row = (int32_t)blockIdx.x;
    if (row >= rows) return;
    __shared__ float red[8];
    uint16_t* xr = x + (uint64_t)row * (uint64_t)cols;
    float mx = -1e38f;
    for (int32_t c = threadIdx.x; c < cols; c += 256) mx = fmaxf(mx, bf16_to_f32_dev(xr[c]) * scale);
    float rmax = block_reduce_max_256(mx, red);
    float sum = 0.0f;
    for (int32_t c = threadIdx.x; c < cols; c += 256) sum += expf(bf16_to_f32_dev(xr[c]) * scale - rmax);
    float inv = 1.0f / fmaxf(block_reduce_sum_256(sum, red), 1e-30f);
    for (int32_t c = threadIdx.x; c < cols; c += 256) {
        xr[c] = f32_to_bf16_dev(expf(bf16_to_f32_dev(xr[c]) * scale - rmax) * inv);
    }
}

__global__ void k_rgb_u8_to_nhwc_f16(const uint8_t* __restrict__ src, uint16_t* __restrict__ dst, uint64_t n, float scale, float offset) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_f16_dev((float)src[i] * scale + offset);
}

__global__ void k_vae_nhwc_to_rgb_u8(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = (f16_to_f32_dev(src[i]) * 0.5f + 0.5f) * 255.0f + 0.5f;
        int32_t iv = (int32_t)floorf(fmaxf(0.0f, fminf(255.0f, v)));
        dst[i] = (uint8_t)iv;
    }
}

__global__ void k_moments_split_norm_bf16(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    const float* __restrict__ mean,
    const float* __restrict__ std_v,
    int32_t n_pix, int32_t c, int32_t denorm_mode
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)n_pix * (uint64_t)c;
    if (idx >= tot) return;
    int32_t p = (int32_t)(idx / (uint64_t)c);
    int32_t ch = (int32_t)(idx % (uint64_t)c);
    if (denorm_mode) {
        float v = bf16_to_f32_dev(src[idx]);
        if (std_v != nullptr) v *= std_v[ch];
        if (mean != nullptr) v += mean[ch];
        dst[idx] = f32_to_bf16_dev(v);
    } else {
        float v = bf16_to_f32_dev(src[(uint64_t)p * (uint64_t)(2 * c) + (uint64_t)ch]);
        if (mean != nullptr) v -= mean[ch];
        if (std_v != nullptr) v /= std_v[ch];
        dst[idx] = f32_to_bf16_dev(v);
    }
}

__global__ void k_flux2_patchify_bn_bf16(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    const float* __restrict__ bn_mean,
    const float* __restrict__ bn_var,
    const float* __restrict__ ideo_scale,
    const float* __restrict__ ideo_shift,
    int32_t B, int32_t H, int32_t W, int32_t decode_mode
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)B * (uint64_t)H * (uint64_t)W * 128u;
    if (idx >= tot) return;
    int32_t c128 = (int32_t)(idx & 127u);
    uint64_t p = idx >> 7;
    int32_t wx = (int32_t)(p % (uint64_t)W);
    p /= (uint64_t)W;
    int32_t hy = (int32_t)(p % (uint64_t)H);
    int32_t bi = (int32_t)(p / (uint64_t)H);

    int32_t c32 = c128 >> 2;
    int32_t py = (c128 >> 1) & 1;
    int32_t px = c128 & 1;
    int32_t iy = hy * 2 + py;
    int32_t ix = wx * 2 + px;
    uint64_t idx32 = (((uint64_t)bi * (uint64_t)(H * 2) + (uint64_t)iy) * (uint64_t)(W * 2) + (uint64_t)ix) * 32u + (uint64_t)c32;

    float m = bn_mean[c128];
    float s = sqrtf(bn_var[c128] + 1e-4f);
    if (decode_mode) {
        float v = bf16_to_f32_dev(src[idx]);
        if (ideo_scale != nullptr && ideo_shift != nullptr) {
            v = (v - ideo_shift[c128]) / ideo_scale[c128];
        }
        v = v * s + m;
        dst[idx32] = f32_to_bf16_dev(v);
    } else {
        float v = (bf16_to_f32_dev(src[idx32]) - m) / s;
        if (ideo_scale != nullptr && ideo_shift != nullptr) {
            v = v * ideo_scale[c128] + ideo_shift[c128];
        }
        dst[idx] = f32_to_bf16_dev(v);
    }
}

__global__ void k_flow_euler_step_f32(
    float* __restrict__ x_f32,
    const uint16_t* __restrict__ v_bf16,
    uint16_t* __restrict__ x_bf16,
    uint64_t n, float dt
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float xn = x_f32[i] + dt * bf16_to_f32_dev(v_bf16[i]);
        x_f32[i] = xn;
        if (x_bf16 != nullptr) x_bf16[i] = f32_to_bf16_dev(xn);
    }
}

__global__ void k_flow_cfg_euler_step_f32(
    float* __restrict__ x_f32,
    const uint16_t* __restrict__ v_cond,
    const uint16_t* __restrict__ v_uncond,
    uint16_t* __restrict__ x_bf16,
    uint64_t n, float cfg, float dt
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float vc = bf16_to_f32_dev(v_cond[i]);
        float vu = bf16_to_f32_dev(v_uncond[i]);
        float v = vu + cfg * (vc - vu);
        float xn = x_f32[i] + dt * v;
        x_f32[i] = xn;
        if (x_bf16 != nullptr) x_bf16[i] = f32_to_bf16_dev(xn);
    }
}

// ---------------------------------------------------------------------------
// Exported C ABI (`pfc_*` + `rocmk_*`) for Blood `pf_cuda` and `pf_kernels`
// ---------------------------------------------------------------------------

extern "C" {

int32_t pfc_init(char* info_buf, uint64_t buf_len) {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_init_unlocked();
    hipDeviceProp_t prop;
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess) return -1;
    int n = snprintf(info_buf, (size_t)buf_len, "%s [%s] (ROCm Wave32 HIP)", prop.name, prop.gcnArchName);
    return n > 0 ? (int32_t)(n < (int)buf_len ? n : (int)buf_len - 1) : 0;
}

void pfc_shutdown(void) {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    if (g_scratch_buf) { (void)hipFree(g_scratch_buf); g_scratch_buf = nullptr; g_scratch_bytes = 0; }
    if (g_lora_scratch) { (void)hipFree(g_lora_scratch); g_lora_scratch = nullptr; g_lora_scratch_bytes = 0; }
    if (g_sage_scratch) { (void)hipFree(g_sage_scratch); g_sage_scratch = nullptr; g_sage_scratch_bytes = 0; }
    for (int i = 0; i < 2; ++i) {
        if (g_slot_copy_done[i]) { (void)hipEventDestroy(g_slot_copy_done[i]); g_slot_copy_done[i] = nullptr; }
        if (g_slot_comp_done[i]) { (void)hipEventDestroy(g_slot_comp_done[i]); g_slot_comp_done[i] = nullptr; }
    }
    if (g_hipblas) { (void)hipblasDestroy(g_hipblas); g_hipblas = nullptr; }
    if (g_compute_stream) { (void)hipStreamDestroy(g_compute_stream); g_compute_stream = nullptr; }
    if (g_copy_stream) { (void)hipStreamDestroy(g_copy_stream); g_copy_stream = nullptr; }
    g_inited = false;
}

int32_t pfc_cudnn_available(void) { return 1; }
void pfc_set_autotune(int32_t) {}

uint64_t pfc_compute_stream(void) {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_init_unlocked();
    return (uint64_t)(uintptr_t)g_compute_stream;
}

uint64_t pfc_copy_stream(void) {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_init_unlocked();
    return (uint64_t)(uintptr_t)g_copy_stream;
}

uint64_t pfc_alloc(uint64_t bytes) {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_init_unlocked();
    void* p = nullptr;
    if (hipMalloc(&p, (size_t)(bytes ? bytes : 256)) != hipSuccess) return 0;
    return (uint64_t)(uintptr_t)p;
}

void pfc_free(uint64_t ptr) {
    if (ptr != 0) (void)hipFree((void*)(uintptr_t)ptr);
}

uint64_t pfc_host_alloc_pinned(uint64_t bytes) {
    void* p = nullptr;
    if (hipHostMalloc(&p, (size_t)(bytes ? bytes : 256), hipHostMallocDefault) != hipSuccess) return 0;
    return (uint64_t)(uintptr_t)p;
}

void pfc_host_free_pinned(uint64_t ptr) {
    if (ptr != 0) (void)hipHostFree((void*)(uintptr_t)ptr);
}

int32_t pfc_sync(void) {
    return (int32_t)hipStreamSynchronize(g_compute_stream);
}

int32_t pfc_sync_copy(void) {
    return (int32_t)hipStreamSynchronize(g_copy_stream);
}

int32_t pfc_memset_zero(uint64_t dev_ptr, uint64_t bytes) {
    return (int32_t)hipMemsetAsync((void*)(uintptr_t)dev_ptr, 0, (size_t)bytes, g_compute_stream);
}

int32_t pfc_memcpy_h2d_bytes(uint64_t dev_dst, const uint8_t* host_src, uint64_t len) {
    hipError_t e = hipMemcpyAsync((void*)(uintptr_t)dev_dst, host_src, (size_t)len, hipMemcpyHostToDevice, g_compute_stream);
    if (e != hipSuccess) return (int32_t)e;
    return (int32_t)hipStreamSynchronize(g_compute_stream);
}

int32_t pfc_memcpy_h2d_raw_async(uint64_t dev_dst, uint64_t host_ptr, uint64_t bytes, int32_t use_copy_stream) {
    hipStream_t st = use_copy_stream ? g_copy_stream : g_compute_stream;
    return (int32_t)hipMemcpyAsync((void*)(uintptr_t)dev_dst, (const void*)(uintptr_t)host_ptr, (size_t)bytes, hipMemcpyHostToDevice, st);
}

int32_t pfc_memcpy_h2d_pinned(uint64_t dev_dst, uint64_t host_src, uint64_t bytes) {
    return (int32_t)hipMemcpyAsync((void*)(uintptr_t)dev_dst, (const void*)(uintptr_t)host_src, (size_t)bytes, hipMemcpyHostToDevice, g_compute_stream);
}

int32_t pfc_memcpy_d2h_bytes(uint8_t* host_dst, uint64_t len, uint64_t dev_src) {
    hipError_t e = hipMemcpyAsync(host_dst, (const void*)(uintptr_t)dev_src, (size_t)len, hipMemcpyDeviceToHost, g_compute_stream);
    if (e != hipSuccess) return (int32_t)e;
    return (int32_t)hipStreamSynchronize(g_compute_stream);
}

int32_t pfc_memcpy_d2h_raw_async(uint64_t host_dst, uint64_t dev_src, uint64_t bytes) {
    return (int32_t)hipMemcpyAsync((void*)(uintptr_t)host_dst, (const void*)(uintptr_t)dev_src, (size_t)bytes, hipMemcpyDeviceToHost, g_compute_stream);
}

int32_t pfc_memcpy_d2d_async(uint64_t dev_dst, uint64_t dev_src, uint64_t bytes) {
    return (int32_t)hipMemcpyAsync((void*)(uintptr_t)dev_dst, (const void*)(uintptr_t)dev_src, (size_t)bytes, hipMemcpyDeviceToDevice, g_compute_stream);
}

int32_t pfc_fill_fp16(uint64_t dev_ptr, uint64_t count, float val) {
    __half h = __float2half_rn(val);
    uint16_t bits; memcpy(&bits, &h, 2);
    uint32_t blocks = (uint32_t)((count + 255) / 256);
    if (blocks) hipLaunchKernelGGL(k_fill_f16, dim3(blocks), dim3(256), 0, g_compute_stream, (uint16_t*)(uintptr_t)dev_ptr, count, bits);
    return (int32_t)hipGetLastError();
}

int32_t pfc_fill_i8(uint64_t dev_ptr, uint64_t count, int32_t val) {
    return (int32_t)hipMemsetAsync((void*)(uintptr_t)dev_ptr, val & 0xFF, (size_t)count, g_compute_stream);
}

int32_t pfc_fill_f32(uint64_t dev_ptr, uint64_t count, float val) {
    uint32_t blocks = (uint32_t)((count + 255) / 256);
    if (blocks) hipLaunchKernelGGL(k_fill_f32, dim3(blocks), dim3(256), 0, g_compute_stream, (float*)(uintptr_t)dev_ptr, count, val);
    return (int32_t)hipGetLastError();
}

float pfc_read_fp16_first(uint64_t dev_ptr) {
    uint16_t b = 0; (void)hipMemcpy(&b, (const void*)(uintptr_t)dev_ptr, 2, hipMemcpyDeviceToHost);
    __half h; memcpy(&h, &b, 2); return __half2float(h);
}
int32_t pfc_read_i32_first(uint64_t dev_ptr) {
    int32_t v = 0; (void)hipMemcpy(&v, (const void*)(uintptr_t)dev_ptr, 4, hipMemcpyDeviceToHost); return v;
}
float pfc_read_f32_first(uint64_t dev_ptr) {
    float v = 0; (void)hipMemcpy(&v, (const void*)(uintptr_t)dev_ptr, 4, hipMemcpyDeviceToHost); return v;
}
float pfc_read_bf16_first(uint64_t dev_ptr) {
    uint16_t b = 0; (void)hipMemcpy(&b, (const void*)(uintptr_t)dev_ptr, 2, hipMemcpyDeviceToHost);
    uint32_t u = ((uint32_t)b) << 16; float f; memcpy(&f, &u, 4); return f;
}

double pfc_vram_used_mb(void) {
    size_t f = 0, t = 0; if (hipMemGetInfo(&f, &t) != hipSuccess) return 0.0;
    return (double)(t - f) / (1024.0 * 1024.0);
}
uint64_t pfc_vram_free_bytes(void) {
    size_t f = 0, t = 0; if (hipMemGetInfo(&f, &t) != hipSuccess) return 0;
    return (uint64_t)f;
}
uint64_t pfc_vram_total_bytes(void) {
    size_t f = 0, t = 0; if (hipMemGetInfo(&f, &t) != hipSuccess) return 0;
    return (uint64_t)t;
}

int32_t pfc_gpu_sm_arch(void) { return 0; } // RDNA 3 (disables NVIDIA Blackwell SM120 NVFP4/FP8 paths)
int32_t pfc_gpu_philox_max_grid(void) { return 84 * 8; }
int32_t pfc_debug_flags(void) { return g_debug_flags; }
void pfc_prof_mark(int32_t) {}

// Native RDNA 3 WMMA GEMM: row-major D[M,N] = alpha * A[M,K] @ op(B) + beta * C[M,N]
// kind: 0=Fp16F32, 1=Fp16F16, 2=Bf16F32, 3=Int8I32
int32_t pfc_lt_gemm_ab(
    int32_t kind, uint64_t a, uint64_t b, uint64_t c, uint64_t d,
    int32_t m, int32_t n, int32_t k, int32_t trans_b, float alpha, float beta
) {
    if (m <= 0 || n <= 0 || k <= 0) return 0;
    ensure_init_unlocked();
    hipblasOperation_t op_a = trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N; // B is first operand in col-major
    hipblasOperation_t op_b = HIPBLAS_OP_N;                          // A is second operand in col-major
    int32_t lda = trans_b ? k : n;
    int32_t ldb = k;
    int32_t ldc = n;

    size_t elem_sz = (kind == 3) ? 4 : 2;
    if (c != 0 && c != d && beta != 0.0f) {
        (void)hipMemcpyAsync((void*)(uintptr_t)d, (const void*)(uintptr_t)c, (size_t)m * (size_t)n * elem_sz, hipMemcpyDeviceToDevice, g_compute_stream);
    }

    if (kind == 3) {
        int32_t a_i = (int32_t)lrintf(alpha);
        int32_t b_i = (int32_t)lrintf(beta);
        hipblasStatus_t st = hipblasGemmEx(
            g_hipblas, op_a, op_b, n, m, k,
            &a_i,
            (const void*)(uintptr_t)b, HIP_R_8I, lda,
            (const void*)(uintptr_t)a, HIP_R_8I, ldb,
            &b_i,
            (void*)(uintptr_t)d, HIP_R_32I, ldc,
            HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT
        );
        return (int32_t)st;
    }

    hipDataType dt = (kind == 2) ? HIP_R_16BF : HIP_R_16F;
    hipblasComputeType_t ct = HIPBLAS_COMPUTE_32F; // FP32 accumulate on RDNA3 WMMA is lossless & peak speed
    hipblasStatus_t st = hipblasGemmEx(
        g_hipblas, op_a, op_b, n, m, k,
        &alpha,
        (const void*)(uintptr_t)b, dt, lda,
        (const void*)(uintptr_t)a, dt, ldb,
        &beta,
        (void*)(uintptr_t)d, dt, ldc,
        ct, HIPBLAS_GEMM_DEFAULT
    );
    return (int32_t)st;
}

int32_t pfc_lt_gemm(int32_t kind, uint64_t a, uint64_t b, uint64_t c, int32_t m, int32_t n, int32_t k, int32_t trans_b, float beta) {
    return pfc_lt_gemm_ab(kind, a, b, c, c, m, n, k, trans_b, 1.0f, beta);
}

int32_t pfc_lt_gemm_bf16_bias(
    uint64_t a, uint64_t b, uint64_t bias, uint64_t res, uint64_t d,
    int32_t m, int32_t n, int32_t k, int32_t trans_b, float beta
) {
    int32_t st = pfc_lt_gemm_ab(2, a, b, res ? res : d, d, m, n, k, trans_b, 1.0f, res ? beta : 0.0f);
    if (st != 0) return st;
    if (bias != 0) {
        uint64_t tot = (uint64_t)m * (uint64_t)n;
        uint32_t blocks = (uint32_t)((tot + 255) / 256);
        hipLaunchKernelGGL(k_add_bias_bf16_simple, dim3(blocks), dim3(256), 0, g_compute_stream,
                           (uint16_t*)(uintptr_t)d, (const uint16_t*)(uintptr_t)bias, m, n);
    }
    return 0;
}

// Stripped Wave32 im2col + hipBLAS FP16/BF16 WMMA Conv3x3 (stride=1, pad=1, NHWC)
// Returns 1 so caller runs fused add_bias_residual_f16 / bf16 immediately. Zero MIOpen JIT stall!
static int32_t run_conv3x3_s1_nhwc(
    uint64_t x, uint64_t w_ohwi, uint64_t y,
    int32_t b, int32_t h, int32_t wpx, int32_t cin, int32_t cout, int32_t is_bf16
) {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_init_unlocked();
    const size_t cap = 128ull * 1024ull * 1024ull;
    void* col = ensure_scratch(cap);
    if (!col) return -1;
    int32_t k = 9 * cin;
    size_t row_bytes = (size_t)wpx * (size_t)k * 2;
    int32_t strip_h = row_bytes ? (int32_t)(cap / row_bytes) : h;
    if (strip_h < 1) strip_h = 1;
    if (strip_h > h) strip_h = h;
    int32_t kind = is_bf16 ? 2 : 0;

    for (int32_t bi = 0; bi < b; ++bi) {
        uint64_t x_b = x + (uint64_t)bi * (uint64_t)h * (uint64_t)wpx * (uint64_t)cin * 2u;
        uint64_t y_b = y + (uint64_t)bi * (uint64_t)h * (uint64_t)wpx * (uint64_t)cout * 2u;
        for (int32_t oh0 = 0; oh0 < h; oh0 += strip_h) {
            int32_t ohc = (oh0 + strip_h <= h) ? strip_h : (h - oh0);
            uint64_t tot = (uint64_t)ohc * (uint64_t)wpx * (uint64_t)k;
            uint32_t blocks = (uint32_t)((tot + 255) / 256);
            hipLaunchKernelGGL(k_im2col_3x3_s1_strip_16, dim3(blocks), dim3(256), 0, g_compute_stream,
                               (const uint16_t*)(uintptr_t)x_b, (uint16_t*)col, h, wpx, cin, oh0, ohc);
            uint64_t y_strip = y_b + (uint64_t)oh0 * (uint64_t)wpx * (uint64_t)cout * 2u;
            int32_t st = pfc_lt_gemm_ab(kind, (uint64_t)(uintptr_t)col, w_ohwi, y_strip, y_strip, ohc * wpx, cout, k, 1, 1.0f, 0.0f);
            if (st != 0) return -st;
        }
    }
    return 1; // caller applies bias + residual
}

int32_t pfc_cudnn_conv3x3_nhwc_f16(
    uint64_t x, uint64_t w, uint64_t, uint64_t, uint64_t y,
    int32_t b, int32_t h, int32_t wpx, int32_t cin, int32_t cout, int32_t stride, int32_t
) {
    if (stride != 1) return -2;
    return run_conv3x3_s1_nhwc(x, w, y, b, h, wpx, cin, cout, 0);
}

int32_t pfc_cudnn_conv2d_nhwc(
    uint64_t x, uint64_t w, uint64_t, uint64_t, uint64_t y,
    int32_t b, int32_t h, int32_t wpx, int32_t cin, int32_t cout,
    int32_t kh, int32_t kw, int32_t sh, int32_t sw, int32_t ph, int32_t pw,
    int32_t dh, int32_t dw, int32_t groups, int32_t is_bf16, int32_t
) {
    if (kh == 3 && kw == 3 && sh == 1 && sw == 1 && ph == 1 && pw == 1 && dh == 1 && dw == 1 && groups == 1) {
        return run_conv3x3_s1_nhwc(x, w, y, b, h, wpx, cin, cout, is_bf16);
    }
    if (kh == 1 && kw == 1 && sh == 1 && sw == 1 && ph == 0 && pw == 0 && groups == 1) {
        int32_t st = pfc_lt_gemm_ab(is_bf16 ? 2 : 0, x, w, y, y, b * h * wpx, cout, cin, 1, 1.0f, 0.0f);
        return st == 0 ? 1 : -st;
    }
    return -3;
}

// Native HIP Graphs
int32_t pfc_graph_begin(void) {
    return (int32_t)hipStreamBeginCapture(g_compute_stream, hipStreamCaptureModeGlobal);
}
uint64_t pfc_graph_end_instantiate(void) {
    hipGraph_t graph = nullptr;
    if (hipStreamEndCapture(g_compute_stream, &graph) != hipSuccess || !graph) return 0;
    hipGraphExec_t exec = nullptr;
    hipError_t err = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    (void)hipGraphDestroy(graph);
    if (err != hipSuccess) return 0;
    return (uint64_t)(uintptr_t)exec;
}
int32_t pfc_graph_launch(uint64_t exec_handle) {
    return (int32_t)hipGraphLaunch((hipGraphExec_t)(uintptr_t)exec_handle, g_compute_stream);
}
void pfc_graph_destroy(uint64_t exec_handle) {
    if (exec_handle) (void)hipGraphExecDestroy((hipGraphExec_t)(uintptr_t)exec_handle);
}

// ---------------------------------------------------------------------------
// Inference Kernel Dispatchers (`rocmk_*`)
// ---------------------------------------------------------------------------

int32_t rocmk_f32_to_bf16(uint64_t src, uint64_t dst, uint64_t n, uint64_t stream) {
    uint32_t b = (uint32_t)((n + 255) / 256);
    if (b) hipLaunchKernelGGL(k_f32_to_bf16, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream, (const float*)(uintptr_t)src, (uint16_t*)(uintptr_t)dst, n);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_bf16_to_f32(uint64_t src, uint64_t dst, uint64_t n, uint64_t stream) {
    uint32_t b = (uint32_t)((n + 255) / 256);
    if (b) hipLaunchKernelGGL(k_bf16_to_f32, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream, (const uint16_t*)(uintptr_t)src, (float*)(uintptr_t)dst, n);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_f32_to_f16(uint64_t src, uint64_t dst, uint64_t n, uint64_t stream) {
    uint32_t b = (uint32_t)((n + 255) / 256);
    if (b) hipLaunchKernelGGL(k_f32_to_f16, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream, (const float*)(uintptr_t)src, (uint16_t*)(uintptr_t)dst, n);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_bf16_to_f16(uint64_t src, uint64_t dst, uint64_t n, uint64_t stream) {
    uint32_t b = (uint32_t)((n + 255) / 256);
    if (b) hipLaunchKernelGGL(k_bf16_to_f16, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream, (const uint16_t*)(uintptr_t)src, (uint16_t*)(uintptr_t)dst, n);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_f16_to_bf16(uint64_t src, uint64_t dst, uint64_t n, uint64_t stream) {
    uint32_t b = (uint32_t)((n + 255) / 256);
    if (b) hipLaunchKernelGGL(k_f16_to_bf16, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream, (const uint16_t*)(uintptr_t)src, (uint16_t*)(uintptr_t)dst, n);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_fp8_to_bf16_scaled(uint64_t src, uint64_t dst, uint64_t n, float scale, uint64_t stream) {
    uint32_t b = (uint32_t)((n + 255) / 256);
    if (b) hipLaunchKernelGGL(k_fp8_to_bf16_scaled, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream, (const uint8_t*)(uintptr_t)src, (uint16_t*)(uintptr_t)dst, n, scale);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_embed_lookup_bf16(uint64_t ids, uint64_t tbl, uint64_t out, int32_t seq, int32_t d, int32_t is_fp8, float fp8_scale, uint64_t stream) {
    if (seq <= 0 || d <= 0) return 0;
    hipLaunchKernelGGL(k_embed_lookup_bf16, dim3((uint32_t)seq, (uint32_t)((d + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (const int32_t*)(uintptr_t)ids, (const uint8_t*)(uintptr_t)tbl, (uint16_t*)(uintptr_t)out, seq, d, is_fp8, fp8_scale);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_qwen_tap_pack_bf16(uint64_t src, uint64_t dst, int32_t seq, int32_t d, int32_t n_taps, int32_t tap_idx, int32_t interleave, uint64_t stream) {
    uint64_t tot = (uint64_t)seq * (uint64_t)d;
    uint32_t b = (uint32_t)((tot + 255) / 256);
    if (b) hipLaunchKernelGGL(k_qwen_tap_pack_bf16, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                              (const uint16_t*)(uintptr_t)src, (uint16_t*)(uintptr_t)dst, seq, d, n_taps, tap_idx, interleave);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_add_bias_residual_bf16(uint64_t y, uint64_t bias, uint64_t res, uint64_t gate, int32_t rows, int32_t d, uint64_t stream) {
    if (rows <= 0 || d <= 0) return 0;
    hipLaunchKernelGGL(k_add_bias_residual_bf16, dim3((uint32_t)rows, (uint32_t)((d + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (uint16_t*)(uintptr_t)y, (const uint16_t*)(uintptr_t)bias, (const uint16_t*)(uintptr_t)res, (const uint16_t*)(uintptr_t)gate, rows, d);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_add_bias_residual_f16(uint64_t y, uint64_t bias, uint64_t res, int64_t rows, int32_t d, uint64_t stream) {
    if (rows <= 0 || d <= 0) return 0;
    hipLaunchKernelGGL(k_add_bias_residual_f16, dim3((uint32_t)rows, (uint32_t)((d + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (uint16_t*)(uintptr_t)y, (const uint16_t*)(uintptr_t)bias, (const uint16_t*)(uintptr_t)res, rows, d);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_gated_res_inplace_bf16(uint64_t x, uint64_t y, uint64_t gate, int32_t rows, int32_t d, uint64_t stream) {
    if (rows <= 0 || d <= 0) return 0;
    hipLaunchKernelGGL(k_gated_res_inplace_bf16, dim3((uint32_t)rows, (uint32_t)((d + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)y, (const uint16_t*)(uintptr_t)gate, rows, d);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_silu_mul_bf16(uint64_t gate, uint64_t up, uint64_t out, uint64_t n, uint64_t stream) {
    uint32_t b = (uint32_t)((n + 255) / 256);
    if (b) hipLaunchKernelGGL(k_silu_mul_bf16, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream, (const uint16_t*)(uintptr_t)gate, (const uint16_t*)(uintptr_t)up, (uint16_t*)(uintptr_t)out, n);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_gelu_bf16(uint64_t x, uint64_t out, uint64_t n, uint64_t stream) {
    uint32_t b = (uint32_t)((n + 255) / 256);
    if (b) hipLaunchKernelGGL(k_gelu_bf16, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream, (const uint16_t*)(uintptr_t)x, (uint16_t*)(uintptr_t)out, n);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_silu_or_add_bcast_bf16(uint64_t a, uint64_t b, uint64_t dst, int32_t rows, int32_t d, int32_t flags, uint64_t stream) {
    if (rows <= 0 || d <= 0) return 0;
    hipLaunchKernelGGL(k_silu_or_add_bcast_bf16, dim3((uint32_t)rows, (uint32_t)((d + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (const uint16_t*)(uintptr_t)a, (const uint16_t*)(uintptr_t)b, (uint16_t*)(uintptr_t)dst, rows, d, flags);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_rmsnorm_bf16(uint64_t x, uint64_t w, uint64_t ms, uint64_t msh, uint64_t out, int32_t rows, int32_t d, float eps, uint64_t stream) {
    if (rows <= 0 || d <= 0) return 0;
    hipLaunchKernelGGL(k_rmsnorm_bf16, dim3((uint32_t)rows), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)w, (const uint16_t*)(uintptr_t)ms, (const uint16_t*)(uintptr_t)msh, (uint16_t*)(uintptr_t)out, rows, d, eps);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_adaln_bf16(uint64_t x, uint64_t sc, uint64_t sh, uint64_t out, int32_t rows, int32_t d, float eps, uint64_t stream) {
    if (rows <= 0 || d <= 0) return 0;
    hipLaunchKernelGGL(k_adaln_bf16, dim3((uint32_t)rows), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)sc, (const uint16_t*)(uintptr_t)sh, (uint16_t*)(uintptr_t)out, rows, d, eps);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_groupnorm_silu_nhwc_f16(uint64_t x, uint64_t g, uint64_t b, uint64_t out, int32_t batch, int32_t hw, int32_t c, int32_t groups, float eps, int32_t silu, uint64_t stream) {
    if (batch <= 0 || groups <= 0) return 0;
    hipLaunchKernelGGL(k_groupnorm_silu_nhwc_f16, dim3((uint32_t)(batch * groups)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)g, (const uint16_t*)(uintptr_t)b, (uint16_t*)(uintptr_t)out, batch, hw, c, groups, eps, silu);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_groupnorm_silu_nhwc_bf16(uint64_t x, uint64_t g, uint64_t b, uint64_t out, int32_t batch, int32_t hw, int32_t c, int32_t groups, float eps, int32_t silu, uint64_t stream) {
    if (batch <= 0 || groups <= 0) return 0;
    hipLaunchKernelGGL(k_groupnorm_silu_nhwc_bf16, dim3((uint32_t)(batch * groups)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)g, (const uint16_t*)(uintptr_t)b, (uint16_t*)(uintptr_t)out, batch, hw, c, groups, eps, silu);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_quant_bf16_to_i8_rowwise(uint64_t x, uint64_t q, uint64_t rs, int32_t m, int32_t k, int32_t do_convrot, uint64_t stream) {
    if (m <= 0 || k <= 0) return 0;
    hipLaunchKernelGGL(k_quant_bf16_to_i8_rowwise, dim3((uint32_t)m), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (const uint16_t*)(uintptr_t)x, (int8_t*)(uintptr_t)q, (float*)(uintptr_t)rs, m, k, do_convrot);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_adaln_to_i8_rowwise(uint64_t x, uint64_t sc, uint64_t sh, uint64_t q, uint64_t rs, int32_t m, int32_t d, float eps, int32_t do_convrot, uint64_t stream) {
    if (m <= 0 || d <= 0) return 0;
    hipLaunchKernelGGL(k_adaln_to_i8_rowwise, dim3((uint32_t)m), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)sc, (const uint16_t*)(uintptr_t)sh, (int8_t*)(uintptr_t)q, (float*)(uintptr_t)rs, m, d, eps, do_convrot);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_swiglu_to_bf16(uint64_t attn, uint64_t mlp, uint64_t out, int32_t m, int32_t da, int32_t dm, int32_t stride, uint64_t stream) {
    if (m <= 0) return 0;
    hipLaunchKernelGGL(k_swiglu_to_bf16, dim3((uint32_t)m, (uint32_t)((da + dm + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (const uint16_t*)(uintptr_t)attn, (const uint16_t*)(uintptr_t)mlp, (uint16_t*)(uintptr_t)out, m, da, dm, stride);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_swiglu_to_i8_rowwise(uint64_t attn, uint64_t mlp, uint64_t q, uint64_t rs, int32_t m, int32_t da, int32_t dm, int32_t stride, int32_t do_convrot, uint64_t stream) {
    if (m <= 0) return 0;
    hipLaunchKernelGGL(k_swiglu_to_i8_rowwise, dim3((uint32_t)m), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (const uint16_t*)(uintptr_t)attn, (const uint16_t*)(uintptr_t)mlp, (int8_t*)(uintptr_t)q, (float*)(uintptr_t)rs, m, da, dm, stride, do_convrot);
    return (int32_t)hipGetLastError();
}
int32_t rocmk_dequant_i32_to_bf16(uint64_t acc, uint64_t rs, uint64_t ws, uint64_t bias, uint64_t res, uint64_t gate, uint64_t out, int32_t m, int32_t n, int32_t wsc_vec, uint64_t stream) {
    if (m <= 0 || n <= 0) return 0;
    hipLaunchKernelGGL(k_dequant_i32_to_bf16, dim3((uint32_t)m, (uint32_t)((n + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (const int32_t*)(uintptr_t)acc, (const float*)(uintptr_t)rs, (const float*)(uintptr_t)ws,
                       (const uint16_t*)(uintptr_t)bias, (const uint16_t*)(uintptr_t)res, (const uint16_t*)(uintptr_t)gate,
                       (uint16_t*)(uintptr_t)out, m, n, wsc_vec);
    return (int32_t)hipGetLastError();
}

// Row-tiled RDNA 3 INT8 WMMA GEMM + Fused BF16 Dequant (adaptive VRAM-safe scratch cuts linear1 weight reads!)
int32_t rocmk_gemm_i8_dequant_bf16(
    uint64_t a_i8, uint64_t b_i8, uint64_t rs, uint64_t ws,
    uint64_t bias, uint64_t res, uint64_t gate, uint64_t out,
    int32_t m, int32_t n, int32_t k, int32_t wsc_vec, uint64_t stream
) {
    if (m <= 0 || n <= 0 || k <= 0) return 0;
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_init_unlocked();
    size_t want_bytes = (size_t)m * (size_t)n * 4u;
    size_t cap_lim = 512ull * 1024ull * 1024ull;
    if (g_scratch_bytes < cap_lim && want_bytes > 128ull * 1024ull * 1024ull) {
        size_t free_b = 0, tot_b = 0;
        if (hipMemGetInfo(&free_b, &tot_b) == hipSuccess) {
            if (free_b < 3072ull * 1024ull * 1024ull) {
                cap_lim = 192ull * 1024ull * 1024ull;
            } else if (free_b < 4608ull * 1024ull * 1024ull) {
                cap_lim = 384ull * 1024ull * 1024ull;
            }
        }
    }
    const size_t cap = (want_bytes < cap_lim) ? want_bytes : cap_lim;
    void* acc = ensure_scratch(cap);
    if (!acc) return -1;
    int32_t max_rows = (int32_t)(cap / ((size_t)n * 4u));
    if (max_rows < 1) max_rows = 1;
    if (max_rows > m) max_rows = m;
    hipStream_t st_hip = (hipStream_t)(uintptr_t)stream;
    (void)hipblasSetStream(g_hipblas, st_hip);

    for (int32_t r0 = 0; r0 < m; r0 += max_rows) {
        int32_t rc = (r0 + max_rows <= m) ? max_rows : (m - r0);
        int32_t alpha_i = 1, beta_i = 0;
        hipblasStatus_t st = hipblasGemmEx(
            g_hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, n, rc, k,
            &alpha_i,
            (const void*)(uintptr_t)b_i8, HIP_R_8I, k,
            (const void*)(uintptr_t)(a_i8 + (uint64_t)r0 * (uint64_t)k), HIP_R_8I, k,
            &beta_i,
            acc, HIP_R_32I, n,
            HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT
        );
        if (st != HIPBLAS_STATUS_SUCCESS) return (int32_t)st;
        uint64_t res_r = res ? (res + (uint64_t)r0 * (uint64_t)n * 2u) : 0u;
        uint64_t out_r = out + (uint64_t)r0 * (uint64_t)n * 2u;
        uint64_t rs_r  = rs + (uint64_t)r0 * 4u;
        hipLaunchKernelGGL(k_dequant_i32_to_bf16, dim3((uint32_t)rc, (uint32_t)((n + 255) / 256)), dim3(256), 0, st_hip,
                           (const int32_t*)acc, (const float*)(uintptr_t)rs_r, (const float*)(uintptr_t)ws,
                           (const uint16_t*)(uintptr_t)bias, (const uint16_t*)(uintptr_t)res_r, (const uint16_t*)(uintptr_t)gate,
                           (uint16_t*)(uintptr_t)out_r, rc, n, wsc_vec);
    }
    return (int32_t)hipGetLastError();
}

int32_t rocmk_dequant_i8_weight_to_bf16(uint64_t w_i8, uint64_t w_sc, uint64_t dst, int32_t n, int32_t k, uint64_t stream) {
    uint64_t tot = (uint64_t)n * (uint64_t)k;
    uint32_t b = (uint32_t)((tot + 255) / 256);
    if (b) hipLaunchKernelGGL(k_dequant_i8_weight_to_bf16, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                              (const int8_t*)(uintptr_t)w_i8, (const float*)(uintptr_t)w_sc, (uint16_t*)(uintptr_t)dst, n, k);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_qk_rmsnorm_rope_bf16(
    uint64_t q, uint64_t k, uint64_t qw, uint64_t kw, uint64_t cos_t, uint64_t sin_t,
    int32_t b, int32_t s, int32_t hq, int32_t hkv, int32_t d,
    int32_t qs, int32_t ks, float eps, int32_t is_pairwise, uint64_t stream
) {
    if (b <= 0 || s <= 0 || hq <= 0) return 0;
    uint32_t th = (d <= 128) ? 128u : 256u;
    hipLaunchKernelGGL(k_qk_rmsnorm_rope_bf16, dim3((uint32_t)(b * s), (uint32_t)(hq + (k ? hkv : 0))), dim3(th), 0, (hipStream_t)(uintptr_t)stream,
                       (uint16_t*)(uintptr_t)q, (uint16_t*)(uintptr_t)k, (const uint16_t*)(uintptr_t)qw, (const uint16_t*)(uintptr_t)kw,
                       (const float*)(uintptr_t)cos_t, (const float*)(uintptr_t)sin_t, b, s, hq, hkv, d, qs, ks, eps, is_pairwise);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_flash_sdpa_bf16_hd128(
    uint64_t q, uint64_t k, uint64_t v, uint64_t o, uint64_t lse,
    int32_t b, int32_t hq, int32_t hkv, int32_t sq, int32_t sk,
    int32_t qs, int32_t ks, int32_t vs, int32_t os,
    int32_t flags, int32_t valid_k_len, float scale, uint64_t stream
) {
    if (b <= 0 || hq <= 0 || sq <= 0 || sk <= 0) return 0;
    hipStream_t st_hip = (hipStream_t)(uintptr_t)stream;

    // Fast path: Native RDNA 3 Wave32 FULL-INT8 WMMA SageAttention (2.22x faster, cos_sim = 0.99997)!
    // flags bit 2 (4) forces exact BF16 FlashSDPA (used by Pixal3D 3D sparse-voxel geometry).
    // Set BLOOD3D_DEBUG_FLAGS=2 to force exact BF16 FlashSDPA globally for A/B testing.
    if (lse == 0u && (flags & 7) == 0 && sq >= 256 && sk >= 256 &&
        (valid_k_len <= 0 || valid_k_len >= sk) && (g_debug_flags & 2) == 0) {
        int32_t sk_pad = ((sk + 63) / 64) * 64;
        int32_t n_ktiles = sk_pad >> 6;
        auto a256 = [](size_t x) -> size_t { return (x + 255u) & ~255u; };
        size_t sz_qi8  = a256((size_t)b * (size_t)hq  * (size_t)sq * 128u);
        size_t sz_qsc  = a256((size_t)b * (size_t)hq  * (size_t)sq * 4u);
        size_t sz_ki8  = a256((size_t)b * (size_t)hkv * (size_t)sk_pad * 128u);
        size_t sz_ksc  = a256((size_t)b * (size_t)hkv * (size_t)sk_pad * 4u);
        size_t sz_vam  = a256((size_t)b * (size_t)hkv * 128u * 4u);
        size_t sz_vsc  = a256((size_t)b * (size_t)hkv * 128u * 4u);
        size_t sz_vi8  = a256((size_t)b * (size_t)hkv * (size_t)sk_pad * 128u);
        size_t total_need = sz_qi8 + sz_qsc + sz_ki8 + sz_ksc + sz_vam + sz_vsc + sz_vi8;

        void* base = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_rt_mu);
            ensure_init_unlocked();
            base = ensure_sage_scratch(total_need);
        }
        if (base != nullptr) {
            uint8_t* p = (uint8_t*)base;
            int8_t* q_i8   = (int8_t*)p;  p += sz_qi8;
            float*  q_sc   = (float*)p;   p += sz_qsc;
            int8_t* k_i8   = (int8_t*)p;  p += sz_ki8;
            float*  k_sc   = (float*)p;   p += sz_ksc;
            float*  v_amax = (float*)p;   p += sz_vam;
            float*  v_sc   = (float*)p;   p += sz_vsc;
            int8_t* v_i8_t = (int8_t*)p;

            hipLaunchKernelGGL(k_sage_quant_qk_i8, dim3((uint32_t)(b * hq), (uint32_t)sq), dim3(128), 0, st_hip,
                               (const uint16_t*)(uintptr_t)q, q_i8, q_sc, b, hq, sq, sq, qs);
            hipLaunchKernelGGL(k_sage_quant_qk_i8, dim3((uint32_t)(b * hkv), (uint32_t)sk_pad), dim3(128), 0, st_hip,
                               (const uint16_t*)(uintptr_t)k, k_i8, k_sc, b, hkv, sk, sk_pad, ks);
            (void)hipMemsetAsync(v_amax, 0, (size_t)b * (size_t)hkv * 128u * 4u, st_hip);
            hipLaunchKernelGGL(k_sage_v_amax, dim3((uint32_t)(b * hkv), (uint32_t)((sk + 255) / 256)), dim3(128), 0, st_hip,
                               (const uint16_t*)(uintptr_t)v, v_amax, b, hkv, sk, vs);
            hipLaunchKernelGGL(k_sage_v_quant_tiled_t, dim3((uint32_t)(b * hkv), (uint32_t)n_ktiles), dim3(128), 0, st_hip,
                               (const uint16_t*)(uintptr_t)v, v_amax, v_i8_t, v_sc, b, hkv, sk, n_ktiles, vs);
            hipLaunchKernelGGL(k_sage_i8_v3_br128, dim3((uint32_t)(b * hq), (uint32_t)((sq + 127) / 128)), dim3(256), 0, st_hip,
                               q_i8, q_sc, k_i8, k_sc, v_i8_t, v_sc, (uint16_t*)(uintptr_t)o,
                               b, hq, hkv, sq, sk, sk_pad, os, scale);
            return (int32_t)hipGetLastError();
        }
    }

    dim3 grid((uint32_t)(b * hq), (uint32_t)((sq + 63) / 64));
    hipLaunchKernelGGL(k_flash_sdpa_bf16_hd128, grid, dim3(128), 0, st_hip,
                       (const uint16_t*)(uintptr_t)q, (const uint16_t*)(uintptr_t)k, (const uint16_t*)(uintptr_t)v,
                       (uint16_t*)(uintptr_t)o, (float*)(uintptr_t)lse,
                       b, hq, hkv, sq, sk, qs, ks, vs, os, flags, valid_k_len, scale);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_bf16_sub_out(uint64_t a, uint64_t b, uint64_t out, uint64_t n, uint64_t stream) {
    uint32_t bl = (uint32_t)((n + 255u) / 256u);
    if (bl) hipLaunchKernelGGL(k_bf16_sub_out, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                               (const uint16_t*)(uintptr_t)a, (const uint16_t*)(uintptr_t)b, (uint16_t*)(uintptr_t)out, n);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_bf16_add_inplace(uint64_t dst, uint64_t delta, uint64_t n, uint64_t stream) {
    uint32_t bl = (uint32_t)((n + 255u) / 256u);
    if (bl) hipLaunchKernelGGL(k_bf16_add_inplace, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                               (uint16_t*)(uintptr_t)dst, (const uint16_t*)(uintptr_t)delta, n);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_bf16_sub_l1_ratio(uint64_t a, uint64_t b, uint64_t prev, uint64_t out_res, uint64_t stats2, uint64_t n, uint64_t stream) {
    hipStream_t st_hip = (hipStream_t)(uintptr_t)stream;
    (void)hipMemsetAsync((void*)(uintptr_t)stats2, 0, 8u, st_hip);
    uint32_t bl = (uint32_t)((n + 255u) / 256u);
    if (bl > 1024u) bl = 1024u;
    if (bl) hipLaunchKernelGGL(k_bf16_sub_l1_ratio, dim3(bl), dim3(256), 0, st_hip,
                               (const uint16_t*)(uintptr_t)a, (const uint16_t*)(uintptr_t)b,
                               (const uint16_t*)(uintptr_t)prev, (uint16_t*)(uintptr_t)out_res,
                               (float*)(uintptr_t)stats2, n);
    return (int32_t)hipGetLastError();
}

// Double-buffered async pinned-host -> VRAM weight streaming event primitives (zero CPU stall!)
int32_t pfc_slot_copy_record(int32_t slot) {
    if (slot < 0 || slot > 1 || !g_slot_copy_done[slot]) return -1;
    return (int32_t)hipEventRecord(g_slot_copy_done[slot], g_copy_stream);
}
int32_t pfc_slot_compute_wait_copy(int32_t slot) {
    if (slot < 0 || slot > 1 || !g_slot_copy_done[slot]) return -1;
    return (int32_t)hipStreamWaitEvent(g_compute_stream, g_slot_copy_done[slot], 0);
}
int32_t pfc_slot_compute_record(int32_t slot) {
    if (slot < 0 || slot > 1 || !g_slot_comp_done[slot]) return -1;
    return (int32_t)hipEventRecord(g_slot_comp_done[slot], g_compute_stream);
}
int32_t pfc_slot_copy_wait_compute(int32_t slot) {
    if (slot < 0 || slot > 1 || !g_slot_comp_done[slot]) return -1;
    return (int32_t)hipStreamWaitEvent(g_copy_stream, g_slot_comp_done[slot], 0);
}
int32_t pfc_memcpy_h2h_raw(uint64_t dst, uint64_t src, uint64_t bytes) {
    if (!dst || !src || !bytes) return 0;
    memcpy((void*)(uintptr_t)dst, (const void*)(uintptr_t)src, (size_t)bytes);
    return 0;
}
int32_t pfc_host_register_ro(uint64_t addr, uint64_t bytes) {
    if (!addr || !bytes) return -1;
    return (int32_t)hipHostRegister((void*)(uintptr_t)addr, (size_t)bytes, hipHostRegisterReadOnly);
}
void pfc_host_unregister(uint64_t addr) {
    if (addr) (void)hipHostUnregister((void*)(uintptr_t)addr);
}

int32_t rocmk_lse_merge_2way_bf16(uint64_t oa, uint64_t ob, uint64_t la, uint64_t lb, uint64_t out, int32_t m, int32_t d, uint64_t stream) {
    if (m <= 0 || d <= 0) return 0;
    hipLaunchKernelGGL(k_lse_merge_2way_bf16, dim3((uint32_t)m, (uint32_t)((d + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (const uint16_t*)(uintptr_t)oa, (const uint16_t*)(uintptr_t)ob, (const float*)(uintptr_t)la, (const float*)(uintptr_t)lb, (uint16_t*)(uintptr_t)out, m, d);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_lse_merge_nag_bf16(
    uint64_t o_ii, uint64_t o_ip, uint64_t o_in, uint64_t l_ii, uint64_t l_ip, uint64_t l_in,
    uint64_t out_bf16, uint64_t q_out, uint64_t rs, int32_t m, int32_t d, float scale, float tau, float alpha, int32_t do_convrot, uint64_t stream
) {
    if (m <= 0 || d <= 0) return 0;
    hipLaunchKernelGGL(k_lse_merge_nag_bf16, dim3((uint32_t)m), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                       (const uint16_t*)(uintptr_t)o_ii, (const uint16_t*)(uintptr_t)o_ip, (const uint16_t*)(uintptr_t)o_in,
                       (const float*)(uintptr_t)l_ii, (const float*)(uintptr_t)l_ip, (const float*)(uintptr_t)l_in,
                       (uint16_t*)(uintptr_t)out_bf16, (int8_t*)(uintptr_t)q_out, (float*)(uintptr_t)rs,
                       m, d, scale, tau, alpha, do_convrot);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_oihw_to_ohwi_gen(uint64_t src, uint64_t dst, int32_t cout, int32_t cin, int32_t k_area, uint64_t stream) {
    uint64_t tot = (uint64_t)cout * (uint64_t)cin * (uint64_t)k_area;
    uint32_t b = (uint32_t)((tot + 255) / 256);
    if (b) hipLaunchKernelGGL(k_oihw_to_ohwi_gen, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                              (const uint16_t*)(uintptr_t)src, (uint16_t*)(uintptr_t)dst, cout, cin, k_area);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_im2col_3x3_s2_asym_strip_f16(uint64_t x, uint64_t col, int32_t h, int32_t w, int32_t c, int32_t oh0, int32_t oh_cnt, uint64_t stream) {
    uint64_t tot = (uint64_t)oh_cnt * (uint64_t)(w / 2) * 9u * (uint64_t)c;
    uint32_t b = (uint32_t)((tot + 255) / 256);
    if (b) hipLaunchKernelGGL(k_im2col_3x3_s2_asym_strip_16, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                              (const uint16_t*)(uintptr_t)x, (uint16_t*)(uintptr_t)col, h, w, c, oh0, oh_cnt);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_upsample2x_nhwc_f16(uint64_t x, uint64_t out, int32_t b, int32_t h, int32_t w, int32_t c, uint64_t stream) {
    uint64_t tot = (uint64_t)b * (uint64_t)(h * 2) * (uint64_t)(w * 2) * (uint64_t)c;
    uint32_t bl = (uint32_t)((tot + 255) / 256);
    if (bl) hipLaunchKernelGGL(k_upsample2x_nhwc_16, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                               (const uint16_t*)(uintptr_t)x, (uint16_t*)(uintptr_t)out, b, h, w, c);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_softmax_rows_f16(uint64_t x, int32_t rows, int32_t cols, float scale, uint64_t stream) {
    if (rows <= 0 || cols <= 0) return 0;
    hipLaunchKernelGGL(k_softmax_rows_f16, dim3((uint32_t)rows), dim3(256), 0, (hipStream_t)(uintptr_t)stream, (uint16_t*)(uintptr_t)x, rows, cols, scale);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_softmax_rows_bf16(uint64_t x, int32_t rows, int32_t cols, float scale, uint64_t stream) {
    if (rows <= 0 || cols <= 0) return 0;
    hipLaunchKernelGGL(k_softmax_rows_bf16, dim3((uint32_t)rows), dim3(256), 0, (hipStream_t)(uintptr_t)stream, (uint16_t*)(uintptr_t)x, rows, cols, scale);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_rgb_u8_to_nhwc_f16(uint64_t src, uint64_t dst, int64_t n, float scale, float offset, uint64_t stream) {
    uint32_t b = (uint32_t)(((uint64_t)n + 255) / 256);
    if (b) hipLaunchKernelGGL(k_rgb_u8_to_nhwc_f16, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream, (const uint8_t*)(uintptr_t)src, (uint16_t*)(uintptr_t)dst, (uint64_t)n, scale, offset);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_vae_nhwc_to_rgb_u8(uint64_t src, uint64_t dst, int64_t n, uint64_t stream) {
    uint32_t b = (uint32_t)(((uint64_t)n + 255) / 256);
    if (b) hipLaunchKernelGGL(k_vae_nhwc_to_rgb_u8, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream, (const uint16_t*)(uintptr_t)src, (uint8_t*)(uintptr_t)dst, (uint64_t)n);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_moments_split_norm_bf16(uint64_t src, uint64_t dst, uint64_t mean, uint64_t std_v, int32_t n_pix, int32_t c, int32_t denorm, uint64_t stream) {
    uint64_t tot = (uint64_t)n_pix * (uint64_t)c;
    uint32_t b = (uint32_t)((tot + 255) / 256);
    if (b) hipLaunchKernelGGL(k_moments_split_norm_bf16, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                              (const uint16_t*)(uintptr_t)src, (uint16_t*)(uintptr_t)dst, (const float*)(uintptr_t)mean, (const float*)(uintptr_t)std_v, n_pix, c, denorm);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_flux2_patchify_bn_bf16(uint64_t src, uint64_t dst, uint64_t bn_m, uint64_t bn_v, uint64_t sc, uint64_t sh, int32_t b, int32_t h, int32_t w, int32_t decode, uint64_t stream) {
    uint64_t tot = (uint64_t)b * (uint64_t)h * (uint64_t)w * 128u;
    uint32_t bl = (uint32_t)((tot + 255) / 256);
    if (bl) hipLaunchKernelGGL(k_flux2_patchify_bn_bf16, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                               (const uint16_t*)(uintptr_t)src, (uint16_t*)(uintptr_t)dst,
                               (const float*)(uintptr_t)bn_m, (const float*)(uintptr_t)bn_v,
                               (const float*)(uintptr_t)sc, (const float*)(uintptr_t)sh, b, h, w, decode);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_flow_euler_step_f32(uint64_t x_f32, uint64_t v_bf16, uint64_t x_bf16, uint64_t n, float dt, uint64_t stream) {
    uint32_t b = (uint32_t)((n + 255) / 256);
    if (b) hipLaunchKernelGGL(k_flow_euler_step_f32, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                              (float*)(uintptr_t)x_f32, (const uint16_t*)(uintptr_t)v_bf16, (uint16_t*)(uintptr_t)x_bf16, n, dt);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_flow_cfg_euler_step_f32(uint64_t x_f32, uint64_t vc, uint64_t vu, uint64_t x_bf16, uint64_t n, float cfg, float dt, uint64_t stream) {
    uint32_t b = (uint32_t)((n + 255) / 256);
    if (b) hipLaunchKernelGGL(k_flow_cfg_euler_step_f32, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
                              (float*)(uintptr_t)x_f32, (const uint16_t*)(uintptr_t)vc, (const uint16_t*)(uintptr_t)vu, (uint16_t*)(uintptr_t)x_bf16, n, cfg, dt);
    return (int32_t)hipGetLastError();
}

// Native RDNA 3 In-Place WMMA BF16 LoRA Bypass: base_out[M, N] += scale * (X[M, K] @ down[R, K]^T) @ up[N, R]^T
int32_t rocmk_lora_bypass_bf16_inplace(
    uint64_t x, uint64_t base_out, uint64_t down, uint64_t up,
    int32_t m, int32_t k, int32_t r, int32_t n, float scale, uint64_t stream
) {
    if (m <= 0 || k <= 0 || r <= 0 || n <= 0) return 0;
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_init_unlocked();
    hipStream_t st_hip = (hipStream_t)(uintptr_t)stream;
    (void)hipblasSetStream(g_hipblas, st_hip);
    size_t need = (size_t)m * (size_t)r * 2u;
    if (need > g_lora_scratch_bytes) {
        if (g_lora_scratch) { (void)hipFree(g_lora_scratch); g_lora_scratch = nullptr; g_lora_scratch_bytes = 0; }
        if (hipMalloc(&g_lora_scratch, need) != hipSuccess) return -1;
        g_lora_scratch_bytes = need;
    }
    float one = 1.0f, zero = 0.0f;
    hipblasStatus_t st = hipblasGemmEx(
        g_hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, r, m, k,
        &one, (const void*)(uintptr_t)down, HIP_R_16BF, k,
        (const void*)(uintptr_t)x, HIP_R_16BF, k,
        &zero, g_lora_scratch, HIP_R_16BF, r,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT
    );
    if (st != HIPBLAS_STATUS_SUCCESS) return (int32_t)st;
    st = hipblasGemmEx(
        g_hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, r,
        &scale, (const void*)(uintptr_t)up, HIP_R_16BF, r,
        (const void*)g_lora_scratch, HIP_R_16BF, r,
        &one, (void*)(uintptr_t)base_out, HIP_R_16BF, n,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT
    );
    return (int32_t)st;
}

__global__ void k_dequant_nvfp4_comfy_to_bf16(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ sc_e4m3,
    uint16_t* __restrict__ out_bf16,
    int32_t n, int32_t k, float tensor_scale
) {
    static constexpr float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t half_total = (uint64_t)n * (uint64_t)(k >> 1);
    if (idx >= half_total) return;
    int32_t half_k = k >> 1;
    int32_t row = (int32_t)(idx / (uint64_t)half_k);
    int32_t col_pair = (int32_t)(idx % (uint64_t)half_k);
    int32_t col0 = col_pair << 1;

    // Swizzled 128x4 cuBLAS block-scale index (exact comfy_kitchen::from_blocked!)
    int32_t n_col_blocks = ((k >> 4) + 3) >> 2;
    int32_t rb = row >> 7;
    int32_t r_in = row & 127;
    int32_t r_grp = r_in >> 5;
    int32_t r_sub = r_in & 31;
    int32_t blk_col = col0 >> 4;
    int32_t cb = blk_col >> 2;
    int32_t c_sub = blk_col & 3;
    uint64_t sc_idx = ((uint64_t)(rb * n_col_blocks + cb) << 9) + (uint64_t)(r_sub * 16 + r_grp * 4 + c_sub);
    float total_sc = tensor_scale * fp8_e4m3fn_to_f32_dev(sc_e4m3[sc_idx]);

    uint8_t byte_val = w_u8[idx];
    uint32_t hi_nib = (byte_val >> 4) & 0x0Fu;
    uint32_t lo_nib = byte_val & 0x0Fu;
    uint64_t out_base = (uint64_t)row * (uint64_t)k + (uint64_t)col0;
    out_bf16[out_base]     = f32_to_bf16_dev(lut[hi_nib] * total_sc);
    out_bf16[out_base + 1] = f32_to_bf16_dev(lut[lo_nib] * total_sc);
}

int32_t rocmk_dequant_nvfp4_comfy_to_bf16(
    uint64_t w_u8, uint64_t sc_e4m3, uint64_t out_bf16,
    int32_t n, int32_t k, float tensor_scale, uint64_t stream
) {
    uint64_t half_total = (uint64_t)n * (uint64_t)(k >> 1);
    uint32_t b = (uint32_t)((half_total + 255) / 256);
    if (b) hipLaunchKernelGGL(
        k_dequant_nvfp4_comfy_to_bf16, dim3(b), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint8_t*)(uintptr_t)w_u8, (const uint8_t*)(uintptr_t)sc_e4m3,
        (uint16_t*)(uintptr_t)out_bf16, n, k, tensor_scale
    );
    return (int32_t)hipGetLastError();
}

#include "rocm_3d_vision_kernels.hip"
#include "rocm_solid_remesh.hip"

} // extern "C"
