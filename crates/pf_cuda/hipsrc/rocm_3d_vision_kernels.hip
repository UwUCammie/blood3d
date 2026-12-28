// ============================================================================
// Pure-Blood AMD RDNA 3 (gfx1100 Wave32) 3D Vision, Geometry & Rendering Kernels
// Included directly into rocm_infer_runtime.hip inside extern "C" context.
// Covers: DINOv3-L + NAF, BiRefNet (Swin-L + DeformConv2d), Pixal3D Multi-View,
//         Trellis2 Dense/Sparse 3D Conv VAE, and Wave32 HIP World-Normal Rasterizer!
// ============================================================================

// --- 1. Affine LayerNorm (BF16 & FP16) + LayerScale Residual ---
__global__ void k_layernorm_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out,
    int32_t rows, int32_t d, float eps
) {
    int32_t row = (int32_t)blockIdx.x;
    if (row >= rows) return;
    __shared__ float red[8];
    const uint16_t* xr = x + (uint64_t)row * (uint64_t)d;
    uint16_t* yr = out + (uint64_t)row * (uint64_t)d;
    float s = 0.0f;
    for (int32_t c = threadIdx.x; c < d; c += blockDim.x) s += bf16_to_f32_dev(xr[c]);
    float mean = block_reduce_sum_256(s, red) / (float)d;
    float v = 0.0f;
    for (int32_t c = threadIdx.x; c < d; c += blockDim.x) {
        float diff = bf16_to_f32_dev(xr[c]) - mean;
        v += diff * diff;
    }
    float rstd = rsqrtf(block_reduce_sum_256(v, red) / (float)d + eps);
    for (int32_t c = threadIdx.x; c < d; c += blockDim.x) {
        float val = (bf16_to_f32_dev(xr[c]) - mean) * rstd;
        if (w) val *= bf16_to_f32_dev(w[c]);
        if (b) val += bf16_to_f32_dev(b[c]);
        yr[c] = f32_to_bf16_dev(val);
    }
}

__global__ void k_layernorm_f16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out,
    int32_t rows, int32_t d, float eps
) {
    int32_t row = (int32_t)blockIdx.x;
    if (row >= rows) return;
    __shared__ float red[8];
    const uint16_t* xr = x + (uint64_t)row * (uint64_t)d;
    uint16_t* yr = out + (uint64_t)row * (uint64_t)d;
    float s = 0.0f;
    for (int32_t c = threadIdx.x; c < d; c += blockDim.x) s += f16_to_f32_dev(xr[c]);
    float mean = block_reduce_sum_256(s, red) / (float)d;
    float v = 0.0f;
    for (int32_t c = threadIdx.x; c < d; c += blockDim.x) {
        float diff = f16_to_f32_dev(xr[c]) - mean;
        v += diff * diff;
    }
    float rstd = rsqrtf(block_reduce_sum_256(v, red) / (float)d + eps);
    for (int32_t c = threadIdx.x; c < d; c += blockDim.x) {
        float val = (f16_to_f32_dev(xr[c]) - mean) * rstd;
        if (w) val *= f16_to_f32_dev(w[c]);
        if (b) val += f16_to_f32_dev(b[c]);
        yr[c] = f32_to_f16_dev(val);
    }
}

__global__ void k_layerscale_res_bf16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ lam,
    const uint16_t* __restrict__ res,
    uint16_t* __restrict__ out,
    int32_t rows, int32_t d
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t n = (uint64_t)rows * (uint64_t)d;
    if (i >= n) return;
    int32_t c = (int32_t)(i % (uint64_t)d);
    float v = bf16_to_f32_dev(res[i]) + bf16_to_f32_dev(x[i]) * bf16_to_f32_dev(lam[c]);
    out[i] = f32_to_bf16_dev(v);
}

__global__ void k_gelu_f16(const uint16_t* __restrict__ x, uint16_t* __restrict__ out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = f16_to_f32_dev(x[i]);
    // Exact erf GELU (DINOv3 & BiRefNet use nn.GELU())
    out[i] = f32_to_f16_dev(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
}

__global__ void k_gelu_exact_bf16(const uint16_t* __restrict__ x, uint16_t* __restrict__ out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = bf16_to_f32_dev(x[i]);
    out[i] = f32_to_bf16_dev(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
}

__global__ void k_relu_f16(const uint16_t* __restrict__ x, uint16_t* __restrict__ out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = f16_to_f32_dev(x[i]);
    out[i] = f32_to_f16_dev(v > 0.0f ? v : 0.0f);
}

__global__ void k_sigmoid_mul_f16(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ gate_1ch,
    uint16_t* __restrict__ out,
    int32_t hw, int32_t c
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t n = (uint64_t)hw * (uint64_t)c;
    if (i >= n) return;
    int32_t p = (int32_t)(i / (uint64_t)c);
    float g = 1.0f / (1.0f + expf(-f16_to_f32_dev(gate_1ch[p])));
    out[i] = f32_to_f16_dev(f16_to_f32_dev(x[i]) * g);
}

// --- 2. DINOv3-L: 16x16 Patch Im2Col + 2D Split-Half RoPE + WMMA FlashAttention-2 HD=64 ---
__global__ void k_dino_patch16_im2col_bf16(
    const uint8_t* __restrict__ rgb_u8,
    uint16_t* __restrict__ col_bf16,
    int32_t H, int32_t W
) {
    // Output shape: [(H/16)*(W/16), 3*16*16 = 768] in CHW patch order matching PyTorch Conv2d weight [1024, 3, 16, 16]!
    int32_t ph = H >> 4;
    int32_t pw = W >> 4;
    int32_t n_patches = ph * pw;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)n_patches * 768u;
    if (idx >= total) return;
    int32_t p = (int32_t)(idx / 768u);
    int32_t k = (int32_t)(idx % 768u);
    int32_t py = p / pw;
    int32_t px = p % pw;
    int32_t ch = k >> 8;          // 0..2
    int32_t rem = k & 255;
    int32_t ky = rem >> 4;        // 0..15
    int32_t kx = rem & 15;        // 0..15
    int32_t y = (py << 4) + ky;
    int32_t x = (px << 4) + kx;
    static constexpr float mean[3] = {0.485f, 0.456f, 0.406f};
    static constexpr float inv_std[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};
    float v = ((float)rgb_u8[((uint64_t)y * (uint64_t)W + (uint64_t)x) * 3u + (uint64_t)ch] * (1.0f / 255.0f) - mean[ch]) * inv_std[ch];
    col_bf16[idx] = f32_to_bf16_dev(v);
}

__global__ void k_dino_rope_bf16(
    uint16_t* __restrict__ Q,
    uint16_t* __restrict__ K,
    const float* __restrict__ cos_t, // [n_patches, hd]
    const float* __restrict__ sin_t, // [n_patches, hd]
    int32_t seq, int32_t n_prefix, int32_t heads, int32_t hd
) {
    int32_t th = (int32_t)blockIdx.x;
    int32_t n_patches = seq - n_prefix;
    int32_t pi = th / heads;
    int32_t h  = th % heads;
    if (pi >= n_patches) return;
    int32_t half = hd >> 1;
    int32_t tid = threadIdx.x;
    if (tid >= half) return;
    int32_t tok = n_prefix + pi;
    int32_t stride = heads * hd;
    float c0 = cos_t[(uint64_t)pi * (uint64_t)hd + (uint64_t)tid];
    float s0 = sin_t[(uint64_t)pi * (uint64_t)hd + (uint64_t)tid];
    float c1 = cos_t[(uint64_t)pi * (uint64_t)hd + (uint64_t)(tid + half)];
    float s1 = sin_t[(uint64_t)pi * (uint64_t)hd + (uint64_t)(tid + half)];
    // Note: in DINOv3 angles = angles.tile(2), so cos[tid] == cos[tid + half]
    uint16_t* qp = Q + (uint64_t)tok * (uint64_t)stride + (uint64_t)h * (uint64_t)hd;
    float q0 = bf16_to_f32_dev(qp[tid]);
    float q1 = bf16_to_f32_dev(qp[tid + half]);
    qp[tid]        = f32_to_bf16_dev(q0 * c0 - q1 * s0);
    qp[tid + half] = f32_to_bf16_dev(q1 * c1 + q0 * s1);

    uint16_t* kp = K + (uint64_t)tok * (uint64_t)stride + (uint64_t)h * (uint64_t)hd;
    float k0 = bf16_to_f32_dev(kp[tid]);
    float k1 = bf16_to_f32_dev(kp[tid + half]);
    kp[tid]        = f32_to_bf16_dev(k0 * c0 - k1 * s0);
    kp[tid + half] = f32_to_bf16_dev(k1 * c1 + k0 * s1);
}

// Native gfx1100 WMMA FlashAttention-2 for HD=64 (DINOv3-L 16H x 64HD!)
__global__ void k_flash_sdpa_bf16_hd64(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    uint16_t* __restrict__ O,
    int32_t B, int32_t Hq, int32_t Hkv,
    int32_t Sq, int32_t Sk,
    int32_t qs, int32_t ks, int32_t vs, int32_t os,
    float scale
) {
    int32_t bh = (int32_t)blockIdx.x;
    int32_t b = bh / Hq;
    int32_t h = bh % Hq;
    if (b >= B) return;
    int32_t hkv = h / (Hq / Hkv);

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int sub  = lane & 15;
    int half = lane >> 4;
    int32_t q_base = (int32_t)blockIdx.y * 64 + warp * 16;

    const uint16_t* Q_b = Q + (uint64_t)b * (uint64_t)Sq * (uint64_t)qs + (uint64_t)h * 64u;
    const uint16_t* K_b = K + (uint64_t)b * (uint64_t)Sk * (uint64_t)ks + (uint64_t)hkv * 64u;
    const uint16_t* V_b = V + (uint64_t)b * (uint64_t)Sk * (uint64_t)vs + (uint64_t)hkv * 64u;
    uint16_t* O_b       = O + (uint64_t)b * (uint64_t)Sq * (uint64_t)os + (uint64_t)h * 64u;

    wmma_bf16x16 q_reg[4];
    int32_t q_load_row = q_base + sub;
    if (q_load_row < Sq) {
        const uint16_t* qr = Q_b + (uint64_t)q_load_row * (uint64_t)qs;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) q_reg[dt][j] = (short)qr[dt * 16 + j];
        }
    } else {
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) q_reg[dt][j] = 0;
        }
    }

    wmma_f32x8 accO[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) accO[dt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    float m_i[8], l_i[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { m_i[i] = -1e30f; l_i[i] = 0.0f; }

    __shared__ uint16_t sK[32][72];
    __shared__ uint16_t sVT[64][36];
    __shared__ uint16_t sP[4][16][36];

    for (int32_t k0 = 0; k0 < Sk; k0 += 32) {
        int32_t tile_len = min(32, Sk - k0);
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int r  = idx >> 4;
            int c4 = (idx & 15) << 2;
            if (r < tile_len) {
                const uint16_t* kr = K_b + (uint64_t)(k0 + r) * (uint64_t)ks + (uint64_t)c4;
                const uint16_t* vr = V_b + (uint64_t)(k0 + r) * (uint64_t)vs + (uint64_t)c4;
                sK[r][c4+0]=kr[0]; sK[r][c4+1]=kr[1]; sK[r][c4+2]=kr[2]; sK[r][c4+3]=kr[3];
                sVT[c4+0][r]=vr[0]; sVT[c4+1][r]=vr[1]; sVT[c4+2][r]=vr[2]; sVT[c4+3][r]=vr[3];
            } else {
                sK[r][c4+0]=0; sK[r][c4+1]=0; sK[r][c4+2]=0; sK[r][c4+3]=0;
                sVT[c4+0][r]=0; sVT[c4+1][r]=0; sVT[c4+2][r]=0; sVT[c4+3][r]=0;
            }
        }
        __syncthreads();

        wmma_f32x8 s0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        wmma_f32x8 s1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            wmma_bf16x16 kb0, kb1;
            const uint16_t* p0 = &sK[sub][dt * 16];
            const uint16_t* p1 = &sK[16 + sub][dt * 16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) { kb0[j] = (short)p0[j]; kb1[j] = (short)p1[j]; }
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_reg[dt], kb0, s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_reg[dt], kb1, s1);
        }

        int32_t kc0 = k0 + sub;
        int32_t kc1 = k0 + 16 + sub;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int32_t row_in_w = i * 2 + half;
            bool ok0 = (kc0 < Sk);
            bool ok1 = (kc1 < Sk);
            float v0 = ok0 ? (s0[i] * scale) : -1e30f;
            float v1 = ok1 ? (s1[i] * scale) : -1e30f;
            float rmax = fmaxf(v0, v1);
            rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 16));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 16));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 16));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 16));
            float m_new = fmaxf(m_i[i], rmax);
            float alpha = (m_i[i] > -1e29f) ? expf(m_i[i] - m_new) : 0.0f;
            float p0 = ok0 ? expf(v0 - m_new) : 0.0f;
            float p1 = ok1 ? expf(v1 - m_new) : 0.0f;
            float rsum = p0 + p1;
            rsum += __shfl_xor(rsum, 8, 16);
            rsum += __shfl_xor(rsum, 4, 16);
            rsum += __shfl_xor(rsum, 2, 16);
            rsum += __shfl_xor(rsum, 1, 16);
            l_i[i] = l_i[i] * alpha + rsum;
            m_i[i] = m_new;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) accO[dt][i] *= alpha;
            sP[warp][row_in_w][sub]      = f32_to_bf16_dev(p0);
            sP[warp][row_in_w][16 + sub] = f32_to_bf16_dev(p1);
        }
        __syncthreads();

        wmma_bf16x16 pa0, pa1;
        const uint16_t* pr0 = &sP[warp][sub][0];
        const uint16_t* pr1 = &sP[warp][sub][16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) { pa0[j] = (short)pr0[j]; pa1[j] = (short)pr1[j]; }
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            int d_col = dt * 16 + sub;
            wmma_bf16x16 vb0, vb1;
            const uint16_t* vr0 = &sVT[d_col][0];
            const uint16_t* vr1 = &sVT[d_col][16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) { vb0[j] = (short)vr0[j]; vb1[j] = (short)vr1[j]; }
            accO[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pa0, vb0, accO[dt]);
            accO[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pa1, vb1, accO[dt]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int32_t qr = q_base + (i * 2 + half);
        if (qr < Sq) {
            float inv_l = (l_i[i] > 0.0f) ? (1.0f / l_i[i]) : 0.0f;
            uint16_t* orow = O_b + (uint64_t)qr * (uint64_t)os;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) orow[dt * 16 + sub] = f32_to_bf16_dev(accO[dt][i] * inv_l);
        }
    }
}

// --- 3. NAF: Reflect-Pad Conv2d, Adaptive AvgPool2d, Bilinear Resize, 2D RoPE, 9x9 NA2D ---
__global__ void k_bilinear_nhwc_bf16(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
    int32_t Hi, int32_t Wi, int32_t Ho, int32_t Wo, int32_t C, int32_t align_corners
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)Ho * (uint64_t)Wo * (uint64_t)C;
    if (idx >= total) return;
    int32_t c = (int32_t)(idx % (uint64_t)C);
    uint64_t pix = idx / (uint64_t)C;
    int32_t oy = (int32_t)(pix / (uint64_t)Wo);
    int32_t ox = (int32_t)(pix % (uint64_t)Wo);
    float fy, fx;
    if (align_corners) {
        fy = (Ho > 1) ? ((float)oy * (float)(Hi - 1) / (float)(Ho - 1)) : 0.0f;
        fx = (Wo > 1) ? ((float)ox * (float)(Wi - 1) / (float)(Wo - 1)) : 0.0f;
    } else {
        fy = ((float)oy + 0.5f) * (float)Hi / (float)Ho - 0.5f;
        fx = ((float)ox + 0.5f) * (float)Wi / (float)Wo - 0.5f;
        fy = fmaxf(0.0f, fminf(fy, (float)(Hi - 1)));
        fx = fmaxf(0.0f, fminf(fx, (float)(Wi - 1)));
    }
    int32_t y0 = (int32_t)floorf(fy), x0 = (int32_t)floorf(fx);
    int32_t y1 = min(y0 + 1, Hi - 1), x1 = min(x0 + 1, Wi - 1);
    float wy = fy - (float)y0, wx = fx - (float)x0;
    float v00 = bf16_to_f32_dev(src[((uint64_t)y0 * Wi + x0) * C + c]);
    float v01 = bf16_to_f32_dev(src[((uint64_t)y0 * Wi + x1) * C + c]);
    float v10 = bf16_to_f32_dev(src[((uint64_t)y1 * Wi + x0) * C + c]);
    float v11 = bf16_to_f32_dev(src[((uint64_t)y1 * Wi + x1) * C + c]);
    float v = (v00 * (1.f - wx) + v01 * wx) * (1.f - wy) + (v10 * (1.f - wx) + v11 * wx) * wy;
    dst[idx] = f32_to_bf16_dev(v);
}

__global__ void k_bilinear_nhwc_f16(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
    int32_t Hi, int32_t Wi, int32_t Ho, int32_t Wo, int32_t C, int32_t align_corners
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)Ho * (uint64_t)Wo * (uint64_t)C;
    if (idx >= total) return;
    int32_t c = (int32_t)(idx % (uint64_t)C);
    uint64_t pix = idx / (uint64_t)C;
    int32_t oy = (int32_t)(pix / (uint64_t)Wo);
    int32_t ox = (int32_t)(pix % (uint64_t)Wo);
    float fy, fx;
    if (align_corners) {
        fy = (Ho > 1) ? ((float)oy * (float)(Hi - 1) / (float)(Ho - 1)) : 0.0f;
        fx = (Wo > 1) ? ((float)ox * (float)(Wi - 1) / (float)(Wo - 1)) : 0.0f;
    } else {
        fy = ((float)oy + 0.5f) * (float)Hi / (float)Ho - 0.5f;
        fx = ((float)ox + 0.5f) * (float)Wi / (float)Wo - 0.5f;
        fy = fmaxf(0.0f, fminf(fy, (float)(Hi - 1)));
        fx = fmaxf(0.0f, fminf(fx, (float)(Wi - 1)));
    }
    int32_t y0 = (int32_t)floorf(fy), x0 = (int32_t)floorf(fx);
    int32_t y1 = min(y0 + 1, Hi - 1), x1 = min(x0 + 1, Wi - 1);
    float wy = fy - (float)y0, wx = fx - (float)x0;
    float v00 = f16_to_f32_dev(src[((uint64_t)y0 * Wi + x0) * C + c]);
    float v01 = f16_to_f32_dev(src[((uint64_t)y0 * Wi + x1) * C + c]);
    float v10 = f16_to_f32_dev(src[((uint64_t)y1 * Wi + x0) * C + c]);
    float v11 = f16_to_f32_dev(src[((uint64_t)y1 * Wi + x1) * C + c]);
    float v = (v00 * (1.f - wx) + v01 * wx) * (1.f - wy) + (v10 * (1.f - wx) + v11 * wx) * wy;
    dst[idx] = f32_to_f16_dev(v);
}

__global__ void k_avgpool_nhwc_bf16(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
    int32_t Hi, int32_t Wi, int32_t Ho, int32_t Wo, int32_t C
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)Ho * (uint64_t)Wo * (uint64_t)C;
    if (idx >= total) return;
    int32_t c = (int32_t)(idx % (uint64_t)C);
    uint64_t pix = idx / (uint64_t)C;
    int32_t oy = (int32_t)(pix / (uint64_t)Wo);
    int32_t ox = (int32_t)(pix % (uint64_t)Wo);
    int32_t y0 = (oy * Hi) / Ho, y1 = ((oy + 1) * Hi + Ho - 1) / Ho;
    int32_t x0 = (ox * Wi) / Wo, x1 = ((ox + 1) * Wi + Wo - 1) / Wo;
    float acc = 0.0f;
    int32_t cnt = 0;
    for (int32_t y = y0; y < y1; ++y) {
        for (int32_t x = x0; x < x1; ++x) {
            acc += bf16_to_f32_dev(src[((uint64_t)y * Wi + x) * C + c]);
            ++cnt;
        }
    }
    dst[idx] = f32_to_bf16_dev(cnt > 0 ? acc / (float)cnt : 0.0f);
}

__global__ void k_im2col_3x3_reflect_bf16(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ col,
    int32_t H, int32_t W, int32_t C, int32_t y0, int32_t y_cnt
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)y_cnt * (uint64_t)W * 9u * (uint64_t)C;
    if (idx >= total) return;
    int32_t c = (int32_t)(idx % (uint64_t)C);
    uint64_t rem = idx / (uint64_t)C;
    int32_t k = (int32_t)(rem % 9u);
    uint64_t pix = rem / 9u;
    int32_t oy = y0 + (int32_t)(pix / (uint64_t)W);
    int32_t ox = (int32_t)(pix % (uint64_t)W);
    int32_t ky = (k / 3) - 1;
    int32_t kx = (k % 3) - 1;
    int32_t iy = oy + ky;
    int32_t ix = ox + kx;
    // Reflect padding matching PyTorch padding_mode="reflect"
    if (iy < 0) iy = -iy; else if (iy >= H) iy = 2 * H - 2 - iy;
    if (ix < 0) ix = -ix; else if (ix >= W) ix = 2 * W - 2 - ix;
    iy = max(0, min(iy, H - 1));
    ix = max(0, min(ix, W - 1));
    col[idx] = x[((uint64_t)iy * W + ix) * C + c];
}

__global__ void k_naf_rope_nhwc_bf16(
    uint16_t* __restrict__ x, const float* __restrict__ periods,
    int32_t H, int32_t W, int32_t n_heads, int32_t d_head
) {
    // x: [H, W, n_heads * d_head], periods: [d_head / 4]
    int32_t pix = (int32_t)blockIdx.x;
    if (pix >= H * W) return;
    int32_t y = pix / W;
    int32_t xp = pix % W;
    float cy = (((float)y + 0.5f) / (float)H) * 2.0f - 1.0f;
    float cx = (((float)xp + 0.5f) / (float)W) * 2.0f - 1.0f;
    int32_t half = d_head >> 1;
    int32_t qtr  = d_head >> 2;
    int32_t tid = threadIdx.x;
    if (tid >= n_heads * half) return;
    int32_t h = tid / half;
    int32_t d = tid % half;
    float coord = (d < qtr) ? cy : cx;
    float per = periods[d % qtr];
    float ang = 6.283185307179586f * coord / per;
    float cs = cosf(ang), sn = sinf(ang);
    uint16_t* p = x + (uint64_t)pix * (uint64_t)(n_heads * d_head) + (uint64_t)h * (uint64_t)d_head;
    float v0 = bf16_to_f32_dev(p[d]);
    float v1 = bf16_to_f32_dev(p[d + half]);
    p[d]        = f32_to_bf16_dev(v0 * cs - v1 * sn);
    p[d + half] = f32_to_bf16_dev(v1 * cs + v0 * sn);
}

// Zero-Allocation Fused NAF 9x9 Windowed Cross-Attention (NHWC):
// Q: [H, W, n_heads * d_qk], K: [h, w, n_heads * d_qk], V: [h, w, n_heads * d_v] -> Out: [H, W, n_heads * d_v]
__global__ void k_naf_na2d_bf16(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    uint16_t* __restrict__ Out,
    int32_t H, int32_t W, int32_t h, int32_t w,
    int32_t n_heads, int32_t d_qk, int32_t d_v, int32_t kh, int32_t kw, float scale
) {
    // 1 block = 1 (HR pixel, head), 256 threads cooperate on d_v output channels!
    int32_t bh = (int32_t)blockIdx.x;
    int32_t pix = bh / n_heads;
    int32_t hd_i = bh % n_heads;
    if (pix >= H * W) return;
    int32_t oy = pix / W;
    int32_t ox = pix % W;
    int32_t dh = H / h;
    int32_t dw = W / w;
    int32_t ly = oy / dh;
    int32_t lx = ox / dw;
    int32_t kk = kh * kw; // max 81
    int32_t hy = kh >> 1;
    int32_t hx = kw >> 1;

    __shared__ float s_weights[128];
    __shared__ float s_q[128];
    int tid = threadIdx.x;
    const uint16_t* q_ptr = Q + (uint64_t)pix * (uint64_t)(n_heads * d_qk) + (uint64_t)hd_i * (uint64_t)d_qk;
    if (tid < d_qk) s_q[tid] = bf16_to_f32_dev(q_ptr[tid]);
    __syncthreads();

    // Compute 81 Q.K scores in parallel (threads 0..kk-1)
    if (tid < kk) {
        int32_t ky = (tid / kw) - hy + ly;
        int32_t kx = (tid % kw) - hx + lx;
        float dot = 0.0f;
        if (ky >= 0 && ky < h && kx >= 0 && kx < w) {
            const uint16_t* k_ptr = K + ((uint64_t)ky * (uint64_t)w + (uint64_t)kx) * (uint64_t)(n_heads * d_qk) + (uint64_t)hd_i * (uint64_t)d_qk;
            for (int32_t d = 0; d < d_qk; ++d) dot += s_q[d] * bf16_to_f32_dev(k_ptr[d]);
        }
        s_weights[tid] = dot * scale;
    }
    __syncthreads();

    // Softmax over kk scores by thread 0 (kk=81 takes <20 cycles)
    if (tid == 0) {
        float mx = -1e30f;
        for (int i = 0; i < kk; ++i) mx = fmaxf(mx, s_weights[i]);
        float sm = 0.0f;
        for (int i = 0; i < kk; ++i) { s_weights[i] = expf(s_weights[i] - mx); sm += s_weights[i]; }
        float inv = 1.0f / fmaxf(sm, 1e-30f);
        for (int i = 0; i < kk; ++i) s_weights[i] *= inv;
    }
    __syncthreads();

    // Accumulate weighted V over d_v channels
    uint16_t* out_ptr = Out + (uint64_t)pix * (uint64_t)(n_heads * d_v) + (uint64_t)hd_i * (uint64_t)d_v;
    for (int32_t dv = tid; dv < d_v; dv += blockDim.x) {
        float acc = 0.0f;
        for (int32_t ki = 0; ki < kk; ++ki) {
            int32_t ky = (ki / kw) - hy + ly;
            int32_t kx = (ki % kw) - hx + lx;
            if (ky >= 0 && ky < h && kx >= 0 && kx < w) {
                const uint16_t* v_ptr = V + ((uint64_t)ky * (uint64_t)w + (uint64_t)kx) * (uint64_t)(n_heads * d_v) + (uint64_t)hd_i * (uint64_t)d_v;
                acc += s_weights[ki] * bf16_to_f32_dev(v_ptr[dv]);
            }
        }
        out_ptr[dv] = f32_to_bf16_dev(acc);
    }
}

// --- 4. BiRefNet: Swin 12x12 Window Attention & Deformable Conv2d (FP16 NHWC) ---
__global__ void k_swin_window_attn_f16(
    const uint16_t* __restrict__ qkv,       // [n_win, N, 3*C] FP16
    const uint16_t* __restrict__ rel_tbl,   // [(2W-1)*(2W-1), heads] FP16
    const int64_t*  __restrict__ rel_idx,   // [N, N]
    const float*    __restrict__ shift_mask,// optional [n_mask_win, N, N] (nullptr if shift=0)
    uint16_t* __restrict__ out,             // [n_win, N, C] FP16
    int32_t n_win, int32_t n_mask_win, int32_t N, int32_t heads, int32_t hd, float scale
) {
    // 1 block = (window, head, query_row), 144 threads (>= N=144) or 256 threads
    int32_t wh = (int32_t)blockIdx.x;
    int32_t w_i = wh / heads;
    int32_t h_i = wh % heads;
    int32_t qr  = (int32_t)blockIdx.y;
    if (w_i >= n_win || qr >= N) return;
    int32_t C = heads * hd;
    int32_t stride3 = 3 * C;
    const uint16_t* win_qkv = qkv + (uint64_t)w_i * (uint64_t)N * (uint64_t)stride3;
    const uint16_t* q_ptr = win_qkv + (uint64_t)qr * (uint64_t)stride3 + (uint64_t)h_i * (uint64_t)hd;

    __shared__ float s_q[64];
    __shared__ float s_sc[256];
    int tid = threadIdx.x;
    if (tid < hd) s_q[tid] = f16_to_f32_dev(q_ptr[tid]) * scale;
    __syncthreads();

    if (tid < N) {
        const uint16_t* k_ptr = win_qkv + (uint64_t)tid * (uint64_t)stride3 + (uint64_t)(C + h_i * hd);
        float dot = 0.0f;
        for (int32_t d = 0; d < hd; ++d) dot += s_q[d] * f16_to_f32_dev(k_ptr[d]);
        int64_t rbi = rel_idx[(uint64_t)qr * (uint64_t)N + (uint64_t)tid];
        dot += f16_to_f32_dev(rel_tbl[(uint64_t)rbi * (uint64_t)heads + (uint64_t)h_i]);
        if (shift_mask != nullptr && n_mask_win > 0) {
            int32_t mw = w_i % n_mask_win;
            dot += shift_mask[((uint64_t)mw * (uint64_t)N + (uint64_t)qr) * (uint64_t)N + (uint64_t)tid];
        }
        s_sc[tid] = dot;
    }
    __syncthreads();

    if (tid == 0) {
        float mx = -1e30f;
        for (int i = 0; i < N; ++i) mx = fmaxf(mx, s_sc[i]);
        float sm = 0.0f;
        for (int i = 0; i < N; ++i) { s_sc[i] = expf(s_sc[i] - mx); sm += s_sc[i]; }
        float inv = 1.0f / fmaxf(sm, 1e-30f);
        for (int i = 0; i < N; ++i) s_sc[i] *= inv;
    }
    __syncthreads();

    if (tid < hd) {
        float acc = 0.0f;
        for (int32_t ki = 0; ki < N; ++ki) {
            const uint16_t* v_ptr = win_qkv + (uint64_t)ki * (uint64_t)stride3 + (uint64_t)(2 * C + h_i * hd);
            acc += s_sc[ki] * f16_to_f32_dev(v_ptr[tid]);
        }
        out[((uint64_t)w_i * (uint64_t)N + (uint64_t)qr) * (uint64_t)C + (uint64_t)(h_i * hd + tid)] = f32_to_f16_dev(acc);
    }
}

__global__ void k_deform_im2col_nhwc_f16(
    const uint16_t* __restrict__ x,      // [H, W, Cin]
    const uint16_t* __restrict__ off,    // [H, W, 2*Kh*Kw] (dy0, dx0, dy1, dx1, ...)
    const uint16_t* __restrict__ mask,   // [H, W, Kh*Kw] (sigmoid already applied or raw -> apply sigmoid!)
    uint16_t* __restrict__ col,          // [y_cnt * W, Kh*Kw*Cin]
    int32_t H, int32_t W, int32_t Cin, int32_t Kh, int32_t Kw, int32_t pad,
    int32_t y0, int32_t y_cnt, int32_t apply_sigmoid_mask
) {
    int32_t kk = Kh * Kw;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)y_cnt * (uint64_t)W * (uint64_t)kk * (uint64_t)Cin;
    if (idx >= total) return;
    int32_t c = (int32_t)(idx % (uint64_t)Cin);
    uint64_t rem = idx / (uint64_t)Cin;
    int32_t ki = (int32_t)(rem % (uint64_t)kk);
    uint64_t pix = rem / (uint64_t)kk;
    int32_t oy = y0 + (int32_t)(pix / (uint64_t)W);
    int32_t ox = (int32_t)(pix % (uint64_t)W);
    int32_t ky = ki / Kw;
    int32_t kx = ki % Kw;
    uint64_t gp = (uint64_t)oy * (uint64_t)W + (uint64_t)ox;
    float dy = f16_to_f32_dev(off[gp * (uint64_t)(2 * kk) + (uint64_t)(2 * ki)]);
    float dx = f16_to_f32_dev(off[gp * (uint64_t)(2 * kk) + (uint64_t)(2 * ki + 1)]);
    float mval = 1.0f;
    if (mask != nullptr) {
        float rm = f16_to_f32_dev(mask[gp * (uint64_t)kk + (uint64_t)ki]);
        if (apply_sigmoid_mask == 2) mval = 2.0f / (1.0f + expf(-rm));
        else if (apply_sigmoid_mask == 1) mval = 1.0f / (1.0f + expf(-rm));
        else mval = rm;
    }
    float fy = (float)(oy - pad + ky) + dy;
    float fx = (float)(ox - pad + kx) + dx;
    float v = 0.0f;
    if (fy > -1.0f && fx > -1.0f && fy < (float)H && fx < (float)W) {
        int32_t y_lo = (int32_t)floorf(fy), x_lo = (int32_t)floorf(fx);
        int32_t y_hi = y_lo + 1, x_hi = x_lo + 1;
        float wy = fy - (float)y_lo, wx = fx - (float)x_lo;
        float v00 = (y_lo >= 0 && y_lo < H && x_lo >= 0 && x_lo < W) ? f16_to_f32_dev(x[((uint64_t)y_lo * W + x_lo) * Cin + c]) : 0.0f;
        float v01 = (y_lo >= 0 && y_lo < H && x_hi >= 0 && x_hi < W) ? f16_to_f32_dev(x[((uint64_t)y_lo * W + x_hi) * Cin + c]) : 0.0f;
        float v10 = (y_hi >= 0 && y_hi < H && x_lo >= 0 && x_lo < W) ? f16_to_f32_dev(x[((uint64_t)y_hi * W + x_lo) * Cin + c]) : 0.0f;
        float v11 = (y_hi >= 0 && y_hi < H && x_hi >= 0 && x_hi < W) ? f16_to_f32_dev(x[((uint64_t)y_hi * W + x_hi) * Cin + c]) : 0.0f;
        v = ((v00 * (1.f - wx) + v01 * wx) * (1.f - wy) + (v10 * (1.f - wx) + v11 * wx) * wy) * mval;
    }
    col[idx] = f32_to_f16_dev(v);
}

// --- 5. Pixal3D Multi-View: Per-Head MultiHeadRMSNorm + 3D Pairwise RoPE + Back-Projection ---
__global__ void k_mh_qk_rmsnorm_rope_bf16(
    uint16_t* __restrict__ Q,
    uint16_t* __restrict__ K,
    const uint16_t* __restrict__ qw_mh, // [heads, hd]
    const uint16_t* __restrict__ kw_mh, // [heads, hd] (nullable)
    const float* __restrict__ cos_t,    // [s, hd/2] (nullable if do_rope==0)
    const float* __restrict__ sin_t,    // [s, hd/2]
    int32_t sq, int32_t sk, int32_t heads, int32_t hd,
    int32_t q_stride, int32_t k_stride, int32_t do_rope, float eps
) {
    int32_t idx = (int32_t)blockIdx.x;
    int32_t max_s = max(sq, sk);
    int32_t is_k = (idx >= max_s * heads) ? 1 : 0;
    int32_t local = is_k ? (idx - max_s * heads) : idx;
    int32_t pos = local / heads;
    int32_t h   = local % heads;
    if (is_k && (K == nullptr || pos >= sk)) return;
    if (!is_k && (Q == nullptr || pos >= sq)) return;

    uint16_t* base = is_k
        ? (K + (uint64_t)pos * (uint64_t)k_stride + (uint64_t)h * (uint64_t)hd)
        : (Q + (uint64_t)pos * (uint64_t)q_stride + (uint64_t)h * (uint64_t)hd);
    const uint16_t* w = is_k ? (kw_mh ? kw_mh + (uint64_t)h * (uint64_t)hd : nullptr)
                             : (qw_mh ? qw_mh + (uint64_t)h * (uint64_t)hd : nullptr);

    __shared__ float vals[256];
    __shared__ float red[8];
    int tid = threadIdx.x;
    float ssq = 0.0f;
    if (tid < hd) {
        float v = bf16_to_f32_dev(base[tid]);
        vals[tid] = v;
        ssq = v * v;
    }
    float rms = rsqrtf(block_reduce_sum_256(ssq, red) / (float)hd + eps);
    if (tid < hd) {
        float v = vals[tid] * rms;
        if (w) v *= bf16_to_f32_dev(w[tid]);
        vals[tid] = v;
    }
    __syncthreads();

    if (do_rope && cos_t && sin_t) {
        int32_t half = hd >> 1;
        if (tid < half) {
            float c = cos_t[(uint64_t)pos * (uint64_t)half + (uint64_t)tid];
            float sn = sin_t[(uint64_t)pos * (uint64_t)half + (uint64_t)tid];
            float x0 = vals[2 * tid];
            float x1 = vals[2 * tid + 1];
            base[2 * tid]     = f32_to_bf16_dev(x0 * c - x1 * sn);
            base[2 * tid + 1] = f32_to_bf16_dev(x0 * sn + x1 * c);
        }
    } else if (tid < hd) {
        base[tid] = f32_to_bf16_dev(vals[tid]);
    }
}

__global__ void k_backproj_sample_bf16(
    const int32_t* __restrict__ coords, // [N, 3] (x, y, z)
    const uint16_t* __restrict__ fmap,  // [fm_h, fm_w, C] BF16
    const float* __restrict__ w2c_12,   // 3x4 row-major world-to-cam matrix
    float focal_px, float mesh_scale, float img_res,
    int32_t fm_h, int32_t fm_w, int32_t C, int32_t N, int32_t coord_res,
    float* __restrict__ out_f32,        // [N, out_stride] FP32 accumulator
    int32_t out_stride, int32_t out_col_off, float weight_mul
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)N * (uint64_t)C;
    if (idx >= total) return;
    int32_t n = (int32_t)(idx / (uint64_t)C);
    int32_t c = (int32_t)(idx % (uint64_t)C);

    // Exact _coords_to_proj_world: norm = coord/(res-1)*2-1; R = [[1,0,0],[0,0,-1],[0,1,0]]; world = (norm @ R^T) / scale / 2
    float denom_r = (coord_res > 1) ? (float)(coord_res - 1) : 1.0f;
    float nx = (coord_res > 1) ? ((float)coords[n * 3 + 0] / denom_r * 2.0f - 1.0f) : 0.0f;
    float ny = (coord_res > 1) ? ((float)coords[n * 3 + 1] / denom_r * 2.0f - 1.0f) : 0.0f;
    float nz = (coord_res > 1) ? ((float)coords[n * 3 + 2] / denom_r * 2.0f - 1.0f) : 0.0f;
    float inv_2s = 0.5f / mesh_scale;
    float wx = nx * inv_2s;
    float wy = -nz * inv_2s;
    float wz = ny * inv_2s;

    float xc = w2c_12[0]*wx + w2c_12[1]*wy + w2c_12[2]*wz + w2c_12[3];
    float yc = w2c_12[4]*wx + w2c_12[5]*wy + w2c_12[6]*wz + w2c_12[7];
    float zc = w2c_12[8]*wx + w2c_12[9]*wy + w2c_12[10]*wz + w2c_12[11];
    float d = -zc + 1e-8f;
    float x_pix = focal_px * xc / d + img_res * 0.5f;
    float y_pix = -focal_px * yc / d + img_res * 0.5f;
    // Exact F.grid_sample(align_corners=False, padding_mode="border")
    float u = (x_pix + 0.5f) / img_res * (float)fm_w - 0.5f;
    float v = (y_pix + 0.5f) / img_res * (float)fm_h - 0.5f;
    u = fmaxf(0.0f, fminf(u, (float)(fm_w - 1)));
    v = fmaxf(0.0f, fminf(v, (float)(fm_h - 1)));
    int32_t x0 = (int32_t)floorf(u), y0 = (int32_t)floorf(v);
    int32_t x1 = min(x0 + 1, fm_w - 1), y1 = min(y0 + 1, fm_h - 1);
    float wu = u - (float)x0, wv = v - (float)y0;
    float f00 = bf16_to_f32_dev(fmap[((uint64_t)y0 * fm_w + x0) * C + c]);
    float f01 = bf16_to_f32_dev(fmap[((uint64_t)y0 * fm_w + x1) * C + c]);
    float f10 = bf16_to_f32_dev(fmap[((uint64_t)y1 * fm_w + x0) * C + c]);
    float f11 = bf16_to_f32_dev(fmap[((uint64_t)y1 * fm_w + x1) * C + c]);
    float val = (f00 * (1.f - wu) + f01 * wu) * (1.f - wv) + (f10 * (1.f - wu) + f11 * wu) * wv;
    out_f32[(uint64_t)n * (uint64_t)out_stride + (uint64_t)(out_col_off + c)] += val * weight_mul;
}

// --- 6. Trellis2 Shape VAE: Dense 3D Conv + PixelShuffle3D + O(1) GPU Sparse Hash SubMConv3D ---
__global__ void k_im2col_3d_bf16(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ col,
    int32_t D, int32_t H, int32_t W, int32_t Cin, int32_t z0, int32_t z_cnt
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)z_cnt * (uint64_t)H * (uint64_t)W * 27u * (uint64_t)Cin;
    if (idx >= total) return;
    int32_t c = (int32_t)(idx % (uint64_t)Cin);
    uint64_t rem = idx / (uint64_t)Cin;
    int32_t k = (int32_t)(rem % 27u);
    uint64_t pix = rem / 27u;
    int32_t oz = z0 + (int32_t)(pix / (uint64_t)(H * W));
    int32_t rem_hw = (int32_t)(pix % (uint64_t)(H * W));
    int32_t oy = rem_hw / W;
    int32_t ox = rem_hw % W;
    int32_t kz = (k / 9) - 1;
    int32_t ky = ((k % 9) / 3) - 1;
    int32_t kx = (k % 3) - 1;
    int32_t iz = oz + kz, iy = oy + ky, ix = ox + kx;
    if (iz >= 0 && iz < D && iy >= 0 && iy < H && ix >= 0 && ix < W) {
        col[idx] = x[(((uint64_t)iz * H + iy) * W + ix) * Cin + c];
    } else {
        col[idx] = 0;
    }
}

__global__ void k_pixel_shuffle_3d_bf16(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ out,
    int32_t D, int32_t H, int32_t W, int32_t Cout
) {
    // x: [D, H, W, Cout * 8] (PyTorch channel order [Cout, 2, 2, 2] -> sub = (sd*4 + sh*2 + sw)) -> out: [2D, 2H, 2W, Cout]
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int32_t D2 = D * 2, H2 = H * 2, W2 = W * 2;
    uint64_t total = (uint64_t)D2 * (uint64_t)H2 * (uint64_t)W2 * (uint64_t)Cout;
    if (idx >= total) return;
    int32_t c = (int32_t)(idx % (uint64_t)Cout);
    uint64_t pix = idx / (uint64_t)Cout;
    int32_t oz = (int32_t)(pix / (uint64_t)(H2 * W2));
    int32_t rhw = (int32_t)(pix % (uint64_t)(H2 * W2));
    int32_t oy = rhw / W2;
    int32_t ox = rhw % W2;
    int32_t iz = oz >> 1, iy = oy >> 1, ix = ox >> 1;
    int32_t sub = ((oz & 1) << 2) | ((oy & 1) << 1) | (ox & 1);
    int32_t in_ch = c * 8 + sub;
    out[idx] = x[(((uint64_t)iz * H + iy) * W + ix) * (uint64_t)(Cout * 8) + (uint64_t)in_ch];
}

__device__ __forceinline__ uint64_t hash_key64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

__global__ void k_sparse_hash_init(uint64_t* keys, int32_t* vals, uint32_t cap) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cap) { keys[i] = 0xFFFFFFFFFFFFFFFFULL; vals[i] = -1; }
}

__global__ void k_sparse_hash_insert(
    const int32_t* __restrict__ coords, // [N, 3]
    int32_t N, int32_t W, int32_t H, int32_t D,
    uint64_t* __restrict__ keys, int32_t* __restrict__ vals, uint32_t mask
) {
    int32_t i = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= N) return;
    uint64_t x = (uint64_t)coords[i * 3 + 0];
    uint64_t y = (uint64_t)coords[i * 3 + 1];
    uint64_t z = (uint64_t)coords[i * 3 + 2];
    uint64_t key = (x * (uint64_t)H + y) * (uint64_t)D + z;
    uint32_t slot = (uint32_t)hash_key64(key) & mask;
    while (true) {
        unsigned long long prev = atomicCAS((unsigned long long*)&keys[slot], 0xFFFFFFFFFFFFFFFFULL, (unsigned long long)key);
        if (prev == 0xFFFFFFFFFFFFFFFFULL || prev == (unsigned long long)key) {
            vals[slot] = i;
            return;
        }
        slot = (slot + 1u) & mask;
    }
}

__device__ __forceinline__ int32_t sparse_hash_lookup_dev(
    uint64_t key, const uint64_t* __restrict__ keys, const int32_t* __restrict__ vals, uint32_t mask
) {
    uint32_t slot = (uint32_t)hash_key64(key) & mask;
    for (int step = 0; step < 256; ++step) {
        uint64_t k = keys[slot];
        if (k == key) return vals[slot];
        if (k == 0xFFFFFFFFFFFFFFFFULL) return -1;
        slot = (slot + 1u) & mask;
    }
    return -1;
}

__global__ void k_sparse_subm_gather_bf16(
    const uint16_t* __restrict__ feats,  // [N, Cin]
    const int32_t*  __restrict__ coords, // [N, 3]
    const uint64_t* __restrict__ keys,
    const int32_t*  __restrict__ vals,
    uint32_t mask,
    uint16_t* __restrict__ gathered,     // [chunk, 27 * Cin]
    int32_t start_n, int32_t chunk, int32_t W, int32_t H, int32_t D, int32_t Cin
) {
    // 1 block = 1 (voxel in chunk, neighbor k in 0..26), threads copy Cin channels!
    int32_t nk = (int32_t)blockIdx.x;
    int32_t li = nk / 27;
    int32_t k  = nk % 27;
    if (li >= chunk) return;
    int32_t gi = start_n + li;
    int32_t cx = coords[gi * 3 + 0] + (k / 9) - 1;
    int32_t cy = coords[gi * 3 + 1] + ((k % 9) / 3) - 1;
    int32_t cz = coords[gi * 3 + 2] + (k % 3) - 1;
    int32_t nb = -1;
    if (cx >= 0 && cx < W && cy >= 0 && cy < H && cz >= 0 && cz < D) {
        uint64_t key = ((uint64_t)cx * (uint64_t)H + (uint64_t)cy) * (uint64_t)D + (uint64_t)cz;
        nb = sparse_hash_lookup_dev(key, keys, vals, mask);
    }
    uint16_t* dst = gathered + ((uint64_t)li * 27u + (uint64_t)k) * (uint64_t)Cin;
    if (nb >= 0) {
        const uint16_t* src = feats + (uint64_t)nb * (uint64_t)Cin;
        for (int32_t c = threadIdx.x; c < Cin; c += blockDim.x) dst[c] = src[c];
    } else {
        for (int32_t c = threadIdx.x; c < Cin; c += blockDim.x) dst[c] = 0;
    }
}

// --- 7. Wave32 HIP Software World-Normal + Depth + Mask Rasterizer (for Pure-Blood UltraTex!) ---
// cam_params[16]:
//   [0..2] cam_pos, [3..5] cam_right, [6..8] cam_up, [9..11] cam_fwd (-look_dir),
//   [12] ortho_half (if >0 -> ortho; else perspective using [13]=tan_half_fov),
//   [14] flip_y_normal (1.0 -> flip G = 1 - G for UltraTex!), [15] unused
__global__ void k_render_mesh_init(uint32_t* zbuf_u32, uint8_t* norm_rgb, uint8_t* mask_u8, float* depth_f32, int32_t res) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t n = (uint64_t)res * (uint64_t)res;
    if (i >= n) return;
    zbuf_u32[i] = 0xFFFFFFFFu;
    norm_rgb[i * 3u + 0u] = 255u;
    norm_rgb[i * 3u + 1u] = 255u;
    norm_rgb[i * 3u + 2u] = 255u;
    mask_u8[i] = 0u;
    depth_f32[i] = 0.0f;
}

__global__ void k_render_mesh_zpass(
    const float* __restrict__ verts,    // [V, 3]
    const int32_t* __restrict__ faces,  // [F, 3]
    int32_t n_faces,
    const float* __restrict__ cam,      // [16]
    int32_t res,
    uint32_t* __restrict__ zbuf_u32     // packs (depth_u16 << 16) | ... or 24-bit depth -> wait: use 64-bit atomicMin (depth_u32 << 32 | face_idx)!
) {
    // unused stub: we use 64-bit atomicMin in k_render_mesh_zpass64!
    (void)verts; (void)faces; (void)n_faces; (void)cam; (void)res; (void)zbuf_u32;
}

__device__ __forceinline__ void project_vert_cam(
    float vx, float vy, float vz, const float* __restrict__ cam, int32_t res,
    float& sx, float& sy, float& depth
) {
    float dx = vx - cam[0], dy = vy - cam[1], dz = vz - cam[2];
    float cx = dx * cam[3] + dy * cam[4] + dz * cam[5];
    float cy = dx * cam[6] + dy * cam[7] + dz * cam[8];
    float cz = dx * cam[9] + dy * cam[10] + dz * cam[11]; // +depth along look_dir
    depth = cz;
    float ortho_half = cam[12];
    float ndc_x, ndc_y;
    if (ortho_half > 0.0f) {
        ndc_x = cx / ortho_half;
        ndc_y = cy / ortho_half;
    } else {
        float inv_z = 1.0f / fmaxf(cz, 1e-4f);
        float inv_t = 1.0f / fmaxf(cam[13], 1e-4f);
        ndc_x = cx * inv_z * inv_t;
        ndc_y = cy * inv_z * inv_t;
    }
    sx = (ndc_x * 0.5f + 0.5f) * (float)res;
    sy = (0.5f - ndc_y * 0.5f) * (float)res;
}

__global__ void k_render_mesh_zpass64(
    const float* __restrict__ verts,
    const int32_t* __restrict__ faces,
    int32_t n_faces,
    const float* __restrict__ cam,
    int32_t res,
    unsigned long long* __restrict__ zface64
) {
    int32_t f = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (f >= n_faces) return;
    int32_t i0 = faces[f * 3 + 0], i1 = faces[f * 3 + 1], i2 = faces[f * 3 + 2];
    float x0, y0, z0, x1, y1, z1, x2, y2, z2;
    project_vert_cam(verts[i0*3+0], verts[i0*3+1], verts[i0*3+2], cam, res, x0, y0, z0);
    project_vert_cam(verts[i1*3+0], verts[i1*3+1], verts[i1*3+2], cam, res, x1, y1, z1);
    project_vert_cam(verts[i2*3+0], verts[i2*3+1], verts[i2*3+2], cam, res, x2, y2, z2);
    if (z0 <= 0.01f || z1 <= 0.01f || z2 <= 0.01f) return;

    float area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    if (fabsf(area) < 1e-5f) return;
    float inv_area = 1.0f / area;

    int32_t minx = max(0, (int32_t)floorf(fminf(x0, fminf(x1, x2))));
    int32_t maxx = min(res - 1, (int32_t)ceilf(fmaxf(x0, fmaxf(x1, x2))));
    int32_t miny = max(0, (int32_t)floorf(fminf(y0, fminf(y1, y2))));
    int32_t maxy = min(res - 1, (int32_t)ceilf(fmaxf(y0, fmaxf(y1, y2))));
    if ((maxx - minx) > res || (maxy - miny) > res) return;

    for (int32_t py = miny; py <= maxy; ++py) {
        float fy = (float)py + 0.5f;
        for (int32_t px = minx; px <= maxx; ++px) {
            float fx = (float)px + 0.5f;
            float w0 = ((x1 - fx) * (y2 - fy) - (x2 - fx) * (y1 - fy)) * inv_area;
            float w1 = ((x2 - fx) * (y0 - fy) - (x0 - fx) * (y2 - fy)) * inv_area;
            float w2 = 1.0f - w0 - w1;
            if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
                float z = w0 * z0 + w1 * z1 + w2 * z2;
                if (z > 0.01f) {
                    uint32_t z_bits = __float_as_uint(z);
                    unsigned long long packed = (((unsigned long long)z_bits) << 32) | (unsigned long long)(uint32_t)f;
                    atomicMin(&zface64[(uint64_t)py * (uint64_t)res + (uint64_t)px], packed);
                }
            }
        }
    }
}

__global__ void k_render_mesh_shade(
    const float* __restrict__ verts,
    const float* __restrict__ vnorms,
    const int32_t* __restrict__ faces,
    const float* __restrict__ cam,
    const unsigned long long* __restrict__ zface64,
    int32_t res,
    uint8_t* __restrict__ out_norm_rgb,
    uint8_t* __restrict__ out_mask,
    float* __restrict__ out_depth
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t n = (uint64_t)res * (uint64_t)res;
    if (idx >= n) return;
    unsigned long long packed = zface64[idx];
    if (packed == 0xFFFFFFFFFFFFFFFFULL) {
        out_norm_rgb[idx * 3u + 0u] = 255u;
        out_norm_rgb[idx * 3u + 1u] = 255u;
        out_norm_rgb[idx * 3u + 2u] = 255u;
        out_mask[idx] = 0u;
        out_depth[idx] = __int_as_float(0x7F800000); // +Inf matches ComfyUI ~isfinite(depth)
        return;
    }
    uint32_t z_bits = (uint32_t)(packed >> 32);
    int32_t f = (int32_t)(uint32_t)(packed & 0xFFFFFFFFULL);
    int32_t py = (int32_t)(idx / (uint64_t)res);
    int32_t px = (int32_t)(idx % (uint64_t)res);
    int32_t i0 = faces[f * 3 + 0], i1 = faces[f * 3 + 1], i2 = faces[f * 3 + 2];
    float x0, y0, z0, x1, y1, z1, x2, y2, z2;
    project_vert_cam(verts[i0*3+0], verts[i0*3+1], verts[i0*3+2], cam, res, x0, y0, z0);
    project_vert_cam(verts[i1*3+0], verts[i1*3+1], verts[i1*3+2], cam, res, x1, y1, z1);
    project_vert_cam(verts[i2*3+0], verts[i2*3+1], verts[i2*3+2], cam, res, x2, y2, z2);
    float area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    float inv_area = (fabsf(area) > 1e-6f) ? (1.0f / area) : 0.0f;
    float fx = (float)px + 0.5f, fy = (float)py + 0.5f;
    float w0 = ((x1 - fx) * (y2 - fy) - (x2 - fx) * (y1 - fy)) * inv_area;
    float w1 = ((x2 - fx) * (y0 - fy) - (x0 - fx) * (y2 - fy)) * inv_area;
    float w2 = 1.0f - w0 - w1;
    float nx = w0 * vnorms[i0*3+0] + w1 * vnorms[i1*3+0] + w2 * vnorms[i2*3+0];
    float ny = w0 * vnorms[i0*3+1] + w1 * vnorms[i1*3+1] + w2 * vnorms[i2*3+1];
    float nz = w0 * vnorms[i0*3+2] + w1 * vnorms[i1*3+2] + w2 * vnorms[i2*3+2];
    float inv_len = rsqrtf(nx*nx + ny*ny + nz*nz + 1e-12f);
    nx *= inv_len; ny *= inv_len; nz *= inv_len;
    float r = nx * 0.5f + 0.5f;
    float g = ny * 0.5f + 0.5f;
    float b = nz * 0.5f + 0.5f;
    if (cam[14] > 0.5f) g = 1.0f - g; // UltraTex Y-flipped world normal convention!
    out_norm_rgb[idx * 3u + 0u] = (uint8_t)fminf(255.0f, fmaxf(0.0f, r * 255.0f + 0.5f));
    out_norm_rgb[idx * 3u + 1u] = (uint8_t)fminf(255.0f, fmaxf(0.0f, g * 255.0f + 0.5f));
    out_norm_rgb[idx * 3u + 2u] = (uint8_t)fminf(255.0f, fmaxf(0.0f, b * 255.0f + 0.5f));
    out_mask[idx] = 255u;
    if (cam[12] > 0.0f) {
        out_depth[idx] = __uint_as_float(z_bits);
    } else {
        float px_w = w0 * verts[i0*3+0] + w1 * verts[i1*3+0] + w2 * verts[i2*3+0];
        float py_w = w0 * verts[i0*3+1] + w1 * verts[i1*3+1] + w2 * verts[i2*3+1];
        float pz_w = w0 * verts[i0*3+2] + w1 * verts[i1*3+2] + w2 * verts[i2*3+2];
        float dx_w = px_w - cam[0], dy_w = py_w - cam[1], dz_w = pz_w - cam[2];
        out_depth[idx] = sqrtf(dx_w*dx_w + dy_w*dy_w + dz_w*dz_w);
    }
}

// ============================================================================
// C-ABI Entry Points
// ============================================================================

int32_t rocmk_layernorm_bf16(uint64_t x, uint64_t w, uint64_t b, uint64_t o, int32_t rows, int32_t d, float eps, uint64_t stream) {
    if (rows > 0) hipLaunchKernelGGL(k_layernorm_bf16, dim3((uint32_t)rows), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)w, (const uint16_t*)(uintptr_t)b, (uint16_t*)(uintptr_t)o, rows, d, eps);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_layernorm_f16(uint64_t x, uint64_t w, uint64_t b, uint64_t o, int32_t rows, int32_t d, float eps, uint64_t stream) {
    if (rows > 0) hipLaunchKernelGGL(k_layernorm_f16, dim3((uint32_t)rows), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)w, (const uint16_t*)(uintptr_t)b, (uint16_t*)(uintptr_t)o, rows, d, eps);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_layerscale_res_bf16(uint64_t x, uint64_t lam, uint64_t res, uint64_t o, int32_t rows, int32_t d, uint64_t stream) {
    uint64_t n = (uint64_t)rows * (uint64_t)d;
    uint32_t bl = (uint32_t)((n + 255) / 256);
    if (bl) hipLaunchKernelGGL(k_layerscale_res_bf16, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)lam, (const uint16_t*)(uintptr_t)res, (uint16_t*)(uintptr_t)o, rows, d);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_gelu_f16(uint64_t x, uint64_t o, uint64_t n, uint64_t stream) {
    uint32_t bl = (uint32_t)((n + 255) / 256);
    if (bl) hipLaunchKernelGGL(k_gelu_f16, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)x, (uint16_t*)(uintptr_t)o, n);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_gelu_exact_bf16(uint64_t x, uint64_t o, uint64_t n, uint64_t stream) {
    uint32_t bl = (uint32_t)((n + 255) / 256);
    if (bl) hipLaunchKernelGGL(k_gelu_exact_bf16, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)x, (uint16_t*)(uintptr_t)o, n);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_relu_f16(uint64_t x, uint64_t o, uint64_t n, uint64_t stream) {
    uint32_t bl = (uint32_t)((n + 255) / 256);
    if (bl) hipLaunchKernelGGL(k_relu_f16, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)x, (uint16_t*)(uintptr_t)o, n);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_sigmoid_mul_f16(uint64_t x, uint64_t g, uint64_t o, int32_t hw, int32_t c, uint64_t stream) {
    uint64_t n = (uint64_t)hw * (uint64_t)c;
    uint32_t bl = (uint32_t)((n + 255) / 256);
    if (bl) hipLaunchKernelGGL(k_sigmoid_mul_f16, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)g, (uint16_t*)(uintptr_t)o, hw, c);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_dino_patch16_im2col_bf16(uint64_t rgb_u8, uint64_t col_bf16, int32_t H, int32_t W, uint64_t stream) {
    uint64_t n = (uint64_t)(H >> 4) * (uint64_t)(W >> 4) * 768u;
    uint32_t bl = (uint32_t)((n + 255) / 256);
    if (bl) hipLaunchKernelGGL(k_dino_patch16_im2col_bf16, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint8_t*)(uintptr_t)rgb_u8, (uint16_t*)(uintptr_t)col_bf16, H, W);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_dino_rope_bf16(uint64_t q, uint64_t k, uint64_t cs, uint64_t sn, int32_t seq, int32_t np, int32_t h, int32_t hd, uint64_t stream) {
    int32_t n_patches = seq - np;
    if (n_patches > 0) hipLaunchKernelGGL(k_dino_rope_bf16, dim3((uint32_t)(n_patches * h)), dim3(64), 0, (hipStream_t)(uintptr_t)stream,
        (uint16_t*)(uintptr_t)q, (uint16_t*)(uintptr_t)k, (const float*)(uintptr_t)cs, (const float*)(uintptr_t)sn, seq, np, h, hd);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_flash_sdpa_bf16_hd64(
    uint64_t q, uint64_t k, uint64_t v, uint64_t o,
    int32_t b, int32_t hq, int32_t hkv, int32_t sq, int32_t sk,
    int32_t qs, int32_t ks, int32_t vs, int32_t os, float scale, uint64_t stream
) {
    if (b <= 0 || sq <= 0 || sk <= 0) return 0;
    dim3 grid((uint32_t)(b * hq), (uint32_t)((sq + 63) / 64));
    hipLaunchKernelGGL(k_flash_sdpa_bf16_hd64, grid, dim3(128), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)q, (const uint16_t*)(uintptr_t)k, (const uint16_t*)(uintptr_t)v,
        (uint16_t*)(uintptr_t)o, b, hq, hkv, sq, sk, qs, ks, vs, os, scale);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_bilinear_nhwc_bf16(uint64_t s, uint64_t d, int32_t Hi, int32_t Wi, int32_t Ho, int32_t Wo, int32_t C, int32_t ac, uint64_t stream) {
    uint64_t n = (uint64_t)Ho * (uint64_t)Wo * (uint64_t)C;
    uint32_t bl = (uint32_t)((n + 255) / 256);
    if (bl) hipLaunchKernelGGL(k_bilinear_nhwc_bf16, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)s, (uint16_t*)(uintptr_t)d, Hi, Wi, Ho, Wo, C, ac);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_bilinear_nhwc_f16(uint64_t s, uint64_t d, int32_t Hi, int32_t Wi, int32_t Ho, int32_t Wo, int32_t C, int32_t ac, uint64_t stream) {
    uint64_t n = (uint64_t)Ho * (uint64_t)Wo * (uint64_t)C;
    uint32_t bl = (uint32_t)((n + 255) / 256);
    if (bl) hipLaunchKernelGGL(k_bilinear_nhwc_f16, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)s, (uint16_t*)(uintptr_t)d, Hi, Wi, Ho, Wo, C, ac);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_avgpool_nhwc_bf16(uint64_t s, uint64_t d, int32_t Hi, int32_t Wi, int32_t Ho, int32_t Wo, int32_t C, uint64_t stream) {
    uint64_t n = (uint64_t)Ho * (uint64_t)Wo * (uint64_t)C;
    uint32_t bl = (uint32_t)((n + 255) / 256);
    if (bl) hipLaunchKernelGGL(k_avgpool_nhwc_bf16, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)s, (uint16_t*)(uintptr_t)d, Hi, Wi, Ho, Wo, C);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_reflect_conv3x3_nhwc_bf16(
    uint64_t x, uint64_t w_ohwi, uint64_t bias, uint64_t y,
    int32_t H, int32_t W, int32_t Cin, int32_t Cout, uint64_t stream
) {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_init_unlocked();
    hipStream_t st = (hipStream_t)(uintptr_t)stream;
    (void)hipblasSetStream(g_hipblas, st);
    size_t row_bytes = (size_t)W * 9u * (size_t)Cin * 2u;
    size_t max_buf = 64u * 1024u * 1024u;
    int32_t strip_h = (int32_t)std::max<size_t>(1, std::min<size_t>((size_t)H, max_buf / std::max<size_t>(1, row_bytes)));
    size_t need = (size_t)strip_h * row_bytes;
    if (need > g_scratch_bytes) {
        if (g_scratch_buf) { (void)hipFree(g_scratch_buf); g_scratch_buf = nullptr; g_scratch_bytes = 0; }
        if (hipMalloc(&g_scratch_buf, need) != hipSuccess) return -1;
        g_scratch_bytes = need;
    }
    float one = 1.0f, zero = 0.0f;
    int32_t K = 9 * Cin;
    for (int32_t y0 = 0; y0 < H; y0 += strip_h) {
        int32_t yc = std::min(strip_h, H - y0);
        uint64_t total = (uint64_t)yc * (uint64_t)W * (uint64_t)K;
        hipLaunchKernelGGL(k_im2col_3x3_reflect_bf16, dim3((uint32_t)((total + 255) / 256)), dim3(256), 0, st,
            (const uint16_t*)(uintptr_t)x, (uint16_t*)g_scratch_buf, H, W, Cin, y0, yc);
        int32_t M = yc * W;
        uint64_t y_off = (uint64_t)y0 * (uint64_t)W * (uint64_t)Cout * 2u;
        hipblasStatus_t hs = hipblasGemmEx(
            g_hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, Cout, M, K,
            &one, (const void*)(uintptr_t)w_ohwi, HIP_R_16BF, K,
            (const void*)g_scratch_buf, HIP_R_16BF, K,
            &zero, (void*)(uintptr_t)(y + y_off), HIP_R_16BF, Cout,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT
        );
        if (hs != HIPBLAS_STATUS_SUCCESS) return (int32_t)hs;
        if (bias != 0) {
            hipLaunchKernelGGL(k_add_bias_residual_bf16, dim3((uint32_t)M, (uint32_t)((Cout + 255) / 256)), dim3(256), 0, st,
                (uint16_t*)(uintptr_t)(y + y_off), (const uint16_t*)(uintptr_t)bias, nullptr, nullptr, M, Cout);
        }
    }
    return (int32_t)hipGetLastError();
}

int32_t rocmk_naf_rope_nhwc_bf16(uint64_t x, uint64_t per, int32_t H, int32_t W, int32_t nh, int32_t dh, uint64_t stream) {
    if (H * W > 0) hipLaunchKernelGGL(k_naf_rope_nhwc_bf16, dim3((uint32_t)(H * W)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (uint16_t*)(uintptr_t)x, (const float*)(uintptr_t)per, H, W, nh, dh);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_naf_na2d_bf16(
    uint64_t q, uint64_t k, uint64_t v, uint64_t out,
    int32_t H, int32_t W, int32_t h, int32_t w,
    int32_t nh, int32_t dqk, int32_t dv, int32_t kh, int32_t kw, float scale, uint64_t stream
) {
    uint32_t blocks = (uint32_t)(H * W * nh);
    if (blocks) hipLaunchKernelGGL(k_naf_na2d_bf16, dim3(blocks), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)q, (const uint16_t*)(uintptr_t)k, (const uint16_t*)(uintptr_t)v, (uint16_t*)(uintptr_t)out,
        H, W, h, w, nh, dqk, dv, kh, kw, scale);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_swin_window_attn_f16(
    uint64_t qkv, uint64_t rtbl, uint64_t ridx, uint64_t smask, uint64_t out,
    int32_t nw, int32_t nmw, int32_t N, int32_t heads, int32_t hd, float scale, uint64_t stream
) {
    if (nw > 0 && N > 0) {
        dim3 grid((uint32_t)(nw * heads), (uint32_t)N);
        hipLaunchKernelGGL(k_swin_window_attn_f16, grid, dim3(256), 0, (hipStream_t)(uintptr_t)stream,
            (const uint16_t*)(uintptr_t)qkv, (const uint16_t*)(uintptr_t)rtbl, (const int64_t*)(uintptr_t)ridx,
            (const float*)(uintptr_t)smask, (uint16_t*)(uintptr_t)out, nw, nmw, N, heads, hd, scale);
    }
    return (int32_t)hipGetLastError();
}

int32_t rocmk_deform_conv2d_nhwc_f16(
    uint64_t x, uint64_t off, uint64_t mask, uint64_t w_ohwi, uint64_t bias, uint64_t y,
    int32_t H, int32_t W, int32_t Cin, int32_t Cout, int32_t Kh, int32_t Kw, int32_t pad, int32_t sig_m, uint64_t stream
) {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_init_unlocked();
    hipStream_t st = (hipStream_t)(uintptr_t)stream;
    (void)hipblasSetStream(g_hipblas, st);
    int32_t K = Kh * Kw * Cin;
    size_t row_bytes = (size_t)W * (size_t)K * 2u;
    size_t max_buf = 64u * 1024u * 1024u;
    int32_t strip_h = (int32_t)std::max<size_t>(1, std::min<size_t>((size_t)H, max_buf / std::max<size_t>(1, row_bytes)));
    size_t need = (size_t)strip_h * row_bytes;
    if (need > g_scratch_bytes) {
        if (g_scratch_buf) { (void)hipFree(g_scratch_buf); g_scratch_buf = nullptr; g_scratch_bytes = 0; }
        if (hipMalloc(&g_scratch_buf, need) != hipSuccess) return -1;
        g_scratch_bytes = need;
    }
    float one = 1.0f, zero = 0.0f;
    for (int32_t y0 = 0; y0 < H; y0 += strip_h) {
        int32_t yc = std::min(strip_h, H - y0);
        uint64_t total = (uint64_t)yc * (uint64_t)W * (uint64_t)K;
        hipLaunchKernelGGL(k_deform_im2col_nhwc_f16, dim3((uint32_t)((total + 255) / 256)), dim3(256), 0, st,
            (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)off, (const uint16_t*)(uintptr_t)mask,
            (uint16_t*)g_scratch_buf, H, W, Cin, Kh, Kw, pad, y0, yc, sig_m);
        int32_t M = yc * W;
        uint64_t y_off = (uint64_t)y0 * (uint64_t)W * (uint64_t)Cout * 2u;
        hipblasStatus_t hs = hipblasGemmEx(
            g_hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, Cout, M, K,
            &one, (const void*)(uintptr_t)w_ohwi, HIP_R_16F, K,
            (const void*)g_scratch_buf, HIP_R_16F, K,
            &zero, (void*)(uintptr_t)(y + y_off), HIP_R_16F, Cout,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT
        );
        if (hs != HIPBLAS_STATUS_SUCCESS) return (int32_t)hs;
        if (bias != 0) {
            hipLaunchKernelGGL(k_add_bias_residual_f16, dim3((uint32_t)M, (uint32_t)((Cout + 255) / 256)), dim3(256), 0, st,
                (uint16_t*)(uintptr_t)(y + y_off), (const uint16_t*)(uintptr_t)bias, nullptr, (int64_t)M, Cout);
        }
    }
    return (int32_t)hipGetLastError();
}

int32_t rocmk_mh_qk_rmsnorm_rope_bf16(
    uint64_t q, uint64_t k, uint64_t qw, uint64_t kw, uint64_t cs, uint64_t sn,
    int32_t sq, int32_t sk, int32_t h, int32_t hd, int32_t qs, int32_t ks, int32_t do_rope, float eps, uint64_t stream
) {
    int32_t max_s = std::max(sq, sk);
    int32_t n_blk = max_s * h * (k ? 2 : 1);
    if (n_blk > 0) hipLaunchKernelGGL(k_mh_qk_rmsnorm_rope_bf16, dim3((uint32_t)n_blk), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (uint16_t*)(uintptr_t)q, (uint16_t*)(uintptr_t)k, (const uint16_t*)(uintptr_t)qw, (const uint16_t*)(uintptr_t)kw,
        (const float*)(uintptr_t)cs, (const float*)(uintptr_t)sn, sq, sk, h, hd, qs, ks, do_rope, eps);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_backproj_sample_bf16(
    uint64_t coords, uint64_t fmap, uint64_t w2c_12,
    float focal_px, float mesh_scale, float img_res,
    int32_t fm_h, int32_t fm_w, int32_t C, int32_t N, int32_t coord_res,
    uint64_t out_f32, int32_t out_stride, int32_t out_col_off, float weight_mul, uint64_t stream
) {
    uint64_t total = (uint64_t)N * (uint64_t)C;
    uint32_t bl = (uint32_t)((total + 255) / 256);
    if (bl) hipLaunchKernelGGL(k_backproj_sample_bf16, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const int32_t*)(uintptr_t)coords, (const uint16_t*)(uintptr_t)fmap, (const float*)(uintptr_t)w2c_12,
        focal_px, mesh_scale, img_res, fm_h, fm_w, C, N, coord_res, (float*)(uintptr_t)out_f32, out_stride, out_col_off, weight_mul);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_dense_conv3d_bf16(
    uint64_t x, uint64_t w_odhw_i, uint64_t bias, uint64_t res, uint64_t y,
    int32_t D, int32_t H, int32_t W, int32_t Cin, int32_t Cout, int32_t ksize, uint64_t stream
) {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_init_unlocked();
    hipStream_t st = (hipStream_t)(uintptr_t)stream;
    (void)hipblasSetStream(g_hipblas, st);
    float one = 1.0f, beta = (res != 0) ? 1.0f : 0.0f;
    if (ksize == 1) {
        int32_t M = D * H * W;
        if (res != 0 && res != y) (void)hipMemcpyAsync((void*)(uintptr_t)y, (const void*)(uintptr_t)res, (size_t)M * (size_t)Cout * 2u, hipMemcpyDeviceToDevice, st);
        hipblasStatus_t hs = hipblasGemmEx(
            g_hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, Cout, M, Cin,
            &one, (const void*)(uintptr_t)w_odhw_i, HIP_R_16BF, Cin,
            (const void*)(uintptr_t)x, HIP_R_16BF, Cin,
            &beta, (void*)(uintptr_t)y, HIP_R_16BF, Cout,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT
        );
        if (hs != HIPBLAS_STATUS_SUCCESS) return (int32_t)hs;
        if (bias != 0) {
            hipLaunchKernelGGL(k_add_bias_residual_bf16, dim3((uint32_t)M, (uint32_t)((Cout + 255) / 256)), dim3(256), 0, st,
                (uint16_t*)(uintptr_t)y, (const uint16_t*)(uintptr_t)bias, nullptr, nullptr, M, Cout);
        }
        return (int32_t)hipGetLastError();
    }
    int32_t K = 27 * Cin;
    size_t slice_bytes = (size_t)H * (size_t)W * (size_t)K * 2u;
    size_t max_buf = 96u * 1024u * 1024u;
    int32_t strip_z = (int32_t)std::max<size_t>(1, std::min<size_t>((size_t)D, max_buf / std::max<size_t>(1, slice_bytes)));
    size_t need = (size_t)strip_z * slice_bytes;
    if (need > g_scratch_bytes) {
        if (g_scratch_buf) { (void)hipFree(g_scratch_buf); g_scratch_buf = nullptr; g_scratch_bytes = 0; }
        if (hipMalloc(&g_scratch_buf, need) != hipSuccess) return -1;
        g_scratch_bytes = need;
    }
    for (int32_t z0 = 0; z0 < D; z0 += strip_z) {
        int32_t zc = std::min(strip_z, D - z0);
        uint64_t total = (uint64_t)zc * (uint64_t)H * (uint64_t)W * (uint64_t)K;
        hipLaunchKernelGGL(k_im2col_3d_bf16, dim3((uint32_t)((total + 255) / 256)), dim3(256), 0, st,
            (const uint16_t*)(uintptr_t)x, (uint16_t*)g_scratch_buf, D, H, W, Cin, z0, zc);
        int32_t M = zc * H * W;
        uint64_t y_off = (uint64_t)z0 * (uint64_t)H * (uint64_t)W * (uint64_t)Cout * 2u;
        if (res != 0 && res != y) (void)hipMemcpyAsync((void*)(uintptr_t)(y + y_off), (const void*)(uintptr_t)(res + y_off), (size_t)M * (size_t)Cout * 2u, hipMemcpyDeviceToDevice, st);
        hipblasStatus_t hs = hipblasGemmEx(
            g_hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, Cout, M, K,
            &one, (const void*)(uintptr_t)w_odhw_i, HIP_R_16BF, K,
            (const void*)g_scratch_buf, HIP_R_16BF, K,
            &beta, (void*)(uintptr_t)(y + y_off), HIP_R_16BF, Cout,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT
        );
        if (hs != HIPBLAS_STATUS_SUCCESS) return (int32_t)hs;
        if (bias != 0) {
            hipLaunchKernelGGL(k_add_bias_residual_bf16, dim3((uint32_t)M, (uint32_t)((Cout + 255) / 256)), dim3(256), 0, st,
                (uint16_t*)(uintptr_t)(y + y_off), (const uint16_t*)(uintptr_t)bias, nullptr, nullptr, M, Cout);
        }
    }
    return (int32_t)hipGetLastError();
}

int32_t rocmk_pixel_shuffle_3d_bf16(uint64_t x, uint64_t o, int32_t D, int32_t H, int32_t W, int32_t Cout, uint64_t stream) {
    uint64_t n = (uint64_t)(D * 2) * (uint64_t)(H * 2) * (uint64_t)(W * 2) * (uint64_t)Cout;
    uint32_t bl = (uint32_t)((n + 255) / 256);
    if (bl) hipLaunchKernelGGL(k_pixel_shuffle_3d_bf16, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)x, (uint16_t*)(uintptr_t)o, D, H, W, Cout);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_sparse_hash_build(
    uint64_t coords, int32_t N, int32_t W, int32_t H, int32_t D,
    uint64_t keys, uint64_t vals, uint32_t cap, uint64_t stream
) {
    hipStream_t st = (hipStream_t)(uintptr_t)stream;
    hipLaunchKernelGGL(k_sparse_hash_init, dim3((cap + 255u) / 256u), dim3(256), 0, st, (uint64_t*)(uintptr_t)keys, (int32_t*)(uintptr_t)vals, cap);
    if (N > 0) hipLaunchKernelGGL(k_sparse_hash_insert, dim3((uint32_t)((N + 255) / 256)), dim3(256), 0, st,
        (const int32_t*)(uintptr_t)coords, N, W, H, D, (uint64_t*)(uintptr_t)keys, (int32_t*)(uintptr_t)vals, cap - 1u);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_sparse_subm_conv3d_bf16(
    uint64_t feats, uint64_t coords, uint64_t keys, uint64_t vals, uint32_t cap,
    uint64_t w_o_27_i, uint64_t bias, uint64_t out,
    int32_t N, int32_t W, int32_t H, int32_t D, int32_t Cin, int32_t Cout, uint64_t stream
) {
    if (N <= 0) return 0;
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_init_unlocked();
    hipStream_t st = (hipStream_t)(uintptr_t)stream;
    (void)hipblasSetStream(g_hipblas, st);
    int32_t K = 27 * Cin;
    size_t row_bytes = (size_t)K * 2u;
    size_t max_buf = 96u * 1024u * 1024u;
    int32_t chunk = (int32_t)std::max<size_t>(1, std::min<size_t>((size_t)N, max_buf / std::max<size_t>(1, row_bytes)));
    size_t need = (size_t)chunk * row_bytes;
    if (need > g_scratch_bytes) {
        if (g_scratch_buf) { (void)hipFree(g_scratch_buf); g_scratch_buf = nullptr; g_scratch_bytes = 0; }
        if (hipMalloc(&g_scratch_buf, need) != hipSuccess) return -1;
        g_scratch_bytes = need;
    }
    float one = 1.0f, zero = 0.0f;
    for (int32_t s = 0; s < N; s += chunk) {
        int32_t cur = std::min(chunk, N - s);
        hipLaunchKernelGGL(k_sparse_subm_gather_bf16, dim3((uint32_t)(cur * 27)), dim3(256), 0, st,
            (const uint16_t*)(uintptr_t)feats, (const int32_t*)(uintptr_t)coords,
            (const uint64_t*)(uintptr_t)keys, (const int32_t*)(uintptr_t)vals, cap - 1u,
            (uint16_t*)g_scratch_buf, s, cur, W, H, D, Cin);
        uint64_t out_off = (uint64_t)s * (uint64_t)Cout * 2u;
        hipblasStatus_t hs = hipblasGemmEx(
            g_hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, Cout, cur, K,
            &one, (const void*)(uintptr_t)w_o_27_i, HIP_R_16BF, K,
            (const void*)g_scratch_buf, HIP_R_16BF, K,
            &zero, (void*)(uintptr_t)(out + out_off), HIP_R_16BF, Cout,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT
        );
        if (hs != HIPBLAS_STATUS_SUCCESS) return (int32_t)hs;
        if (bias != 0) {
            hipLaunchKernelGGL(k_add_bias_residual_bf16, dim3((uint32_t)cur, (uint32_t)((Cout + 255) / 256)), dim3(256), 0, st,
                (uint16_t*)(uintptr_t)(out + out_off), (const uint16_t*)(uintptr_t)bias, nullptr, nullptr, cur, Cout);
        }
    }
    return (int32_t)hipGetLastError();
}

int32_t rocmk_render_mesh_normals(
    uint64_t verts, uint64_t vnorms, uint64_t faces, int32_t n_faces,
    uint64_t cam16, int32_t res,
    uint64_t zface64_scratch, uint64_t out_norm_rgb, uint64_t out_mask, uint64_t out_depth, uint64_t stream
) {
    hipStream_t st = (hipStream_t)(uintptr_t)stream;
    uint64_t n_pix = (uint64_t)res * (uint64_t)res;
    (void)hipMemsetAsync((void*)(uintptr_t)zface64_scratch, 0xFF, (size_t)(n_pix * 8u), st);
    if (n_faces > 0) {
        hipLaunchKernelGGL(k_render_mesh_zpass64, dim3((uint32_t)((n_faces + 255) / 256)), dim3(256), 0, st,
            (const float*)(uintptr_t)verts, (const int32_t*)(uintptr_t)faces, n_faces,
            (const float*)(uintptr_t)cam16, res, (unsigned long long*)(uintptr_t)zface64_scratch);
    }
    hipLaunchKernelGGL(k_render_mesh_shade, dim3((uint32_t)((n_pix + 255) / 256)), dim3(256), 0, st,
        (const float*)(uintptr_t)verts, (const float*)(uintptr_t)vnorms, (const int32_t*)(uintptr_t)faces,
        (const float*)(uintptr_t)cam16, (const unsigned long long*)(uintptr_t)zface64_scratch, res,
        (uint8_t*)(uintptr_t)out_norm_rgb, (uint8_t*)(uintptr_t)out_mask, (float*)(uintptr_t)out_depth);
    return (int32_t)hipGetLastError();
}

// --- 8. Sparse Subdiv Gather/Skip, Flow RescaleCFG, UltraTex Token Masking, & 4K UV Bake Helpers ---
__global__ void k_sparse_subdiv_gather_bf16(
    const uint16_t* __restrict__ src, const int32_t* __restrict__ flat_idx,
    uint16_t* __restrict__ out, int32_t M, int32_t C
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)M * (uint64_t)C;
    if (i >= tot) return;
    int32_t m = (int32_t)(i / (uint64_t)C);
    int32_t c = (int32_t)(i % (uint64_t)C);
    int32_t si = flat_idx[m];
    out[i] = src[(uint64_t)si * (uint64_t)C + (uint64_t)c];
}

__global__ void k_sparse_skip_add_bf16(
    uint16_t* __restrict__ h, const uint16_t* __restrict__ skip,
    int32_t M, int32_t Cout, int32_t Cskip
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)M * (uint64_t)Cout;
    if (i >= tot) return;
    int32_t m = (int32_t)(i / (uint64_t)Cout);
    int32_t c = (int32_t)(i % (uint64_t)Cout);
    int32_t rep = Cout / Cskip;
    int32_t sc = c / rep;
    float v = bf16_to_f32_dev(h[i]) + bf16_to_f32_dev(skip[(uint64_t)m * (uint64_t)Cskip + (uint64_t)sc]);
    h[i] = f32_to_bf16_dev(v);
}

__global__ void k_rescale_cfg_stats_pass1(
    const float* __restrict__ x, const uint16_t* __restrict__ vc, const uint16_t* __restrict__ vu,
    uint64_t n, float sigma, float cfg, float* __restrict__ stats4
) {
    __shared__ float s_mc[8], s_mg[8];
    float lc = 0.0f, lg = 0.0f;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        float xi = x[i];
        float x0c = xi - sigma * bf16_to_f32_dev(vc[i]);
        float x0u = xi - sigma * bf16_to_f32_dev(vu[i]);
        float x0g = x0u + cfg * (x0c - x0u);
        lc += x0c; lg += x0g;
    }
    float bc = block_reduce_sum_256(lc, s_mc);
    float bg = block_reduce_sum_256(lg, s_mg);
    if (threadIdx.x == 0) {
        atomicAdd(&stats4[0], bc);
        atomicAdd(&stats4[1], bg);
    }
}

__global__ void k_rescale_cfg_stats_pass2(
    const float* __restrict__ x, const uint16_t* __restrict__ vc, const uint16_t* __restrict__ vu,
    uint64_t n, float sigma, float cfg, float* __restrict__ stats4
) {
    __shared__ float s_vc[8], s_vg[8];
    float inv_n = 1.0f / (float)(n > 0 ? n : 1u);
    float mc = stats4[0] * inv_n;
    float mg = stats4[1] * inv_n;
    float lvc = 0.0f, lvg = 0.0f;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        float xi = x[i];
        float x0c = xi - sigma * bf16_to_f32_dev(vc[i]);
        float x0u = xi - sigma * bf16_to_f32_dev(vu[i]);
        float x0g = x0u + cfg * (x0c - x0u);
        float dc = x0c - mc, dg = x0g - mg;
        lvc += dc * dc; lvg += dg * dg;
    }
    float bvc = block_reduce_sum_256(lvc, s_vc);
    float bvg = block_reduce_sum_256(lvg, s_vg);
    if (threadIdx.x == 0) {
        atomicAdd(&stats4[2], bvc);
        atomicAdd(&stats4[3], bvg);
    }
}

__global__ void k_rescale_cfg_apply(
    float* __restrict__ x, const uint16_t* __restrict__ vc, const uint16_t* __restrict__ vu,
    uint16_t* __restrict__ out_bf16, uint64_t n, float sigma, float dt, float cfg, float mult,
    const float* __restrict__ stats4
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float inv_n = 1.0f / (float)(n > 1u ? (n - 1u) : 1u);
    float std_c = sqrtf(fmaxf(stats4[2] * inv_n, 0.0f));
    float std_g = sqrtf(fmaxf(stats4[3] * inv_n, 1e-12f));
    float factor = std_c / std_g;
    float xi = x[i];
    float x0c = xi - sigma * bf16_to_f32_dev(vc[i]);
    float x0u = xi - sigma * bf16_to_f32_dev(vu[i]);
    float x0g = x0u + cfg * (x0c - x0u);
    float x0f = mult * (x0g * factor) + (1.0f - mult) * x0g;
    float veff = (xi - x0f) / fmaxf(sigma, 1e-6f);
    float xn = xi + veff * dt;
    x[i] = xn;
    if (out_bf16) out_bf16[i] = f32_to_bf16_dev(xn);
}

__global__ void k_scatter_bg_tokens_bf16(
    const uint16_t* __restrict__ pred_fg, const int32_t* __restrict__ keep_idx,
    const uint16_t* __restrict__ x_full, const uint16_t* __restrict__ bg_full,
    uint16_t* __restrict__ dst_full, int32_t n_full, int32_t n_keep, int32_t d, float inv_sigma
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)n_full * (uint64_t)d;
    if (i < tot) {
        float v = (bf16_to_f32_dev(x_full[i]) - bf16_to_f32_dev(bg_full[i])) * inv_sigma;
        dst_full[i] = f32_to_bf16_dev(v);
    }
    (void)pred_fg; (void)keep_idx; (void)n_keep;
}

__global__ void k_scatter_fg_overwrite_bf16(
    const uint16_t* __restrict__ pred_fg, const int32_t* __restrict__ keep_idx,
    uint16_t* __restrict__ dst_full, int32_t n_keep, int32_t d
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)n_keep * (uint64_t)d;
    if (i >= tot) return;
    int32_t ki = (int32_t)(i / (uint64_t)d);
    int32_t c  = (int32_t)(i % (uint64_t)d);
    int32_t dst_row = keep_idx[ki];
    dst_full[(uint64_t)dst_row * (uint64_t)d + (uint64_t)c] = pred_fg[i];
}

__global__ void k_uv_eval_texels_pn(
    const float* __restrict__ verts, const float* __restrict__ vnorms, const int32_t* __restrict__ faces,
    const int64_t* __restrict__ face_idx, const float* __restrict__ bary, const int32_t* __restrict__ cov_pix,
    int32_t K, float* __restrict__ out_p, float* __restrict__ out_n
) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= K) return;
    int32_t pix = cov_pix[k];
    int32_t f = (int32_t)face_idx[pix];
    float b0 = bary[pix * 3 + 0], b1 = bary[pix * 3 + 1], b2 = bary[pix * 3 + 2];
    int32_t i0 = faces[f * 3 + 0], i1 = faces[f * 3 + 1], i2 = faces[f * 3 + 2];
    out_p[k*3+0] = b0*verts[i0*3+0] + b1*verts[i1*3+0] + b2*verts[i2*3+0];
    out_p[k*3+1] = b0*verts[i0*3+1] + b1*verts[i1*3+1] + b2*verts[i2*3+1];
    out_p[k*3+2] = b0*verts[i0*3+2] + b1*verts[i1*3+2] + b2*verts[i2*3+2];
    float nx = b0*vnorms[i0*3+0] + b1*vnorms[i1*3+0] + b2*vnorms[i2*3+0];
    float ny = b0*vnorms[i0*3+1] + b1*vnorms[i1*3+1] + b2*vnorms[i2*3+1];
    float nz = b0*vnorms[i0*3+2] + b1*vnorms[i1*3+2] + b2*vnorms[i2*3+2];
    float il = rsqrtf(nx*nx + ny*ny + nz*nz + 1e-12f);
    out_n[k*3+0] = nx * il; out_n[k*3+1] = ny * il; out_n[k*3+2] = nz * il;
}

__global__ void k_depth_edges_fade(
    const float* __restrict__ depth, int32_t H, int32_t W, float ortho_half, float tan_half_fov,
    uint8_t* __restrict__ keep_u8, float* __restrict__ fades_f32
) {
    int32_t pix = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (pix >= H * W) return;
    int32_t y = pix / W, x = pix % W;
    float d = depth[pix];
    if (d <= 0.0f || !isfinite(d)) { keep_u8[pix] = 0u; fades_f32[pix] = 1e-3f; return; }
    float px_p = (ortho_half > 0.0f) ? (2.0f * ortho_half / (float)H) : (d * 2.0f * tan_half_fov / (float)H);
    float edge_thresh = 8.0f * px_p + 0.01f * d;
    bool is_rim = false;
    int32_t rad = 3;
    for (int dy = -rad; dy <= rad && !is_rim; ++dy) {
        int32_t ny = y + dy;
        for (int dx = -rad; dx <= rad; ++dx) {
            int32_t nx = x + dx;
            if (ny < 0 || ny >= H || nx < 0 || nx >= W) { is_rim = true; break; }
            float dn = depth[ny * W + nx];
            if (dn <= 0.0f || !isfinite(dn) || fabsf(dn - d) > edge_thresh) { is_rim = true; break; }
        }
    }
    keep_u8[pix] = 1u;
    fades_f32[pix] = is_rim ? 0.15f : 1.0f;
}

__global__ void k_finalize_uv_proj(
    const float* __restrict__ num, const float* __restrict__ den, const int32_t* __restrict__ cov_pix,
    int32_t K, int32_t res, float* __restrict__ out_rgb_f32, uint8_t* __restrict__ out_valid_u8
) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= K) return;
    int32_t pix = cov_pix[k];
    float d = den[k];
    if (d > 1e-8f) {
        float inv = 1.0f / d;
        out_rgb_f32[pix*3+0] = fminf(1.0f, fmaxf(0.0f, num[k*3+0] * inv));
        out_rgb_f32[pix*3+1] = fminf(1.0f, fmaxf(0.0f, num[k*3+1] * inv));
        out_rgb_f32[pix*3+2] = fminf(1.0f, fmaxf(0.0f, num[k*3+2] * inv));
        out_valid_u8[pix] = 1u;
    }
    (void)res;
}

int32_t rocmk_sparse_subdiv_gather_bf16(uint64_t src, uint64_t idx, uint64_t out, int32_t M, int32_t C, uint64_t stream) {
    uint64_t n = (uint64_t)M * (uint64_t)C;
    uint32_t bl = (uint32_t)((n + 255) / 256);
    if (bl) hipLaunchKernelGGL(k_sparse_subdiv_gather_bf16, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)src, (const int32_t*)(uintptr_t)idx, (uint16_t*)(uintptr_t)out, M, C);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_sparse_skip_add_bf16(uint64_t h, uint64_t skip, int32_t M, int32_t Cout, int32_t Cskip, uint64_t stream) {
    uint64_t n = (uint64_t)M * (uint64_t)Cout;
    uint32_t bl = (uint32_t)((n + 255) / 256);
    if (bl) hipLaunchKernelGGL(k_sparse_skip_add_bf16, dim3(bl), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (uint16_t*)(uintptr_t)h, (const uint16_t*)(uintptr_t)skip, M, Cout, Cskip);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_rescale_cfg_euler_step_f32(
    uint64_t x, uint64_t vc, uint64_t vu, uint64_t out_bf16, uint64_t n,
    float sigma, float dt, float cfg, float mult, uint64_t stream
) {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_init_unlocked();
    hipStream_t st = (hipStream_t)(uintptr_t)stream;
    if (g_scratch_bytes < 256u) {
        if (g_scratch_buf) (void)hipFree(g_scratch_buf);
        if (hipMalloc(&g_scratch_buf, 4096u) != hipSuccess) return -1;
        g_scratch_bytes = 4096u;
    }
    float* stats4 = (float*)g_scratch_buf;
    (void)hipMemsetAsync(stats4, 0, 16u, st);
    uint32_t rbl = (uint32_t)std::min<uint64_t>(256u, (n + 255u) / 256u);
    if (rbl > 0) {
        hipLaunchKernelGGL(k_rescale_cfg_stats_pass1, dim3(rbl), dim3(256), 0, st,
            (const float*)(uintptr_t)x, (const uint16_t*)(uintptr_t)vc, (const uint16_t*)(uintptr_t)vu, n, sigma, cfg, stats4);
        hipLaunchKernelGGL(k_rescale_cfg_stats_pass2, dim3(rbl), dim3(256), 0, st,
            (const float*)(uintptr_t)x, (const uint16_t*)(uintptr_t)vc, (const uint16_t*)(uintptr_t)vu, n, sigma, cfg, stats4);
    }
    uint32_t abl = (uint32_t)((n + 255u) / 256u);
    if (abl > 0) {
        hipLaunchKernelGGL(k_rescale_cfg_apply, dim3(abl), dim3(256), 0, st,
            (float*)(uintptr_t)x, (const uint16_t*)(uintptr_t)vc, (const uint16_t*)(uintptr_t)vu,
            (uint16_t*)(uintptr_t)out_bf16, n, sigma, dt, cfg, mult, stats4);
    }
    return (int32_t)hipGetLastError();
}

int32_t rocmk_scatter_bg_tokens_bf16(
    uint64_t pred_fg, uint64_t keep_idx, uint64_t x_full, uint64_t bg_full, uint64_t dst_full,
    int32_t n_full, int32_t n_keep, int32_t d, float sigma, uint64_t stream
) {
    hipStream_t st = (hipStream_t)(uintptr_t)stream;
    float inv_s = 1.0f / fmaxf(sigma, 1e-6f);
    uint64_t tot_f = (uint64_t)n_full * (uint64_t)d;
    if (tot_f > 0) hipLaunchKernelGGL(k_scatter_bg_tokens_bf16, dim3((uint32_t)((tot_f + 255u) / 256u)), dim3(256), 0, st,
        (const uint16_t*)(uintptr_t)pred_fg, (const int32_t*)(uintptr_t)keep_idx,
        (const uint16_t*)(uintptr_t)x_full, (const uint16_t*)(uintptr_t)bg_full,
        (uint16_t*)(uintptr_t)dst_full, n_full, n_keep, d, inv_s);
    uint64_t tot_k = (uint64_t)n_keep * (uint64_t)d;
    if (tot_k > 0) hipLaunchKernelGGL(k_scatter_fg_overwrite_bf16, dim3((uint32_t)((tot_k + 255u) / 256u)), dim3(256), 0, st,
        (const uint16_t*)(uintptr_t)pred_fg, (const int32_t*)(uintptr_t)keep_idx,
        (uint16_t*)(uintptr_t)dst_full, n_keep, d);
    return (int32_t)hipGetLastError();
}

__global__ void k_rgb_u8_to_f32(const uint8_t* __restrict__ src, float* __restrict__ dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (float)src[i] * (1.0f / 255.0f);
}

__global__ void k_rgb_f32_to_u8(const float* __restrict__ src, uint8_t* __restrict__ dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (uint8_t)fminf(255.0f, fmaxf(0.0f, src[i] * 255.0f + 0.5f));
}

int32_t rocmk_uv_eval_texels_pn(
    uint64_t verts, uint64_t vnorms, uint64_t faces, uint64_t face_idx, uint64_t bary, uint64_t cov_pix,
    int32_t K, uint64_t out_p, uint64_t out_n, uint64_t stream
) {
    if (K > 0) hipLaunchKernelGGL(k_uv_eval_texels_pn, dim3((uint32_t)((K + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const float*)(uintptr_t)verts, (const float*)(uintptr_t)vnorms, (const int32_t*)(uintptr_t)faces,
        (const int64_t*)(uintptr_t)face_idx, (const float*)(uintptr_t)bary, (const int32_t*)(uintptr_t)cov_pix,
        K, (float*)(uintptr_t)out_p, (float*)(uintptr_t)out_n);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_rgb_u8_to_f32(uint64_t src, uint64_t dst, uint64_t n, uint64_t stream) {
    if (n > 0) hipLaunchKernelGGL(k_rgb_u8_to_f32, dim3((uint32_t)((n + 255u) / 256u)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint8_t*)(uintptr_t)src, (float*)(uintptr_t)dst, n);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_rgb_f32_to_u8(uint64_t src, uint64_t dst, uint64_t n, uint64_t stream) {
    if (n > 0) hipLaunchKernelGGL(k_rgb_f32_to_u8, dim3((uint32_t)((n + 255u) / 256u)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const float*)(uintptr_t)src, (uint8_t*)(uintptr_t)dst, n);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_depth_edges_fade(
    uint64_t depth, int32_t H, int32_t W, float ortho_half, float tan_half_fov,
    uint64_t keep_u8, uint64_t fades_f32, uint64_t stream
) {
    int32_t n = H * W;
    if (n > 0) hipLaunchKernelGGL(k_depth_edges_fade, dim3((uint32_t)((n + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const float*)(uintptr_t)depth, H, W, ortho_half, tan_half_fov, (uint8_t*)(uintptr_t)keep_u8, (float*)(uintptr_t)fades_f32);
    return (int32_t)hipGetLastError();
}

int32_t rocmk_finalize_uv_proj(
    uint64_t num, uint64_t den, uint64_t cov_pix, int32_t K, int32_t res,
    uint64_t out_rgb_f32, uint64_t out_valid_u8, uint64_t stream
) {
    if (K > 0) hipLaunchKernelGGL(k_finalize_uv_proj, dim3((uint32_t)((K + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const float*)(uintptr_t)num, (const float*)(uintptr_t)den, (const int32_t*)(uintptr_t)cov_pix,
        K, res, (float*)(uintptr_t)out_rgb_f32, (uint8_t*)(uintptr_t)out_valid_u8);
    return (int32_t)hipGetLastError();
}

// --- 9. Pure-Blood GPU BiRefNet (Swin-L + ASPP-Deform Decoder) & 18-View Exterior Face Orientation ---
__global__ void k_im2col_gen_nhwc_f16(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ col,
    int32_t H, int32_t W, int32_t Cin,
    int32_t Ho, int32_t Wo, int32_t Kh, int32_t Kw, int32_t sh, int32_t sw, int32_t ph, int32_t pw,
    int32_t oy0, int32_t oy_cnt
) {
    int32_t kk = Kh * Kw;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)oy_cnt * (uint64_t)Wo * (uint64_t)kk * (uint64_t)Cin;
    if (idx >= total) return;
    int32_t c = (int32_t)(idx % (uint64_t)Cin);
    uint64_t rem = idx / (uint64_t)Cin;
    int32_t ki = (int32_t)(rem % (uint64_t)kk);
    uint64_t pix = rem / (uint64_t)kk;
    int32_t oy = oy0 + (int32_t)(pix / (uint64_t)Wo);
    int32_t ox = (int32_t)(pix % (uint64_t)Wo);
    int32_t ky = ki / Kw;
    int32_t kx = ki % Kw;
    int32_t iy = oy * sh - ph + ky;
    int32_t ix = ox * sw - pw + kx;
    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
        col[idx] = x[((uint64_t)iy * (uint64_t)W + (uint64_t)ix) * (uint64_t)Cin + (uint64_t)c];
    } else {
        col[idx] = 0;
    }
    (void)Ho;
}

int32_t rocmk_conv2d_nhwc_f16(
    uint64_t x, uint64_t w_ohwi, uint64_t bias, uint64_t res, uint64_t y,
    int32_t H, int32_t W, int32_t Cin, int32_t Cout,
    int32_t Kh, int32_t Kw, int32_t sh, int32_t sw, int32_t ph, int32_t pw, uint64_t stream
) {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_init_unlocked();
    hipStream_t st = (hipStream_t)(uintptr_t)stream;
    (void)hipblasSetStream(g_hipblas, st);
    int32_t Ho = (H + 2 * ph - Kh) / sh + 1;
    int32_t Wo = (W + 2 * pw - Kw) / sw + 1;
    float one = 1.0f, zero = 0.0f;
    if (Kh == 1 && Kw == 1 && sh == 1 && sw == 1 && ph == 0 && pw == 0) {
        int32_t M = Ho * Wo;
        hipblasStatus_t hs = hipblasGemmEx(
            g_hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, Cout, M, Cin,
            &one, (const void*)(uintptr_t)w_ohwi, HIP_R_16F, Cin,
            (const void*)(uintptr_t)x, HIP_R_16F, Cin,
            &zero, (void*)(uintptr_t)y, HIP_R_16F, Cout,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT
        );
        if (hs != HIPBLAS_STATUS_SUCCESS) return (int32_t)hs;
        if (bias != 0 || res != 0) {
            hipLaunchKernelGGL(k_add_bias_residual_f16, dim3((uint32_t)M, (uint32_t)((Cout + 255) / 256)), dim3(256), 0, st,
                (uint16_t*)(uintptr_t)y, (const uint16_t*)(uintptr_t)bias, (const uint16_t*)(uintptr_t)res, (int64_t)M, Cout);
        }
        return (int32_t)hipGetLastError();
    }
    int32_t K = Kh * Kw * Cin;
    size_t row_bytes = (size_t)Wo * (size_t)K * 2u;
    size_t max_buf = 64u * 1024u * 1024u;
    int32_t strip_h = (int32_t)std::max<size_t>(1, std::min<size_t>((size_t)Ho, max_buf / std::max<size_t>(1, row_bytes)));
    size_t need = (size_t)strip_h * row_bytes;
    if (need > g_scratch_bytes) {
        if (g_scratch_buf) { (void)hipFree(g_scratch_buf); g_scratch_buf = nullptr; g_scratch_bytes = 0; }
        if (hipMalloc(&g_scratch_buf, need) != hipSuccess) return -1;
        g_scratch_bytes = need;
    }
    for (int32_t y0 = 0; y0 < Ho; y0 += strip_h) {
        int32_t yc = std::min(strip_h, Ho - y0);
        uint64_t total = (uint64_t)yc * (uint64_t)Wo * (uint64_t)K;
        hipLaunchKernelGGL(k_im2col_gen_nhwc_f16, dim3((uint32_t)((total + 255) / 256)), dim3(256), 0, st,
            (const uint16_t*)(uintptr_t)x, (uint16_t*)g_scratch_buf, H, W, Cin, Ho, Wo, Kh, Kw, sh, sw, ph, pw, y0, yc);
        int32_t M = yc * Wo;
        uint64_t y_off = (uint64_t)y0 * (uint64_t)Wo * (uint64_t)Cout * 2u;
        hipblasStatus_t hs = hipblasGemmEx(
            g_hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, Cout, M, K,
            &one, (const void*)(uintptr_t)w_ohwi, HIP_R_16F, K,
            (const void*)g_scratch_buf, HIP_R_16F, K,
            &zero, (void*)(uintptr_t)(y + y_off), HIP_R_16F, Cout,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT
        );
        if (hs != HIPBLAS_STATUS_SUCCESS) return (int32_t)hs;
        if (bias != 0 || res != 0) {
            hipLaunchKernelGGL(k_add_bias_residual_f16, dim3((uint32_t)M, (uint32_t)((Cout + 255) / 256)), dim3(256), 0, st,
                (uint16_t*)(uintptr_t)(y + y_off), (const uint16_t*)(uintptr_t)bias,
                (res != 0) ? (const uint16_t*)(uintptr_t)(res + y_off) : nullptr, (int64_t)M, Cout);
        }
    }
    return (int32_t)hipGetLastError();
}

__global__ void k_fold_bn_conv_w_f16(
    const uint16_t* __restrict__ w_oihw, const uint16_t* __restrict__ bn_w, const uint16_t* __restrict__ bn_var,
    uint16_t* __restrict__ out_ohwi, int32_t Cout, int32_t Cin, int32_t Karea, float eps
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)Cout * (uint64_t)Karea * (uint64_t)Cin;
    if (idx >= tot) return;
    int32_t ci = (int32_t)(idx % (uint64_t)Cin);
    uint64_t rem = idx / (uint64_t)Cin;
    int32_t k  = (int32_t)(rem % (uint64_t)Karea);
    int32_t co = (int32_t)(rem / (uint64_t)Karea);
    float wv = f16_to_f32_dev(w_oihw[((uint64_t)co * (uint64_t)Cin + (uint64_t)ci) * (uint64_t)Karea + (uint64_t)k]);
    if (bn_w != nullptr && bn_var != nullptr) {
        float sc = f16_to_f32_dev(bn_w[co]) * rsqrtf(f16_to_f32_dev(bn_var[co]) + eps);
        wv *= sc;
    }
    out_ohwi[idx] = f32_to_f16_dev(wv);
}

__global__ void k_fold_bn_conv_b_f16(
    const uint16_t* __restrict__ b_conv, const uint16_t* __restrict__ bn_w, const uint16_t* __restrict__ bn_b,
    const uint16_t* __restrict__ bn_mean, const uint16_t* __restrict__ bn_var,
    uint16_t* __restrict__ out_b, int32_t Cout, float eps
) {
    int32_t co = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (co >= Cout) return;
    float bc = b_conv ? f16_to_f32_dev(b_conv[co]) : 0.0f;
    if (bn_w != nullptr && bn_var != nullptr) {
        float sc = f16_to_f32_dev(bn_w[co]) * rsqrtf(f16_to_f32_dev(bn_var[co]) + eps);
        float bm = bn_mean ? f16_to_f32_dev(bn_mean[co]) : 0.0f;
        float bb = bn_b ? f16_to_f32_dev(bn_b[co]) : 0.0f;
        out_b[co] = f32_to_f16_dev((bc - bm) * sc + bb);
    } else {
        out_b[co] = f32_to_f16_dev(bc);
    }
}

int32_t rocmk_fold_bn_conv_f16(
    uint64_t w_oihw, uint64_t b_conv, uint64_t bn_w, uint64_t bn_b, uint64_t bn_mean, uint64_t bn_var,
    uint64_t out_ohwi, uint64_t out_b, int32_t Cout, int32_t Cin, int32_t Karea, float eps, uint64_t stream
) {
    hipStream_t st = (hipStream_t)(uintptr_t)stream;
    uint64_t tot = (uint64_t)Cout * (uint64_t)Cin * (uint64_t)Karea;
    if (tot > 0) hipLaunchKernelGGL(k_fold_bn_conv_w_f16, dim3((uint32_t)((tot + 255) / 256)), dim3(256), 0, st,
        (const uint16_t*)(uintptr_t)w_oihw, (const uint16_t*)(uintptr_t)bn_w, (const uint16_t*)(uintptr_t)bn_var,
        (uint16_t*)(uintptr_t)out_ohwi, Cout, Cin, Karea, eps);
    if (out_b != 0 && Cout > 0) hipLaunchKernelGGL(k_fold_bn_conv_b_f16, dim3((uint32_t)((Cout + 255) / 256)), dim3(256), 0, st,
        (const uint16_t*)(uintptr_t)b_conv, (const uint16_t*)(uintptr_t)bn_w, (const uint16_t*)(uintptr_t)bn_b,
        (const uint16_t*)(uintptr_t)bn_mean, (const uint16_t*)(uintptr_t)bn_var, (uint16_t*)(uintptr_t)out_b, Cout, eps);
    return (int32_t)hipGetLastError();
}

__global__ void k_birefnet_img_norm_f16(const uint8_t* __restrict__ rgb, uint16_t* __restrict__ out, int32_t H, int32_t W) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)H * (uint64_t)W * 3u;
    if (i >= tot) return;
    static constexpr float mean[3] = {0.485f, 0.456f, 0.406f};
    static constexpr float inv_s[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};
    int32_t c = (int32_t)(i % 3u);
    float v = ((float)rgb[i] * (1.0f / 255.0f) - mean[c]) * inv_s[c];
    out[i] = f32_to_f16_dev(v);
}

int32_t rocmk_birefnet_img_norm_f16(uint64_t rgb, uint64_t out, int32_t H, int32_t W, uint64_t stream) {
    uint64_t tot = (uint64_t)H * (uint64_t)W * 3u;
    if (tot > 0) hipLaunchKernelGGL(k_birefnet_img_norm_f16, dim3((uint32_t)((tot + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint8_t*)(uintptr_t)rgb, (uint16_t*)(uintptr_t)out, H, W);
    return (int32_t)hipGetLastError();
}

__global__ void k_swin_win_part_f16(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ out,
    int32_t H, int32_t W, int32_t C, int32_t win, int32_t shift
) {
    int32_t nwy = (H + win - 1) / win;
    int32_t nwx = (W + win - 1) / win;
    int32_t Hp = nwy * win;
    int32_t Wp = nwx * win;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)Hp * (uint64_t)Wp * (uint64_t)C;
    if (idx >= tot) return;
    int32_t c = (int32_t)(idx % (uint64_t)C);
    uint64_t tok = idx / (uint64_t)C;
    int32_t ww = win * win;
    int32_t wi = (int32_t)(tok / (uint64_t)ww);
    int32_t li = (int32_t)(tok % (uint64_t)ww);
    int32_t ry = (wi / nwx) * win + (li / win);
    int32_t rx = (wi % nwx) * win + (li % win);
    int32_t sy = (ry + shift) % Hp;
    int32_t sx = (rx + shift) % Wp;
    out[idx] = (sy < H && sx < W) ? x[((uint64_t)sy * (uint64_t)W + (uint64_t)sx) * (uint64_t)C + (uint64_t)c] : 0;
}

int32_t rocmk_swin_win_part_f16(uint64_t x, uint64_t out, int32_t H, int32_t W, int32_t C, int32_t win, int32_t shift, uint64_t stream) {
    int32_t Hp = ((H + win - 1) / win) * win;
    int32_t Wp = ((W + win - 1) / win) * win;
    uint64_t tot = (uint64_t)Hp * (uint64_t)Wp * (uint64_t)C;
    if (tot > 0) hipLaunchKernelGGL(k_swin_win_part_f16, dim3((uint32_t)((tot + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)x, (uint16_t*)(uintptr_t)out, H, W, C, win, shift);
    return (int32_t)hipGetLastError();
}

__global__ void k_swin_win_rev_f16(
    const uint16_t* __restrict__ win_x, uint16_t* __restrict__ out_res,
    int32_t H, int32_t W, int32_t C, int32_t win, int32_t shift
) {
    int32_t nwy = (H + win - 1) / win;
    int32_t nwx = (W + win - 1) / win;
    int32_t Hp = nwy * win;
    int32_t Wp = nwx * win;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)H * (uint64_t)W * (uint64_t)C;
    if (idx >= tot) return;
    int32_t c = (int32_t)(idx % (uint64_t)C);
    uint64_t pix = idx / (uint64_t)C;
    int32_t y = (int32_t)(pix / (uint64_t)W);
    int32_t x = (int32_t)(pix % (uint64_t)W);
    int32_t ry = (y - shift + Hp) % Hp;
    int32_t rx = (x - shift + Wp) % Wp;
    int32_t wi = (ry / win) * nwx + (rx / win);
    int32_t li = (ry % win) * win + (rx % win);
    uint64_t src_i = ((uint64_t)wi * (uint64_t)(win * win) + (uint64_t)li) * (uint64_t)C + (uint64_t)c;
    float v = f16_to_f32_dev(out_res[idx]) + f16_to_f32_dev(win_x[src_i]);
    out_res[idx] = f32_to_f16_dev(v);
}

int32_t rocmk_swin_win_rev_f16(uint64_t win_x, uint64_t out_res, int32_t H, int32_t W, int32_t C, int32_t win, int32_t shift, uint64_t stream) {
    uint64_t tot = (uint64_t)H * (uint64_t)W * (uint64_t)C;
    if (tot > 0) hipLaunchKernelGGL(k_swin_win_rev_f16, dim3((uint32_t)((tot + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)win_x, (uint16_t*)(uintptr_t)out_res, H, W, C, win, shift);
    return (int32_t)hipGetLastError();
}

__global__ void k_swin_patch_merge_f16(const uint16_t* __restrict__ x, uint16_t* __restrict__ out, int32_t H, int32_t W, int32_t C) {
    int32_t Ho = (H + 1) >> 1;
    int32_t Wo = (W + 1) >> 1;
    int32_t C4 = 4 * C;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)Ho * (uint64_t)Wo * (uint64_t)C4;
    if (idx >= tot) return;
    int32_t c4 = (int32_t)(idx % (uint64_t)C4);
    uint64_t pix = idx / (uint64_t)C4;
    int32_t oy = (int32_t)(pix / (uint64_t)Wo);
    int32_t ox = (int32_t)(pix % (uint64_t)Wo);
    int32_t q = c4 / C; // 0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1)
    int32_t c = c4 % C;
    int32_t iy = oy * 2 + (q & 1);
    int32_t ix = ox * 2 + ((q >> 1) & 1);
    out[idx] = (iy < H && ix < W) ? x[((uint64_t)iy * (uint64_t)W + (uint64_t)ix) * (uint64_t)C + (uint64_t)c] : 0;
}

int32_t rocmk_swin_patch_merge_f16(uint64_t x, uint64_t out, int32_t H, int32_t W, int32_t C, uint64_t stream) {
    uint64_t tot = (uint64_t)((H + 1) >> 1) * (uint64_t)((W + 1) >> 1) * (uint64_t)(4 * C);
    if (tot > 0) hipLaunchKernelGGL(k_swin_patch_merge_f16, dim3((uint32_t)((tot + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)x, (uint16_t*)(uintptr_t)out, H, W, C);
    return (int32_t)hipGetLastError();
}

__global__ void k_concat_ch_f16(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ out, int32_t hw, int32_t ca, int32_t cb) {
    int32_t ct = ca + cb;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)hw * (uint64_t)ct;
    if (idx >= tot) return;
    int32_t p = (int32_t)(idx / (uint64_t)ct);
    int32_t c = (int32_t)(idx % (uint64_t)ct);
    out[idx] = (c < ca) ? a[(uint64_t)p * (uint64_t)ca + (uint64_t)c] : b[(uint64_t)p * (uint64_t)cb + (uint64_t)(c - ca)];
}

int32_t rocmk_concat_ch_f16(uint64_t a, uint64_t b, uint64_t out, int32_t hw, int32_t ca, int32_t cb, uint64_t stream) {
    uint64_t tot = (uint64_t)hw * (uint64_t)(ca + cb);
    if (tot > 0) hipLaunchKernelGGL(k_concat_ch_f16, dim3((uint32_t)((tot + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)a, (const uint16_t*)(uintptr_t)b, (uint16_t*)(uintptr_t)out, hw, ca, cb);
    return (int32_t)hipGetLastError();
}

__global__ void k_avgpool1x1_nhwc_f16(const uint16_t* __restrict__ x, uint16_t* __restrict__ out, int32_t hw, int32_t C) {
    int32_t c = (int32_t)blockIdx.x;
    if (c >= C) return;
    __shared__ float red[8];
    float s = 0.0f;
    for (int32_t p = threadIdx.x; p < hw; p += blockDim.x) s += f16_to_f32_dev(x[(uint64_t)p * (uint64_t)C + (uint64_t)c]);
    float tot = block_reduce_sum_256(s, red);
    if (threadIdx.x == 0) out[c] = f32_to_f16_dev(tot / (float)max(1, hw));
}

int32_t rocmk_avgpool1x1_nhwc_f16(uint64_t x, uint64_t out, int32_t hw, int32_t C, uint64_t stream) {
    if (C > 0) hipLaunchKernelGGL(k_avgpool1x1_nhwc_f16, dim3((uint32_t)C), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)x, (uint16_t*)(uintptr_t)out, hw, C);
    return (int32_t)hipGetLastError();
}

__global__ void k_bcast_spatial_f16(const uint16_t* __restrict__ x1, uint16_t* __restrict__ out, int32_t hw, int32_t C) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)hw * (uint64_t)C;
    if (idx < tot) out[idx] = x1[idx % (uint64_t)C];
}

int32_t rocmk_bcast_spatial_f16(uint64_t x1, uint64_t out, int32_t hw, int32_t C, uint64_t stream) {
    uint64_t tot = (uint64_t)hw * (uint64_t)C;
    if (tot > 0) hipLaunchKernelGGL(k_bcast_spatial_f16, dim3((uint32_t)((tot + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)x1, (uint16_t*)(uintptr_t)out, hw, C);
    return (int32_t)hipGetLastError();
}

__global__ void k_birefnet_patches_f16(const uint16_t* __restrict__ img, uint16_t* __restrict__ out, int32_t H, int32_t W, int32_t th, int32_t tw) {
    int32_t nr = H / th;
    int32_t nc = W / tw;
    int32_t Cout = nc * nr * 3;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)th * (uint64_t)tw * (uint64_t)Cout;
    if (idx >= tot) return;
    int32_t co = (int32_t)(idx % (uint64_t)Cout);
    uint64_t pix = idx / (uint64_t)Cout;
    int32_t oy = (int32_t)(pix / (uint64_t)tw);
    int32_t ox = (int32_t)(pix % (uint64_t)tw);
    int32_t c  = co % 3;
    int32_t pi = co / 3;
    int32_t col = pi / nr;
    int32_t row = pi % nr;
    int32_t iy = row * th + oy;
    int32_t ix = col * tw + ox;
    out[idx] = img[((uint64_t)iy * (uint64_t)W + (uint64_t)ix) * 3u + (uint64_t)c];
}

int32_t rocmk_birefnet_patches_f16(uint64_t img, uint64_t out, int32_t H, int32_t W, int32_t th, int32_t tw, uint64_t stream) {
    uint64_t tot = (uint64_t)H * (uint64_t)W * 3u;
    if (tot > 0) hipLaunchKernelGGL(k_birefnet_patches_f16, dim3((uint32_t)((tot + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)img, (uint16_t*)(uintptr_t)out, H, W, th, tw);
    return (int32_t)hipGetLastError();
}

__global__ void k_sigmoid_to_u8_f16(const uint16_t* __restrict__ logits, uint8_t* __restrict__ out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 1.0f / (1.0f + expf(-f16_to_f32_dev(logits[i])));
    out[i] = (uint8_t)fminf(255.0f, fmaxf(0.0f, s * 255.0f + 0.5f));
}

int32_t rocmk_sigmoid_to_u8_f16(uint64_t logits, uint64_t out, uint64_t n, uint64_t stream) {
    if (n > 0) hipLaunchKernelGGL(k_sigmoid_to_u8_f16, dim3((uint32_t)((n + 255u) / 256u)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const uint16_t*)(uintptr_t)logits, (uint8_t*)(uintptr_t)out, n);
    return (int32_t)hipGetLastError();
}

__global__ void k_vote_visible_face_orient(
    const float* __restrict__ verts, const int32_t* __restrict__ faces,
    const float* __restrict__ cam, const unsigned long long* __restrict__ zface64,
    int32_t res, int32_t* __restrict__ votes
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t n = (uint64_t)res * (uint64_t)res;
    if (idx >= n) return;
    unsigned long long packed = zface64[idx];
    if (packed == 0xFFFFFFFFFFFFFFFFULL) return;
    int32_t f = (int32_t)(uint32_t)(packed & 0xFFFFFFFFULL);
    int32_t i0 = faces[f * 3 + 0], i1 = faces[f * 3 + 1], i2 = faces[f * 3 + 2];
    float x0 = verts[i0*3+0], y0 = verts[i0*3+1], z0 = verts[i0*3+2];
    float x1 = verts[i1*3+0], y1 = verts[i1*3+1], z1 = verts[i1*3+2];
    float x2 = verts[i2*3+0], y2 = verts[i2*3+1], z2 = verts[i2*3+2];
    float e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
    float e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;
    float nx = e1y * e2z - e1z * e2y;
    float ny = e1z * e2x - e1x * e2z;
    float nz = e1x * e2y - e1y * e2x;
    float vx = cam[0] - (x0 + x1 + x2) * 0.33333334f;
    float vy = cam[1] - (y0 + y1 + y2) * 0.33333334f;
    float vz = cam[2] - (z0 + z1 + z2) * 0.33333334f;
    float dot = nx * vx + ny * vy + nz * vz;
    atomicAdd(&votes[f], (dot >= 0.0f) ? 1 : -1);
}

int32_t rocmk_orient_visible_faces(
    uint64_t verts, uint64_t faces, int32_t n_faces,
    uint64_t cams16_arr, int32_t n_cams, int32_t res,
    uint64_t zface64_scratch, uint64_t votes_i32, uint64_t stream
) {
    hipStream_t st = (hipStream_t)(uintptr_t)stream;
    uint64_t n_pix = (uint64_t)res * (uint64_t)res;
    if (n_faces > 0) (void)hipMemsetAsync((void*)(uintptr_t)votes_i32, 0, (size_t)n_faces * 4u, st);
    for (int32_t ci = 0; ci < n_cams; ++ci) {
        uint64_t cam_ptr = cams16_arr + (uint64_t)ci * 16u * 4u;
        (void)hipMemsetAsync((void*)(uintptr_t)zface64_scratch, 0xFF, (size_t)(n_pix * 8u), st);
        if (n_faces > 0) {
            hipLaunchKernelGGL(k_render_mesh_zpass64, dim3((uint32_t)((n_faces + 255) / 256)), dim3(256), 0, st,
                (const float*)(uintptr_t)verts, (const int32_t*)(uintptr_t)faces, n_faces,
                (const float*)(uintptr_t)cam_ptr, res, (unsigned long long*)(uintptr_t)zface64_scratch);
            hipLaunchKernelGGL(k_vote_visible_face_orient, dim3((uint32_t)((n_pix + 255) / 256)), dim3(256), 0, st,
                (const float*)(uintptr_t)verts, (const int32_t*)(uintptr_t)faces,
                (const float*)(uintptr_t)cam_ptr, (const unsigned long long*)(uintptr_t)zface64_scratch,
                res, (int32_t*)(uintptr_t)votes_i32);
        }
    }
    return (int32_t)hipGetLastError();
}

__device__ __forceinline__ void ut_cubic_weights(float t, float w[4]) {
    const float a = -0.75f;
    float t1 = t + 1.0f;
    float omt = 1.0f - t;
    w[0] = ((a * t1 - 5.0f * a) * t1 + 8.0f * a) * t1 - 4.0f * a;
    w[1] = ((a + 2.0f) * t - (a + 3.0f)) * t * t + 1.0f;
    w[2] = ((a + 2.0f) * omt - (a + 3.0f)) * omt * omt + 1.0f;
    w[3] = 1.0f - w[0] - w[1] - w[2];
}

__device__ __forceinline__ float ut_sample_fade_bilinear(
    const float* __restrict__ fades, int32_t H, int32_t W, float gx, float neg_gy
) {
    float fx = (gx + 1.0f) * 0.5f * (float)W - 0.5f;
    float fy = (neg_gy + 1.0f) * 0.5f * (float)H - 0.5f;
    int32_t x0 = (int32_t)floorf(fx);
    int32_t y0 = (int32_t)floorf(fy);
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;
    int32_t x1 = x0 + 1, y1 = y0 + 1;
    x0 = x0 < 0 ? 0 : (x0 >= W ? W - 1 : x0);
    x1 = x1 < 0 ? 0 : (x1 >= W ? W - 1 : x1);
    y0 = y0 < 0 ? 0 : (y0 >= H ? H - 1 : y0);
    y1 = y1 < 0 ? 0 : (y1 >= H ? H - 1 : y1);
    float v00 = fades[(int64_t)y0 * W + x0], v01 = fades[(int64_t)y0 * W + x1];
    float v10 = fades[(int64_t)y1 * W + x0], v11 = fades[(int64_t)y1 * W + x1];
    return (v00 * (1.0f - tx) + v01 * tx) * (1.0f - ty) + (v10 * (1.0f - tx) + v11 * tx) * ty;
}

__global__ void k_project_view_uv_cam16(
    const float* __restrict__ P,
    const float* __restrict__ N,
    uint64_t K,
    const float* __restrict__ cam, // [eye(3), right(3), up(3), fwd(3), ortho_half, tan_half_fov, ...]
    const float* __restrict__ view,
    int32_t H, int32_t W,
    const float* __restrict__ depth,
    const uint8_t* __restrict__ keep,
    const float* __restrict__ fades,
    float blend_exp,
    float* __restrict__ num,
    float* __restrict__ den
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= K) return;

    float px = P[idx * 3u + 0u] - cam[0];
    float py = P[idx * 3u + 1u] - cam[1];
    float pz = P[idx * 3u + 2u] - cam[2];

    float rx = cam[3], ry = cam[4], rz = cam[5];
    float ux = cam[6], uy = cam[7], uz = cam[8];
    float fx = cam[9], fy = cam[10], fz = cam[11];
    float ortho_half = cam[12];
    float tan_half_fov = cam[13];

    float z = px * fx + py * fy + pz * fz;
    if (z <= 0.0f) return;

    float nx = N[idx * 3u + 0u];
    float ny = N[idx * 3u + 1u];
    float nz = N[idx * 3u + 2u];

    float dist, gx, gy, cs, px_p;
    float aspect = (float)W / (float)H;
    if (ortho_half <= 0.0f) {
        dist = sqrtf(px * px + py * py + pz * pz);
        if (dist <= 1e-12f) return;
        gx = (px * rx + py * ry + pz * rz) / (z * tan_half_fov * aspect);
        gy = (px * ux + py * uy + pz * uz) / (z * tan_half_fov);
        cs = -(nx * px + ny * py + nz * pz) / dist;
        px_p = z * (2.0f * tan_half_fov / (float)H);
    } else {
        dist = z;
        gx = (px * rx + py * ry + pz * rz) / (ortho_half * aspect);
        gy = (px * ux + py * uy + pz * uz) / ortho_half;
        cs = -(nx * fx + ny * fy + nz * fz);
        px_p = 2.0f * ortho_half / (float)H;
    }

    if (fabsf(gx) >= 1.0f || fabsf(gy) >= 1.0f || cs <= 0.18f) return;

    float cs_c = cs > 0.35f ? cs : 0.35f;
    float tan_v = fminf(sqrtf(fmaxf(0.0f, 1.0f - cs * cs)) / cs_c, 2.2f);
    float tol = 1.6f * px_p * (1.0f + tan_v) + 1e-4f * dist;

    float sfx = (gx + 1.0f) * (0.5f * (float)W) - 0.5f;
    float sfy = (1.0f - gy) * (0.5f * (float)H) - 0.5f;
    int32_t x0 = (int32_t)floorf(sfx);
    int32_t y0 = (int32_t)floorf(sfy);
    float tx = sfx - (float)x0;
    float ty = sfy - (float)y0;

    float cx[4], cy[4];
    ut_cubic_weights(tx, cx);
    ut_cubic_weights(ty, cy);

    int32_t ix_arr[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int32_t ix = x0 + (k - 1);
        ix_arr[k] = ix < 0 ? 0 : (ix >= W ? W - 1 : ix);
    }

    float bic0 = 0.0f, bic1 = 0.0f, bic2 = 0.0f;
    float lin0 = 0.0f, lin1 = 0.0f, lin2 = 0.0f;
    float cov = 0.0f;
    bool clean = true;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int32_t iy = y0 + (j - 1);
        iy = iy < 0 ? 0 : (iy >= H ? H - 1 : iy);
        int64_t row = (int64_t)iy * W;
        float wy_c = cy[j];
        float wy_l = (j == 2) ? ty : (1.0f - ty);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int32_t ix = ix_arr[k];
            float dval = depth[row + ix];
            bool same = isfinite(dval) && (fabsf(dval - dist) <= tol) && (keep[row + ix] != 0u);
            const float* vp = view + (row + ix) * 3;
            float v0 = vp[0], v1 = vp[1], v2 = vp[2];
            float wc = wy_c * cx[k];
            bic0 += wc * v0; bic1 += wc * v1; bic2 += wc * v2;
            clean = clean && same;
            if ((j == 1 || j == 2) && (k == 1 || k == 2)) {
                float wl = same ? (wy_l * ((k == 2) ? tx : (1.0f - tx))) : 0.0f;
                lin0 += wl * v0; lin1 += wl * v1; lin2 += wl * v2;
                cov += wl;
            }
        }
    }

    if (cov <= 1e-6f) return;
    float inv_cov = 1.0f / cov;
    float val0 = clean ? bic0 : (lin0 * inv_cov);
    float val1 = clean ? bic1 : (lin1 * inv_cov);
    float val2 = clean ? bic2 : (lin2 * inv_cov);

    float fade = ut_sample_fade_bilinear(fades, H, W, gx, -gy);
    float view_w = (cam[14] > 0.0f) ? cam[14] : 1.0f;
    float w = view_w * cov * fade * powf(cs, blend_exp);
    num[idx * 3u + 0u] += w * val0;
    num[idx * 3u + 1u] += w * val1;
    num[idx * 3u + 2u] += w * val2;
    den[idx] += w;
}

int32_t rocmk_project_view_uv_cam16(
    uint64_t P_ptr, uint64_t N_ptr, uint64_t K,
    uint64_t cam16_ptr, uint64_t view_ptr, int32_t H, int32_t W,
    uint64_t depth_ptr, uint64_t keep_ptr, uint64_t fades_ptr,
    float blend_exp, uint64_t num_ptr, uint64_t den_ptr, uint64_t stream
) {
    if (K == 0) return 0;
    hipLaunchKernelGGL(
        k_project_view_uv_cam16, dim3((uint32_t)((K + 255u) / 256u)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const float*)(uintptr_t)P_ptr, (const float*)(uintptr_t)N_ptr, K,
        (const float*)(uintptr_t)cam16_ptr, (const float*)(uintptr_t)view_ptr, H, W,
        (const float*)(uintptr_t)depth_ptr, (const uint8_t*)(uintptr_t)keep_ptr, (const float*)(uintptr_t)fades_ptr,
        blend_exp, (float*)(uintptr_t)num_ptr, (float*)(uintptr_t)den_ptr
    );
    return (int32_t)hipGetLastError();
}

// ============================================================================
// High-Quality Smooth 12-px Silhouette Edge Fade + Background-Side Occlusion
// Guard + White/Black Silhouette Halo Rejection
// Eliminates foreground-over-background projection bleed (e.g. A-pose hands
// over hips, bangs over face/eyelids, antlers/collar over hair) and VAE halo!
// ============================================================================
__global__ void k_depth_edges_mark(
    const float* __restrict__ depth, int32_t H, int32_t W, float ortho_half, float tan_half_fov,
    uint8_t* __restrict__ edge_u8, uint8_t* __restrict__ out_u8,
    uint8_t* __restrict__ occ_bg_u8, float* __restrict__ occ_d_f32
) {
    int32_t pix = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (pix >= H * W) return;
    int32_t y = pix / W, x = pix % W;
    float d = depth[pix];
    if (d <= 0.0f || !isfinite(d)) {
        edge_u8[pix] = 1u;
        out_u8[pix] = 1u;
        occ_bg_u8[pix] = 0u;
        occ_d_f32[pix] = 0.0f;
        return;
    }
    out_u8[pix] = 0u;
    float px_p = (ortho_half > 0.0f) ? (2.0f * ortho_half / (float)H) : (d * 2.0f * tan_half_fov / (float)H);
    bool e = false;
    bool is_occ_bg = false;
    const int dx4[4] = {-1, 1, 0, 0};
    const int dy4[4] = {0, 0, -1, 1};
    for (int k = 0; k < 4; ++k) {
        int nx = x + dx4[k], ny = y + dy4[k];
        if (nx < 0 || nx >= W || ny < 0 || ny >= H) { e = true; continue; }
        float dn = depth[ny * W + nx];
        if (dn <= 0.0f || !isfinite(dn)) { e = true; continue; }
        float px_n = (ortho_half > 0.0f) ? (2.0f * ortho_half / (float)H) : (dn * 2.0f * tan_half_fov / (float)H);
        float px_max = fmaxf(px_p, px_n);
        if (fabsf(dn - d) > 6.0f * px_max) {
            e = true;
            // Mark ONLY the farther (occluded/background) side of a macro depth jump (> ~2.8 cm)
            // (e.g., outer hip behind A-pose hand, hair behind antlers, jacket behind arm)
            // while preserving delicate facial relief (nose/cheek/eyelid/bangs) in front view!
            if ((d - dn) > 16.0f * px_max) {
                is_occ_bg = true;
            }
        }
    }
    edge_u8[pix] = e ? 1u : 0u;
    occ_bg_u8[pix] = is_occ_bg ? 1u : 0u;
    occ_d_f32[pix] = is_occ_bg ? d : 0.0f;
}

// Depth-aware background-side occlusion dilation: expands the reject guard across the
// occluded background surface (hip/cheek/jacket) without ever eroding the foreground
// hand, hair strand, or antler sitting in front of it!
__global__ void k_occ_bg_dilate1(
    const float* __restrict__ depth,
    const uint8_t* __restrict__ src_u8,
    const float* __restrict__ src_d,
    uint8_t* __restrict__ dst_u8,
    float* __restrict__ dst_d,
    int32_t H, int32_t W, float ortho_half, float tan_half_fov
) {
    int32_t pix = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (pix >= H * W) return;
    if (src_u8[pix]) {
        dst_u8[pix] = 1u;
        dst_d[pix] = src_d[pix];
        return;
    }
    float d = depth[pix];
    if (d <= 0.0f || !isfinite(d)) {
        dst_u8[pix] = 0u;
        dst_d[pix] = 0.0f;
        return;
    }
    float px_p = (ortho_half > 0.0f) ? (2.0f * ortho_half / (float)H) : (d * 2.0f * tan_half_fov / (float)H);
    int32_t y = pix / W, x = pix % W;
    uint8_t hit = 0u;
    float best_d = d;
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = min(H - 1, max(0, y + dy));
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = min(W - 1, max(0, x + dx));
            int32_t npix = ny * W + nx;
            if (src_u8[npix]) {
                float sd = src_d[npix];
                // Only propagate onto pixels at similar or deeper depth (same background surface!)
                if (d >= sd - 4.0f * px_p) {
                    hit = 1u;
                    if (sd < best_d) best_d = sd;
                }
            }
        }
    }
    dst_u8[pix] = hit;
    dst_d[pix] = hit ? best_d : 0.0f;
}

__global__ void k_edge_dilate_accum(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, float* __restrict__ acc, int32_t H, int32_t W
) {
    int32_t pix = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (pix >= H * W) return;
    int32_t y = pix / W, x = pix % W;
    uint8_t hit = 0u;
    for (int dy = -1; dy <= 1 && !hit; ++dy) {
        int ny = min(H - 1, max(0, y + dy));
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = min(W - 1, max(0, x + dx));
            if (src[ny * W + nx]) { hit = 1u; break; }
        }
    }
    dst[pix] = hit;
    acc[pix] += (hit ? 0.0f : 1.0f);
}

__global__ void k_edge_fade_finalize_and_rim_keep(
    const float* __restrict__ view_f32,
    const uint8_t* __restrict__ out_u8,
    const uint8_t* __restrict__ sil_rim_u8,
    const uint8_t* __restrict__ occ_bg_u8,
    float* __restrict__ fades_f32,
    uint8_t* __restrict__ keep_u8,
    int32_t H, int32_t W, float inv_width,
    float bg_r, float bg_g, float bg_b, int32_t has_bg
) {
    int32_t pix = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (pix >= H * W) return;
    float w = fades_f32[pix] * inv_width;
    w = fminf(1.0f, fmaxf(0.0f, w));
    float s = w * w * (3.0f - 2.0f * w);
    fades_f32[pix] = fmaxf(1e-3f, s);

    // Reject exterior background AND the 6-px occluded background boundary around internal depth jumps!
    if (out_u8[pix] || occ_bg_u8[pix]) {
        keep_u8[pix] = 0u;
        return;
    }
    if (sil_rim_u8[pix]) {
        float vr = view_f32[pix * 3 + 0];
        float vg = view_f32[pix * 3 + 1];
        float vb = view_f32[pix * 3 + 2];
        // Reject BOTH pure-black VAE background bleed AND clipped pure-white UltraTex silhouette halo bleed!
        if (has_bg) {
            float mdiff = fmaxf(fabsf(vr - bg_r), fmaxf(fabsf(vg - bg_g), fabsf(vb - bg_b)));
            if (mdiff < 0.075f) {
                keep_u8[pix] = 0u;
                return;
            }
        }
        if (vr > 0.93f && vg > 0.93f && vb > 0.93f) {
            keep_u8[pix] = 0u;
            return;
        }
        // Reject antialiased neutral-white/light-grey VAE halo fringe on the exterior silhouette
        // (antler tips, hair tips, ears) without touching warm saturated fur/skin!
        float min_c = fminf(vr, fminf(vg, vb));
        float max_c = fmaxf(vr, fmaxf(vg, vb));
        if (min_c > 0.76f && (max_c - min_c) < 0.075f) {
            keep_u8[pix] = 0u;
            return;
        }
    }
    keep_u8[pix] = 1u;
}

__global__ void k_mask_dilate1(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int32_t H, int32_t W) {
    int32_t pix = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (pix >= H * W) return;
    int32_t y = pix / W, x = pix % W;
    uint8_t hit = 0u;
    for (int dy = -1; dy <= 1 && !hit; ++dy) {
        int ny = min(H - 1, max(0, y + dy));
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = min(W - 1, max(0, x + dx));
            if (src[ny * W + nx]) { hit = 1u; break; }
        }
    }
    dst[pix] = hit;
}

int32_t rocmk_depth_edges_fade_v2(
    uint64_t depth_ptr, uint64_t view_f32_ptr, int32_t H, int32_t W,
    float ortho_half, float tan_half_fov,
    uint64_t keep_u8_ptr, uint64_t fades_f32_ptr, uint64_t stream_ptr
) {
    int32_t n = H * W;
    if (n <= 0) return 0;
    hipStream_t st = (hipStream_t)(uintptr_t)stream_ptr;
    uint32_t bl = (uint32_t)((n + 255) / 256);

    uint8_t* buf_a = nullptr;
    uint8_t* buf_b = nullptr;
    uint8_t* out_u8 = nullptr;
    uint8_t* occ_a = nullptr;
    uint8_t* occ_b = nullptr;
    float* occ_da = nullptr;
    float* occ_db = nullptr;
    hipError_t err = hipMalloc(&buf_a, (size_t)n);
    if (err != hipSuccess) return (int32_t)err;
    err = hipMalloc(&buf_b, (size_t)n);
    if (err != hipSuccess) { (void)hipFree(buf_a); return (int32_t)err; }
    err = hipMalloc(&out_u8, (size_t)n);
    if (err != hipSuccess) { (void)hipFree(buf_a); (void)hipFree(buf_b); return (int32_t)err; }
    err = hipMalloc(&occ_a, (size_t)n);
    if (err != hipSuccess) { (void)hipFree(buf_a); (void)hipFree(buf_b); (void)hipFree(out_u8); return (int32_t)err; }
    err = hipMalloc(&occ_b, (size_t)n);
    if (err != hipSuccess) { (void)hipFree(buf_a); (void)hipFree(buf_b); (void)hipFree(out_u8); (void)hipFree(occ_a); return (int32_t)err; }
    err = hipMalloc(&occ_da, (size_t)n * sizeof(float));
    if (err != hipSuccess) { (void)hipFree(buf_a); (void)hipFree(buf_b); (void)hipFree(out_u8); (void)hipFree(occ_a); (void)hipFree(occ_b); return (int32_t)err; }
    err = hipMalloc(&occ_db, (size_t)n * sizeof(float));
    if (err != hipSuccess) { (void)hipFree(buf_a); (void)hipFree(buf_b); (void)hipFree(out_u8); (void)hipFree(occ_a); (void)hipFree(occ_b); (void)hipFree(occ_da); return (int32_t)err; }

    (void)hipMemsetAsync((void*)(uintptr_t)fades_f32_ptr, 0, (size_t)n * sizeof(float), st);
    hipLaunchKernelGGL(k_depth_edges_mark, dim3(bl), dim3(256), 0, st,
        (const float*)(uintptr_t)depth_ptr, H, W, ortho_half, tan_half_fov, buf_a, out_u8, occ_a, occ_da);

    const int32_t fade_w = 12;
    uint8_t* cur = buf_a;
    uint8_t* nxt = buf_b;
    for (int32_t step = 0; step < fade_w; ++step) {
        hipLaunchKernelGGL(k_edge_dilate_accum, dim3(bl), dim3(256), 0, st,
            cur, nxt, (float*)(uintptr_t)fades_f32_ptr, H, W);
        uint8_t* tmp = cur; cur = nxt; nxt = tmp;
    }

    // 6-px depth-aware background-side macro-occlusion guard (only triggers on > 16*px_max macro jumps,
    // killing 100% of hand-on-hip / arm-on-torso halo bleed while keeping front facial/collar edges razor sharp!)
    uint8_t* oc_cur = occ_a;
    uint8_t* oc_nxt = occ_b;
    float* od_cur = occ_da;
    float* od_nxt = occ_db;
    const int32_t occ_dil = (H >= 900) ? 6 : 4;
    for (int32_t step = 0; step < occ_dil; ++step) {
        hipLaunchKernelGGL(k_occ_bg_dilate1, dim3(bl), dim3(256), 0, st,
            (const float*)(uintptr_t)depth_ptr, oc_cur, od_cur, oc_nxt, od_nxt,
            H, W, ortho_half, tan_half_fov);
        uint8_t* tu = oc_cur; oc_cur = oc_nxt; oc_nxt = tu;
        float* tf = od_cur; od_cur = od_nxt; od_nxt = tf;
    }

    // 3-pixel exterior silhouette rim for white/black halo rejection
    hipLaunchKernelGGL(k_mask_dilate1, dim3(bl), dim3(256), 0, st, out_u8, buf_a, H, W);
    hipLaunchKernelGGL(k_mask_dilate1, dim3(bl), dim3(256), 0, st, buf_a, buf_b, H, W);
    hipLaunchKernelGGL(k_mask_dilate1, dim3(bl), dim3(256), 0, st, buf_b, buf_a, H, W);

    // Check corner pixel of view_f32 on host to detect exact pure-black VAE background!
    float corner_rgb[3] = {0.0f, 0.0f, 0.0f};
    (void)hipMemcpyAsync(corner_rgb, (const void*)(uintptr_t)view_f32_ptr, 3 * sizeof(float), hipMemcpyDeviceToHost, st);
    (void)hipStreamSynchronize(st);
    int32_t has_bg = (corner_rgb[0] < 0.08f && corner_rgb[1] < 0.08f && corner_rgb[2] < 0.08f) ? 1 : 0;

    hipLaunchKernelGGL(k_edge_fade_finalize_and_rim_keep, dim3(bl), dim3(256), 0, st,
        (const float*)(uintptr_t)view_f32_ptr, out_u8, buf_a, oc_cur,
        (float*)(uintptr_t)fades_f32_ptr, (uint8_t*)(uintptr_t)keep_u8_ptr,
        H, W, 1.0f / (float)fade_w, corner_rgb[0], corner_rgb[1], corner_rgb[2], has_bg);

    err = hipStreamSynchronize(st);
    (void)hipFree(buf_a);
    (void)hipFree(buf_b);
    (void)hipFree(out_u8);
    (void)hipFree(occ_a);
    (void)hipFree(occ_b);
    (void)hipFree(occ_da);
    (void)hipFree(occ_db);
    return (int32_t)err;
}

// Finalize 4K UV projection with 3D-surface-diffused vertex color fallback for unseen/occluded texels!
__global__ void k_finalize_uv_proj_vcol(
    const float* __restrict__ num, const float* __restrict__ den,
    const int32_t* __restrict__ cov_pix, const int64_t* __restrict__ face_idx,
    const float* __restrict__ bary, const int32_t* __restrict__ faces,
    const float* __restrict__ vcol, const uint8_t* __restrict__ vknown,
    int32_t K, float* __restrict__ out_rgb_f32, uint8_t* __restrict__ out_valid_u8
) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= K) return;
    int32_t pix = cov_pix[k];
    float d = den[k];
    if (d > 1e-8f) {
        float inv = 1.0f / d;
        out_rgb_f32[pix * 3 + 0] = fminf(1.0f, fmaxf(0.0f, num[k * 3 + 0] * inv));
        out_rgb_f32[pix * 3 + 1] = fminf(1.0f, fmaxf(0.0f, num[k * 3 + 1] * inv));
        out_rgb_f32[pix * 3 + 2] = fminf(1.0f, fmaxf(0.0f, num[k * 3 + 2] * inv));
        out_valid_u8[pix] = 1u;
        return;
    }
    // Unseen texel: interpolate 3D surface-diffused vertex colors (zero cross-chart JFA bleed!)
    int32_t f = (int32_t)face_idx[pix];
    int32_t i0 = faces[f * 3 + 0], i1 = faces[f * 3 + 1], i2 = faces[f * 3 + 2];
    float w0 = (vknown[i0] ? fmaxf(0.0f, bary[pix * 3 + 0]) : 0.0f);
    float w1 = (vknown[i1] ? fmaxf(0.0f, bary[pix * 3 + 1]) : 0.0f);
    float w2 = (vknown[i2] ? fmaxf(0.0f, bary[pix * 3 + 2]) : 0.0f);
    float ws = w0 + w1 + w2;
    if (ws > 1e-8f) {
        float inv = 1.0f / ws;
        out_rgb_f32[pix * 3 + 0] = fminf(1.0f, fmaxf(0.0f, (w0 * vcol[i0 * 3 + 0] + w1 * vcol[i1 * 3 + 0] + w2 * vcol[i2 * 3 + 0]) * inv));
        out_rgb_f32[pix * 3 + 1] = fminf(1.0f, fmaxf(0.0f, (w0 * vcol[i0 * 3 + 1] + w1 * vcol[i1 * 3 + 1] + w2 * vcol[i2 * 3 + 1]) * inv));
        out_rgb_f32[pix * 3 + 2] = fminf(1.0f, fmaxf(0.0f, (w0 * vcol[i0 * 3 + 2] + w1 * vcol[i1 * 3 + 2] + w2 * vcol[i2 * 3 + 2]) * inv));
        out_valid_u8[pix] = 1u;
    }
}

int32_t rocmk_finalize_uv_proj_vcol(
    uint64_t num, uint64_t den, uint64_t cov_pix, uint64_t face_idx, uint64_t bary,
    uint64_t faces, uint64_t vcol, uint64_t vknown, int32_t K,
    uint64_t out_rgb_f32, uint64_t out_valid_u8, uint64_t stream
) {
    if (K > 0) hipLaunchKernelGGL(
        k_finalize_uv_proj_vcol, dim3((uint32_t)((K + 255) / 256)), dim3(256), 0, (hipStream_t)(uintptr_t)stream,
        (const float*)(uintptr_t)num, (const float*)(uintptr_t)den,
        (const int32_t*)(uintptr_t)cov_pix, (const int64_t*)(uintptr_t)face_idx,
        (const float*)(uintptr_t)bary, (const int32_t*)(uintptr_t)faces,
        (const float*)(uintptr_t)vcol, (const uint8_t*)(uintptr_t)vknown,
        K, (float*)(uintptr_t)out_rgb_f32, (uint8_t*)(uintptr_t)out_valid_u8
    );
    return (int32_t)hipGetLastError();
}
