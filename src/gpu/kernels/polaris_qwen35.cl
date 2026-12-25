// MiniCPM-Polaris v2 OpenCL C kernels optimized for AMD Polaris 12 (RX 550, Wave64, Mesa rusticl/ACO).
// Build flags: -cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros

#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// ---------- Helpers ----------
inline float fast_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float fast_softplus(float x) {
    return (x > 20.0f) ? x : log1p(exp(x));
}

inline float sg_sum_32(float v) {
    v += sub_group_shuffle_xor(v, 16);
    v += sub_group_shuffle_xor(v, 8);
    v += sub_group_shuffle_xor(v, 4);
    v += sub_group_shuffle_xor(v, 2);
    v += sub_group_shuffle_xor(v, 1);
    return v;
}

inline float sg_sum_64(float v) {
    v += sub_group_shuffle_xor(v, 32);
    return sg_sum_32(v);
}

inline float fp16_to_f32_exact(ushort h) {
    return vload_half(0, (const __private ushort*)&h);
}

inline ushort f32_to_fp16_exact(float f) {
    uint x = as_uint(f);
    uint sign = (x >> 16) & 0x8000u;
    int e = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint m = x & 0x007FFFFFu;
    if (e <= 0) {
        if (e < -10) return (ushort)sign;
        m = (m | 0x00800000u) >> (1 - e);
        return (ushort)(sign | ((m + 0x1000u) >> 13));
    }
    if (e >= 31) return (ushort)(sign | 0x7C00u);
    uint rounded = m + 0x1000u;
    if (rounded & 0x00800000u) {
        rounded = 0;
        ++e;
        if (e >= 31) return (ushort)(sign | 0x7C00u);
    }
    return (ushort)(sign | ((uint)e << 10) | (rounded >> 13));
}

// ---------- Embedding lookup (reads repacked lossless Q6_K i8 or Q4_K SOA) ----------
__kernel void embed_lookup_q6k_i8(
    const __global char* q_buf,
    const __global ushort* sc_buf,
    const __global half* d_buf,
    __global float* out,
    const uint token_id,
    const uint n_embd)
{
    const uint i = get_global_id(0);
    if (i >= n_embd) return;
    const uint flat = token_id * n_embd + i;
    const uint idx = flat >> 5;
    const ushort sc2 = sc_buf[idx];
    const char sc = (i & 16u) ? (char)(sc2 >> 8) : (char)(sc2 & 0xFFu);
    out[i] = (float)d_buf[idx >> 3] * (float)sc * (float)q_buf[flat];
}

__kernel void embed_lookup_q6k_i8_batch(
    const __global char* q_buf,
    const __global ushort* sc_buf,
    const __global half* d_buf,
    const __global int* token_ids,
    __global float* out,
    const uint n_embd,
    const uint bt)
{
    const uint i = get_global_id(0);
    const uint t = get_global_id(1);
    if (i >= n_embd || t >= bt) return;
    const uint tid = (uint)token_ids[t];
    const uint flat = tid * n_embd + i;
    const uint idx = flat >> 5;
    const ushort sc2 = sc_buf[idx];
    const char sc = (i & 16u) ? (char)(sc2 >> 8) : (char)(sc2 & 0xFFu);
    out[t * n_embd + i] = (float)d_buf[idx >> 3] * (float)sc * (float)q_buf[flat];
}

// ---------- RMSNorm & Fused Residual+RMSNorm (Wave64 reductions) ----------
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rmsnorm_f32(
    const __global float* x,
    const __global float* w,
    __global float* y,
    const uint n,
    const float eps)
{
    __local float wsum[4];
    const uint lid = get_local_id(0);
    const uint wid = lid >> 6;
    const uint lane = lid & 63u;
    const uint row = get_group_id(0);
    const __global float* xr = x + (size_t)row * n;
    __global float* yr = y + (size_t)row * n;

    float acc = 0.0f;
    for (uint i = lid; i < n; i += 256u) {
        float v = xr[i];
        acc += v * v;
    }
    acc = sg_sum_64(acc);
    if (lane == 0u) wsum[wid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = rsqrt(tot / (float)n + eps);
    for (uint i = lid; i < n; i += 256u) {
        yr[i] = xr[i] * scale * w[i];
    }
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void res_add_rmsnorm_f32(
    __global float* x,
    const __global float* delta,
    const __global float* w,
    __global float* y,
    const uint n,
    const float eps)
{
    __local float wsum[4];
    const uint lid = get_local_id(0);
    const uint wid = lid >> 6;
    const uint lane = lid & 63u;
    const uint row = get_group_id(0);
    const size_t off = (size_t)row * n;
    __global float* xr = x + off;
    const __global float* dr = delta + off;
    __global float* yr = y + off;

    float acc = 0.0f;
    for (uint i = lid; i < n; i += 256u) {
        float v = xr[i] + dr[i];
        xr[i] = v;
        acc += v * v;
    }
    acc = sg_sum_64(acc);
    if (lane == 0u) wsum[wid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = rsqrt(tot / (float)n + eps);
    for (uint i = lid; i < n; i += 256u) {
        yr[i] = xr[i] * scale * w[i];
    }
}

__kernel void residual_add_f32(
    __global float* x,
    const __global float* delta,
    const uint n)
{
    const uint i = get_global_id(0);
    if (i < n) x[i] += delta[i];
}

// ---------- Q6_K Lossless int8 Dot & MatVec (83.56 GB/s on RX 550) ----------
inline float i8_dot32(char16 w0, char16 w1, ushort sc2, float d, const float4 xv[8]) {
    float a0 = dot(convert_float4(w0.s0123), xv[0])
             + dot(convert_float4(w0.s4567), xv[1])
             + dot(convert_float4(w0.s89ab), xv[2])
             + dot(convert_float4(w0.scdef), xv[3]);
    float a1 = dot(convert_float4(w1.s0123), xv[4])
             + dot(convert_float4(w1.s4567), xv[5])
             + dot(convert_float4(w1.s89ab), xv[6])
             + dot(convert_float4(w1.scdef), xv[7]);
    const float s0 = d * (float)(char)(sc2 & 0xFFu);
    const float s1 = d * (float)(char)(sc2 >> 8);
    return a0 * s0 + a1 * s1;
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void matvec_q6k_i8_r8(
    const __global char16* q_buf,
    const __global ushort* sc_buf,
    const __global half* d_buf,
    const __global float* x,
    __global float* y,
    const uint cols,
    const uint rows)
{
    const uint lane = get_local_id(0) & 31u;
    const uint row0 = (get_global_id(0) >> 5) * 8u;
    const uint tc = cols >> 5;

    float acc[8] = {0,0,0,0,0,0,0,0};
    if (row0 < rows) {
        for (uint ch = lane; ch < tc; ch += 32u) {
            const __global float4* xp = (const __global float4*)(x + (ch << 5));
            float4 xv[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) xv[k] = xp[k];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint row = row0 + (uint)r;
                if (row >= rows) break;
                const uint idx = row * tc + ch;
                const char16 w0 = q_buf[idx * 2u];
                const char16 w1 = q_buf[idx * 2u + 1u];
                acc[r] += i8_dot32(w0, w1, sc_buf[idx], (float)d_buf[idx >> 3], xv);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float t = sg_sum_32(acc[r]);
        if (lane == 0u && row0 + (uint)r < rows) y[row0 + (uint)r] = t;
    }
}

// Batched Q6_K i8 GEMM (M <= 16 tokens, 2 rows per 32-lane sub-wave = 4 rows per wave64)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void matmul_q6k_i8_t16_r2(
    const __global char16* q_buf,
    const __global ushort* sc_buf,
    const __global half* d_buf,
    const __global float* x,
    __global float* y,
    const uint cols,
    const uint rows,
    const uint bt)
{
    const uint lane = get_local_id(0) & 31u;
    const uint row0 = (get_global_id(0) >> 5) * 2u;
    const uint tc = cols >> 5;

    float acc0[16];
    float acc1[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    if (row0 < rows) {
        for (uint ch = lane; ch < tc; ch += 32u) {
            const uint xoff = ch << 5;
            if (row0 < rows) {
                const uint idx = row0 * tc + ch;
                const char16 w0 = q_buf[idx * 2u];
                const char16 w1 = q_buf[idx * 2u + 1u];
                const ushort sc2 = sc_buf[idx];
                const float d = (float)d_buf[idx >> 3];
                const float s0 = d * (float)(char)(sc2 & 0xFFu);
                const float s1 = d * (float)(char)(sc2 >> 8);
                const float4 f0 = convert_float4(w0.s0123) * s0;
                const float4 f1 = convert_float4(w0.s4567) * s0;
                const float4 f2 = convert_float4(w0.s89ab) * s0;
                const float4 f3 = convert_float4(w0.scdef) * s0;
                const float4 f4 = convert_float4(w1.s0123) * s1;
                const float4 f5 = convert_float4(w1.s4567) * s1;
                const float4 f6 = convert_float4(w1.s89ab) * s1;
                const float4 f7 = convert_float4(w1.scdef) * s1;
                for (uint t = 0; t < bt; ++t) {
                    const __global float4* xp = (const __global float4*)(x + t * cols + xoff);
                    acc0[t] += dot(f0, xp[0]) + dot(f1, xp[1]) + dot(f2, xp[2]) + dot(f3, xp[3])
                             + dot(f4, xp[4]) + dot(f5, xp[5]) + dot(f6, xp[6]) + dot(f7, xp[7]);
                }
            }
            if (row0 + 1u < rows) {
                const uint idx = (row0 + 1u) * tc + ch;
                const char16 w0 = q_buf[idx * 2u];
                const char16 w1 = q_buf[idx * 2u + 1u];
                const ushort sc2 = sc_buf[idx];
                const float d = (float)d_buf[idx >> 3];
                const float s0 = d * (float)(char)(sc2 & 0xFFu);
                const float s1 = d * (float)(char)(sc2 >> 8);
                const float4 f0 = convert_float4(w0.s0123) * s0;
                const float4 f1 = convert_float4(w0.s4567) * s0;
                const float4 f2 = convert_float4(w0.s89ab) * s0;
                const float4 f3 = convert_float4(w0.scdef) * s0;
                const float4 f4 = convert_float4(w1.s0123) * s1;
                const float4 f5 = convert_float4(w1.s4567) * s1;
                const float4 f6 = convert_float4(w1.s89ab) * s1;
                const float4 f7 = convert_float4(w1.scdef) * s1;
                for (uint t = 0; t < bt; ++t) {
                    const __global float4* xp = (const __global float4*)(x + t * cols + xoff);
                    acc1[t] += dot(f0, xp[0]) + dot(f1, xp[1]) + dot(f2, xp[2]) + dot(f3, xp[3])
                             + dot(f4, xp[4]) + dot(f5, xp[5]) + dot(f6, xp[6]) + dot(f7, xp[7]);
                }
            }
        }
    }
    for (uint t = 0; t < bt; ++t) {
        float s0 = sg_sum_32(acc0[t]);
        float s1 = sg_sum_32(acc1[t]);
        if (lane == 0u) {
            if (row0 < rows) y[t * rows + row0] = s0;
            if (row0 + 1u < rows) y[t * rows + row0 + 1u] = s1;
        }
    }
}

// ---------- Q4_K Packed SOA (uint4 + half2 dm) Dot, MatVec, Fused Gate/Up, Fused K/V, GEMM ----------
inline float q4k_dot32_u4(uint4 qv, float d_eff, float m_eff, const float4 xv[8], float sx) {
    uchar4 lo0 = as_uchar4(qv.x & 0x0F0F0F0Fu);
    uchar4 hi0 = as_uchar4((qv.x >> 4) & 0x0F0F0F0Fu);
    uchar4 lo1 = as_uchar4(qv.y & 0x0F0F0F0Fu);
    uchar4 hi1 = as_uchar4((qv.y >> 4) & 0x0F0F0F0Fu);
    uchar4 lo2 = as_uchar4(qv.z & 0x0F0F0F0Fu);
    uchar4 hi2 = as_uchar4((qv.z >> 4) & 0x0F0F0F0Fu);
    uchar4 lo3 = as_uchar4(qv.w & 0x0F0F0F0Fu);
    uchar4 hi3 = as_uchar4((qv.w >> 4) & 0x0F0F0F0Fu);
    float acc = dot(convert_float4(lo0), xv[0])
              + dot(convert_float4(hi0), xv[1])
              + dot(convert_float4(lo1), xv[2])
              + dot(convert_float4(hi1), xv[3])
              + dot(convert_float4(lo2), xv[4])
              + dot(convert_float4(hi2), xv[5])
              + dot(convert_float4(lo3), xv[6])
              + dot(convert_float4(hi3), xv[7]);
    return d_eff * acc - m_eff * sx;
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void matvec_q4k_soa_u4_h2_r8(
    const __global uint4* qs_buf,
    const __global half2* dm_buf,
    const __global float* x,
    __global float* y,
    const uint cols,
    const uint rows)
{
    const uint lane = get_local_id(0) & 31u;
    const uint row0 = (get_global_id(0) >> 5) * 8u;
    const uint tc = cols >> 5;

    float acc[8] = {0,0,0,0,0,0,0,0};
    if (row0 < rows) {
        for (uint ch = lane; ch < tc; ch += 32u) {
            const __global float4* xp = (const __global float4*)(x + (ch << 5));
            float4 xv[8];
            float sx = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                xv[k] = xp[k];
                sx += xv[k].x + xv[k].y + xv[k].z + xv[k].w;
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint row = row0 + (uint)r;
                if (row >= rows) break;
                const uint idx = row * tc + ch;
                const float2 dm = convert_float2(dm_buf[idx]);
                acc[r] += q4k_dot32_u4(qs_buf[idx], dm.x, dm.y, xv, sx);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float t = sg_sum_32(acc[r]);
        if (lane == 0u && row0 + (uint)r < rows) y[row0 + (uint)r] = t;
    }
}

// Fused K+V Q4_K matvec (saves 6 launches/tok on full-attention layers)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void matvec_q4k_kv_h2_r8(
    const __global uint4* k_qs,
    const __global half2* k_dm,
    const __global uint4* v_qs,
    const __global half2* v_dm,
    const __global float* x,
    __global float* k_out,
    __global float* v_out,
    const uint cols,
    const uint rows)
{
    const uint lane = get_local_id(0) & 31u;
    const uint subg = get_global_id(0) >> 5;
    const uint k_groups = (rows + 7u) >> 3;
    const uint is_v = (subg >= k_groups) ? 1u : 0u;
    const uint row0 = (is_v ? (subg - k_groups) : subg) * 8u;
    const __global uint4* qs_buf = is_v ? v_qs : k_qs;
    const __global half2* dm_buf = is_v ? v_dm : k_dm;
    __global float* y = is_v ? v_out : k_out;
    const uint tc = cols >> 5;

    float acc[8] = {0,0,0,0,0,0,0,0};
    if (row0 < rows) {
        for (uint ch = lane; ch < tc; ch += 32u) {
            const __global float4* xp = (const __global float4*)(x + (ch << 5));
            float4 xv[8];
            float sx = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                xv[k] = xp[k];
                sx += xv[k].x + xv[k].y + xv[k].z + xv[k].w;
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint row = row0 + (uint)r;
                if (row >= rows) break;
                const uint idx = row * tc + ch;
                const float2 dm = convert_float2(dm_buf[idx]);
                acc[r] += q4k_dot32_u4(qs_buf[idx], dm.x, dm.y, xv, sx);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float t = sg_sum_32(acc[r]);
        if (lane == 0u && row0 + (uint)r < rows) y[row0 + (uint)r] = t;
    }
}

// Fused FFN Gate + Up + SwiGLU (shares xv[8] and sx across both matrices!)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void matvec_q4k_gate_up_swiglu_h2_r4(
    const __global uint4* g_qs,
    const __global half2* g_dm,
    const __global uint4* u_qs,
    const __global half2* u_dm,
    const __global float* x,
    __global float* out,
    const uint cols,
    const uint rows)
{
    const uint lane = get_local_id(0) & 31u;
    const uint row0 = (get_global_id(0) >> 5) * 4u;
    const uint tc = cols >> 5;

    float ga[4] = {0,0,0,0};
    float ua[4] = {0,0,0,0};
    if (row0 < rows) {
        for (uint ch = lane; ch < tc; ch += 32u) {
            const __global float4* xp = (const __global float4*)(x + (ch << 5));
            float4 xv[8];
            float sx = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                xv[k] = xp[k];
                sx += xv[k].x + xv[k].y + xv[k].z + xv[k].w;
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint row = row0 + (uint)r;
                if (row >= rows) break;
                const uint idx = row * tc + ch;
                const float2 dmg = convert_float2(g_dm[idx]);
                const float2 dmu = convert_float2(u_dm[idx]);
                ga[r] += q4k_dot32_u4(g_qs[idx], dmg.x, dmg.y, xv, sx);
                ua[r] += q4k_dot32_u4(u_qs[idx], dmu.x, dmu.y, xv, sx);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float g = sg_sum_32(ga[r]);
        float u = sg_sum_32(ua[r]);
        if (lane == 0u && row0 + (uint)r < rows) out[row0 + (uint)r] = fast_silu(g) * u;
    }
}

// Batched Q4_K SOA GEMM (M <= 16 tokens, 2 rows per 32-lane sub-wave)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void matmul_q4k_u4_h2_t16_r2(
    const __global uint4* qs_buf,
    const __global half2* dm_buf,
    const __global float* x,
    __global float* y,
    const uint cols,
    const uint rows,
    const uint bt)
{
    const uint lane = get_local_id(0) & 31u;
    const uint row0 = (get_global_id(0) >> 5) * 2u;
    const uint tc = cols >> 5;

    float acc0[16];
    float acc1[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    if (row0 < rows) {
        for (uint ch = lane; ch < tc; ch += 32u) {
            const uint xoff = ch << 5;
            if (row0 < rows) {
                const uint idx = row0 * tc + ch;
                const uint4 qv = qs_buf[idx];
                const float2 dm = convert_float2(dm_buf[idx]);
                const float4 f0 = convert_float4(as_uchar4(qv.x & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f1 = convert_float4(as_uchar4((qv.x >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f2 = convert_float4(as_uchar4(qv.y & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f3 = convert_float4(as_uchar4((qv.y >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f4 = convert_float4(as_uchar4(qv.z & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f5 = convert_float4(as_uchar4((qv.z >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f6 = convert_float4(as_uchar4(qv.w & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f7 = convert_float4(as_uchar4((qv.w >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                for (uint t = 0; t < bt; ++t) {
                    const __global float4* xp = (const __global float4*)(x + t * cols + xoff);
                    acc0[t] += dot(f0, xp[0]) + dot(f1, xp[1]) + dot(f2, xp[2]) + dot(f3, xp[3])
                             + dot(f4, xp[4]) + dot(f5, xp[5]) + dot(f6, xp[6]) + dot(f7, xp[7]);
                }
            }
            if (row0 + 1u < rows) {
                const uint idx = (row0 + 1u) * tc + ch;
                const uint4 qv = qs_buf[idx];
                const float2 dm = convert_float2(dm_buf[idx]);
                const float4 f0 = convert_float4(as_uchar4(qv.x & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f1 = convert_float4(as_uchar4((qv.x >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f2 = convert_float4(as_uchar4(qv.y & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f3 = convert_float4(as_uchar4((qv.y >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f4 = convert_float4(as_uchar4(qv.z & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f5 = convert_float4(as_uchar4((qv.z >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f6 = convert_float4(as_uchar4(qv.w & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f7 = convert_float4(as_uchar4((qv.w >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                for (uint t = 0; t < bt; ++t) {
                    const __global float4* xp = (const __global float4*)(x + t * cols + xoff);
                    acc1[t] += dot(f0, xp[0]) + dot(f1, xp[1]) + dot(f2, xp[2]) + dot(f3, xp[3])
                             + dot(f4, xp[4]) + dot(f5, xp[5]) + dot(f6, xp[6]) + dot(f7, xp[7]);
                }
            }
        }
    }
    for (uint t = 0; t < bt; ++t) {
        float s0 = sg_sum_32(acc0[t]);
        float s1 = sg_sum_32(acc1[t]);
        if (lane == 0u) {
            if (row0 < rows) y[t * rows + row0] = s0;
            if (row0 + 1u < rows) y[t * rows + row0 + 1u] = s1;
        }
    }
}

// Batched Fused Gate + Up + SwiGLU (M <= 16, 1 row per 32-lane sub-wave)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void matmul_q4k_gate_up_swiglu_t16_r1(
    const __global uint4* g_qs,
    const __global half2* g_dm,
    const __global uint4* u_qs,
    const __global half2* u_dm,
    const __global float* x,
    __global float* out,
    const uint cols,
    const uint rows,
    const uint bt)
{
    const uint lane = get_local_id(0) & 31u;
    const uint row = get_global_id(0) >> 5;
    const uint tc = cols >> 5;

    float ga[16];
    float ua[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) { ga[t] = 0.0f; ua[t] = 0.0f; }

    if (row < rows) {
        for (uint ch = lane; ch < tc; ch += 32u) {
            const uint xoff = ch << 5;
            const uint idx = row * tc + ch;
            {
                const uint4 qv = g_qs[idx];
                const float2 dm = convert_float2(g_dm[idx]);
                const float4 f0 = convert_float4(as_uchar4(qv.x & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f1 = convert_float4(as_uchar4((qv.x >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f2 = convert_float4(as_uchar4(qv.y & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f3 = convert_float4(as_uchar4((qv.y >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f4 = convert_float4(as_uchar4(qv.z & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f5 = convert_float4(as_uchar4((qv.z >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f6 = convert_float4(as_uchar4(qv.w & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f7 = convert_float4(as_uchar4((qv.w >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                for (uint t = 0; t < bt; ++t) {
                    const __global float4* xp = (const __global float4*)(x + t * cols + xoff);
                    ga[t] += dot(f0, xp[0]) + dot(f1, xp[1]) + dot(f2, xp[2]) + dot(f3, xp[3])
                           + dot(f4, xp[4]) + dot(f5, xp[5]) + dot(f6, xp[6]) + dot(f7, xp[7]);
                }
            }
            {
                const uint4 qv = u_qs[idx];
                const float2 dm = convert_float2(u_dm[idx]);
                const float4 f0 = convert_float4(as_uchar4(qv.x & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f1 = convert_float4(as_uchar4((qv.x >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f2 = convert_float4(as_uchar4(qv.y & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f3 = convert_float4(as_uchar4((qv.y >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f4 = convert_float4(as_uchar4(qv.z & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f5 = convert_float4(as_uchar4((qv.z >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f6 = convert_float4(as_uchar4(qv.w & 0x0F0F0F0Fu)) * dm.x - dm.y;
                const float4 f7 = convert_float4(as_uchar4((qv.w >> 4) & 0x0F0F0F0Fu)) * dm.x - dm.y;
                for (uint t = 0; t < bt; ++t) {
                    const __global float4* xp = (const __global float4*)(x + t * cols + xoff);
                    ua[t] += dot(f0, xp[0]) + dot(f1, xp[1]) + dot(f2, xp[2]) + dot(f3, xp[3])
                           + dot(f4, xp[4]) + dot(f5, xp[5]) + dot(f6, xp[6]) + dot(f7, xp[7]);
                }
            }
        }
    }
    for (uint t = 0; t < bt; ++t) {
        float g = sg_sum_32(ga[t]);
        float u = sg_sum_32(ua[t]);
        if (lane == 0u && row < rows) out[t * rows + row] = fast_silu(g) * u;
    }
}

// ---------- Fused F32 SSM Alpha + Beta (saves 18 launches/tok; supports batched bt >= 1) ----------
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void ssm_alpha_beta_f32_batch(
    const __global float* w_alpha,
    const __global float* w_beta,
    const __global float* x,
    __global float* y_alpha,
    __global float* y_beta,
    const uint cols,
    const uint rows,
    const uint bt)
{
    const uint lane = get_local_id(0);
    const uint row = get_group_id(0);
    const uint is_beta = (row >= rows) ? 1u : 0u;
    const uint r = is_beta ? (row - rows) : row;
    const uint c4 = cols >> 2;
    const __global float4* wr = (const __global float4*)((is_beta ? w_beta : w_alpha) + (size_t)r * cols);
    __global float* y = is_beta ? y_beta : y_alpha;

    for (uint t = 0; t < bt; ++t) {
        const __global float4* xt = (const __global float4*)(x + (size_t)t * cols);
        float acc = 0.0f;
        for (uint c = lane; c < c4; c += 64u) {
            acc += dot(wr[c], xt[c]);
        }
        acc = sg_sum_64(acc);
        if (lane == 0u) y[t * rows + r] = acc;
    }
}

// ---------- DeltaNet Conv1d + SiLU (single & chunked) ----------
__kernel void deltanet_conv1d_silu_batch(
    const __global float* qkv_in,
    __global float* conv_buf,
    const __global float* conv_w,
    __global float* qkv_out,
    const uint qkv_dim,
    const uint conv_k,
    const uint bt)
{
    const uint c = get_global_id(0);
    if (c >= qkv_dim) return;
    const uint hist_len = conv_k - 1u;
    __global float* hb = conv_buf + c * hist_len;
    const __global float* cw = conv_w + c * conv_k;

    float h0 = (hist_len > 0u) ? hb[0] : 0.0f;
    float h1 = (hist_len > 1u) ? hb[1] : 0.0f;
    float h2 = (hist_len > 2u) ? hb[2] : 0.0f;
    const float w0 = (conv_k > 0u) ? cw[0] : 0.0f;
    const float w1 = (conv_k > 1u) ? cw[1] : 0.0f;
    const float w2 = (conv_k > 2u) ? cw[2] : 0.0f;
    const float w3 = (conv_k > 3u) ? cw[3] : 0.0f;

    if (conv_k == 4u) {
        for (uint t = 0; t < bt; ++t) {
            const float cur = qkv_in[(size_t)t * qkv_dim + c];
            const float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
            h0 = h1; h1 = h2; h2 = cur;
            qkv_out[(size_t)t * qkv_dim + c] = fast_silu(acc);
        }
        hb[0] = h0; hb[1] = h1; hb[2] = h2;
    } else {
        for (uint t = 0; t < bt; ++t) {
            const float cur = qkv_in[(size_t)t * qkv_dim + c];
            float acc = cw[hist_len] * cur;
            for (uint j = 0; j < hist_len; ++j) acc += cw[j] * hb[j];
            for (uint j = 0; j + 1u < hist_len; ++j) hb[j] = hb[j + 1u];
            if (hist_len > 0u) hb[hist_len - 1u] = cur;
            qkv_out[(size_t)t * qkv_dim + c] = fast_silu(acc);
        }
    }
}

// ---------- DeltaNet Register-Split Recurrent Step (100% lossless F32, S[vh, ki, vi]) ----------
// 2 WGs/head x 64 vi cols, 4 k-parts x 32 ki rows in reg_s[32].
// Reads S ONCE and writes S ONCE across the entire chunk bt (1..16)!
// 11.5x faster than v1 for decode, ~15x faster than naive loop for prefill!
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void deltanet_chunk_f32_split4_64(
    __global float* S,
    const __global float* qkv_conv,
    const __global float* alpha,
    const __global float* beta_raw,
    const __global float* ssm_a,
    const __global float* dt_bias,
    __global float* out_y_unnorm,
    const uint n_qk_heads,
    const uint n_v_heads,
    const uint dk,
    const uint dv,
    const float eps,
    const uint bt)
{
    const uint v_tile = get_group_id(0); // 0..1 (64 vi cols each; requires dk=dv=128)
    const uint vh = get_group_id(1);
    const uint tid = get_local_id(0);
    const uint wid = tid >> 6;           // 0..3
    const uint lane = tid & 63u;         // 0..63
    const uint vi_l = lane;
    const uint kp = wid;                 // 0..3 (each owns 32 ki rows)
    const uint vi = v_tile * 64u + vi_l;
    const uint kh = vh / (n_v_heads / n_qk_heads);
    const uint qk_dim = n_qk_heads * dk;
    const uint qkv_dim = 2u * qk_dim + n_v_heads * dv;
    const float q_scale = rsqrt((float)dk);
    const float a_val = ssm_a[vh];
    const float dtb = dt_bias[vh];

    __local float lq[128];
    __local float lk[128];
    __local float lsg[4];
    __local float lred[4][64];

    __global float* Sh = S + (size_t)vh * dk * dv;
    const uint k0 = kp * 32u;
    float reg_s[32];
    #pragma unroll
    for (uint i = 0; i < 32u; ++i) {
        reg_s[i] = Sh[(size_t)(k0 + i) * dv + vi];
    }

    for (uint t = 0; t < bt; ++t) {
        const __global float* qkv_t = qkv_conv + (size_t)t * qkv_dim;
        const __global float* q_ptr = qkv_t + kh * dk;
        const __global float* k_ptr = qkv_t + qk_dim + kh * dk;
        const __global float* v_ptr = qkv_t + 2u * qk_dim + vh * dv;

        // Waves 0,1 L2-norm Q; waves 2,3 L2-norm K (zero divergence, 2 barriers total)
        float raw_qk = (tid < 128u) ? q_ptr[tid] : k_ptr[tid - 128u];
        float sq = sg_sum_64(raw_qk * raw_qk);
        if (lane == 0u) lsg[wid] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid < 128u) {
            lq[tid] = raw_qk * rsqrt(lsg[0] + lsg[1] + eps) * q_scale;
        } else {
            lk[tid - 128u] = raw_qk * rsqrt(lsg[2] + lsg[3] + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float g = exp(a_val * fast_softplus(alpha[t * n_v_heads + vh] + dtb));
        const float b = fast_sigmoid(beta_raw[t * n_v_heads + vh]);

        float pred = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 32u; ++i) {
            const float sv = reg_s[i] * g;
            reg_s[i] = sv;
            pred += sv * lk[k0 + i];
        }
        lred[kp][vi_l] = pred;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float psum = lred[0][vi_l] + lred[1][vi_l] + lred[2][vi_l] + lred[3][vi_l];
        const float delta = (v_ptr[vi] - psum) * b;

        float yv = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 32u; ++i) {
            const float sv = reg_s[i] + lk[k0 + i] * delta;
            reg_s[i] = sv;
            yv += sv * lq[k0 + i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        lred[kp][vi_l] = yv;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (kp == 0u) {
            out_y_unnorm[((size_t)t * n_v_heads + vh) * dv + vi] =
                lred[0][vi_l] + lred[1][vi_l] + lred[2][vi_l] + lred[3][vi_l];
        }
        if (t + 1u < bt) barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (uint i = 0; i < 32u; ++i) {
        Sh[(size_t)(k0 + i) * dv + vi] = reg_s[i];
    }
}

// Per-head RMSNorm * ssm_norm * SiLU(z) across bt * n_v_heads heads
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void ssm_norm_silu_gate_f32(
    const __global float* y_in,
    const __global float* z,
    const __global float* ssm_norm,
    __global float* y_out,
    const uint n_v_heads,
    const uint dv,
    const float eps)
{
    __local float wsum[2];
    const uint h_global = get_group_id(0); // [0, bt * n_v_heads)
    const uint vi = get_local_id(0);       // [0, dv=128)
    const uint wid = vi >> 6;
    const uint lane = vi & 63u;
    const size_t off = (size_t)h_global * dv + vi;

    const float yv = y_in[off];
    float sq = sg_sum_64(yv * yv);
    if (lane == 0u) wsum[wid] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float scale = rsqrt((wsum[0] + wsum[1]) / (float)dv + eps);
    y_out[off] = yv * scale * ssm_norm[vi] * fast_silu(z[off]);
}

// ---------- Full GQA Attention ----------
// Fused per-head Q/K RMSNorm + partial RoPE + F16 KV cache append (supports bt >= 1)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void attn_qk_norm_rope_kv_append(
    const __global float* q_full,
    const __global float* k_cur,
    const __global float* v_cur,
    const __global float* q_norm_w,
    const __global float* k_norm_w,
    __global float* q_out,
    __global float* g_out,
    __global ushort* k_cache,
    __global ushort* v_cache,
    const uint n_heads,
    const uint n_kv_heads,
    const uint head_dim,
    const uint rope_dim,
    const uint pos0,
    const float freq_base,
    const float eps,
    const uint q_gate_interleaved,
    const uint rope_neox)
{
    const uint g = get_group_id(0);
    const uint t = get_group_id(1);
    const uint d = get_local_id(0);
    if (d >= head_dim) return;

    __local float lv[256];
    __local float wsum[4];

    const uint is_q = (g < n_heads) ? 1u : 0u;
    const uint h = is_q ? g : (g - n_heads);
    const uint kv_dim = n_kv_heads * head_dim;
    const uint q_dim = n_heads * head_dim;
    const uint pos = pos0 + t;

    float val;
    if (is_q) {
        const __global float* qf_t = q_full + (size_t)t * 2u * q_dim;
        if (q_gate_interleaved) {
            val = qf_t[(2u * h) * head_dim + d];
            g_out[(size_t)t * q_dim + h * head_dim + d] = qf_t[(2u * h + 1u) * head_dim + d];
        } else {
            val = qf_t[h * head_dim + d];
            g_out[(size_t)t * q_dim + h * head_dim + d] = qf_t[q_dim + h * head_dim + d];
        }
    } else {
        val = k_cur[(size_t)t * kv_dim + h * head_dim + d];
        v_cache[(size_t)pos * kv_dim + h * head_dim + d] =
            f32_to_fp16_exact(v_cur[(size_t)t * kv_dim + h * head_dim + d]);
    }

    float sq = sg_sum_64(val * val);
    if ((d & 63u) == 0u) wsum[d >> 6] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float scale = rsqrt((wsum[0] + wsum[1] + wsum[2] + wsum[3]) / (float)head_dim + eps);
    val = val * scale * (is_q ? q_norm_w[d] : k_norm_w[d]);
    lv[d] = val;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (d < rope_dim) {
        const uint half_r = rope_dim >> 1;
        uint pair_idx, partner;
        int sign;
        if (rope_neox) {
            if (d < half_r) { pair_idx = d; partner = d + half_r; sign = -1; }
            else { pair_idx = d - half_r; partner = d - half_r; sign = 1; }
        } else {
            pair_idx = d >> 1;
            if ((d & 1u) == 0u) { partner = d + 1u; sign = -1; }
            else { partner = d - 1u; sign = 1; }
        }
        const float freq = pow(freq_base, -2.0f * (float)pair_idx / (float)rope_dim);
        const float theta = (float)pos * freq;
        const float c = cos(theta);
        const float s = sin(theta);
        val = (sign < 0) ? (lv[d] * c - lv[partner] * s) : (lv[partner] * s + lv[d] * c);
    }

    if (is_q) {
        q_out[(size_t)t * q_dim + h * head_dim + d] = val;
    } else {
        k_cache[(size_t)pos * kv_dim + h * head_dim + d] = f32_to_fp16_exact(val);
    }
}

// Wave64 online-softmax GQA attention + sigmoid output gating (ZERO barriers inside the t loop!)
// Supports both decode (bt=1) and batched prefill (bt>=1, causal mask t_kv <= pos0 + t_q).
// Launch: global = (n_heads * 64, bt), local = (64, 1). Requires head_dim == 256.
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void gqa_decode_attn_f16kv_w64(
    const __global float* q,
    const __global float* g,
    const __global half* k_cache,
    const __global half* v_cache,
    __global float* out,
    const uint n_heads,
    const uint n_kv_heads,
    const uint head_dim,
    const uint pos0)
{
    const uint h = get_group_id(0);
    const uint tq = get_group_id(1);
    const uint lane = get_local_id(0); // 0..63, owns 4 dims (float4)
    const uint kv_group = n_heads / n_kv_heads;
    const uint kh = h / kv_group;
    const uint kv_dim = n_kv_heads * head_dim;
    const uint q_dim = n_heads * head_dim;
    const uint seq_len = pos0 + tq + 1u;
    const float scale = rsqrt((float)head_dim);

    const __global float4* qh4 = (const __global float4*)(q + (size_t)tq * q_dim + h * head_dim);
    const float4 qv = qh4[lane];

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float4 acc = (float4)(0.0f);

    const uint d4 = lane * 4u;
    for (uint t = 0; t < seq_len; ++t) {
        const size_t kv_off = (size_t)t * kv_dim + kh * head_dim + d4;
        const float4 kf = vload_half4(0, (const __global half*)(k_cache + kv_off));
        const float score = sg_sum_64(dot(qv, kf)) * scale;
        const float m_new = fmax(m_prev, score);
        const float alpha = exp(m_prev - m_new);
        const float p = exp(score - m_new);
        const float4 vf = vload_half4(0, (const __global half*)(v_cache + kv_off));
        acc = acc * alpha + p * vf;
        l_prev = l_prev * alpha + p;
        m_prev = m_new;
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    const __global float4* gh4 = (const __global float4*)(g + (size_t)tq * q_dim + h * head_dim);
    const float4 gv = gh4[lane];
    const float4 sig_g = (float4)(
        fast_sigmoid(gv.x), fast_sigmoid(gv.y), fast_sigmoid(gv.z), fast_sigmoid(gv.w));
    __global float4* oh4 = (__global float4*)(out + (size_t)tq * q_dim + h * head_dim);
    oh4[lane] = (acc * inv_l) * sig_g;
}

// ---------- Two-stage GPU Argmax (float4 vectorized, wave64 reduction) ----------
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void argmax_stage1(
    const __global float* logits,
    __global float* part_val,
    __global int* part_idx,
    const uint n)
{
    __local float lv[256];
    __local int li[256];
    const uint lid = get_local_id(0);
    const uint gid = get_group_id(0);
    const uint stride = get_num_groups(0) * 256u;

    float best_v = -1e30f;
    int best_i = 0;
    const uint n4 = n >> 2;
    const __global float4* l4 = (const __global float4*)logits;
    for (uint i = gid * 256u + lid; i < n4; i += stride) {
        float4 v = l4[i];
        int base = (int)(i << 2);
        if (v.x > best_v) { best_v = v.x; best_i = base; }
        if (v.y > best_v) { best_v = v.y; best_i = base + 1; }
        if (v.z > best_v) { best_v = v.z; best_i = base + 2; }
        if (v.w > best_v) { best_v = v.w; best_i = base + 3; }
    }
    if (gid == 0u) {
        for (uint i = (n4 << 2) + lid; i < n; i += 256u) {
            float v = logits[i];
            if (v > best_v) { best_v = v; best_i = (int)i; }
        }
    }
    lv[lid] = best_v;
    li[lid] = best_i;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0; s >>= 1) {
        if (lid < s && lv[lid + s] > lv[lid]) {
            lv[lid] = lv[lid + s];
            li[lid] = li[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        part_val[gid] = lv[0];
        part_idx[gid] = li[0];
    }
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void argmax_stage2(
    const __global float* part_val,
    const __global int* part_idx,
    __global int* out_idx,
    const uint n_groups)
{
    __local float lv[256];
    __local int li[256];
    const uint lid = get_local_id(0);

    float best_v = -1e30f;
    int best_i = 0;
    for (uint i = lid; i < n_groups; i += 256u) {
        float v = part_val[i];
        if (v > best_v) { best_v = v; best_i = part_idx[i]; }
    }
    lv[lid] = best_v;
    li[lid] = best_i;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0; s >>= 1) {
        if (lid < s && lv[lid + s] > lv[lid]) {
            lv[lid] = lv[lid + s];
            li[lid] = li[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) out_idx[0] = li[0];
}
