#include "inkling2.cuh"

// the fused kernels keep the operation order of the unfused graph where it is cheap to do so,
// __fmul_rn/__fadd_rn stop the compiler from contracting a separate MUL and ADD into one FMA

static __global__ void situ_f32(
        const float * gate, const float * up, float * dst, const int ne0, const int ne1, const int ne2, const int64_t nrows,
        const int64_t g_s1, const int64_t g_s2, const int64_t g_s3, const int64_t u_s1, const int64_t u_s2, const int64_t u_s3,
        const float s0, const float b0, const float s1, const float b1, const float s2, const float b2, const float s3, const float b3) {
    ggml_cuda_pdl_lc();
    const int i0 = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i0 >= ne0) {
        return;
    }

    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 = row / ((int64_t) ne1*ne2);

        const float g = gate[i3*g_s3 + i2*g_s2 + i1*g_s1 + i0];
        const float u = up  [i3*u_s3 + i2*u_s2 + i1*u_s1 + i0];

        const float act = s1*tanhf(s0*g + b0) + b1;
        const float sig = 1.0f/(1.0f + expf(-g));
        const float lin = s3*tanhf(s2*u + b2) + b3;

        dst[row*ne0 + i0] = __fmul_rn(__fmul_rn(act, sig), lin);
    }
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst) {
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->nb[0] == sizeof(float) && up->nb[0] == sizeof(float) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(gate, up) && ggml_are_same_shape(gate, dst));

    const int64_t ne0   = gate->ne[0];
    const int64_t nrows = ggml_nrows(gate);

    const int  block_size = 256;
    const dim3 grid((ne0 + block_size - 1)/block_size, std::min<int64_t>(nrows, 65535), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(situ_f32, params,
            (const float *) gate->data, (const float *) up->data, (float *) dst->data, (int) ne0, (int) gate->ne[1], (int) gate->ne[2], nrows,
            (int64_t) (gate->nb[1]/sizeof(float)), (int64_t) (gate->nb[2]/sizeof(float)), (int64_t) (gate->nb[3]/sizeof(float)),
            (int64_t) (up->nb[1]/sizeof(float)), (int64_t) (up->nb[2]/sizeof(float)), (int64_t) (up->nb[3]/sizeof(float)),
            s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
}

// one thread per (channel, run of tokens of one sequence). the last K columns of x stay in registers, right-aligned in
// M = GGML_CUDA_SHORT_CONV_MAX_K slots with zero weights in front, so K needs no template and the sums keep their order.
// a thread reads cur at a token before it writes dst there and never again, so dst may be cur itself when a thread has
// the whole sequence
template <bool has_dyn, bool has_res>
static __global__ void short_conv_f32(const ggml_cuda_short_conv_args a) {
    ggml_cuda_pdl_lc();
    constexpr int M = GGML_CUDA_SHORT_CONV_MAX_K;

    const int K  = a.K;
    const int K1 = K - 1;
    const int c  = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (c >= a.C) {
        return;
    }

    float w[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        w[m] = m >= M - K ? a.w[c*K + m - (M - K)] : 0.0f;
    }

    const int n_runs = (a.Ts + a.run - 1)/a.run;
    for (int r = blockIdx.y; r < a.S*n_runs; r += gridDim.y) {
        const int s  = r / n_runs;
        const int t0 = (r - s*n_runs)*a.run;
        const int t1 = min(t0 + a.run, a.Ts);

        const float * pc = a.past + c*a.past_s1 + s*a.past_s2;
        const float * xc = a.cur + (int64_t) s*a.Ts*a.C + c;

        // x[M - K + k] is column ts + k of [past; cur^T]
        float x[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = t0 + m - (M - K);
            x[m] = j < 0 ? 0.0f : j < K1 ? pc[j] : xc[(int64_t) (j - K1)*a.C];
        }

        for (int ts = t0; ts < t1; ++ts) {
            const int64_t t = (int64_t) s*a.Ts + ts;

            x[M - 1] = xc[(int64_t) ts*a.C];

            float y = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y += x[m]*w[m];
            }

            if constexpr (has_dyn) {
                const float * d = a.dyn + t*a.dyn_s1 + (c / (a.C / a.n_heads))*K;
#pragma unroll
                for (int lag = 0; lag < M; ++lag) {
                    if (lag < K) {
                        y = __fadd_rn(y, __fmul_rn(x[M - 1 - lag], d[lag]));
                    }
                }
            }

            float o = a.scale*__fadd_rn(x[M - 1], y) + a.bias;
            if constexpr (has_res) {
                o = __fadd_rn(a.res[t*a.C + c], o);
            }
            a.dst[t*a.C + c] = o;

#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                x[m] = x[m + 1];
            }

            // x now holds the K - 1 columns that end at token ts: the conv state of slot Ts - 1 - ts, if it is kept
            if (ts >= a.Ts - a.kw) {
                float * st = a.state + (a.Ts - 1 - ts)*a.state_slot_s + c*a.state_ch_s + s*a.state_seq_s;
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    if (m >= M - K) {
                        st[m - (M - K)] = x[m];
                    }
                }
            }
        }
    }
}

void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_args & a) {
    GGML_ASSERT(a.K >= 2 && a.K <= GGML_CUDA_SHORT_CONV_MAX_K);

    const int  block_size = 128;
    const int  n_runs     = (a.Ts + a.run - 1)/a.run;
    const dim3 grid((a.C + block_size - 1)/block_size, std::min(a.S*n_runs, 65535), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    if (a.dyn) {
        if (a.res) {
            ggml_cuda_kernel_launch(short_conv_f32<true, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(short_conv_f32<true, false>, params, a);
        }
    } else {
        if (a.res) {
            ggml_cuda_kernel_launch(short_conv_f32<false, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(short_conv_f32<false, false>, params, a);
        }
    }
}

// one block per (query, token): the dot products of the B stack rows and of cur with the query, the softmax over the
// B + 1 rows and the weighted sum; the norm of cur is a scale of its dot product
template <int block_size>
static __global__ void depth_mix_f32(
        const float * stack, const float * cur, const float * query, float * dst, const int n, const int B, const int Q,
        const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1, const int64_t query_s1,
        const bool norm_cur, const float eps, const float scale) {
    ggml_cuda_pdl_lc();
    constexpr int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS;
    constexpr int NW  = block_size/WARP_SIZE;

    const int q    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float * qv = query + q*query_s1;
    const float * st = stack + t*stack_s2;
    const float * xc = cur   + t*cur_s1;

    // [0, B): the stack rows, MAX: cur, MAX + 1: the sum of squares of cur
    float acc[MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        acc[r] = 0.0f;
    }

    ggml_cuda_pdl_sync();

    for (int i = tid; i < n; i += block_size) {
        const float qi = qv[i];
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                acc[r] += st[r*stack_s1 + i]*qi;
            }
        }
        const float xi = xc[i];
        acc[MAX]     += xi*qi;
        acc[MAX + 1] += xi*xi;
    }

    __shared__ float s_acc[NW][MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = warp_reduce_sum(acc[r]);
            if (lane == 0) {
                s_acc[warp][r] = acc[r];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                acc[r] += s_acc[w][r];
            }
        }
    }

    const float sc = norm_cur ? rsqrtf(acc[MAX + 1]/n + eps) : 1.0f;

    float mx = scale*(sc*acc[MAX]);
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = scale*acc[r];
            mx = fmaxf(mx, acc[r]);
        }
    }

    float p_cur = expf(scale*(sc*acc[MAX]) - mx);
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = expf(acc[r] - mx);
            sum += acc[r];
        }
    }
    sum += p_cur;

    const float inv = 1.0f/sum;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        acc[r] *= inv;
    }
    p_cur *= inv*sc;

    for (int i = tid; i < n; i += block_size) {
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                o += acc[r]*st[r*stack_s1 + i];
            }
        }
        o += p_cur*xc[i];
        dst[((int64_t) t*n + i)*Q + q] = o;
    }
}

// Fast register-resident single-pass float4 depth_mix kernel (evolved on sm_75 TITAN RTX: ~2.7x vs generic).
// Keeps stack[0..B-1] and cur in registers across pass 1 -> pass 2 (ZERO second-pass HBM reads!).
// Triggered when n == 2304, 1 <= B <= 8, and all pointers/strides are 16-byte aligned.
template <int B_CONST>
static __global__ void depth_mix_f32_reg288_f4(
        const float * __restrict__ stack, const float * __restrict__ cur, const float * __restrict__ query,
        float * __restrict__ dst, const int n, const int Q,
        const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1, const int64_t query_s1,
        const bool norm_cur, const float eps, const float scale) {
    ggml_cuda_pdl_lc();
    constexpr int BLOCK = 288; // 9 warps, 2 float4s/thread = exact 2304 floats
    constexpr int NW    = BLOCK / WARP_SIZE;

    const int q    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float4 * qv4 = reinterpret_cast<const float4 *>(query + q*query_s1);
    const float *  st  = stack + t*stack_s2;
    const float4 * xc4 = reinterpret_cast<const float4 *>(cur + t*cur_s1);

    ggml_cuda_pdl_sync();

    const float4 q0 = qv4[tid];
    const float4 q1 = qv4[tid + BLOCK];
    const float4 x0 = xc4[tid];
    const float4 x1 = xc4[tid + BLOCK];

    float4 s0[B_CONST], s1[B_CONST];
    float acc[B_CONST + 2];
    acc[B_CONST]     = x0.x*q0.x + x0.y*q0.y + x0.z*q0.z + x0.w*q0.w
                     + x1.x*q1.x + x1.y*q1.y + x1.z*q1.z + x1.w*q1.w;
    acc[B_CONST + 1] = x0.x*x0.x + x0.y*x0.y + x0.z*x0.z + x0.w*x0.w
                     + x1.x*x1.x + x1.y*x1.y + x1.z*x1.z + x1.w*x1.w;

#pragma unroll
    for (int r = 0; r < B_CONST; ++r) {
        const float4 * sp = reinterpret_cast<const float4 *>(st + r*stack_s1);
        s0[r] = sp[tid];
        s1[r] = sp[tid + BLOCK];
        acc[r] = s0[r].x*q0.x + s0[r].y*q0.y + s0[r].z*q0.z + s0[r].w*q0.w
               + s1[r].x*q1.x + s1[r].y*q1.y + s1[r].z*q1.z + s1[r].w*q1.w;
    }

    __shared__ float s_acc[NW][B_CONST + 2];
#pragma unroll
    for (int r = 0; r < B_CONST + 2; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0) {
            s_acc[warp][r] = v;
        }
    }
    __syncthreads();

    __shared__ float s_w[B_CONST + 1];
    if (tid < B_CONST + 2) {
        float sum_w = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            sum_w += s_acc[w][tid];
        }
        s_acc[0][tid] = sum_w;
    }
    __syncthreads();

    if (tid == 0) {
        const float sc    = norm_cur ? rsqrtf(s_acc[0][B_CONST + 1]/n + eps) : 1.0f;
        const float d_cur = scale*(sc*s_acc[0][B_CONST]);
        float mx = d_cur;
        float vals[B_CONST];
#pragma unroll
        for (int r = 0; r < B_CONST; ++r) {
            vals[r] = scale*s_acc[0][r];
            mx = fmaxf(mx, vals[r]);
        }
        const float p_cur = expf(d_cur - mx);
        float denom = p_cur;
#pragma unroll
        for (int r = 0; r < B_CONST; ++r) {
            vals[r] = expf(vals[r] - mx);
            denom += vals[r];
        }
        const float inv = 1.0f/denom;
#pragma unroll
        for (int r = 0; r < B_CONST; ++r) {
            s_w[r] = vals[r]*inv;
        }
        s_w[B_CONST] = p_cur*inv*sc;
    }
    __syncthreads();

    const float wc = s_w[B_CONST];
    float4 o0 = make_float4(wc*x0.x, wc*x0.y, wc*x0.z, wc*x0.w);
    float4 o1 = make_float4(wc*x1.x, wc*x1.y, wc*x1.z, wc*x1.w);
#pragma unroll
    for (int r = 0; r < B_CONST; ++r) {
        const float wr = s_w[r];
        o0.x = fmaf(wr, s0[r].x, o0.x); o0.y = fmaf(wr, s0[r].y, o0.y);
        o0.z = fmaf(wr, s0[r].z, o0.z); o0.w = fmaf(wr, s0[r].w, o0.w);
        o1.x = fmaf(wr, s1[r].x, o1.x); o1.y = fmaf(wr, s1[r].y, o1.y);
        o1.z = fmaf(wr, s1[r].z, o1.z); o1.w = fmaf(wr, s1[r].w, o1.w);
    }

    if (Q == 1) {
        float4 * d4 = reinterpret_cast<float4 *>(dst + (int64_t) t*n);
        d4[tid]         = o0;
        d4[tid + BLOCK] = o1;
    } else {
        const int b0 = tid*4;
        const int b1 = (tid + BLOCK)*4;
        float * d0 = dst + ((int64_t) t*n + b0)*Q + q;
        float * d1 = dst + ((int64_t) t*n + b1)*Q + q;
        d0[0] = o0.x; d0[Q] = o0.y; d0[2*Q] = o0.z; d0[3*Q] = o0.w;
        d1[0] = o1.x; d1[Q] = o1.y; d1[2*Q] = o1.z; d1[3*Q] = o1.w;
    }
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    GGML_ASSERT(B >= 1 && B <= GGML_CUDA_DEPTH_MIX_MAX_ROWS);
    GGML_ASSERT(stack->nb[0] == sizeof(float) && cur->nb[0] == sizeof(float) && query->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && dst->ne[0] == Q && dst->ne[1] == n && dst->ne[2] == T);
    GGML_ASSERT(T <= 65535 && Q <= 65535);

    const int64_t stack_s1 = (int64_t) (stack->nb[1]/sizeof(float));
    const int64_t stack_s2 = (int64_t) (stack->nb[2]/sizeof(float));
    const int64_t cur_s1   = (int64_t) (cur->nb[2]/sizeof(float));
    const int64_t query_s1 = (int64_t) (query->nb[1]/sizeof(float));

    const bool fast_aligned = (n == 2304) && (B >= 1 && B <= 8) &&
        (((uintptr_t) stack->data & 15) == 0) && (((uintptr_t) cur->data & 15) == 0) &&
        (((uintptr_t) query->data & 15) == 0) && (((uintptr_t) dst->data & 15) == 0) &&
        ((stack_s1 & 3) == 0) && ((stack_s2 & 3) == 0) && ((cur_s1 & 3) == 0) && ((query_s1 & 3) == 0);

    if (fast_aligned) {
        const ggml_cuda_kernel_launch_params params(dim3(Q, T, 1), dim3(288, 1, 1), 0, ctx.stream());
        switch ((int) B) {
            case 1: ggml_cuda_kernel_launch(depth_mix_f32_reg288_f4<1>, params, (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data, (int) n, (int) Q, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); return;
            case 2: ggml_cuda_kernel_launch(depth_mix_f32_reg288_f4<2>, params, (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data, (int) n, (int) Q, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); return;
            case 3: ggml_cuda_kernel_launch(depth_mix_f32_reg288_f4<3>, params, (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data, (int) n, (int) Q, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); return;
            case 4: ggml_cuda_kernel_launch(depth_mix_f32_reg288_f4<4>, params, (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data, (int) n, (int) Q, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); return;
            case 5: ggml_cuda_kernel_launch(depth_mix_f32_reg288_f4<5>, params, (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data, (int) n, (int) Q, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); return;
            case 6: ggml_cuda_kernel_launch(depth_mix_f32_reg288_f4<6>, params, (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data, (int) n, (int) Q, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); return;
            case 7: ggml_cuda_kernel_launch(depth_mix_f32_reg288_f4<7>, params, (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data, (int) n, (int) Q, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); return;
            case 8: ggml_cuda_kernel_launch(depth_mix_f32_reg288_f4<8>, params, (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data, (int) n, (int) Q, stack_s1, stack_s2, cur_s1, query_s1, norm_cur, eps, scale); return;
            default: break;
        }
    }

    const int  block_size = 256;
    const dim3 grid(Q, T, 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(depth_mix_f32<block_size>, params,
            (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
            (int) n, (int) B, (int) Q,
            stack_s1, stack_s2, cur_s1, query_s1,
            norm_cur, eps, scale);
}

// one block per (rank row, token): the sums of squares of cur and msg and their dot products with the two halves of the row
template <int block_size>
static __global__ void loop_ctrl_down_f32(
        const float * cur, const float * msg, const float * w, float * gate, const int n,
        const int64_t cur_s1, const int64_t msg_s1, const int64_t w_s1, const int64_t gate_s1, const float eps) {
    ggml_cuda_pdl_lc();
    const int r   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const float * xc = cur + t*cur_s1;
    const float * xm = msg + t*msg_s1;
    const float * wr = w   + r*w_s1;

    ggml_cuda_pdl_sync();

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd = make_float2(0.0f, 0.0f);
    for (int i = tid; i < n; i += block_size) {
        const float c = xc[i];
        const float m = xm[i];
        ss.x += c*c;
        ss.y += m*m;
        dd.x += wr[i]*c;
        dd.y += wr[n + i]*m;
    }

    __shared__ float2 s_ss[32];
    __shared__ float2 s_dd[32];
    ss = block_reduce<block_reduce_method::SUM, block_size>(ss, s_ss);
    dd = block_reduce<block_reduce_method::SUM, block_size>(dd, s_dd);

    if (tid == 0) {
        gate[t*gate_s1 + r] = rsqrtf(ss.x/n + eps)*dd.x + rsqrtf(ss.y/n + eps)*dd.y;
    }
}

// one warp per (output channel, token): the gain and forget dot products over the rank and the combine
static __global__ void loop_ctrl_up_f32(
        const float * cur, const float * msg, const float * gate, const float * wg, const float * wf, float * dst,
        const int n, const int rank, const int64_t cur_s1, const int64_t msg_s1, const int64_t gate_s1,
        const int64_t wg_s1, const int64_t wf_s1, const int64_t dst_s1) {
    ggml_cuda_pdl_lc();
    const int i    = blockIdx.x*blockDim.y + threadIdx.y;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i >= n) {
        return;
    }

    const float * gt = gate + t*gate_s1;

    float g = 0.0f;
    float f = 0.0f;
    for (int k = lane; k < rank; k += WARP_SIZE) {
        const float x = gt[k];
        g += wg[i*wg_s1 + k]*x;
        f += wf[i*wf_s1 + k]*x;
    }
    g = warp_reduce_sum(g);
    f = warp_reduce_sum(f);

    if (lane == 0) {
        const float c = cur[t*cur_s1 + i];
        const float m = msg[t*msg_s1 + i];
        const float a = __fsub_rn(c, __fmul_rn(tanhf(f), c));
        dst[t*dst_s1 + i] = __fadd_rn(a, __fmul_rn(tanhf(g), m));
    }
}

void ggml_cuda_op_loop_ctrl(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst) {
    const int64_t n    = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = w_down->ne[1];

    GGML_ASSERT(cur->nb[0] == sizeof(float) && msg->nb[0] == sizeof(float) && gate->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(w_down->ne[0] == 2*n && w_gain->ne[0] == rank && w_forget->ne[0] == rank && w_gain->ne[1] == n && w_forget->ne[1] == n);
    GGML_ASSERT(T <= GGML_CUDA_LOOP_CTRL_MAX_TOKENS);

    cudaStream_t stream = ctx.stream();

    {
        const int block_size = 256;
        const ggml_cuda_kernel_launch_params params(dim3(rank, T, 1), dim3(block_size, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_down_f32<block_size>, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, (float *) gate->data, (int) n,
                (int64_t) (cur->nb[1]/sizeof(float)), (int64_t) (msg->nb[1]/sizeof(float)),
                (int64_t) (w_down->nb[1]/sizeof(float)), (int64_t) (gate->nb[1]/sizeof(float)), eps);
    }
    {
        const int rows_per_block = 8;
        const ggml_cuda_kernel_launch_params params(dim3((n + rows_per_block - 1)/rows_per_block, T, 1), dim3(WARP_SIZE, rows_per_block, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_up_f32, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data, (int) n, (int) rank,
                (int64_t) (cur->nb[1]/sizeof(float)), (int64_t) (msg->nb[1]/sizeof(float)), (int64_t) (gate->nb[1]/sizeof(float)),
                (int64_t) (w_gain->nb[1]/sizeof(float)), (int64_t) (w_forget->nb[1]/sizeof(float)), (int64_t) (dst->nb[1]/sizeof(float)));
    }
}
