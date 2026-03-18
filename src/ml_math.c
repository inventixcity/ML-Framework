#include "../include/ml_math.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#define ML_X86_FAMILY 1
#else
#define ML_X86_FAMILY 0
#endif

#if ML_X86_FAMILY && defined(__GNUC__)
#define ML_GNU_X86 1
#else
#define ML_GNU_X86 0
#endif

#if ML_GNU_X86
#include <immintrin.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#define ML_HAS_OPENMP 1
#else
#define ML_HAS_OPENMP 0
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#define ML_ARM_NEON 1
#include <arm_neon.h>
#else
#define ML_ARM_NEON 0
#endif

#if defined(ML_USE_CBLAS)
#include <cblas.h>
#define ML_HAS_CBLAS 1
#else
#define ML_HAS_CBLAS 0
#endif

static MlMatmulBackend g_last_backend = ML_MATMUL_BACKEND_SCALAR;

static MlGemmConfig g_gemm_cfg = {
    96, 64, 64, 4, 8, 96, 1, 0
};
static int g_gemm_cfg_initialized = 0;

static int ml_runtime_has_avx2_fma(void);

static int ml_get_env_int(const char* name, int default_value) {
    const char* v = getenv(name);
    if (!v || !*v) return default_value;
    char* end = NULL;
    long x = strtol(v, &end, 10);
    if (!end || *end != '\0') return default_value;
    if (x > INT_MAX) return INT_MAX;
    if (x < INT_MIN) return INT_MIN;
    return (int)x;
}

static int ml_max_threads_default(void) {
#if ML_HAS_OPENMP
    int n = omp_get_max_threads();
    return (n > 0) ? n : 1;
#else
    return 1;
#endif
}

static void ml_gemm_apply_env_overrides(void) {
    int v = ml_get_env_int("ML_GEMM_BM", g_gemm_cfg.BM);
    if (v >= 16 && v <= 512) g_gemm_cfg.BM = v;
    v = ml_get_env_int("ML_GEMM_BN", g_gemm_cfg.BN);
    if (v >= 16 && v <= 512) g_gemm_cfg.BN = v;
    v = ml_get_env_int("ML_GEMM_BK", g_gemm_cfg.BK);
    if (v >= 16 && v <= 512) g_gemm_cfg.BK = v;
    v = ml_get_env_int("ML_GEMM_APACK_THRESHOLD", g_gemm_cfg.apack_threshold);
    if (v >= 16 && v <= 8192) g_gemm_cfg.apack_threshold = v;
    v = ml_get_env_int("ML_GEMM_NUM_THREADS", g_gemm_cfg.num_threads);
    if (v > 0 && v <= 256) g_gemm_cfg.num_threads = v;
}

static void ml_gemm_init_config_once(void) {
    if (g_gemm_cfg_initialized) return;

    g_gemm_cfg.num_threads = ml_max_threads_default();

#if defined(ML_EMBEDDED_PROFILE)
    g_gemm_cfg.BM = 64;
    g_gemm_cfg.BN = 64;
    g_gemm_cfg.BK = 48;
    g_gemm_cfg.apack_threshold = 64;
#endif

#if ML_GNU_X86
    if (ml_runtime_has_avx2_fma()) {
        g_gemm_cfg.MR = 8;
        g_gemm_cfg.NR = 8;
        g_gemm_cfg.BM = 128;
        g_gemm_cfg.BN = 128;
        g_gemm_cfg.BK = 96;
        g_gemm_cfg.apack_threshold = 96;
    }
#endif

#if ML_ARM_NEON
    g_gemm_cfg.MR = 8;
    g_gemm_cfg.NR = 8;
    if (g_gemm_cfg.BM < 96) g_gemm_cfg.BM = 96;
    if (g_gemm_cfg.BN < 96) g_gemm_cfg.BN = 96;
    if (g_gemm_cfg.BK < 64) g_gemm_cfg.BK = 64;
#endif

    ml_gemm_apply_env_overrides();
    g_gemm_cfg_initialized = 1;
}

MlGemmConfig ml_gemm_get_config(void) {
    ml_gemm_init_config_once();
    return g_gemm_cfg;
}

void ml_gemm_set_num_threads(int num_threads) {
    ml_gemm_init_config_once();
    if (num_threads > 0 && num_threads <= 256) {
        g_gemm_cfg.num_threads = num_threads;
    }
}

static double ml_probe_scalar_4x8(int rounds) {
    float a[4 * 64];
    float b[64 * 8];
    float c[4 * 8];
    for (int i = 0; i < 4 * 64; i++) a[i] = (float)((i % 13) - 6) * 0.1f;
    for (int i = 0; i < 64 * 8; i++) b[i] = (float)((i % 11) - 5) * 0.1f;
    for (int i = 0; i < 4 * 8; i++) c[i] = 0.0f;

    clock_t t0 = clock();
    for (int r = 0; r < rounds; r++) {
        for (int k = 0; k < 64; k++) {
            const float* ap = a + k * 4;
            const float* bp = b + k * 8;
            for (int i = 0; i < 4; i++) {
                float av = ap[i];
                for (int j = 0; j < 8; j++) {
                    c[i * 8 + j] += av * bp[j];
                }
            }
        }
    }
    clock_t t1 = clock();
    volatile float sink = c[0];
    (void)sink;
    return (double)(t1 - t0) / (double)CLOCKS_PER_SEC;
}

void ml_gemm_autotune(void) {
    ml_gemm_init_config_once();

    // Lightweight startup autotune: prefer larger register tile when profitable.
    double t = ml_probe_scalar_4x8(512);
    if (t > 0.0) {
#if ML_GNU_X86
        if (ml_runtime_has_avx2_fma()) {
            g_gemm_cfg.MR = 8;
            g_gemm_cfg.NR = 8;
            g_gemm_cfg.BM = 128;
            g_gemm_cfg.BN = 128;
            g_gemm_cfg.BK = 96;
        }
#elif ML_ARM_NEON
        g_gemm_cfg.MR = 8;
        g_gemm_cfg.NR = 8;
        g_gemm_cfg.BM = 96;
        g_gemm_cfg.BN = 128;
        g_gemm_cfg.BK = 64;
#else
        g_gemm_cfg.MR = 4;
        g_gemm_cfg.NR = 8;
#endif
    }

    ml_gemm_apply_env_overrides();
    g_gemm_cfg.autotuned = 1;
}

MlMatmulBackend ml_matmul_last_backend(void) {
    return g_last_backend;
}

const char* ml_matmul_backend_name(MlMatmulBackend backend) {
    switch (backend) {
        case ML_MATMUL_BACKEND_AVX2_FMA: return "avx2_fma";
        case ML_MATMUL_BACKEND_NEON: return "neon";
        case ML_MATMUL_BACKEND_CBLAS: return "cblas";
        case ML_MATMUL_BACKEND_SCALAR:
        default:
            return "scalar";
    }
}

static int matmul_validate(const Tensor* a, const Tensor* b, int* out_m, int* out_k, int* out_n) {
    if (!a || !b || !a->data || !b->data) return 0;
    if (a->ndim != 2 || b->ndim != 2) return 0;

    int M = a->shape[0];
    int K = a->shape[1];
    int N = b->shape[1];
    if (M <= 0 || K <= 0 || N <= 0) return 0;
    if (K != b->shape[0]) return 0;

    if (out_m) *out_m = M;
    if (out_k) *out_k = K;
    if (out_n) *out_n = N;
    return 1;
}

static int matmul_is_row_major_contiguous(const Tensor* t) {
    if (!t || t->ndim != 2) return 0;
    if (t->shape[0] <= 0 || t->shape[1] <= 0) return 0;
    return (t->strides[1] == 1 && t->strides[0] == t->shape[1]);
}

static Tensor* tensor_matmul_scalar(MemoryArena* arena, const Tensor* a, const Tensor* b) {
    int M = 0, K = 0, N = 0;
    if (!arena || !matmul_validate(a, b, &M, &K, &N)) return NULL;

    int out_shape[2] = {M, N};
    Tensor* out = tensor_create(arena, 2, out_shape);
    if (!out) return NULL;

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += a->data[i * a->strides[0] + k * a->strides[1]] *
                       b->data[k * b->strides[0] + j * b->strides[1]];
            }
            out->data[i * out->strides[0] + j * out->strides[1]] = sum;
        }
    }

    return out;
}

static void gemm_microkernel_4x8(
    int kb,
    const float* a_pack,
    int a_ld,
    const float* b_pack,
    int b_ld,
    float* c,
    int ldc) {
    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f, c04 = 0.0f, c05 = 0.0f, c06 = 0.0f, c07 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f, c14 = 0.0f, c15 = 0.0f, c16 = 0.0f, c17 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f, c24 = 0.0f, c25 = 0.0f, c26 = 0.0f, c27 = 0.0f;
    float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f, c34 = 0.0f, c35 = 0.0f, c36 = 0.0f, c37 = 0.0f;

    for (int k = 0; k < kb; k++) {
        const float* ap = a_pack + (size_t)k * (size_t)a_ld;
        const float* bp = b_pack + (size_t)k * (size_t)b_ld;

        float a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
        float b0 = bp[0], b1 = bp[1], b2 = bp[2], b3 = bp[3], b4 = bp[4], b5 = bp[5], b6 = bp[6], b7 = bp[7];

        c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3;
        c04 += a0 * b4; c05 += a0 * b5; c06 += a0 * b6; c07 += a0 * b7;

        c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3;
        c14 += a1 * b4; c15 += a1 * b5; c16 += a1 * b6; c17 += a1 * b7;

        c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3;
        c24 += a2 * b4; c25 += a2 * b5; c26 += a2 * b6; c27 += a2 * b7;

        c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3;
        c34 += a3 * b4; c35 += a3 * b5; c36 += a3 * b6; c37 += a3 * b7;
    }

    c[0 * ldc + 0] += c00; c[0 * ldc + 1] += c01; c[0 * ldc + 2] += c02; c[0 * ldc + 3] += c03;
    c[0 * ldc + 4] += c04; c[0 * ldc + 5] += c05; c[0 * ldc + 6] += c06; c[0 * ldc + 7] += c07;

    c[1 * ldc + 0] += c10; c[1 * ldc + 1] += c11; c[1 * ldc + 2] += c12; c[1 * ldc + 3] += c13;
    c[1 * ldc + 4] += c14; c[1 * ldc + 5] += c15; c[1 * ldc + 6] += c16; c[1 * ldc + 7] += c17;

    c[2 * ldc + 0] += c20; c[2 * ldc + 1] += c21; c[2 * ldc + 2] += c22; c[2 * ldc + 3] += c23;
    c[2 * ldc + 4] += c24; c[2 * ldc + 5] += c25; c[2 * ldc + 6] += c26; c[2 * ldc + 7] += c27;

    c[3 * ldc + 0] += c30; c[3 * ldc + 1] += c31; c[3 * ldc + 2] += c32; c[3 * ldc + 3] += c33;
    c[3 * ldc + 4] += c34; c[3 * ldc + 5] += c35; c[3 * ldc + 6] += c36; c[3 * ldc + 7] += c37;
}

static void gemm_microkernel_8x8_scalar(
    int kb,
    const float* a_pack,
    int a_ld,
    const float* b_pack,
    int b_ld,
    float* c,
    int ldc) {
    float acc[8][8] = {{0.0f}};
    for (int k = 0; k < kb; k++) {
        const float* ap = a_pack + (size_t)k * (size_t)a_ld;
        const float* bp = b_pack + (size_t)k * (size_t)b_ld;
        for (int i = 0; i < 8; i++) {
            float av = ap[i];
            for (int j = 0; j < 8; j++) {
                acc[i][j] += av * bp[j];
            }
        }
    }
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            c[i * ldc + j] += acc[i][j];
        }
    }
}

#if ML_GNU_X86
__attribute__((target("avx2,fma")))
static void gemm_microkernel_8x8_avx2(
    int kb,
    const float* a_pack,
    int a_ld,
    const float* b_pack,
    int b_ld,
    float* c,
    int ldc) {
    __m256 c0 = _mm256_loadu_ps(c + 0 * ldc);
    __m256 c1 = _mm256_loadu_ps(c + 1 * ldc);
    __m256 c2 = _mm256_loadu_ps(c + 2 * ldc);
    __m256 c3 = _mm256_loadu_ps(c + 3 * ldc);
    __m256 c4 = _mm256_loadu_ps(c + 4 * ldc);
    __m256 c5 = _mm256_loadu_ps(c + 5 * ldc);
    __m256 c6 = _mm256_loadu_ps(c + 6 * ldc);
    __m256 c7 = _mm256_loadu_ps(c + 7 * ldc);

    for (int k = 0; k < kb; k++) {
        const float* ap = a_pack + (size_t)k * (size_t)a_ld;
        const float* bp = b_pack + (size_t)k * (size_t)b_ld;
        __m256 b = _mm256_loadu_ps(bp);

        c0 = _mm256_fmadd_ps(_mm256_set1_ps(ap[0]), b, c0);
        c1 = _mm256_fmadd_ps(_mm256_set1_ps(ap[1]), b, c1);
        c2 = _mm256_fmadd_ps(_mm256_set1_ps(ap[2]), b, c2);
        c3 = _mm256_fmadd_ps(_mm256_set1_ps(ap[3]), b, c3);
        c4 = _mm256_fmadd_ps(_mm256_set1_ps(ap[4]), b, c4);
        c5 = _mm256_fmadd_ps(_mm256_set1_ps(ap[5]), b, c5);
        c6 = _mm256_fmadd_ps(_mm256_set1_ps(ap[6]), b, c6);
        c7 = _mm256_fmadd_ps(_mm256_set1_ps(ap[7]), b, c7);
    }

    _mm256_storeu_ps(c + 0 * ldc, c0);
    _mm256_storeu_ps(c + 1 * ldc, c1);
    _mm256_storeu_ps(c + 2 * ldc, c2);
    _mm256_storeu_ps(c + 3 * ldc, c3);
    _mm256_storeu_ps(c + 4 * ldc, c4);
    _mm256_storeu_ps(c + 5 * ldc, c5);
    _mm256_storeu_ps(c + 6 * ldc, c6);
    _mm256_storeu_ps(c + 7 * ldc, c7);
}
#endif

#if ML_ARM_NEON
static void gemm_microkernel_8x8_neon(
    int kb,
    const float* a_pack,
    int a_ld,
    const float* b_pack,
    int b_ld,
    float* c,
    int ldc) {
    float32x4_t c_lo[8];
    float32x4_t c_hi[8];
    for (int i = 0; i < 8; i++) {
        c_lo[i] = vld1q_f32(c + i * ldc + 0);
        c_hi[i] = vld1q_f32(c + i * ldc + 4);
    }

    for (int k = 0; k < kb; k++) {
        const float* ap = a_pack + (size_t)k * (size_t)a_ld;
        const float* bp = b_pack + (size_t)k * (size_t)b_ld;
        float32x4_t b0 = vld1q_f32(bp + 0);
        float32x4_t b1 = vld1q_f32(bp + 4);
        for (int i = 0; i < 8; i++) {
            float32x4_t av = vdupq_n_f32(ap[i]);
            c_lo[i] = vmlaq_f32(c_lo[i], av, b0);
            c_hi[i] = vmlaq_f32(c_hi[i], av, b1);
        }
    }

    for (int i = 0; i < 8; i++) {
        vst1q_f32(c + i * ldc + 0, c_lo[i]);
        vst1q_f32(c + i * ldc + 4, c_hi[i]);
    }
}
#endif

static void gemm_microkernel_8x8_dispatch(
    int kb,
    const float* a_pack,
    int a_ld,
    const float* b_pack,
    int b_ld,
    float* c,
    int ldc) {
#if ML_GNU_X86
    if (ml_runtime_has_avx2_fma()) {
        gemm_microkernel_8x8_avx2(kb, a_pack, a_ld, b_pack, b_ld, c, ldc);
        return;
    }
#endif
#if ML_ARM_NEON
    gemm_microkernel_8x8_neon(kb, a_pack, a_ld, b_pack, b_ld, c, ldc);
    return;
#endif
    gemm_microkernel_8x8_scalar(kb, a_pack, a_ld, b_pack, b_ld, c, ldc);
}

Tensor* tensor_matmul_blocked(MemoryArena* arena, const Tensor* a, const Tensor* b) {
    ml_gemm_init_config_once();
    if (ml_get_env_int("ML_GEMM_AUTOTUNE", 0) == 1 && !g_gemm_cfg.autotuned) {
        ml_gemm_autotune();
    }

    int M = 0, K = 0, N = 0;
    if (!arena || !matmul_validate(a, b, &M, &K, &N)) return NULL;

    if (!matmul_is_row_major_contiguous(a) || !matmul_is_row_major_contiguous(b)) {
        return tensor_matmul_scalar(arena, a, b);
    }

    int out_shape[2] = {M, N};
    Tensor* out = tensor_create(arena, 2, out_shape);
    if (!out) return NULL;

    for (int i = 0; i < out->size; i++) {
        out->data[i] = 0.0f;
    }

    int BM = g_gemm_cfg.BM;
    int BK = g_gemm_cfg.BK;
    int BN = g_gemm_cfg.BN;
    int MR = g_gemm_cfg.MR;
    int NR = g_gemm_cfg.NR;

    if (BM < 16) BM = 16;
    if (BN < 16) BN = 16;
    if (BK < 16) BK = 16;
    if (MR != 4 && MR != 8) MR = 4;
    if (NR != 8) NR = 8;

    size_t bpack_cap = (size_t)BK * (size_t)BN;
    if (bpack_cap > SIZE_MAX / sizeof(float)) return NULL;
    float* bpack = (float*)arena_alloc(arena, bpack_cap * sizeof(float));
    if (!bpack) {
        return tensor_matmul_scalar(arena, a, b);
    }

    size_t apack_cap = (size_t)BK * (size_t)BM;
    if (apack_cap > SIZE_MAX / sizeof(float)) return NULL;
    float* apack = (float*)arena_alloc(arena, apack_cap * sizeof(float));
    if (!apack) {
        return tensor_matmul_scalar(arena, a, b);
    }

    // Packed-A path is most beneficial for larger batch dimensions.
    int use_apack = (M >= g_gemm_cfg.apack_threshold) ? 1 : 0;
    int thread_count = g_gemm_cfg.num_threads;
#if !ML_HAS_OPENMP
    thread_count = 1;
#endif
    if (thread_count < 1) thread_count = 1;

    for (int kk = 0; kk < K; kk += BK) {
        int kend = (kk + BK < K) ? (kk + BK) : K;
        int kb = kend - kk;

        for (int jj = 0; jj < N; jj += BN) {
            int jend = (jj + BN < N) ? (jj + BN) : N;
            int nb = jend - jj;

            for (int k = 0; k < kb; k++) {
                const float* src = b->data + (size_t)(kk + k) * (size_t)b->strides[0] + (size_t)jj * (size_t)b->strides[1];
                float* dst = bpack + (size_t)k * (size_t)nb;
                memcpy(dst, src, (size_t)nb * sizeof(float));
            }

#if ML_HAS_OPENMP
#pragma omp parallel num_threads(thread_count) if (thread_count > 1)
#endif
            {
                float* apack_local = NULL;
                if (use_apack) {
                    size_t cap = (size_t)BK * (size_t)BM;
                    apack_local = (float*)malloc(cap * sizeof(float));
                }

#if ML_HAS_OPENMP
#pragma omp for schedule(static)
#endif
                for (int ii = 0; ii < M; ii += BM) {
                    int iend = (ii + BM < M) ? (ii + BM) : M;
                    int mb = iend - ii;

                    if (use_apack && apack_local) {
                        for (int k = 0; k < kb; k++) {
                            const float* asrc = a->data + (size_t)ii * (size_t)a->strides[0] + (size_t)(kk + k) * (size_t)a->strides[1];
                            float* adst = apack_local + (size_t)k * (size_t)mb;
                            for (int i = 0; i < mb; i++) {
                                adst[i] = asrc[(size_t)i * (size_t)a->strides[0]];
                            }
                        }
                    }

                    int i = 0;
                    for (; i + MR <= mb; i += MR) {
                        int j = 0;
                        for (; j + NR <= nb; j += NR) {
                            float* cptr = out->data + (size_t)(ii + i) * (size_t)out->strides[0] + (size_t)(jj + j);

                            if (MR == 8 && NR == 8) {
                                if (use_apack && apack_local) {
                                    gemm_microkernel_8x8_dispatch(kb, apack_local + i, mb, bpack + j, nb, cptr, out->strides[0]);
                                } else {
                                    float atmp[(size_t)kb * (size_t)8];
                                    for (int k = 0; k < kb; k++) {
                                        for (int ir = 0; ir < 8; ir++) {
                                            atmp[(size_t)k * 8 + ir] = a->data[(size_t)(ii + i + ir) * (size_t)a->strides[0] + (size_t)(kk + k) * (size_t)a->strides[1]];
                                        }
                                    }
                                    gemm_microkernel_8x8_dispatch(kb, atmp, 8, bpack + j, nb, cptr, out->strides[0]);
                                }
                            } else {
                                if (use_apack && apack_local) {
                                    gemm_microkernel_4x8(kb, apack_local + i, mb, bpack + j, nb, cptr, out->strides[0]);
                                } else {
                                    float atmp[(size_t)kb * (size_t)4];
                                    for (int k = 0; k < kb; k++) {
                                        for (int ir = 0; ir < 4; ir++) {
                                            atmp[(size_t)k * 4 + ir] = a->data[(size_t)(ii + i + ir) * (size_t)a->strides[0] + (size_t)(kk + k) * (size_t)a->strides[1]];
                                        }
                                    }
                                    gemm_microkernel_4x8(kb, atmp, 4, bpack + j, nb, cptr, out->strides[0]);
                                }
                            }
                        }

                        for (; j < nb; j++) {
                            for (int ir = 0; ir < MR; ir++) {
                                float sum = 0.0f;
                                for (int k = 0; k < kb; k++) {
                                    float av;
                                    if (use_apack && apack_local) {
                                        av = apack_local[(size_t)k * (size_t)mb + (size_t)(i + ir)];
                                    } else {
                                        av = a->data[(size_t)(ii + i + ir) * (size_t)a->strides[0] + (size_t)(kk + k) * (size_t)a->strides[1]];
                                    }
                                    sum += av * bpack[(size_t)k * (size_t)nb + (size_t)j];
                                }
                                out->data[(size_t)(ii + i + ir) * (size_t)out->strides[0] + (size_t)(jj + j)] += sum;
                            }
                        }
                    }

                    for (; i < mb; i++) {
                        float* out_row = out->data + (size_t)(ii + i) * (size_t)out->strides[0] + (size_t)jj;
                        for (int k = 0; k < kb; k++) {
                            float av;
                            if (use_apack && apack_local) {
                                av = apack_local[(size_t)k * (size_t)mb + (size_t)i];
                            } else {
                                av = a->data[(size_t)(ii + i) * (size_t)a->strides[0] + (size_t)(kk + k) * (size_t)a->strides[1]];
                            }
                            const float* bp = bpack + (size_t)k * (size_t)nb;
                            for (int j = 0; j < nb; j++) {
                                out_row[j] += av * bp[j];
                            }
                        }
                    }
                }

                if (apack_local) {
                    free(apack_local);
                }
            }
        }
    }

    return out;
}

static int ml_force_scalar_backend(void) {
    const char* v = getenv("ML_MATMUL_BACKEND");
    if (!v) return 0;
    return (strcmp(v, "scalar") == 0);
}

static int ml_force_backend(const char* name) {
    const char* v = getenv("ML_MATMUL_BACKEND");
    if (!v || !name) return 0;
    return strcmp(v, name) == 0;
}

Tensor* tensor_add(MemoryArena* arena, const Tensor* a, const Tensor* b) {
    if (!arena || !a || !b || !a->data || !b->data) return NULL;
    if (a->ndim <= 0 || a->ndim > MAX_DIMS || b->ndim <= 0 || b->ndim > MAX_DIMS) return NULL;

    // Determine output shape based on standard broadcasting rules
    int out_shape[MAX_DIMS];
    int max_ndim = a->ndim > b->ndim ? a->ndim : b->ndim;
    
    for (int i = 0; i < max_ndim; i++) {
        // Calculate indices backwards (right-to-left alignment)
        int dim_a = (a->ndim - 1 - i >= 0) ? a->shape[a->ndim - 1 - i] : 1;
        int dim_b = (b->ndim - 1 - i >= 0) ? b->shape[b->ndim - 1 - i] : 1;
        
        if (dim_a != dim_b && dim_a != 1 && dim_b != 1) {
            // Unbroadcastable shapes
            return NULL;
        }
        
        out_shape[max_ndim - 1 - i] = (dim_a > dim_b) ? dim_a : dim_b;
    }
    
    Tensor* out = tensor_create(arena, max_ndim, out_shape);
    if (!out) return NULL;

    // Naive continuous loop mapping output indices mapped back to inputs
    for (int i = 0; i < out->size; i++) {
        // Decompose linear output index `i` into multidimensional indices
        int idx[MAX_DIMS] = {0};
        int temp = i;
        for (int d = max_ndim - 1; d >= 0; d--) {
            idx[d] = temp % out_shape[d];
            temp /= out_shape[d];
        }
        
        // Map output ND index to flat indices in A and B
        int a_idx = 0;
        int b_idx = 0;
        for (int d = 0; d < max_ndim; d++) {
             // Offset for A
             int d_a = a->ndim - max_ndim + d;
             if (d_a >= 0) {
                 int val = (a->shape[d_a] == 1) ? 0 : idx[d];
                 a_idx += val * a->strides[d_a];
             }
             // Offset for B
             int d_b = b->ndim - max_ndim + d;
             if (d_b >= 0) {
                 int val = (b->shape[d_b] == 1) ? 0 : idx[d];
                 b_idx += val * b->strides[d_b];
             }
        }
        
        out->data[i] = a->data[a_idx] + b->data[b_idx];
    }
    
    return out;
}

Tensor* tensor_matmul(MemoryArena* arena, const Tensor* a, const Tensor* b) {
    g_last_backend = ML_MATMUL_BACKEND_SCALAR;
    int M = 0, K = 0, N = 0;
    if (!matmul_validate(a, b, &M, &K, &N)) return NULL;

    // Use cache-tiled scalar GEMM for medium and large matrix sizes.
    if ((M >= 32 && N >= 32 && K >= 32) && !ml_force_scalar_backend()) {
        Tensor* out = tensor_matmul_blocked(arena, a, b);
        if (out) return out;
    }
    return tensor_matmul_scalar(arena, a, b);
}

static int ml_runtime_has_avx2_fma(void) {
#if ML_GNU_X86
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return 0;
#endif
}

#if ML_GNU_X86
__attribute__((target("avx2,fma")))
static Tensor* tensor_matmul_avx2_fma(MemoryArena* arena, const Tensor* a, const Tensor* b) {
    int M = 0, K = 0, N = 0;
    if (!arena || !matmul_validate(a, b, &M, &K, &N)) return NULL;
    
    int out_shape[2] = {M, N};
    Tensor* out = tensor_create(arena, 2, out_shape);
    if (!out) return NULL;
    
    // Initialize out to 0.0f
    for (int i = 0; i < out->size; i++) {
        out->data[i] = 0.0f;
    }

    // Assuming contiguous memory layout based on strides to maximize SIMD performance
    int lda = a->strides[0]; // K
    int ldb = b->strides[0]; // N
    int ldc = out->strides[0]; // N

    // Loop iteration re-ordering: I -> K -> J (cache-friendly to B)
    for (int i = 0; i < M; i++) {
        float* out_row = out->data + i * ldc;
        
        for (int k = 0; k < K; k++) {
            // Because I, K are fixed in the inner loop, A[i, k] is a scalar constant!
            float a_val = a->data[i * lda + k];
            __m256 a_vec = _mm256_set1_ps(a_val); // Broadcast scalar to 8 packed floats
            
            float* b_row = b->data + k * ldb;
            
            int j = 0;
            // Process chunks of 8 floats using AVX FMA 
            for (; j <= N - 8; j += 8) {
                // We use _mm256_loadu_ps to safely load if N is not perfectly padded to 32 bytes
                __m256 b_vec = _mm256_loadu_ps(b_row + j);
                __m256 out_vec = _mm256_loadu_ps(out_row + j);
                
                // Fused Multiply-Add: out_vec = a_vec * b_vec + out_vec
                out_vec = _mm256_fmadd_ps(a_vec, b_vec, out_vec);
                
                _mm256_storeu_ps(out_row + j, out_vec);
            }
            
            // Handle remainder dynamically
            for (; j < N; j++) {
                out_row[j] += a_val * b_row[j];
            }
        }
    }
    
    return out;
}
#endif

#if ML_ARM_NEON
static Tensor* tensor_matmul_neon(MemoryArena* arena, const Tensor* a, const Tensor* b) {
    int M = 0, K = 0, N = 0;
    if (!arena || !matmul_validate(a, b, &M, &K, &N)) return NULL;

    int out_shape[2] = {M, N};
    Tensor* out = tensor_create(arena, 2, out_shape);
    if (!out) return NULL;

    for (int i = 0; i < out->size; i++) {
        out->data[i] = 0.0f;
    }

    int lda = a->strides[0];
    int ldb = b->strides[0];
    int ldc = out->strides[0];

    for (int i = 0; i < M; i++) {
        float* out_row = out->data + i * ldc;
        for (int k = 0; k < K; k++) {
            const float32x4_t a_vec = vdupq_n_f32(a->data[i * lda + k]);
            const float* b_row = b->data + k * ldb;

            int j = 0;
            for (; j <= N - 4; j += 4) {
                float32x4_t out_vec = vld1q_f32(out_row + j);
                const float32x4_t b_vec = vld1q_f32(b_row + j);
                out_vec = vmlaq_f32(out_vec, a_vec, b_vec);
                vst1q_f32(out_row + j, out_vec);
            }
            for (; j < N; j++) {
                out_row[j] += a->data[i * lda + k] * b_row[j];
            }
        }
    }

    return out;
}
#endif

#if ML_HAS_CBLAS
static Tensor* tensor_matmul_cblas(MemoryArena* arena, const Tensor* a, const Tensor* b) {
    int M = 0, K = 0, N = 0;
    if (!arena || !matmul_validate(a, b, &M, &K, &N)) return NULL;

    int out_shape[2] = {M, N};
    Tensor* out = tensor_create(arena, 2, out_shape);
    if (!out) return NULL;

    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        M,
        N,
        K,
        1.0f,
        a->data,
        a->strides[0],
        b->data,
        b->strides[0],
        0.0f,
        out->data,
        out->strides[0]);

    return out;
}
#endif

Tensor* tensor_matmul_simd(MemoryArena* arena, const Tensor* a, const Tensor* b) {
    if (ml_force_scalar_backend()) {
        g_last_backend = ML_MATMUL_BACKEND_SCALAR;
        return tensor_matmul_scalar(arena, a, b);
    }

#if ML_HAS_CBLAS
    if (ml_force_backend("cblas") || !getenv("ML_MATMUL_BACKEND")) {
        Tensor* out = tensor_matmul_cblas(arena, a, b);
        if (out) {
            g_last_backend = ML_MATMUL_BACKEND_CBLAS;
            return out;
        }
    }
#endif

#if ML_GNU_X86
    if (ml_force_backend("avx2") || ml_force_backend("avx2_fma") || !getenv("ML_MATMUL_BACKEND")) {
        if (ml_runtime_has_avx2_fma()) {
            Tensor* out = tensor_matmul_avx2_fma(arena, a, b);
            if (out) {
                g_last_backend = ML_MATMUL_BACKEND_AVX2_FMA;
                return out;
            }
        }
    }
#endif

#if ML_ARM_NEON
    if (ml_force_backend("neon") || !getenv("ML_MATMUL_BACKEND")) {
        Tensor* out = tensor_matmul_neon(arena, a, b);
        if (out) {
            g_last_backend = ML_MATMUL_BACKEND_NEON;
            return out;
        }
    }
#endif

    g_last_backend = ML_MATMUL_BACKEND_SCALAR;
    return tensor_matmul_scalar(arena, a, b);
}

static int clamp_i32(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

int tensor_calc_qparams_i8(const Tensor* t, QuantParamsI8* qparams, int symmetric) {
    if (!t || !qparams || !t->data || t->size <= 0) return 0;

    float min_v = FLT_MAX;
    float max_v = -FLT_MAX;
    for (int i = 0; i < t->size; i++) {
        float v = t->data[i];
        if (!isfinite(v)) return 0;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }

    if (symmetric) {
        float absmax = fmaxf(fabsf(min_v), fabsf(max_v));
        qparams->scale = (absmax > 0.0f) ? (absmax / 127.0f) : 1.0f;
        qparams->zero_point = 0;
        return 1;
    }

    float range = max_v - min_v;
    qparams->scale = (range > 0.0f) ? (range / 255.0f) : 1.0f;
    int zp = (int)lrintf(-min_v / qparams->scale) - 128;
    qparams->zero_point = (int8_t)clamp_i32(zp, -128, 127);
    return 1;
}

int tensor_quantize_i8(const Tensor* src, int8_t* dst, int dst_len, QuantParamsI8 qparams) {
    if (!src || !dst || !src->data || src->size <= 0 || dst_len < src->size) return 0;
    if (!(qparams.scale > 0.0f) || !isfinite(qparams.scale)) return 0;

    const float inv = 1.0f / qparams.scale;
    for (int i = 0; i < src->size; i++) {
        float v = src->data[i];
        if (!isfinite(v)) return 0;
        int q = (int)lrintf(v * inv) + (int)qparams.zero_point;
        dst[i] = (int8_t)clamp_i32(q, -128, 127);
    }
    return 1;
}

Tensor* tensor_dequantize_i8(MemoryArena* arena, int ndim, const int* shape, const int8_t* src, int src_len, QuantParamsI8 qparams) {
    if (!arena || !shape || !src || ndim <= 0 || ndim > MAX_DIMS) return NULL;
    if (!(qparams.scale > 0.0f) || !isfinite(qparams.scale)) return NULL;

    Tensor* out = tensor_create(arena, ndim, shape);
    if (!out || !out->data || out->size <= 0) return NULL;
    if (src_len < out->size) return NULL;

    for (int i = 0; i < out->size; i++) {
        out->data[i] = qparams.scale * ((float)src[i] - (float)qparams.zero_point);
    }
    return out;
}

Tensor* tensor_matmul_int8(MemoryArena* arena, const Tensor* a, const Tensor* b, int symmetric_weights) {
    int M = 0, K = 0, N = 0;
    if (!arena || !matmul_validate(a, b, &M, &K, &N)) return NULL;

    QuantParamsI8 qa;
    QuantParamsI8 qb;
    if (!tensor_calc_qparams_i8(a, &qa, 0)) return NULL;
    if (!tensor_calc_qparams_i8(b, &qb, symmetric_weights ? 1 : 0)) return NULL;

    size_t a_elems = (size_t)a->size;
    size_t b_elems = (size_t)b->size;
    if (a_elems > (size_t)INT_MAX || b_elems > (size_t)INT_MAX) return NULL;

    int8_t* aq = (int8_t*)arena_alloc(arena, a_elems * sizeof(int8_t));
    int8_t* bq = (int8_t*)arena_alloc(arena, b_elems * sizeof(int8_t));
    if (!aq || !bq) return NULL;

    if (!tensor_quantize_i8(a, aq, (int)a_elems, qa)) return NULL;
    if (!tensor_quantize_i8(b, bq, (int)b_elems, qb)) return NULL;

    int out_shape[2] = {M, N};
    Tensor* out = tensor_create(arena, 2, out_shape);
    if (!out) return NULL;

    const float scale = qa.scale * qb.scale;
    const int zpa = (int)qa.zero_point;
    const int zpb = (int)qb.zero_point;

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int32_t acc = 0;
            for (int k = 0; k < K; k++) {
                int aidx = i * a->strides[0] + k * a->strides[1];
                int bidx = k * b->strides[0] + j * b->strides[1];
                int va = (int)aq[aidx] - zpa;
                int vb = (int)bq[bidx] - zpb;
                acc += (int32_t)(va * vb);
            }
            out->data[i * out->strides[0] + j * out->strides[1]] = (float)acc * scale;
        }
    }

    return out;
}

int tensor_calc_qparams_i8_per_channel(const Tensor* t, int axis, QuantParamsI8PerChannel* qparams, int qparams_len, int symmetric) {
    if (!t || !qparams || !t->data || t->ndim != 2 || t->size <= 0) return 0;
    if (axis < 0 || axis > 1) return 0;

    int channels = t->shape[axis];
    if (channels <= 0 || qparams_len < channels) return 0;

    if (axis == 1) {
        int K = t->shape[0];
        int N = t->shape[1];
        for (int c = 0; c < N; c++) {
            float min_v = FLT_MAX;
            float max_v = -FLT_MAX;
            for (int k = 0; k < K; k++) {
                float v = t->data[k * t->strides[0] + c * t->strides[1]];
                if (!isfinite(v)) return 0;
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
            }
            if (symmetric) {
                float absmax = fmaxf(fabsf(min_v), fabsf(max_v));
                qparams[c].scale = (absmax > 0.0f) ? (absmax / 127.0f) : 1.0f;
                qparams[c].zero_point = 0;
            } else {
                float range = max_v - min_v;
                qparams[c].scale = (range > 0.0f) ? (range / 255.0f) : 1.0f;
                int zp = (int)lrintf(-min_v / qparams[c].scale) - 128;
                qparams[c].zero_point = (int8_t)clamp_i32(zp, -128, 127);
            }
        }
        return 1;
    }

    int M = t->shape[0];
    int C = t->shape[1];
    for (int r = 0; r < M; r++) {
        float min_v = FLT_MAX;
        float max_v = -FLT_MAX;
        for (int c = 0; c < C; c++) {
            float v = t->data[r * t->strides[0] + c * t->strides[1]];
            if (!isfinite(v)) return 0;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        if (symmetric) {
            float absmax = fmaxf(fabsf(min_v), fabsf(max_v));
            qparams[r].scale = (absmax > 0.0f) ? (absmax / 127.0f) : 1.0f;
            qparams[r].zero_point = 0;
        } else {
            float range = max_v - min_v;
            qparams[r].scale = (range > 0.0f) ? (range / 255.0f) : 1.0f;
            int zp = (int)lrintf(-min_v / qparams[r].scale) - 128;
            qparams[r].zero_point = (int8_t)clamp_i32(zp, -128, 127);
        }
    }
    return 1;
}

int tensor_quantize_i8_per_channel(const Tensor* src, int axis, const QuantParamsI8PerChannel* qparams, int qparams_len, int8_t* dst, int dst_len) {
    if (!src || !qparams || !dst || !src->data || src->ndim != 2 || src->size <= 0) return 0;
    if (axis < 0 || axis > 1) return 0;
    if (dst_len < src->size) return 0;

    int channels = src->shape[axis];
    if (channels <= 0 || qparams_len < channels) return 0;

    for (int i = 0; i < channels; i++) {
        if (!(qparams[i].scale > 0.0f) || !isfinite(qparams[i].scale)) return 0;
    }

    int rows = src->shape[0];
    int cols = src->shape[1];
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            int ch = (axis == 1) ? c : r;
            float v = src->data[r * src->strides[0] + c * src->strides[1]];
            if (!isfinite(v)) return 0;

            float inv = 1.0f / qparams[ch].scale;
            int q = (int)lrintf(v * inv) + (int)qparams[ch].zero_point;
            dst[r * cols + c] = (int8_t)clamp_i32(q, -128, 127);
        }
    }

    return 1;
}

static int cmp_float_asc(const void* a, const void* b) {
    float fa = *(const float*)a;
    float fb = *(const float*)b;
    return (fa > fb) - (fa < fb);
}

int tensor_calibrate_activation_qparams_i8(
    const Tensor* const* samples,
    int num_samples,
    QuantParamsI8* out_qparams,
    int symmetric,
    float percentile) {
    if (!samples || !out_qparams || num_samples <= 0) return 0;
    if (!(percentile > 0.0f) || percentile > 1.0f) return 0;

    size_t total_vals = 0;
    for (int s = 0; s < num_samples; s++) {
        const Tensor* t = samples[s];
        if (!t || !t->data || t->size <= 0) return 0;
        total_vals += (size_t)t->size;
    }
    if (total_vals == 0 || total_vals > (size_t)8 * 1024 * 1024) return 0;

    float* vals = (float*)malloc(total_vals * sizeof(float));
    if (!vals) return 0;

    size_t idx = 0;
    for (int s = 0; s < num_samples; s++) {
        const Tensor* t = samples[s];
        for (int i = 0; i < t->size; i++) {
            float v = t->data[i];
            if (!isfinite(v)) {
                free(vals);
                return 0;
            }
            vals[idx++] = symmetric ? fabsf(v) : v;
        }
    }

    qsort(vals, total_vals, sizeof(float), cmp_float_asc);
    size_t pidx = (size_t)floor((double)(total_vals - 1) * (double)percentile);
    if (pidx >= total_vals) pidx = total_vals - 1;

    if (symmetric) {
        float absmax = vals[pidx];
        out_qparams->scale = (absmax > 0.0f) ? (absmax / 127.0f) : 1.0f;
        out_qparams->zero_point = 0;
    } else {
        float min_v = vals[0];
        float max_v = vals[pidx];
        float range = max_v - min_v;
        out_qparams->scale = (range > 0.0f) ? (range / 255.0f) : 1.0f;
        int zp = (int)lrintf(-min_v / out_qparams->scale) - 128;
        out_qparams->zero_point = (int8_t)clamp_i32(zp, -128, 127);
    }

    free(vals);
    return 1;
}

int tensor_calibrate_activation_qparams_i8_grouped(
    const Tensor* const* samples,
    int num_samples,
    int groups,
    QuantParamsI8PerChannel* out_qparams,
    int out_len,
    int symmetric,
    float percentile) {
    if (!samples || !out_qparams || num_samples <= 0 || groups <= 0) return 0;
    if (!(percentile > 0.0f) || percentile > 1.0f) return 0;

    const Tensor* t0 = samples[0];
    if (!t0 || !t0->data || t0->ndim != 2 || t0->shape[1] <= 0) return 0;
    int channels = t0->shape[1];
    if (channels % groups != 0) return 0;
    if (out_len < groups) return 0;

    int group_size = channels / groups;

    for (int g = 0; g < groups; g++) {
        float min_v = FLT_MAX;
        float max_v = -FLT_MAX;
        for (int s = 0; s < num_samples; s++) {
            const Tensor* t = samples[s];
            if (!t || !t->data || t->ndim != 2 || t->shape[1] != channels) return 0;
            int rows = t->shape[0];
            int c0 = g * group_size;
            int c1 = c0 + group_size;
            for (int r = 0; r < rows; r++) {
                for (int c = c0; c < c1; c++) {
                    float v = t->data[r * t->strides[0] + c * t->strides[1]];
                    if (!isfinite(v)) return 0;
                    if (v < min_v) min_v = v;
                    if (v > max_v) max_v = v;
                }
            }
        }

        if (symmetric) {
            float absmax = fmaxf(fabsf(min_v), fabsf(max_v));
            float clipped = absmax * percentile;
            out_qparams[g].scale = (clipped > 0.0f) ? (clipped / 127.0f) : 1.0f;
            out_qparams[g].zero_point = 0;
        } else {
            float clipped_max = max_v * percentile;
            float range = clipped_max - min_v;
            out_qparams[g].scale = (range > 0.0f) ? (range / 255.0f) : 1.0f;
            int zp = (int)lrintf(-min_v / out_qparams[g].scale) - 128;
            out_qparams[g].zero_point = (int8_t)clamp_i32(zp, -128, 127);
        }
    }

    return 1;
}

Tensor* tensor_matmul_int8_per_channel(MemoryArena* arena, const Tensor* a, const Tensor* b, int weight_axis, int symmetric_weights) {
    int M = 0, K = 0, N = 0;
    if (!arena || !matmul_validate(a, b, &M, &K, &N)) return NULL;
    if (weight_axis != 1) return NULL;

    QuantParamsI8 qa;
    if (!tensor_calc_qparams_i8(a, &qa, 0)) return NULL;

    QuantParamsI8PerChannel* qb = (QuantParamsI8PerChannel*)arena_alloc(arena, (size_t)N * sizeof(QuantParamsI8PerChannel));
    if (!qb) return NULL;
    if (!tensor_calc_qparams_i8_per_channel(b, weight_axis, qb, N, symmetric_weights ? 1 : 0)) return NULL;

    int8_t* aq = (int8_t*)arena_alloc(arena, (size_t)a->size);
    int8_t* bq = (int8_t*)arena_alloc(arena, (size_t)b->size);
    if (!aq || !bq) return NULL;

    if (!tensor_quantize_i8(a, aq, a->size, qa)) return NULL;
    if (!tensor_quantize_i8_per_channel(b, weight_axis, qb, N, bq, b->size)) return NULL;

    int out_shape[2] = {M, N};
    Tensor* out = tensor_create(arena, 2, out_shape);
    if (!out) return NULL;

    int zpa = (int)qa.zero_point;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int32_t acc = 0;
            int zpb = (int)qb[j].zero_point;
            for (int k = 0; k < K; k++) {
                int aidx = i * a->strides[0] + k * a->strides[1];
                int bidx = k * b->strides[0] + j * b->strides[1];
                int va = (int)aq[aidx] - zpa;
                int vb = (int)bq[bidx] - zpb;
                acc += (int32_t)(va * vb);
            }
            out->data[i * out->strides[0] + j * out->strides[1]] = (float)acc * qa.scale * qb[j].scale;
        }
    }

    return out;
}

int tensor_matmul_i8i8_i8pc(
    const int8_t* a_q,
    int M,
    int K,
    int lda,
    int8_t a_zero_point,
    const int8_t* b_q,
    int N,
    int ldb,
    const int8_t* b_zero_points,
    const int32_t* bias,
    float a_scale,
    const float* b_scales,
    float out_scale,
    int8_t out_zero_point,
    int8_t* out_q,
    int out_len) {
    if (!a_q || !b_q || !b_zero_points || !b_scales || !out_q) return 0;
    if (M <= 0 || K <= 0 || N <= 0 || lda <= 0 || ldb <= 0) return 0;
    if (out_len < M * N) return 0;
    if (!(a_scale > 0.0f) || !(out_scale > 0.0f) || !isfinite(a_scale) || !isfinite(out_scale)) return 0;

    for (int j = 0; j < N; j++) {
        if (!(b_scales[j] > 0.0f) || !isfinite(b_scales[j])) return 0;
    }

    int azp = (int)a_zero_point;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int32_t acc = bias ? bias[j] : 0;
            int bzp = (int)b_zero_points[j];

            for (int k = 0; k < K; k++) {
                int va = (int)a_q[i * lda + k] - azp;
                int vb = (int)b_q[k * ldb + j] - bzp;
                acc += (int32_t)(va * vb);
            }

            float real = (float)acc * a_scale * b_scales[j];
            int rq = (int)lrintf(real / out_scale) + (int)out_zero_point;
            out_q[i * N + j] = (int8_t)clamp_i32(rq, -128, 127);
        }
    }

    return 1;
}

uint16_t ml_float_to_fp16(float x) {
    union {
        float f;
        uint32_t u;
    } v;
    v.f = x;

    uint32_t sign = (v.u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((v.u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = v.u & 0x7FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }

    if (exp >= 31) {
        if (mant == 0) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7C00u | ((mant >> 13) ? (mant >> 13) : 1u));
    }

    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

float ml_fp16_to_float(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x03FFu;

    uint32_t out_u;
    if (exp == 0) {
        if (mant == 0) {
            out_u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out_u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out_u = sign | 0x7F800000u | (mant << 13);
    } else {
        out_u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    union {
        uint32_t u;
        float f;
    } out;
    out.u = out_u;
    return out.f;
}

int tensor_quantize_fp16(const Tensor* src, uint16_t* dst, int dst_len) {
    if (!src || !dst || !src->data || src->size <= 0 || dst_len < src->size) return 0;
    for (int i = 0; i < src->size; i++) {
        if (!isfinite(src->data[i])) return 0;
        dst[i] = ml_float_to_fp16(src->data[i]);
    }
    return 1;
}

Tensor* tensor_dequantize_fp16(MemoryArena* arena, int ndim, const int* shape, const uint16_t* src, int src_len) {
    if (!arena || !shape || !src || ndim <= 0 || ndim > MAX_DIMS) return NULL;
    Tensor* out = tensor_create(arena, ndim, shape);
    if (!out || !out->data || out->size <= 0) return NULL;
    if (src_len < out->size) return NULL;

    for (int i = 0; i < out->size; i++) {
        out->data[i] = ml_fp16_to_float(src[i]);
    }
    return out;
}
