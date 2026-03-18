#ifndef ML_MATH_H
#define ML_MATH_H

#include "ml_core.h"
#include <stdint.h>

typedef enum {
	ML_MATMUL_BACKEND_SCALAR = 0,
	ML_MATMUL_BACKEND_AVX2_FMA = 1,
	ML_MATMUL_BACKEND_NEON = 2,
	ML_MATMUL_BACKEND_CBLAS = 3
} MlMatmulBackend;

typedef struct {
	float scale;
	int8_t zero_point;
} QuantParamsI8;

typedef struct {
	float scale;
	int8_t zero_point;
} QuantParamsI8PerChannel;

typedef struct {
	int BM;
	int BN;
	int BK;
	int MR;
	int NR;
	int apack_threshold;
	int num_threads;
	int autotuned;
} MlGemmConfig;

// Computes the point-wise addition of two tensors: out = a + b
// Supports NumPy-style broadcasting.
Tensor* tensor_add(MemoryArena* arena, const Tensor* a, const Tensor* b);

// Computes the matrix multiplication of two 2D tensors: out = a @ b
// A must be shape (M, K) and B must be shape (K, N). Outputs (M, N).
Tensor* tensor_matmul(MemoryArena* arena, const Tensor* a, const Tensor* b);

// Cache-tiled and packed scalar GEMM path used for larger matrices.
Tensor* tensor_matmul_blocked(MemoryArena* arena, const Tensor* a, const Tensor* b);

// Runtime-dispatched matmul: uses AVX2/FMA when available, otherwise falls back
// to the scalar implementation for portability.
Tensor* tensor_matmul_simd(MemoryArena* arena, const Tensor* a, const Tensor* b);

// Returns the backend selected in the most recent call to tensor_matmul_simd.
MlMatmulBackend ml_matmul_last_backend(void);

// Returns a short, stable backend name: scalar|avx2_fma|neon|cblas.
const char* ml_matmul_backend_name(MlMatmulBackend backend);

// GEMM tuning configuration and autotuning controls.
MlGemmConfig ml_gemm_get_config(void);
void ml_gemm_set_num_threads(int num_threads);
void ml_gemm_autotune(void);

// Quantization utilities for edge inference and reduced-memory execution.
int tensor_calc_qparams_i8(const Tensor* t, QuantParamsI8* qparams, int symmetric);
int tensor_quantize_i8(const Tensor* src, int8_t* dst, int dst_len, QuantParamsI8 qparams);
Tensor* tensor_dequantize_i8(MemoryArena* arena, int ndim, const int* shape, const int8_t* src, int src_len, QuantParamsI8 qparams);

// Performs quantized int8 matmul with int32 accumulation and fp32 dequantized output.
Tensor* tensor_matmul_int8(MemoryArena* arena, const Tensor* a, const Tensor* b, int symmetric_weights);

// Per-channel weight quantization helpers, typically used with axis=1 for [K, N] weights.
int tensor_calc_qparams_i8_per_channel(const Tensor* t, int axis, QuantParamsI8PerChannel* qparams, int qparams_len, int symmetric);
int tensor_quantize_i8_per_channel(const Tensor* src, int axis, const QuantParamsI8PerChannel* qparams, int qparams_len, int8_t* dst, int dst_len);

// Dataset-driven activation calibration with percentile clipping.
int tensor_calibrate_activation_qparams_i8(
	const Tensor* const* samples,
	int num_samples,
	QuantParamsI8* out_qparams,
	int symmetric,
	float percentile);

// Grouped/per-channel activation calibration for 2D tensors along the last dimension.
int tensor_calibrate_activation_qparams_i8_grouped(
	const Tensor* const* samples,
	int num_samples,
	int groups,
	QuantParamsI8PerChannel* out_qparams,
	int out_len,
	int symmetric,
	float percentile);

// Performs int8 matmul where the right-hand matrix uses per-channel quantization.
Tensor* tensor_matmul_int8_per_channel(MemoryArena* arena, const Tensor* a, const Tensor* b, int weight_axis, int symmetric_weights);

// Fully integer int8 matmul with int32 accumulation and per-channel requantization.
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
	int out_len);

// IEEE-754 half conversion helpers and tensor conversion utilities.
uint16_t ml_float_to_fp16(float x);
float ml_fp16_to_float(uint16_t h);
int tensor_quantize_fp16(const Tensor* src, uint16_t* dst, int dst_len);
Tensor* tensor_dequantize_fp16(MemoryArena* arena, int ndim, const int* shape, const uint16_t* src, int src_len);

#endif // ML_MATH_H