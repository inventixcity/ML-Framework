#ifndef ML_LAYER_H
#define ML_LAYER_H

#include "ml_core.h"
#include "ml_math.h"
#include "ml_ops.h"
#include "ml_nn.h"

typedef struct {
    Tensor* weights;
    Tensor* bias;
} LinearLayer;

typedef struct {
    int in_features;
    int out_features;
    int per_channel;

    float input_scale;
    int8_t input_zero_point;
    float output_scale;
    int8_t output_zero_point;

    int8_t* weights_q;
    int8_t* weight_zero_points;
    float* weight_scales;
    int32_t* bias_q;
} QuantizedLinearLayer;

// Create and initialize a linear layer (weights random, biases zero)
LinearLayer* layer_linear_create(MemoryArena* arena, int in_features, int out_features);

// The callback supplies uniform samples in [0, 1] from caller-owned state.
LinearLayer* layer_linear_create_with_rng(MemoryArena* arena, int in_features, int out_features,
                                          float (*uniform)(void*), void* state);

// Forward pass: Y = X @ W + b
Tensor* layer_linear_forward(MemoryArena* arena, LinearLayer* layer, Tensor* x);

// Builds a quantized layer from fp32 weights with per-channel or per-tensor quantization.
QuantizedLinearLayer* layer_linear_quantize(
    MemoryArena* arena,
    const LinearLayer* layer,
    float input_scale,
    int8_t input_zero_point,
    float output_scale,
    int8_t output_zero_point,
    int per_channel_weights);

// INT8-only linear forward pass: out_q = requantize((x_q - zp_x) @ (w_q - zp_w) + bias_q).
int layer_linear_forward_int8(
    const QuantizedLinearLayer* qlayer,
    const int8_t* x_q,
    int batch_size,
    int8_t* out_q,
    int out_len);

#endif // ML_LAYER_H