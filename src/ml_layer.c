#include "../include/ml_layer.h"
#include <stdlib.h>
#include <math.h>

static int clamp_i32_layer(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static float default_uniform(void* state) {
    (void)state;
    return (float)rand() / (float)RAND_MAX;
}

LinearLayer* layer_linear_create(MemoryArena* arena, int in_features, int out_features) {
    return layer_linear_create_with_rng(arena, in_features, out_features, default_uniform, NULL);
}

LinearLayer* layer_linear_create_with_rng(MemoryArena* arena, int in_features, int out_features,
                                          float (*uniform)(void*), void* state) {
    if (!arena || !uniform || in_features <= 0 || out_features <= 0) return NULL;

    LinearLayer* layer = (LinearLayer*)arena_alloc(arena, sizeof(LinearLayer));
    if (!layer) return NULL;
    
    int w_shape[] = {in_features, out_features};
    layer->weights = tensor_create(arena, 2, w_shape);
    if (!layer->weights) return NULL;
    tensor_set_requires_grad(arena, layer->weights);
    if (!layer->weights->grad) return NULL;
    
    // Kaiming uniform initialization roughly
    float limit = sqrtf(6.0f / in_features);
    for (int i = 0; i < layer->weights->size; i++) {
        float r = uniform(state) * 2.0f - 1.0f;
        layer->weights->data[i] = r * limit;
    }
    
    int b_shape[] = {1, out_features}; // shape 1xOut for broadcast
    layer->bias = tensor_create(arena, 2, b_shape);
    if (!layer->bias) return NULL;
    tensor_set_requires_grad(arena, layer->bias);
    if (!layer->bias->grad) return NULL;
    for (int i = 0; i < layer->bias->size; i++) {
        layer->bias->data[i] = 0.0f;
    }
    
    return layer;
}

Tensor* layer_linear_forward(MemoryArena* arena, LinearLayer* layer, Tensor* x) {
    if (!arena || !layer || !layer->weights || !layer->bias || !x) return NULL;
    if (x->ndim != 2 || layer->weights->ndim != 2 || layer->bias->ndim != 2) return NULL;
    if (x->shape[1] != layer->weights->shape[0]) return NULL;
    if (layer->bias->shape[0] != 1 || layer->bias->shape[1] != layer->weights->shape[1]) return NULL;

    Tensor* xw = op_matmul(arena, x, layer->weights);
    if (!xw) return NULL;
    Tensor* out = op_add(arena, xw, layer->bias);
    return out;
}

QuantizedLinearLayer* layer_linear_quantize(
    MemoryArena* arena,
    const LinearLayer* layer,
    float input_scale,
    int8_t input_zero_point,
    float output_scale,
    int8_t output_zero_point,
    int per_channel_weights) {
    if (!arena || !layer || !layer->weights || !layer->bias) return NULL;
    if (layer->weights->ndim != 2 || layer->bias->ndim != 2) return NULL;
    if (layer->bias->shape[0] != 1 || layer->bias->shape[1] != layer->weights->shape[1]) return NULL;
    if (!(input_scale > 0.0f) || !(output_scale > 0.0f) || !isfinite(input_scale) || !isfinite(output_scale)) return NULL;

    int K = layer->weights->shape[0];
    int N = layer->weights->shape[1];
    if (K <= 0 || N <= 0) return NULL;

    QuantizedLinearLayer* q = (QuantizedLinearLayer*)arena_alloc(arena, sizeof(QuantizedLinearLayer));
    if (!q) return NULL;

    q->in_features = K;
    q->out_features = N;
    q->per_channel = per_channel_weights ? 1 : 0;
    q->input_scale = input_scale;
    q->input_zero_point = input_zero_point;
    q->output_scale = output_scale;
    q->output_zero_point = output_zero_point;

    q->weights_q = (int8_t*)arena_alloc(arena, (size_t)layer->weights->size);
    q->weight_zero_points = (int8_t*)arena_alloc(arena, (size_t)N);
    q->weight_scales = (float*)arena_alloc(arena, (size_t)N * sizeof(float));
    q->bias_q = (int32_t*)arena_alloc(arena, (size_t)N * sizeof(int32_t));
    if (!q->weights_q || !q->weight_zero_points || !q->weight_scales || !q->bias_q) return NULL;

    if (q->per_channel) {
        QuantParamsI8PerChannel* params = (QuantParamsI8PerChannel*)arena_alloc(arena, (size_t)N * sizeof(QuantParamsI8PerChannel));
        if (!params) return NULL;

        if (!tensor_calc_qparams_i8_per_channel(layer->weights, 1, params, N, 1)) return NULL;
        if (!tensor_quantize_i8_per_channel(layer->weights, 1, params, N, q->weights_q, layer->weights->size)) return NULL;

        for (int j = 0; j < N; j++) {
            q->weight_scales[j] = params[j].scale;
            q->weight_zero_points[j] = params[j].zero_point;

            float bias_f = layer->bias->data[j];
            float denom = q->input_scale * q->weight_scales[j];
            if (!(denom > 0.0f) || !isfinite(denom) || !isfinite(bias_f)) return NULL;

            float qf = bias_f / denom;
            if (!isfinite(qf)) return NULL;
            if (qf > (float)INT32_MAX || qf < (float)INT32_MIN) return NULL;
            q->bias_q[j] = (int32_t)lrintf(qf);
        }
    } else {
        QuantParamsI8 wp;
        if (!tensor_calc_qparams_i8(layer->weights, &wp, 1)) return NULL;
        if (!tensor_quantize_i8(layer->weights, q->weights_q, layer->weights->size, wp)) return NULL;

        for (int j = 0; j < N; j++) {
            q->weight_scales[j] = wp.scale;
            q->weight_zero_points[j] = wp.zero_point;

            float bias_f = layer->bias->data[j];
            float denom = q->input_scale * wp.scale;
            if (!(denom > 0.0f) || !isfinite(denom) || !isfinite(bias_f)) return NULL;

            float qf = bias_f / denom;
            if (!isfinite(qf)) return NULL;
            if (qf > (float)INT32_MAX || qf < (float)INT32_MIN) return NULL;
            q->bias_q[j] = (int32_t)lrintf(qf);
        }
    }

    return q;
}

int layer_linear_forward_int8(
    const QuantizedLinearLayer* qlayer,
    const int8_t* x_q,
    int batch_size,
    int8_t* out_q,
    int out_len) {
    if (!qlayer || !x_q || !out_q) return 0;
    if (batch_size <= 0 || qlayer->in_features <= 0 || qlayer->out_features <= 0) return 0;

    int M = batch_size;
    int K = qlayer->in_features;
    int N = qlayer->out_features;
    if (out_len < M * N) return 0;

    if (!tensor_matmul_i8i8_i8pc(
            x_q,
            M,
            K,
            K,
            qlayer->input_zero_point,
            qlayer->weights_q,
            N,
            N,
            qlayer->weight_zero_points,
            qlayer->bias_q,
            qlayer->input_scale,
            qlayer->weight_scales,
            qlayer->output_scale,
            qlayer->output_zero_point,
            out_q,
            out_len)) {
        return 0;
    }

    for (int i = 0; i < M * N; i++) {
        int v = (int)out_q[i];
        out_q[i] = (int8_t)clamp_i32_layer(v, -128, 127);
    }

    return 1;
}
