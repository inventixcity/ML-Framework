#include "network.h"
#include "../random.h"
#include "ml_autograd.h"
#include "ml_optim.h"
#include <math.h>

int network_init(MemoryArena* arena, Network* net, uint32_t* rng) {
    const int widths[] = {2, HIDDEN, HIDDEN, 1};
    for (int i = 0; i < LAYERS; i++) {
        LinearLayer* layer = layer_linear_create_with_rng(arena, widths[i], widths[i + 1],
                                                          uniform_sample, rng);
        if (!layer) return 0;
        net->layers[i] = layer;
        net->params[2 * i] = layer->weights;
        net->params[2 * i + 1] = layer->bias;
    }
    return 1;
}

Tensor* network_predict(MemoryArena* arena, Network* net, Tensor* x) {
    for (int i = 0; i < LAYERS; i++) {
        x = layer_linear_forward(arena, net->layers[i], x);
        x = i + 1 == LAYERS ? op_sigmoid(arena, x) : op_relu(arena, x);
        if (!x) return NULL;
    }
    return x;
}

int network_train(MemoryArena* arena, Network* net, Tensor* x, Tensor* y) {
    size_t mark = arena_checkpoint(arena);
    Tensor* loss = loss_mse(arena, network_predict(arena, net, x), y);
    if (!loss || !isfinite(loss->data[0])) return 0;
    optim_zero_grad(net->params, 2 * LAYERS);
    tensor_backward(arena, loss);
    optim_sgd_step(net->params, 2 * LAYERS, 0.5f);
    arena_restore(arena, mark);
    return 1;
}

float network_loss(MemoryArena* arena, Network* net, Tensor* x, Tensor* y) {
    size_t mark = arena_checkpoint(arena);
    Tensor* pred = network_predict(arena, net, x);
    Tensor* loss = pred ? loss_mse(arena, pred, y) : NULL;
    float value = loss ? loss->data[0] : NAN;
    arena_restore(arena, mark);
    return value;
}

int network_quantize(MemoryArena* arena, Network* net, Tensor* training) {
    Tensor* x = training;
    QuantParamsI8 ranges[LAYERS + 1];
    size_t mark = arena_checkpoint(arena);
    if (!tensor_calc_qparams_i8(x, &ranges[0], 1)) return 0;
    for (int i = 0; i < LAYERS; i++) {
        x = layer_linear_forward(arena, net->layers[i], x);
        if (!tensor_calc_qparams_i8(x, &ranges[i + 1], 1)) return 0;
        if (i + 1 < LAYERS) x = op_relu(arena, x);
    }
    arena_restore(arena, mark);
    for (int i = 0; i < LAYERS; i++) {
        net->quantized[i] = layer_linear_quantize(arena, net->layers[i],
            ranges[i].scale, ranges[i].zero_point, ranges[i + 1].scale, ranges[i + 1].zero_point, 1);
        if (!net->quantized[i]) return 0;
    }
    return 1;
}

static Tensor* predict_int8(MemoryArena* arena, Network* net, Tensor* x,
                            Tensor* const* reference, LayerError* errors) {
    int rows = x->shape[0];
    QuantizedLinearLayer* first = net->quantized[0];
    QuantParamsI8 input = {first->input_scale, first->input_zero_point};
    int8_t* q = arena_alloc(arena, (size_t)x->size);
    if (!q || !tensor_quantize_i8(x, q, x->size, input)) return NULL;
    for (int i = 0; i < LAYERS; i++) {
        QuantizedLinearLayer* layer = net->quantized[i];
        int count = rows * layer->out_features;
        int8_t* next = arena_alloc(arena, (size_t)count);
        if (!next || !layer_linear_forward_int8(layer, q, rows, next, count)) return NULL;
        if (errors) {
            // Measure before the ReLU clamp, against the matching FP32 preactivation.
            if (reference[i]->size != count) return NULL;
            for (int j = 0; j < count; j++) {
                double value = (double)layer->output_scale * (next[j] - layer->output_zero_point);
                double diff = fabs(value - reference[i]->data[j]);
                if (diff > errors[i].max_abs) errors[i].max_abs = diff;
                errors[i].sum_sq += diff * diff;
            }
            errors[i].count += count;
        }
        if (i + 1 < LAYERS) {
            for (int j = 0; j < count; j++) {
                if (next[j] < layer->output_zero_point) next[j] = layer->output_zero_point;
            }
        }
        q = next;
    }
    QuantizedLinearLayer* last = net->quantized[LAYERS - 1];
    QuantParamsI8 output = {last->output_scale, last->output_zero_point};
    Tensor* logits = tensor_dequantize_i8(arena, 2, (int[]){rows, 1}, q, rows, output);
    return op_sigmoid(arena, logits);
}

Tensor* network_predict_int8(MemoryArena* arena, Network* net, Tensor* x) {
    return predict_int8(arena, net, x, NULL, NULL);
}

int network_layer_error(MemoryArena* arena, Network* net, Tensor* x, LayerError errors[LAYERS]) {
    size_t mark = arena_checkpoint(arena);
    Tensor* preactivations[LAYERS];
    Tensor* h = x;
    for (int i = 0; i < LAYERS && h; i++) {
        preactivations[i] = layer_linear_forward(arena, net->layers[i], h);
        h = preactivations[i] && i + 1 < LAYERS ? op_relu(arena, preactivations[i]) : preactivations[i];
    }
    int ok = h && predict_int8(arena, net, x, preactivations, errors) != NULL;
    arena_restore(arena, mark);
    return ok;
}
