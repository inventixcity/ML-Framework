#ifndef MOONS_NETWORK_H
#define MOONS_NETWORK_H

#include "ml_layer.h"

enum { LAYERS = 3, HIDDEN = 16 };

typedef struct {
    LinearLayer* layers[LAYERS];
    Tensor* params[2 * LAYERS];
    QuantizedLinearLayer* quantized[LAYERS];
} Network;

// Running comparison of FP32 preactivations with dequantized INT8 layer outputs.
typedef struct {
    double max_abs, sum_sq;
    long count;
} LayerError;

int network_init(MemoryArena* arena, Network* net, uint32_t* rng);
int network_train(MemoryArena* arena, Network* net, Tensor* x, Tensor* y);
float network_loss(MemoryArena* arena, Network* net, Tensor* x, Tensor* y);
Tensor* network_predict(MemoryArena* arena, Network* net, Tensor* x);
int network_quantize(MemoryArena* arena, Network* net, Tensor* training);
Tensor* network_predict_int8(MemoryArena* arena, Network* net, Tensor* x);
// Adds this batch to errors[i] for each layer i. Both paths run end to end, so
// a layer's error includes what the earlier quantized layers passed on.
int network_layer_error(MemoryArena* arena, Network* net, Tensor* x, LayerError errors[LAYERS]);

#endif
