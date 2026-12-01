#include "test.h"
#include "../examples/moons/field.h"
#include <math.h>
#include <string.h>

static int layer_errors(uint32_t seed, LayerError errors[LAYERS], float scales[LAYERS]) {
    static unsigned char storage[256 * 1024];
    MemoryArena arena;
    arena_init(&arena, storage, sizeof(storage));
    uint32_t rng = seed;
    Field field;
    field_generate(&field, &rng);
    Network net;
    Tensor* x = NULL;
    Tensor* y = NULL;
    if (network_init(&arena, &net, &rng)) {
        x = tensor_create(&arena, 2, (int[]){TRAIN, 2});
        y = tensor_create(&arena, 2, (int[]){TRAIN, 1});
    }
    CHECK(x && y);
    memcpy(x->data, field.xy, (size_t)x->size * sizeof(float));
    memcpy(y->data, field.labels, (size_t)y->size * sizeof(float));
    for (int step = 0; step < 200; step++) CHECK(network_train(&arena, &net, x, y));
    CHECK(network_quantize(&arena, &net, x));
    size_t used = arena.offset;
    // Start from garbage to show the field resets the accumulators.
    memset(errors, 0x7f, LAYERS * sizeof(*errors));
    CHECK(field_layer_error(&arena, &field, &net, errors));
    CHECK(arena.offset == used);
    for (int i = 0; i < LAYERS; i++) scales[i] = net.quantized[i]->output_scale;
    return 1;
}

int test_moons_layer_error(void) {
    const int widths[LAYERS] = {HIDDEN, HIDDEN, 1};
    LayerError first[LAYERS], second[LAYERS];
    float scales[LAYERS];
    CHECK(layer_errors(20261130, first, scales));
    for (int i = 0; i < LAYERS; i++) {
        CHECK(first[i].count == (long)CELLS * widths[i]);
        double rms = sqrt(first[i].sum_sq / first[i].count);
        CHECK(isfinite(first[i].max_abs) && isfinite(rms));
        CHECK(rms > 0 && rms <= first[i].max_abs);
        // Grid cells beyond the calibration range saturate, so only the RMS
        // stays near one quantization step. A misaligned comparison would not.
        if (i == 0) CHECK(rms < 4 * scales[0]);
    }
    CHECK(layer_errors(20261130, second, scales));
    CHECK(!memcmp(first, second, sizeof(first)));
    return 1;
}
