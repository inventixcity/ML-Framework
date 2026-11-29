#include "test.h"
#include "ml_layer.h"
#include <math.h>
#include <string.h>

int test_quantization(void) {
    unsigned char storage[8192];
    MemoryArena arena;
    arena_init(&arena, storage, sizeof(storage));
    Tensor* x = tensor_create(&arena, 2, (int[]){2, 3});
    CHECK(x);
    for (int sign = -1; sign <= 1; sign += 2) {
        for (int i = 0; i < x->size; i++) x->data[i] = sign * (1.0f + 0.1f * i);
        for (int symmetric = 0; symmetric <= 1; symmetric++) {
            QuantParamsI8 qp;
            int8_t q[6];
            CHECK(tensor_calc_qparams_i8(x, &qp, symmetric));
            CHECK(tensor_quantize_i8(x, q, 6, qp));
            Tensor* restored = tensor_dequantize_i8(&arena, 2, x->shape, q, 6, qp);
            CHECK(restored);
            for (int i = 0; i < x->size; i++) {
                CHECK(fabsf(x->data[i] - restored->data[i]) <= qp.scale * 0.501f);
            }
        }
    }
    return 1;
}

int test_int8_linear(void) {
    unsigned char storage[8192];
    MemoryArena arena;
    arena_init(&arena, storage, sizeof(storage));
    Tensor* x = tensor_create(&arena, 2, (int[]){2, 3});
    LinearLayer layer = {tensor_create(&arena, 2, (int[]){3, 2}),
                         tensor_create(&arena, 2, (int[]){1, 2})};
    CHECK(x && layer.weights && layer.bias);
    memcpy(x->data, (float[]){0.2f, -1, 0.5f, 0.9f, 0.25f, -0.1f}, 6 * sizeof(float));
    memcpy(layer.weights->data, (float[]){1, 0.02f, -0.6f, 0.04f, 0.8f, -0.05f}, 6 * sizeof(float));
    layer.bias->data[0] = -0.35f;
    layer.bias->data[1] = 0.1f;
    Tensor* ref = layer_linear_forward(&arena, &layer, x);
    CHECK(ref);
    QuantParamsI8 input, output;
    CHECK(tensor_calc_qparams_i8(x, &input, 1));
    CHECK(tensor_calc_qparams_i8(ref, &output, 1));
    for (int pc = 0; pc <= 1; pc++) {
        QuantizedLinearLayer* q = layer_linear_quantize(&arena, &layer, input.scale,
            input.zero_point, output.scale, output.zero_point, pc);
        int8_t xq[6], yq[4];
        CHECK(q && tensor_quantize_i8(x, xq, 6, input));
        CHECK(layer_linear_forward_int8(q, xq, 2, yq, 4));
        Tensor* y = tensor_dequantize_i8(&arena, 2, ref->shape, yq, 4, output);
        CHECK(y);
        for (int i = 0; i < 4; i++) CHECK(fabsf(y->data[i] - ref->data[i]) < 0.016f);
    }
    return 1;
}
