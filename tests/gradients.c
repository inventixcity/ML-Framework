#include "test.h"
#include "ml_autograd.h"
#include "ml_ops.h"
#include "ml_nn.h"
#include <math.h>

typedef Tensor* (*Operation)(MemoryArena*, Tensor*, Tensor*);

static Tensor* relu(MemoryArena* arena, Tensor* a, Tensor* b) {
    (void)b;
    return op_relu(arena, a);
}

static Tensor* sigmoid(MemoryArena* arena, Tensor* a, Tensor* b) {
    (void)b;
    return op_sigmoid(arena, a);
}

static Tensor* softmax(MemoryArena* arena, Tensor* a, Tensor* b) {
    (void)b;
    return op_softmax(arena, a, -1);
}

static float sample_loss(const Tensor* out, const Tensor* coefficients) {
    if (!out) return NAN;
    float sum = 0.0f;
    for (int i = 0; i < out->size; i++) sum += out->data[i] * coefficients->data[i];
    return sum;
}

static int gradient_check(const char* name, Operation op, int rows_b, int cols_b) {
    unsigned char storage[65536];
    MemoryArena arena;
    arena_init(&arena, storage, sizeof(storage));
    Tensor* a = tensor_create(&arena, 2, (int[]){2, 3});
    Tensor* b = rows_b ? tensor_create(&arena, 2, (int[]){rows_b, cols_b}) : NULL;
    Tensor* inputs[] = {a, b};
    for (int p = 0; p < (rows_b ? 2 : 1); p++) {
        Tensor* t = inputs[p];
        CHECK(t);
        tensor_set_requires_grad(&arena, t);
        CHECK(t->grad);
        for (int i = 0; i < t->size; i++) t->data[i] = (i - 2.5f) * 0.23f + p * 0.14f;
    }
    if (op == loss_crossentropy) {
        for (int i = 0; i < b->size; i++) b->data[i] = 0.1f * (i + 1);
    }
    Tensor* out = op(&arena, a, b);
    CHECK(out);
    Tensor* coefficients = tensor_create(&arena, out->ndim, out->shape);
    CHECK(coefficients);
    for (int i = 0; i < out->size; i++) coefficients->data[i] = 0.8f - 0.24f * i;
    Tensor* weighted = op_mul(&arena, out, coefficients);
    CHECK(weighted && weighted->requires_grad);
    tensor_backward(&arena, weighted);

    size_t mark = arena_checkpoint(&arena);
    const float h = 0.001f;
    for (int p = 0; p < (rows_b ? 2 : 1); p++) {
        Tensor* t = inputs[p];
        for (int i = 0; i < t->size; i++) {
            float saved = t->data[i];
            t->data[i] = saved + h;
            float plus = sample_loss(op(&arena, a, b), coefficients);
            arena_restore(&arena, mark);
            t->data[i] = saved - h;
            float minus = sample_loss(op(&arena, a, b), coefficients);
            arena_restore(&arena, mark);
            t->data[i] = saved;
            float numerical = (plus - minus) / (2.0f * h);
            if (!(fabsf(t->grad[i] - numerical) < 0.0004f)) {
                fprintf(stderr, "%s input %d[%d]: gradient %g, finite difference %g\n",
                        name, p, i, t->grad[i], numerical);
                return 0;
            }
        }
    }
    return 1;
}

int test_gradients(void) {
    CHECK(gradient_check("broadcast add", op_add, 1, 3));
    CHECK(gradient_check("multiply", op_mul, 2, 3));
    CHECK(gradient_check("matmul", op_matmul, 3, 4));
    CHECK(gradient_check("relu", relu, 0, 0));
    CHECK(gradient_check("sigmoid", sigmoid, 0, 0));
    CHECK(gradient_check("softmax", softmax, 0, 0));
    CHECK(gradient_check("MSE", loss_mse, 2, 3));
    CHECK(gradient_check("cross-entropy", loss_crossentropy, 2, 3));
    return 1;
}
