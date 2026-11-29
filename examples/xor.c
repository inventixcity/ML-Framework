#include "ml_autograd.h"
#include "ml_layer.h"
#include "ml_optim.h"
#include "random.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    unsigned char storage[65536];
    MemoryArena arena;
    arena_init(&arena, storage, sizeof(storage));
    uint32_t seed = 42;
    LinearLayer* hidden = layer_linear_create_with_rng(&arena, 2, 8, uniform_sample, &seed);
    LinearLayer* output = layer_linear_create_with_rng(&arena, 8, 1, uniform_sample, &seed);
    Tensor* x = tensor_create(&arena, 2, (int[]){4, 2});
    Tensor* y = tensor_create(&arena, 2, (int[]){4, 1});
    if (!hidden || !output || !x || !y) return 1;
    memcpy(x->data, (float[]){0, 0, 0, 1, 1, 0, 1, 1}, 8 * sizeof(float));
    memcpy(y->data, (float[]){0, 1, 1, 0}, 4 * sizeof(float));

    Tensor* params[] = {hidden->weights, hidden->bias, output->weights, output->bias};
    size_t mark = arena_checkpoint(&arena);
    for (int epoch = 0; epoch <= 1500; epoch++) {
        Tensor* h = op_relu(&arena, layer_linear_forward(&arena, hidden, x));
        Tensor* prediction = op_sigmoid(&arena, layer_linear_forward(&arena, output, h));
        Tensor* loss = loss_mse(&arena, prediction, y);
        if (!loss) return 1;
        if (epoch % 300 == 0) printf("epoch %d  MSE %.6f\n", epoch, loss->data[0]);
        if (epoch == 1500) break;
        optim_zero_grad(params, 4);
        tensor_backward(&arena, loss);
        optim_sgd_step(params, 4, 0.5f);
        arena_restore(&arena, mark);
    }
    return 0;
}
