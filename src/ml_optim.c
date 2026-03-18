#include "../include/ml_optim.h"
#include <math.h>

void optim_sgd_step(Tensor** params, int num_params, float lr) {
    if (!params || num_params < 0) return;
    if (!(lr > 0.0f) || !isfinite(lr)) return;

    for (int i = 0; i < num_params; i++) {
        Tensor* t = params[i];
        if (!t || !t->requires_grad || !t->grad || !t->data || t->size <= 0) continue;
        
        // Loop over the tensor and adjust weights: W = W - lr * dW
        for (int j = 0; j < t->size; j++) {
            float g = t->grad[j];
            float w = t->data[j];
            if (!isfinite(g) || !isfinite(w)) continue;

            float updated = w - lr * g;
            if (isfinite(updated)) {
                t->data[j] = updated;
            }
        }
    }
}

void optim_zero_grad(Tensor** params, int num_params) {
    if (!params || num_params < 0) return;

    for (int i = 0; i < num_params; i++) {
        Tensor* t = params[i];
        if (!t || !t->requires_grad || !t->grad) continue;
        
        // Zero out the gradients accumulated in the previous backward pass
        for (int j = 0; j < t->size; j++) {
            t->grad[j] = 0.0f;
        }
    }
}
