#include "../include/ml_nn.h"
#include <math.h>
#include <float.h>

static void relu_backward(Tensor* self) {
    Tensor* a = self->parents[0];
    if (a && a->requires_grad && a->grad && self->grad) {
        for (int i = 0; i < a->size; i++) {
            a->grad[i] += (self->data[i] > 0.0f) ? self->grad[i] : 0.0f;
        }
    }
}

Tensor* op_relu(MemoryArena* arena, Tensor* a) {
    if (!arena || !a || !a->data || a->ndim <= 0 || a->size <= 0) return NULL;
    Tensor* out = tensor_create(arena, a->ndim, a->shape);
    if (!out) return NULL;
    for (int i = 0; i < out->size; i++) {
        out->data[i] = a->data[i] > 0.0f ? a->data[i] : 0.0f;
    }
    
    if (a->requires_grad) {
        tensor_set_requires_grad(arena, out);
        out->parents[0] = a;
        out->num_parents = 1;
        out->backward = relu_backward;
    }
    return out;
}

static void sigmoid_backward(Tensor* self) {
    Tensor* a = self->parents[0];
    if (a && a->requires_grad && a->grad && self->grad) {
        for (int i = 0; i < a->size; i++) {
            float s = self->data[i];
            a->grad[i] += self->grad[i] * s * (1.0f - s);
        }
    }
}

Tensor* op_sigmoid(MemoryArena* arena, Tensor* a) {
    if (!arena || !a || !a->data || a->ndim <= 0 || a->size <= 0) return NULL;
    Tensor* out = tensor_create(arena, a->ndim, a->shape);
    if (!out) return NULL;
    for (int i = 0; i < out->size; i++) {
        out->data[i] = 1.0f / (1.0f + expf(-a->data[i]));
    }
    
    if (a->requires_grad) {
        tensor_set_requires_grad(arena, out);
        out->parents[0] = a;
        out->num_parents = 1;
        out->backward = sigmoid_backward;
    }
    return out;
}

// MSE = mean((preds - targets)^2)
static void mse_backward(Tensor* self) {
    Tensor* preds = self->parents[0];
    Tensor* targets = self->parents[1];
    if (!self->grad) return;
    
    float factor = self->grad[0] * (2.0f / preds->size);
    for (int i = 0; i < preds->size; i++) {
        float delta = factor * (preds->data[i] - targets->data[i]);
        if (preds->requires_grad) preds->grad[i] += delta;
        if (targets->requires_grad) targets->grad[i] -= delta;
    }
}

Tensor* loss_mse(MemoryArena* arena, Tensor* preds, Tensor* targets) {
    if (!arena || !preds || !targets || !preds->data || !targets->data) return NULL;
    if (preds->ndim != targets->ndim || preds->size <= 0 || preds->size != targets->size) return NULL;
    for (int d = 0; d < preds->ndim; d++) {
        if (preds->shape[d] != targets->shape[d]) return NULL;
    }

    int shape[] = {1};
    Tensor* out = tensor_create(arena, 1, shape);
    if (!out) return NULL;
    
    float sum_sq = 0.0f;
    for (int i = 0; i < preds->size; i++) {
        float diff = preds->data[i] - targets->data[i];
        sum_sq += diff * diff;
    }
    out->data[0] = sum_sq / preds->size;
    
    if (preds->requires_grad || targets->requires_grad) {
        tensor_set_requires_grad(arena, out);
        out->parents[0] = preds;
        out->parents[1] = targets;
        out->num_parents = 2;
        out->backward = mse_backward;
    }
    return out;
}

static void softmax_backward(Tensor* self) {
    Tensor* a = self->parents[0];
    if (!a || !a->requires_grad || !a->grad || !self->grad) return;

    if (self->ndim == 1) {
        float dot = 0.0f;
        for (int i = 0; i < self->size; i++) {
            dot += self->grad[i] * self->data[i];
        }
        for (int i = 0; i < self->size; i++) {
            a->grad[i] += self->data[i] * (self->grad[i] - dot);
        }
        return;
    }

    if (self->ndim == 2) {
        int rows = self->shape[0];
        int cols = self->shape[1];
        for (int r = 0; r < rows; r++) {
            float dot = 0.0f;
            for (int c = 0; c < cols; c++) {
                int idx = r * cols + c;
                dot += self->grad[idx] * self->data[idx];
            }
            for (int c = 0; c < cols; c++) {
                int idx = r * cols + c;
                a->grad[idx] += self->data[idx] * (self->grad[idx] - dot);
            }
        }
    }
}

Tensor* op_softmax(MemoryArena* arena, Tensor* a, int axis) {
    if (!arena || !a) return NULL;
    if (a->ndim == 1 && axis != 0 && axis != -1) return NULL;
    if (a->ndim == 2 && axis != 1 && axis != -1) return NULL;
    if (a->ndim != 1 && a->ndim != 2) return NULL;

    Tensor* out = tensor_create(arena, a->ndim, a->shape);
    if (!out) return NULL;

    if (a->ndim == 1) {
        float maxv = -FLT_MAX;
        for (int i = 0; i < a->size; i++) {
            if (a->data[i] > maxv) maxv = a->data[i];
        }
        float sum_exp = 0.0f;
        for (int i = 0; i < a->size; i++) {
            float e = expf(a->data[i] - maxv);
            out->data[i] = e;
            sum_exp += e;
        }
        if (sum_exp <= 0.0f) return NULL;
        float inv = 1.0f / sum_exp;
        for (int i = 0; i < a->size; i++) {
            out->data[i] *= inv;
        }
    } else {
        int rows = a->shape[0];
        int cols = a->shape[1];
        for (int r = 0; r < rows; r++) {
            float maxv = -FLT_MAX;
            for (int c = 0; c < cols; c++) {
                float v = a->data[r * cols + c];
                if (v > maxv) maxv = v;
            }

            float sum_exp = 0.0f;
            for (int c = 0; c < cols; c++) {
                float e = expf(a->data[r * cols + c] - maxv);
                out->data[r * cols + c] = e;
                sum_exp += e;
            }
            if (sum_exp <= 0.0f) return NULL;
            float inv = 1.0f / sum_exp;
            for (int c = 0; c < cols; c++) {
                out->data[r * cols + c] *= inv;
            }
        }
    }

    if (a->requires_grad) {
        tensor_set_requires_grad(arena, out);
        out->parents[0] = a;
        out->num_parents = 1;
        out->backward = softmax_backward;
    }

    return out;
}

static void crossentropy_backward(Tensor* self) {
    Tensor* logits = self->parents[0];
    Tensor* targets = self->parents[1];
    if (!logits || !targets || !self->grad) return;

    if (logits->ndim != 2 || targets->ndim != 2) return;
    int rows = logits->shape[0];
    int cols = logits->shape[1];
    if (targets->shape[0] != rows || targets->shape[1] != cols) return;

    const float scale = self->grad[0] / (float)rows;
    for (int r = 0; r < rows; r++) {
        float maxv = -FLT_MAX;
        for (int c = 0; c < cols; c++) {
            float v = logits->data[r * cols + c];
            if (v > maxv) maxv = v;
        }

        float sum_exp = 0.0f;
        for (int c = 0; c < cols; c++) {
            sum_exp += expf(logits->data[r * cols + c] - maxv);
        }
        if (sum_exp <= 0.0f) continue;
        float mass = 0.0f;
        for (int c = 0; c < cols; c++) mass += targets->data[r * cols + c];
        float log_sum = logf(sum_exp);
        for (int c = 0; c < cols; c++) {
            int i = r * cols + c;
            float shifted = logits->data[i] - maxv;
            if (logits->requires_grad) {
                float prob = expf(shifted) / sum_exp;
                logits->grad[i] += scale * (mass * prob - targets->data[i]);
            }
            if (targets->requires_grad) targets->grad[i] += scale * (log_sum - shifted);
        }
    }
}

Tensor* loss_crossentropy(MemoryArena* arena, Tensor* preds, Tensor* targets) {
    if (!arena || !preds || !targets) return NULL;
    if (!preds->data || !targets->data) return NULL;
    if (preds->ndim != 2 || targets->ndim != 2) return NULL;
    if (preds->shape[0] != targets->shape[0] || preds->shape[1] != targets->shape[1]) return NULL;

    int shape[] = {1};
    Tensor* out = tensor_create(arena, 1, shape);
    if (!out) return NULL;

    int rows = preds->shape[0];
    int cols = preds->shape[1];
    float loss_sum = 0.0f;

    for (int r = 0; r < rows; r++) {
        float maxv = -FLT_MAX;
        for (int c = 0; c < cols; c++) {
            float v = preds->data[r * cols + c];
            if (v > maxv) maxv = v;
        }

        float sum_exp = 0.0f;
        for (int c = 0; c < cols; c++) {
            sum_exp += expf(preds->data[r * cols + c] - maxv);
        }
        if (sum_exp <= 0.0f) return NULL;
        float log_sum = logf(sum_exp);

        float sample_loss = 0.0f;
        for (int c = 0; c < cols; c++) {
            float t = targets->data[r * cols + c];
            if (t != 0.0f) {
                sample_loss += t * (log_sum - (preds->data[r * cols + c] - maxv));
            }
        }
        loss_sum += sample_loss;
    }

    out->data[0] = loss_sum / (float)rows;

    if (preds->requires_grad || targets->requires_grad) {
        tensor_set_requires_grad(arena, out);
        out->parents[0] = preds;
        out->parents[1] = targets;
        out->num_parents = 2;
        out->backward = crossentropy_backward;
    }

    return out;
}
