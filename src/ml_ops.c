#include "../include/ml_ops.h"
#include "../include/ml_math.h"

static int broadcast_is_compatible(const Tensor* a, const Tensor* b, int* out_ndim, int out_shape[MAX_DIMS]) {
    if (!a || !b) return 0;
    int max_nd = (a->ndim > b->ndim) ? a->ndim : b->ndim;
    for (int i = 0; i < max_nd; i++) {
        int dim_a = (a->ndim - 1 - i >= 0) ? a->shape[a->ndim - 1 - i] : 1;
        int dim_b = (b->ndim - 1 - i >= 0) ? b->shape[b->ndim - 1 - i] : 1;
        if (dim_a != dim_b && dim_a != 1 && dim_b != 1) {
            return 0;
        }
        out_shape[max_nd - 1 - i] = (dim_a > dim_b) ? dim_a : dim_b;
    }
    *out_ndim = max_nd;
    return 1;
}

static void accumulate_broadcasted_grad(const Tensor* out, const Tensor* parent, const float* out_grad, float* parent_grad) {
    int out_shape[MAX_DIMS] = {0};
    int out_ndim = out->ndim;
    for (int i = 0; i < out_ndim; i++) {
        out_shape[i] = out->shape[i];
    }

    for (int i = 0; i < out->size; i++) {
        int idx[MAX_DIMS] = {0};
        int tmp = i;
        for (int d = out_ndim - 1; d >= 0; d--) {
            idx[d] = tmp % out_shape[d];
            tmp /= out_shape[d];
        }

        int p_idx = 0;
        for (int d = 0; d < out_ndim; d++) {
            int pd = parent->ndim - out_ndim + d;
            if (pd >= 0) {
                int v = (parent->shape[pd] == 1) ? 0 : idx[d];
                p_idx += v * parent->strides[pd];
            }
        }
        parent_grad[p_idx] += out_grad[i];
    }
}

static void add_backward(Tensor* self) {
    Tensor* a = self->parents[0];
    Tensor* b = self->parents[1];
    if (!self->grad) return;

    // d(A+B)/dA = 1, d(A+B)/dB = 1 with reduction across broadcasted axes.
    if (a && a->requires_grad && a->grad) {
        accumulate_broadcasted_grad(self, a, self->grad, a->grad);
    }
    if (b && b->requires_grad && b->grad) {
        accumulate_broadcasted_grad(self, b, self->grad, b->grad);
    }
}

Tensor* op_add(MemoryArena* arena, Tensor* a, Tensor* b) {
    if (!arena || !a || !b) return NULL;

    int out_ndim = 0;
    int out_shape[MAX_DIMS] = {0};
    if (!broadcast_is_compatible(a, b, &out_ndim, out_shape)) {
        return NULL;
    }

    Tensor* out = tensor_add(arena, a, b);
    if (!out) return NULL;
    
    if ((a && a->requires_grad) || (b && b->requires_grad)) {
        tensor_set_requires_grad(arena, out);
        out->parents[0] = a;
        out->parents[1] = b;
        out->num_parents = 2;
        out->backward = add_backward;
    }
    return out;
}

static void mul_backward(Tensor* self) {
    Tensor* a = self->parents[0];
    Tensor* b = self->parents[1];
    if (!self->grad) return;
    
    // d(A*B)/dA = B, d(A*B)/dB = A
    // A.grad += self.grad * B.data
    if (a && a->requires_grad && a->grad) {
        for (int i = 0; i < a->size; i++) {
            a->grad[i] += self->grad[i] * b->data[i];
        }
    }
    if (b && b->requires_grad && b->grad) {
        for (int i = 0; i < b->size; i++) {
            b->grad[i] += self->grad[i] * a->data[i];
        }
    }
}

Tensor* op_mul(MemoryArena* arena, Tensor* a, Tensor* b) {
    if (!arena || !a || !b) return NULL;
    if (a->ndim != b->ndim) return NULL;
    for (int i = 0; i < a->ndim; i++) {
        if (a->shape[i] != b->shape[i]) return NULL;
    }

    // Strict same-shape element-wise mul.
    Tensor* out = tensor_create(arena, a->ndim, a->shape);
    if (!out) return NULL;
    for (int i = 0; i < out->size; i++) {
        out->data[i] = a->data[i] * b->data[i];
    }
    
    if ((a && a->requires_grad) || (b && b->requires_grad)) {
        tensor_set_requires_grad(arena, out);
        out->parents[0] = a;
        out->parents[1] = b;
        out->num_parents = 2;
        out->backward = mul_backward;
    }
    return out;
}

static void matmul_backward(Tensor* self) {
    Tensor* a = self->parents[0];
    Tensor* b = self->parents[1];
    if (!self->grad) return;
    
    // C = A @ B. 
    // dL/dA = dL/dC @ B.T
    // dL/dB = A.T @ dL/dC
    
    // Implementation of simple layout matrix multiplication derivative
    int M = a->shape[0];
    int K = a->shape[1]; // == b->shape[0]
    int N = b->shape[1]; // C is M x N
    
    if (a->requires_grad && a->grad) {
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                float grad_c = self->grad[i * N + j];
                for (int k = 0; k < K; k++) {
                    a->grad[i * K + k] += grad_c * b->data[k * N + j];
                }
            }
        }
    }
    
    if (b->requires_grad && b->grad) {
        for (int i = 0; i < M; i++) {
            for (int k = 0; k < K; k++) {
                float a_val = a->data[i * K + k];
                for (int j = 0; j < N; j++) {
                    b->grad[k * N + j] += a_val * self->grad[i * N + j];
                }
            }
        }
    }
}

Tensor* op_matmul(MemoryArena* arena, Tensor* a, Tensor* b) {
    if (!arena || !a || !b) return NULL;
    if (a->ndim != 2 || b->ndim != 2) return NULL;
    if (a->shape[0] <= 0 || a->shape[1] <= 0 || b->shape[0] <= 0 || b->shape[1] <= 0) return NULL;
    if (a->shape[1] != b->shape[0]) return NULL;

    Tensor* out = tensor_matmul_simd(arena, a, b);
    if (!out) return NULL;
    
    if ((a && a->requires_grad) || (b && b->requires_grad)) {
        tensor_set_requires_grad(arena, out);
        out->parents[0] = a;
        out->parents[1] = b;
        out->num_parents = 2;
        out->backward = matmul_backward;
    }
    return out;
}
