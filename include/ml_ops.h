#ifndef ML_OPS_H
#define ML_OPS_H

#include "ml_core.h"

// Forward Operations with Autograd Tracking
Tensor* op_add(MemoryArena* arena, Tensor* a, Tensor* b);
Tensor* op_mul(MemoryArena* arena, Tensor* a, Tensor* b);
Tensor* op_matmul(MemoryArena* arena, Tensor* a, Tensor* b);

#endif // ML_OPS_H