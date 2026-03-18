#ifndef ML_NN_H
#define ML_NN_H

#include "ml_core.h"

// Activations
Tensor* op_relu(MemoryArena* arena, Tensor* a);
Tensor* op_sigmoid(MemoryArena* arena, Tensor* a);
Tensor* op_softmax(MemoryArena* arena, Tensor* a, int axis);

// Losses
// Returns a scalar tensor containing the MSE loss
Tensor* loss_mse(MemoryArena* arena, Tensor* preds, Tensor* targets);
// Returns a scalar tensor containing the Cross-Entropy loss
Tensor* loss_crossentropy(MemoryArena* arena, Tensor* preds, Tensor* targets);

#endif // ML_NN_H