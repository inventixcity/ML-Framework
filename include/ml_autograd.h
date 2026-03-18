#ifndef ML_AUTOGRAD_H
#define ML_AUTOGRAD_H

#include "ml_core.h"

// Traverses the computational graph and executes backwards() on all nodes
// safely in reverse topological order.
void tensor_backward(MemoryArena* arena, Tensor* root);

#endif // ML_AUTOGRAD_H