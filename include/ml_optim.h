#ifndef ML_OPTIM_H
#define ML_OPTIM_H

#include "ml_core.h"

// Basic SGD formulation
void optim_sgd_step(Tensor** params, int num_params, float lr);

// Reset gradients for the next pass
void optim_zero_grad(Tensor** params, int num_params);

#endif // ML_OPTIM_H