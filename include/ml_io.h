#ifndef ML_IO_H
#define ML_IO_H

#include "ml_core.h"
#include <stdio.h>

// Save model parameters in a versioned, checksummed binary format.
int io_save_weights(const char* filepath, Tensor** params, int num_params);

// Load model parameters with strict metadata and checksum validation.
int io_load_weights(const char* filepath, Tensor** params, int num_params);

#endif // ML_IO_H