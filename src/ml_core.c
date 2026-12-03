#include "../include/ml_core.h"
#include <stdint.h>
#include <limits.h>

// --- Memory Arena Implementation ---
void arena_init(MemoryArena* arena, void* backing_buffer, size_t size) {
    if (!arena) return;
    arena->buffer = (uint8_t*)backing_buffer;
    arena->size = size;
    arena->offset = 0;
    arena->peak = 0;
}

void* arena_alloc(MemoryArena* arena, size_t size) {
    if (!arena || !arena->buffer || size == 0) return NULL;

    // Calculate alignment offset
    size_t current_ptr = (size_t)(arena->buffer + arena->offset);
    size_t offset_padding = (ML_ALIGNMENT - (current_ptr % ML_ALIGNMENT)) % ML_ALIGNMENT;

    if (size > SIZE_MAX - offset_padding) return NULL;
    size_t total_alloc_size = size + offset_padding;

    if (arena->offset > arena->size || total_alloc_size > arena->size - arena->offset) {
        // Out of memory mapping
        return NULL;
    }

    uint8_t* aligned_ptr = arena->buffer + arena->offset + offset_padding;
    arena->offset += total_alloc_size;
    if (arena->offset > arena->peak) arena->peak = arena->offset;

    return aligned_ptr;
}

void arena_reset(MemoryArena* arena) {
    if (!arena) return;
    arena->offset = 0;
}

size_t arena_checkpoint(const MemoryArena* arena) {
    return arena ? arena->offset : 0;
}

void arena_restore(MemoryArena* arena, size_t checkpoint) {
    if (!arena) return;
    if (checkpoint <= arena->size) {
        arena->offset = checkpoint;
    }
}

size_t arena_peak(const MemoryArena* arena) {
    return arena ? arena->peak : 0;
}

// --- Tensor Implementation ---
Tensor* tensor_create(MemoryArena* arena, int ndim, const int* shape) {
    if (!arena || !shape) return NULL;
    if (ndim <= 0 || ndim > MAX_DIMS) return NULL;

    // Allocate the Tensor struct itself from the arena
    Tensor* tensor = (Tensor*)arena_alloc(arena, sizeof(Tensor));
    if (!tensor) return NULL;

    tensor->ndim = ndim;
    size_t total_size = 1;
    
    // Copy shape and calculate total size
    for (int i = 0; i < ndim; i++) {
        if (shape[i] <= 0) return NULL;
        if (total_size > (size_t)INT_MAX / (size_t)shape[i]) return NULL;
        tensor->shape[i] = shape[i];
        total_size *= (size_t)shape[i];
    }
    tensor->size = (int)total_size;
    
    // Calculate strides (Row-major order / C-contiguous)
    int current_stride = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        if (tensor->shape[i] != 0 && current_stride > INT_MAX / tensor->shape[i]) return NULL;
        tensor->strides[i] = current_stride;
        current_stride *= tensor->shape[i];
    }
    
    // Pad remaining dims to 0 for safety
    for (int i = ndim; i < MAX_DIMS; i++) {
        tensor->shape[i] = 0;
        tensor->strides[i] = 0;
    }
    
    // Allocate raw data aligned for SIMD
    if (total_size > SIZE_MAX / sizeof(float)) return NULL;
    tensor->data = (float*)arena_alloc(arena, total_size * sizeof(float));
    if (!tensor->data) return NULL; // OOM

    // Initialize Autograd Fields
    tensor->grad = NULL;
    tensor->requires_grad = false;
    tensor->num_parents = 0;
    tensor->parents[0] = NULL;
    tensor->parents[1] = NULL;
    tensor->backward = NULL;
    tensor->visited = 0;

    return tensor;
}

void tensor_set_requires_grad(MemoryArena* arena, Tensor* t) {
    if (!arena || !t || t->size <= 0 || t->grad != NULL) return;

    size_t bytes = (size_t)t->size * sizeof(float);
    t->grad = (float*)arena_alloc(arena, bytes);
    if (t->grad) {
        for (int i = 0; i < t->size; i++) {
            t->grad[i] = 0.0f;
        }
        t->requires_grad = true;
    }
}
