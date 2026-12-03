#ifndef ML_CORE_H
#define ML_CORE_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

// 32-byte alignment for AVX/AVX2 SIMD operations
#define ML_ALIGNMENT 32 
#define MAX_DIMS 4

// --- Memory Arena ---
typedef struct {
    uint8_t* buffer;
    size_t size;
    size_t offset;
    size_t peak;    // Highest offset since arena_init; restore and reset keep it
} MemoryArena;

void arena_init(MemoryArena* arena, void* backing_buffer, size_t size);
void* arena_alloc(MemoryArena* arena, size_t size);
void arena_reset(MemoryArena* arena);
size_t arena_checkpoint(const MemoryArena* arena);
void arena_restore(MemoryArena* arena, size_t checkpoint);
size_t arena_peak(const MemoryArena* arena);

// --- Tensor ---
typedef struct Tensor {
    float* data;
    float* grad;
    int shape[MAX_DIMS];
    int strides[MAX_DIMS];
    int ndim;
    int size; // Total number of elements
    
    // Autograd Fields
    bool requires_grad;
    struct Tensor* parents[2];
    int num_parents;
    void (*backward)(struct Tensor* self);
    int visited;
} Tensor;

// Create a tensor. Memory for data is allocated from the arena.
Tensor* tensor_create(MemoryArena* arena, int ndim, const int* shape);

// Enable gradients on a given tensor and allocate its gradient buffer
void tensor_set_requires_grad(MemoryArena* arena, Tensor* t);

#endif // ML_CORE_H
