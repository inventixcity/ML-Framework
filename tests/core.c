#include "test.h"
#include "ml_core.h"
#include <limits.h>

int test_arena(void) {
    _Alignas(ML_ALIGNMENT) unsigned char storage[256];
    MemoryArena arena;
    arena_init(&arena, storage + 1, sizeof(storage) - 1);
    unsigned char* first = arena_alloc(&arena, 3);
    CHECK(first == storage + ML_ALIGNMENT);
    first[2] = 42;
    size_t mark = arena_checkpoint(&arena);
    void* next = arena_alloc(&arena, 5);
    CHECK(next == storage + 2 * ML_ALIGNMENT);
    size_t used = arena.offset;
    CHECK(!arena_alloc(&arena, SIZE_MAX) && arena.offset == used);
    arena_restore(&arena, mark);
    CHECK(arena_alloc(&arena, 5) == next && first[2] == 42);
    arena_reset(&arena);
    CHECK(arena_alloc(&arena, sizeof(storage) - ML_ALIGNMENT) == first);
    CHECK(!arena_alloc(&arena, 1));
    return 1;
}

int test_tensor(void) {
    unsigned char storage[2048];
    MemoryArena arena;
    arena_init(&arena, storage, sizeof(storage));
    int shape[] = {2, 3, 4};
    Tensor* t = tensor_create(&arena, 3, shape);
    CHECK(t && t->ndim == 3 && t->size == 24);
    CHECK(t->shape[0] == 2 && t->shape[1] == 3 && t->shape[2] == 4);
    CHECK(t->strides[0] == 12 && t->strides[1] == 4 && t->strides[2] == 1);
    CHECK((uintptr_t)t->data % ML_ALIGNMENT == 0 && !t->requires_grad);
    tensor_set_requires_grad(&arena, t);
    CHECK(t->requires_grad && t->grad && (uintptr_t)t->grad % ML_ALIGNMENT == 0);
    for (int i = 0; i < t->size; i++) CHECK(t->grad[i] == 0.0f);
    CHECK(!tensor_create(&arena, 2, (int[]){INT_MAX, 2}));
    CHECK(!tensor_create(&arena, 1, (int[]){0}));
    return 1;
}
