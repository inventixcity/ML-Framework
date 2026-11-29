#ifndef EXAMPLE_RANDOM_H
#define EXAMPLE_RANDOM_H

#include <stdint.h>

// Use the upper 24 bits to produce exactly representable floats in [0, 1).
static inline float uniform_sample(void* state) {
    uint32_t* s = state;
    *s = *s * UINT32_C(1664525) + UINT32_C(1013904223);
    return (float)(*s >> 8) * 0x1p-24f;
}

#endif
