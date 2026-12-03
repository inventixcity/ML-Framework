#ifndef ML_TEST_H
#define ML_TEST_H

#include <stdio.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
        return 0; \
    } \
} while (0)

int test_gradients(void);
int test_io(void);
int test_quantization(void);
int test_int8_linear(void);
int test_arena(void);
int test_arena_peak(void);
int test_tensor(void);
int test_moons_layer_error(void);

#endif
