#include "test.h"

int main(void) {
    const struct { const char* name; int (*run)(void); } tests[] = {
        {"operator gradients", test_gradients},
        {"weight I/O", test_io},
        {"INT8 round-trip", test_quantization},
        {"INT8 linear", test_int8_linear},
        {"arena", test_arena},
        {"arena peak", test_arena_peak},
        {"tensor", test_tensor},
        {"moons layer error", test_moons_layer_error},
    };
    int failed = 0;
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
        int ok = tests[i].run();
        printf("%s %s\n", ok ? "PASS" : "FAIL", tests[i].name);
        failed += !ok;
    }
    return failed != 0;
}
