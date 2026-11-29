#include "test.h"
#include "ml_io.h"
#include <string.h>

static int toggle_byte(const char* path, long offset, int origin) {
    FILE* fp = fopen(path, "r+b");
    CHECK(fp && fseek(fp, offset, origin) == 0);
    int byte = fgetc(fp);
    CHECK(byte != EOF && fseek(fp, -1, SEEK_CUR) == 0);
    CHECK(fputc(byte ^ 0x01, fp) != EOF);
    CHECK(fclose(fp) == 0);
    return 1;
}

int test_io(void) {
    const char* path = "build/test-weights.bin";
    unsigned char storage[2048];
    MemoryArena arena;
    arena_init(&arena, storage, sizeof(storage));
    Tensor* params[] = {tensor_create(&arena, 2, (int[]){2, 3}),
                        tensor_create(&arena, 1, (int[]){3})};
    CHECK(params[0] && params[1]);
    const float weights[] = {0.25f, -2.0f, 1.0f, 100.0f, 8.5f, 0.0f};
    const float bias[] = {-0.125f, 7.0f, 0.25f};
    memcpy(params[0]->data, weights, sizeof(weights));
    memcpy(params[1]->data, bias, sizeof(bias));
    CHECK(io_save_weights(path, params, 2) == 0);
    memset(params[0]->data, 0, sizeof(weights));
    memset(params[1]->data, 0, sizeof(bias));
    CHECK(io_load_weights(path, params, 2) == 0);
    CHECK(memcmp(params[0]->data, weights, sizeof(weights)) == 0);
    CHECK(memcmp(params[1]->data, bias, sizeof(bias)) == 0);

    CHECK(toggle_byte(path, 28, SEEK_SET));
    CHECK(io_load_weights(path, params, 2) != 0);
    CHECK(toggle_byte(path, 28, SEEK_SET));
    CHECK(toggle_byte(path, -1, SEEK_END));
    params[0]->data[0] = 42.0f;
    CHECK(io_load_weights(path, params, 2) != 0);
    CHECK(params[0]->data[0] == 42.0f);
    CHECK(memcmp(params[1]->data, bias, sizeof(bias)) == 0);
    CHECK(remove(path) == 0);
    return 1;
}
