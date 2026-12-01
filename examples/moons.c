#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "moons/field.h"
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#include <windows.h>
#define make_dir(path) _mkdir(path)
#define enter_dir(path) _chdir(path)
#define remove_dir(path) _rmdir(path)
#else
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#define make_dir(path) mkdir(path, 0777)
#define enter_dir(path) chdir(path)
#define remove_dir(path) rmdir(path)
#endif

typedef struct {
    uint32_t seed;
    int epochs, checkpoints;
    const char* out;
} Options;

typedef struct {
    double train_ms;
    int grid_flips, point_flips, fp_correct, int8_correct;
} Metrics;

static double milliseconds(void) {
#ifdef _WIN32
    LARGE_INTEGER ticks, hz;
    if (!QueryPerformanceFrequency(&hz) || !QueryPerformanceCounter(&ticks)) return -1;
    return 1000.0 * (double)ticks.QuadPart / (double)hz.QuadPart;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return -1;
    return 1000.0 * (double)ts.tv_sec + 1e-6 * ts.tv_nsec;
#endif
}

static int parse_options(Options* opts, int argc, char** argv) {
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) return 0;
        const char* value = argv[i + 1];
        if (!strcmp(argv[i], "--out")) {
            if (!*value) return 0;
            opts->out = value;
            continue;
        }
        if (*value < '0' || *value > '9') return 0;
        errno = 0;
        char* end;
        unsigned long long n = strtoull(value, &end, 10);
        if (*end || errno || n > UINT32_MAX) return 0;
        if (!strcmp(argv[i], "--seed")) opts->seed = (uint32_t)n;
        else if (!strcmp(argv[i], "--epochs") && n > 0 && n <= INT_MAX) opts->epochs = (int)n;
        else if (!strcmp(argv[i], "--checkpoints") && n >= 2 && n <= INT_MAX) opts->checkpoints = (int)n;
        else return 0;
    }
    return opts->checkpoints - 1 <= opts->epochs;
}

static int write_bytes(const char* path, const void* data, size_t size) {
    FILE* fp = fopen(path, "wb");
    if (!fp) { perror(path); return 0; }
    int ok = fwrite(data, 1, size, fp) == size;
    if (fclose(fp) != 0) ok = 0;
    if (!ok) perror(path);
    return ok;
}

static void compare_frames(const uint8_t* fp32, uint8_t* int8, uint8_t* flips, Metrics* m) {
    for (int i = 0; i < CELLS; i++) {
        flips[i] = (fp32[i] >= 128) != (int8[i] >= 128);
        m->grid_flips += flips[i];
    }
    for (int i = 0; i < POINT_COUNT; i++) {
        int pos = CELLS + 4 * i + 3;
        if ((fp32[pos] ^ int8[pos]) & WRONG) {
            int8[pos] |= FLIP;
            m->point_flips++;
        }
        if (fp32[pos] & HELD_OUT) {
            m->fp_correct += !(fp32[pos] & WRONG);
            m->int8_correct += !(int8[pos] & WRONG);
        }
    }
}

static int write_metrics(const Options* opts, const Network* net, const Metrics* m,
                         const float* losses, const LayerError* errors) {
    int weights = 0, channels = 0;
    for (int i = 0; i < LAYERS; i++) {
        weights += net->layers[i]->weights->size;
        channels += net->quantized[i]->out_features;
    }
    int params = weights + channels;
    size_t int8_bytes = weights * sizeof(int8_t) +
        channels * (sizeof(int32_t) + sizeof(int8_t) + sizeof(float));
    MlMatmulBackend backend = ml_matmul_last_backend();
    const char* name = backend == ML_MATMUL_BACKEND_AVX2_FMA ? "avx2" : ml_matmul_backend_name(backend);
    if (backend == ML_MATMUL_BACKEND_CBLAS) {
        fprintf(stderr, "Select scalar, avx2 or neon with ML_MATMUL_BACKEND for profile export.\n");
        return 0;
    }
#if defined(__clang__)
    const char* compiler = "clang";
    int major = __clang_major__, minor = __clang_minor__, patch = __clang_patchlevel__;
#else
    const char* compiler = "gcc";
    int major = __GNUC__, minor = __GNUC_MINOR__, patch = __GNUC_PATCHLEVEL__;
#endif
    size_t cap = 768 + (size_t)opts->checkpoints * 16 + LAYERS * 64;
    char* json = malloc(cap);
    if (!json) return 0;
    int len = snprintf(json, cap,
        "{\"seed\":%" PRIu32 ",\"epochs\":%d,\"checkpoints\":%d,\"params\":%d,"
        "\"train_ms\":%.3f,\"fp32_test_acc\":%.6f,\"int8_test_acc\":%.6f,"
        "\"grid_flips\":%d,\"point_flips\":%d,\"weights_bytes_fp32\":%zu,"
        "\"weights_bytes_int8\":%zu,\"compiler\":\"%s %d.%d.%d\",\"backend\":\"%s\",\"loss\":[",
        opts->seed, opts->epochs, opts->checkpoints, params, m->train_ms,
        (double)m->fp_correct / (POINT_COUNT - TRAIN), (double)m->int8_correct / (POINT_COUNT - TRAIN),
        m->grid_flips, m->point_flips, params * sizeof(float), int8_bytes,
        compiler, major, minor, patch, name);
    // One training-set MSE per exported frame, in frame order.
    for (int i = 0; len > 0 && (size_t)len < cap && i < opts->checkpoints; i++) {
        len += snprintf(json + len, cap - (size_t)len, "%s%.6f", i ? "," : "", losses[i]);
    }
    // Grid-wide error of each dequantized INT8 layer output against FP32.
    for (int i = 0; len > 0 && (size_t)len < cap && i < LAYERS; i++) {
        len += snprintf(json + len, cap - (size_t)len, "%s{\"max_abs_error\":%.6f,\"rms_error\":%.6f}",
                        i ? "," : "],\"layers\":[", errors[i].max_abs,
                        sqrt(errors[i].sum_sq / errors[i].count));
    }
    if (len > 0 && (size_t)len < cap) len += snprintf(json + len, cap - (size_t)len, "]}\n");
    int ok = len > 0 && (size_t)len < cap &&
             write_bytes(".moons-writing/metrics.json", json, (size_t)len);
    if (ok && rename(".moons-writing/metrics.json", "metrics.json") != 0) {
        perror("metrics.json");
        ok = 0;
    }
    if (ok) fputs(json, stdout);
    free(json);
    return ok;
}

static int produce(const Options* opts) {
    static unsigned char storage[256 * 1024];
    MemoryArena arena;
    arena_init(&arena, storage, sizeof(storage));
    uint32_t rng = opts->seed;
    Field field;
    field_generate(&field, &rng);
    Network net;
    if (!network_init(&arena, &net, &rng)) return 0;
    Tensor* x = tensor_create(&arena, 2, (int[]){TRAIN, 2});
    Tensor* y = tensor_create(&arena, 2, (int[]){TRAIN, 1});
    if (!x || !y) return 0;
    memcpy(x->data, field.xy, (size_t)x->size * sizeof(float));
    memcpy(y->data, field.labels, (size_t)y->size * sizeof(float));

    Metrics m = {0};
    float* losses = arena_alloc(&arena, (size_t)opts->checkpoints * sizeof(float));
    if (!losses) return 0;
    uint8_t fp32[FRAME_BYTES], int8[FRAME_BYTES], flips[CELLS];
    int previous = 0;
    char name[48];
    for (int i = 0; i < opts->checkpoints; i++) {
        int epoch = (int)((int64_t)i * opts->epochs / (opts->checkpoints - 1));
        double start = milliseconds();
        for (int step = previous; step < epoch; step++) {
            if (!network_train(&arena, &net, x, y)) return 0;
        }
        double end = milliseconds();
        if (start < 0 || end < start) return 0;
        m.train_ms += end - start;
        previous = epoch;
        losses[i] = network_loss(&arena, &net, x, y);
        if (!isfinite(losses[i])) return 0;
        if (!field_evaluate(&arena, &field, &net, 0, fp32)) return 0;
        snprintf(name, sizeof(name), "frame_%02d.bin", i);
        if (!write_bytes(name, fp32, sizeof(fp32))) return 0;
    }
    if (!network_quantize(&arena, &net, x)) return 0;
    if (!field_evaluate(&arena, &field, &net, 1, int8)) return 0;
    compare_frames(fp32, int8, flips, &m);
    LayerError errors[LAYERS];
    if (!field_layer_error(&arena, &field, &net, errors)) return 0;
    for (int i = 0; i < LAYERS; i++) {
        if (errors[i].count <= 0 || !isfinite(errors[i].max_abs) ||
            !isfinite(errors[i].sum_sq)) return 0;
    }
    if (!write_bytes("frame_int8.bin", int8, sizeof(int8)) ||
        !write_bytes("flips.bin", flips, sizeof(flips))) return 0;

    // A rerun with fewer checkpoints must retire the old trailing frames.
    for (unsigned i = (unsigned)opts->checkpoints; ; i++) {
        snprintf(name, sizeof(name), "frame_%02u.bin", i);
        if (remove(name) != 0) {
            if (errno != ENOENT) { perror(name); return 0; }
            break;
        }
    }
    return write_metrics(opts, &net, &m, losses, errors);
}

int main(int argc, char** argv) {
    Options opts = {20261130, 1500, 8, "out"};
    if (!parse_options(&opts, argc, argv)) {
        fprintf(stderr, "Usage: moons [--seed UINT32] [--epochs E] [--checkpoints 2..E+1] [--out DIR]\n");
        return 2;
    }
    if ((make_dir(opts.out) != 0 && errno != EEXIST) || enter_dir(opts.out) != 0) {
        perror(opts.out);
        return 1;
    }
    if (make_dir(".moons-writing") != 0) { perror(".moons-writing"); return 1; }
    int ok = remove("metrics.json") == 0 || errno == ENOENT;
    if (ok) ok = produce(&opts);
    remove(".moons-writing/metrics.json");
    if (remove_dir(".moons-writing") != 0) { perror(".moons-writing"); return 1; }
    if (!ok) fprintf(stderr, "Moons export failed in %s\n", opts.out);
    return ok ? 0 : 1;
}
