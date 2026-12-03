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
    uint32_t seed, sweep_first, sweep_last;
    int epochs, checkpoints, sweep;
    const char* out;
} Options;

typedef struct {
    double train_ms;
    int grid_flips, point_flips, fp_correct, int8_correct;
    size_t arena_peak;
} Metrics;

typedef struct {
    MemoryArena arena;
    Network net;
    Metrics m;
    float* losses;
    LayerError errors[LAYERS];
    uint8_t fp32[FRAME_BYTES], int8[FRAME_BYTES], flips[CELLS];
} Run;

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

// Reads a decimal uint32 that ends at stop.
static int parse_u32(const char* text, char stop, uint32_t* n, const char** rest) {
    if (*text < '0' || *text > '9') return 0;
    errno = 0;
    char* end;
    unsigned long long v = strtoull(text, &end, 10);
    if (*end != stop || errno || v > UINT32_MAX) return 0;
    *n = (uint32_t)v;
    if (rest) *rest = end;
    return 1;
}

static int parse_options(Options* opts, int argc, char** argv) {
    int export_flags = 0;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) return 0;
        const char* value = argv[i + 1];
        uint32_t n;
        if (!strcmp(argv[i], "--out")) {
            if (!*value) return 0;
            opts->out = value;
            export_flags = 1;
        } else if (!strcmp(argv[i], "--sweep")) {
            const char* last;
            if (!parse_u32(value, ':', &opts->sweep_first, &last) ||
                !parse_u32(last + 1, '\0', &opts->sweep_last, NULL) ||
                opts->sweep_first > opts->sweep_last) return 0;
            opts->sweep = 1;
        } else if (!parse_u32(value, '\0', &n, NULL)) {
            return 0;
        } else if (!strcmp(argv[i], "--seed")) {
            opts->seed = n;
            export_flags = 1;
        } else if (!strcmp(argv[i], "--epochs") && n > 0 && n <= INT_MAX) {
            opts->epochs = (int)n;
        } else if (!strcmp(argv[i], "--checkpoints") && n >= 2 && n <= INT_MAX) {
            opts->checkpoints = (int)n;
            export_flags = 1;
        } else {
            return 0;
        }
    }
    if (opts->sweep) return !export_flags;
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
    size_t cap = 800 + (size_t)opts->checkpoints * 16 + LAYERS * 64;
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
    if (len > 0 && (size_t)len < cap) {
        len += snprintf(json + len, cap - (size_t)len, "],\"arena_peak_bytes\":%zu}\n", m->arena_peak);
    }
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

// Trains one seed and compares its final FP32 and INT8 classes. An export
// also writes every checkpoint frame, the loss beside it and per-layer error.
static int run_seed(Run* run, const Options* opts, uint32_t seed, int export) {
    // Aligned so the peak counts no leading padding and is the same every run.
    static _Alignas(ML_ALIGNMENT) unsigned char storage[256 * 1024];
    MemoryArena* arena = &run->arena;
    arena_init(arena, storage, sizeof(storage));
    uint32_t rng = seed;
    Field field;
    field_generate(&field, &rng);
    Network* net = &run->net;
    if (!network_init(arena, net, &rng)) return 0;
    Tensor* x = tensor_create(arena, 2, (int[]){TRAIN, 2});
    Tensor* y = tensor_create(arena, 2, (int[]){TRAIN, 1});
    if (!x || !y) return 0;
    memcpy(x->data, field.xy, (size_t)x->size * sizeof(float));
    memcpy(y->data, field.labels, (size_t)y->size * sizeof(float));

    Metrics* m = &run->m;
    *m = (Metrics){0};
    // Without frames, train straight from initialization to the last epoch.
    int checkpoints = export ? opts->checkpoints : 2;
    run->losses = NULL;
    if (export) {
        run->losses = arena_alloc(arena, (size_t)checkpoints * sizeof(float));
        if (!run->losses) return 0;
    }
    int previous = 0;
    char name[48];
    for (int i = 0; i < checkpoints; i++) {
        int epoch = (int)((int64_t)i * opts->epochs / (checkpoints - 1));
        double start = milliseconds();
        for (int step = previous; step < epoch; step++) {
            if (!network_train(arena, net, x, y)) return 0;
        }
        double end = milliseconds();
        if (start < 0 || end < start) return 0;
        m->train_ms += end - start;
        previous = epoch;
        if (!export && i < checkpoints - 1) continue;
        if (!field_evaluate(arena, &field, net, 0, run->fp32)) return 0;
        if (!export) continue;
        run->losses[i] = network_loss(arena, net, x, y);
        if (!isfinite(run->losses[i])) return 0;
        snprintf(name, sizeof(name), "frame_%02d.bin", i);
        if (!write_bytes(name, run->fp32, sizeof(run->fp32))) return 0;
    }
    if (!network_quantize(arena, net, x)) return 0;
    if (!field_evaluate(arena, &field, net, 1, run->int8)) return 0;
    compare_frames(run->fp32, run->int8, run->flips, m);
    if (!export) return 1;
    if (!field_layer_error(arena, &field, net, run->errors)) return 0;
    for (int i = 0; i < LAYERS; i++) {
        if (run->errors[i].count <= 0 || !isfinite(run->errors[i].max_abs) ||
            !isfinite(run->errors[i].sum_sq)) return 0;
    }
    m->arena_peak = arena_peak(arena);
    return 1;
}

static int produce(const Options* opts) {
    static Run run;
    if (!run_seed(&run, opts, opts->seed, 1)) return 0;
    if (!write_bytes("frame_int8.bin", run.int8, sizeof(run.int8)) ||
        !write_bytes("flips.bin", run.flips, sizeof(run.flips))) return 0;

    // A rerun with fewer checkpoints must retire the old trailing frames.
    char name[48];
    for (unsigned i = (unsigned)opts->checkpoints; ; i++) {
        snprintf(name, sizeof(name), "frame_%02u.bin", i);
        if (remove(name) != 0) {
            if (errno != ENOENT) { perror(name); return 0; }
            break;
        }
    }
    return write_metrics(opts, &run.net, &run.m, run.losses, run.errors);
}

// Every swept quantity is a small count, so a histogram gives the exact median
// of any number of seeds without storing them.
typedef struct {
    uint64_t hist[CELLS + 1];
    uint64_t n, sum;
    int max;
} Tally;

static void tally_add(Tally* t, int v) {
    t->hist[v]++;
    t->n++;
    t->sum += (uint64_t)v;
    if (v > t->max) t->max = v;
}

static double tally_median(const Tally* t) {
    uint64_t lo = (t->n - 1) / 2, hi = t->n / 2, seen = 0;
    double sum = 0;
    for (int v = 0; v <= CELLS; v++) {
        uint64_t next = seen + t->hist[v];
        if (lo >= seen && lo < next) sum += v;
        if (hi >= seen && hi < next) sum += v;
        seen = next;
    }
    return sum / 2;
}

static int sweep(const Options* opts) {
    static Run run;
    static Tally grid, point, fp_ok, int8_ok;
    const double held_out = POINT_COUNT - TRAIN;
    puts("seed,grid_flips,point_flips,fp32_test_acc,int8_test_acc");
    for (uint64_t seed = opts->sweep_first; seed <= opts->sweep_last; seed++) {
        if (!run_seed(&run, opts, (uint32_t)seed, 0)) {
            fprintf(stderr, "Seed %" PRIu64 " failed\n", seed);
            return 0;
        }
        const Metrics* m = &run.m;
        printf("%" PRIu64 ",%d,%d,%.6f,%.6f\n", seed, m->grid_flips, m->point_flips,
               m->fp_correct / held_out, m->int8_correct / held_out);
        tally_add(&grid, m->grid_flips);
        tally_add(&point, m->point_flips);
        tally_add(&fp_ok, m->fp_correct);
        tally_add(&int8_ok, m->int8_correct);
    }
    double n = (double)grid.n;
    printf("mean,%.3f,%.3f,%.6f,%.6f\n", grid.sum / n, point.sum / n,
           fp_ok.sum / n / held_out, int8_ok.sum / n / held_out);
    printf("median,%.3f,%.3f,%.6f,%.6f\n", tally_median(&grid), tally_median(&point),
           tally_median(&fp_ok) / held_out, tally_median(&int8_ok) / held_out);
    printf("max,%.3f,%.3f,%.6f,%.6f\n", (double)grid.max, (double)point.max,
           fp_ok.max / held_out, int8_ok.max / held_out);
    return fflush(stdout) == 0 && !ferror(stdout);
}

int main(int argc, char** argv) {
    Options opts = {.seed = 20261130, .epochs = 1500, .checkpoints = 8, .out = "out"};
    if (!parse_options(&opts, argc, argv)) {
        fprintf(stderr, "Usage: moons [--seed UINT32] [--epochs E] [--checkpoints 2..E+1] [--out DIR]\n"
                        "       moons --sweep FIRST:LAST [--epochs E]\n");
        return 2;
    }
    if (opts.sweep) return sweep(&opts) ? 0 : 1;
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
