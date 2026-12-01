#include "field.h"
#include "../random.h"
#include <float.h>
#include <math.h>
#include <string.h>

void field_generate(Field* field, uint32_t* rng) {
    float xmin = FLT_MAX, ymin = FLT_MAX, xmax = -FLT_MAX, ymax = -FLT_MAX;
    for (int i = 0; i < POINT_COUNT; i++) {
        int split_index = i < TRAIN ? i : i - TRAIN;
        int per_class = (i < TRAIN ? TRAIN : POINT_COUNT - TRAIN) / 2;
        int label = i % 2;
        float angle = (split_index / 2 + uniform_sample(rng)) * 3.14159265f / per_class;
        float x = cosf(angle), y = sinf(angle);
        if (label) {
            x = 1.0f - x;
            y = 0.5f - y;
        }
        x += 0.16f * (uniform_sample(rng) - 0.5f);
        y += 0.16f * (uniform_sample(rng) - 0.5f);
        field->xy[i][0] = x;
        field->xy[i][1] = y;
        field->labels[i] = (float)label;
        xmin = fminf(xmin, x); xmax = fmaxf(xmax, x);
        ymin = fminf(ymin, y); ymax = fmaxf(ymax, y);
    }
    field->dx = (xmax - xmin) / (SIDE - 6);
    field->dy = (ymax - ymin) / (SIDE - 6);
    field->left = xmin - 3 * field->dx;
    field->top = ymax + 3 * field->dy;
}

static void grid_row(const Field* field, int row, Tensor* x) {
    for (int col = 0; col < SIDE; col++) {
        x->data[2 * col] = field->left + (col + 0.5f) * field->dx;
        x->data[2 * col + 1] = field->top - (row + 0.5f) * field->dy;
    }
}

int field_evaluate(MemoryArena* arena, const Field* field, Network* net, int int8,
                   uint8_t frame[FRAME_BYTES]) {
    size_t mark = arena_checkpoint(arena);
    // One batch per grid row, followed by a batch at the exact sample coordinates.
    for (int row = 0; row <= SIDE; row++) {
        int points = row == SIDE;
        int count = points ? POINT_COUNT : SIDE;
        Tensor* x = tensor_create(arena, 2, (int[]){count, 2});
        if (!x) return 0;
        if (points) {
            memcpy(x->data, field->xy, sizeof(field->xy));
        } else {
            grid_row(field, row, x);
        }
        Tensor* p = int8 ? network_predict_int8(arena, net, x) : network_predict(arena, net, x);
        if (!p) return 0;
        for (int i = 0; i < count; i++) {
            if (!(p->data[i] >= 0 && p->data[i] <= 1)) return 0;
            if (points) {
                uint8_t* entry = frame + CELLS + 4 * i;
                entry[0] = (uint8_t)((field->xy[i][0] - field->left) / field->dx);
                entry[1] = (uint8_t)((field->top - field->xy[i][1]) / field->dy);
                entry[2] = (uint8_t)field->labels[i];
                int wrong = (p->data[i] >= 0.5f) != entry[2];
                entry[3] = USED | (i >= TRAIN ? HELD_OUT : 0) | (wrong ? WRONG : 0);
            } else {
                frame[row * SIDE + i] = (uint8_t)lround((double)p->data[i] * 255);
            }
        }
        arena_restore(arena, mark);
    }
    return 1;
}

int field_layer_error(MemoryArena* arena, const Field* field, Network* net,
                      LayerError errors[LAYERS]) {
    memset(errors, 0, LAYERS * sizeof(*errors));
    size_t mark = arena_checkpoint(arena);
    int ok = 1;
    for (int row = 0; ok && row < SIDE; row++) {
        Tensor* x = tensor_create(arena, 2, (int[]){SIDE, 2});
        if (x) grid_row(field, row, x);
        ok = x && network_layer_error(arena, net, x, errors);
        arena_restore(arena, mark);
    }
    return ok;
}
