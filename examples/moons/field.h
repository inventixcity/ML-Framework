#ifndef MOONS_FIELD_H
#define MOONS_FIELD_H

#include "network.h"

enum { SIDE = 64, CELLS = SIDE * SIDE, TRAIN = 48, POINT_COUNT = 64,
       FRAME_BYTES = CELLS + 4 * POINT_COUNT };
enum { USED = 1, HELD_OUT = 2, FLIP = 4, WRONG = 8 };

typedef struct {
    float xy[POINT_COUNT][2];
    float labels[POINT_COUNT];
    float left, top, dx, dy;
} Field;

void field_generate(Field* field, uint32_t* rng);
int field_evaluate(MemoryArena* arena, const Field* field, Network* net, int int8,
                   uint8_t frame[FRAME_BYTES]);
// Accumulates per-layer INT8 error over the grid cell centres, starting from zero.
int field_layer_error(MemoryArena* arena, const Field* field, Network* net,
                      LayerError errors[LAYERS]);

#endif
