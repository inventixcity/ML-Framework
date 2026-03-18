#include "../include/ml_autograd.h"

// Very simple dynamically sized array structure to hold the sorted nodes
typedef struct {
    Tensor** nodes;
    int count;
    int capacity;
    int overflowed;
} TopoSort;

static void build_topo(Tensor* v, TopoSort* topo) {
    if (!v || !topo || topo->overflowed) return;
    if (v->visited) return;
    
    v->visited = 1; // Mark as visited to prevent cycles
    
    for (int i = 0; i < v->num_parents; i++) {
        if (v->parents[i]) {
            build_topo(v->parents[i], topo);
        }
    }

    if (topo->count >= topo->capacity) {
        topo->overflowed = 1;
        return;
    }
    topo->nodes[topo->count++] = v;
}

void tensor_backward(MemoryArena* arena, Tensor* root) {
    if (!arena || !root || !root->requires_grad || !root->grad) return;

    size_t checkpoint = arena_checkpoint(arena);

    // Use the arena as a temporary scratchpad to hold sorted DAG nodes
    // This cap is intentionally explicit to preserve bounded memory behavior.
    const int max_nodes = 4096;
    Tensor** node_list = (Tensor**)arena_alloc(arena, max_nodes * sizeof(Tensor*));
    if (!node_list) {
        arena_restore(arena, checkpoint);
        return;
    }

    TopoSort topo = { node_list, 0, max_nodes, 0 };
    
    // Step 1: Build the topologically sorted graph
    build_topo(root, &topo);
    if (topo.overflowed) {
        for (int i = 0; i < topo.count; i++) {
            topo.nodes[i]->visited = 0;
        }
        arena_restore(arena, checkpoint);
        return;
    }

    // Step 2: Seed the root gradient to 1.0 (assuming it's a scalar loss)
    for (int i = 0; i < root->size; i++) {
        root->grad[i] = 1.0f;
    }

    // Step 3: Iterate backwards over the topological list and invoke backward functions
    for (int i = topo.count - 1; i >= 0; i--) {
        Tensor* t = topo.nodes[i];
        if (t->backward != NULL) {
            t->backward(t);
        }
    }

    // Since visited trackers are now polluted, zero them optionally here or on next pass.
    for (int i = 0; i < topo.count; i++) {
        topo.nodes[i]->visited = 0;
    }

    // Release temporary topo scratch allocation.
    arena_restore(arena, checkpoint);
}
