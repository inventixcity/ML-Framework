# ML Frame

A C11 library for dense tensor operations, reverse-mode autograd and quantized inference.
Public interfaces live in `include/`, implementations in `src/` and the dependency-free C test runner in `tests/`.

## Build

Use GNU make, GCC or Clang, and a POSIX shell with standard utilities (Git Bash on MinGW).
Run `make` to build `build/libmlframe.a`. Applications include headers from `include/`
and link the archive followed by `-lm`. Use `make test` to build and run the suite.
`make clean` removes generated binaries and objects. Clean before changing compilers or build flags.

```sh
make CC=gcc
make test CC=gcc
make clean
make test CC=clang
```

The default build includes runtime-dispatched AVX2/FMA on x86 and NEON on targets that expose it.
`SIMD=scalar` omits these kernels. `SIMD=avx2` requests the x86 build and retains the runtime CPU check.
Set `ML_MATMUL_BACKEND=scalar` to select scalar inference in a SIMD build.

## XOR

`make examples` builds the training demos under `build/`. Run `build/xor` for a
2-by-8-by-1 network with ReLU, sigmoid and full-batch SGD. It prints the initial MSE
and the loss every 300 updates. `make test` also checks convergence at step 1500.

## Two-moons profile export

```sh
make examples
./build/moons --seed 20261130 --epochs 1500 --checkpoints 8 --out out/
```

These are the defaults. The seed is an unsigned 32-bit integer. Choose at least
two checkpoints and at most one more than the number of epochs. The producer
creates the output directory under an existing parent. Use a dedicated directory.
On a shorter rerun it removes trailing frames. It publishes `metrics.json` last.
An interrupted process can leave a `.moons-writing` directory. Remove that
directory after the process has exited to retry the export.

A seeded 32-bit generator supplies the angle jitter, coordinate noise and initial
weights. Each split samples both arcs, with 48 training points and 16 held out.
A 2-by-16-by-16-by-1 classifier trains on the 48 points with full-batch SGD, MSE,
ReLU hidden layers and a sigmoid output. Checkpoint `i` records the weights after
`floor(i * epochs / (checkpoints - 1))` updates, including initialization and the
final FP32 weights.

Each linear layer uses the library's per-output-channel symmetric INT8 weight
quantization. Calibration uses the final FP32 input and preactivation ranges on
the training points. Inference uses quantized inputs, INT32 biases, integer dot
products and requantization at each layer. Hidden ReLUs clamp at the output zero
point. The final logit is dequantized for the sigmoid. The class threshold is
`p >= 0.5` for both paths.

| File | Bytes | Contents |
| --- | ---: | --- |
| `frame_00.bin` through the last numbered checkpoint | 4352 each | FP32 probability grid followed by the point table |
| `frame_int8.bin` | 4352 | Final INT8 grid and point table |
| `flips.bin` | 4096 | Row-major mask, 1 where the final FP32 and INT8 classes differ, 0 elsewhere |
| `metrics.json` | variable | Run configuration, timing, measured accuracy, flip counts, weight storage, `loss`: the training-set MSE at each numbered frame, per-layer INT8 error in `layers`, and `arena_peak_bytes`: the highest offset the 256 KiB arena reached |

Frame fields use single bytes. Offsets 0 through 4095 are the 64-by-64 grid,
left to right and top to bottom, with one byte per cell centre, `round(255 * p)`.
The field spans the point bounds with a three-cell margin on each axis. The
remaining 256 bytes are 64 records of `x, y, label, flags`. Coordinates are cell
indices, and predictions for flags are evaluated at the original sample positions.
The low flag bits are 0 = used, 1 = held out, 2 = class flip in the INT8 frame,
and 3 = misclassified by this frame. All 64 slots are used. Empty slots in the
format are four zero bytes. The VM can load a frame at 0x6000, placing the point
table at 0x7000.

The JSON records `seed`, `epochs`, `checkpoints`, `params`, `train_ms`,
`fp32_test_acc`, `int8_test_acc`, `grid_flips`, `point_flips`,
`weights_bytes_fp32`, `weights_bytes_int8`, `compiler` and `backend`.
Accuracies are fractions of the 16 held-out points. Point flips cover all 64
points. Parameter count includes biases. FP32 storage counts weights and biases.
INT8 storage counts weight bytes, INT32 biases and one FP32 scale and INT8 zero
point per output channel. Both counts exclude activation metadata, structures,
padding and scratch space. Identical inputs on the same build and backend
reproduce the frames, mask and predictions. `train_ms` measures elapsed training
time, excluding evaluation and file I/O, and varies between runs.

`layers` holds one object per linear layer, input side first, with
`max_abs_error` and `rms_error`. Both compare the dequantized INT8 output of
that layer, before the hidden ReLU clamp, with the FP32 preactivation at the
4096 grid cell centres. Each path runs end to end from the same inputs, so a
layer's error includes what earlier quantized layers passed on. Calibration
covers only the training points, so cells in the margin can saturate and set
the maximum well above the RMS. Identical inputs on
the same build and backend reproduce these values.

### Seed sweep

`--sweep FIRST:LAST` trains every seed in the inclusive range with the same
`--epochs` and writes nothing to disk. It prints one CSV row per seed, then
`mean`, `median` and `max` rows over the per-seed rows. A median over an even
number of seeds averages the middle two. The columns match the fields of the
same names in `metrics.json`, and a seed's row equals that seed's export at the
same epoch count. `--sweep` cannot be combined with `--seed`, `--checkpoints`
or `--out`.

```console
$ ./build/moons --sweep 20261124:20261130
seed,grid_flips,point_flips,fp32_test_acc,int8_test_acc
20261124,21,0,1.000000,1.000000
20261125,104,0,1.000000,1.000000
20261126,29,0,1.000000,1.000000
20261127,28,0,1.000000,1.000000
20261128,32,0,1.000000,1.000000
20261129,23,0,1.000000,1.000000
20261130,34,0,1.000000,1.000000
mean,38.714,0.000,1.000000,1.000000
median,29.000,0.000,1.000000,1.000000
max,104.000,0.000,1.000000,1.000000
```

The counts above come from a GCC build with the AVX2 backend. Other compilers
and backends can round differently and move a few grid cells.

## Runtime

- `ml_core.h` defines a single-owner bump arena and dense row-major tensors with up to four dimensions. Allocations are 32-byte aligned. A checkpoint marks the offset to restore after a training step.
- `ml_autograd.h`, `ml_ops.h` and `ml_nn.h` expose reverse-topological backpropagation, broadcast addition, elementwise multiplication, matrix multiplication, activations and scalar losses.
- `ml_math.h` exposes scalar and runtime-dispatched GEMM, blocked/packed GEMM, INT8 quantization and FP16 conversion. Set `OPENMP=1` at build time for OpenMP in the blocked kernel.
- `ml_layer.h` implements FP32 affine layers and INT8 inference with per-channel or per-tensor weights. `ml_optim.h` provides SGD and gradient reset.
- `ml_io.h` saves and loads versioned weight files with shape validation and separate header and payload CRC32 checksums.
