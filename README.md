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

## Runtime

- `ml_core.h` defines a single-owner bump arena and dense row-major tensors with up to four dimensions. Allocations are 32-byte aligned. A checkpoint marks the offset to restore after a training step.
- `ml_autograd.h`, `ml_ops.h` and `ml_nn.h` expose reverse-topological backpropagation, broadcast addition, elementwise multiplication, matrix multiplication, activations and scalar losses.
- `ml_math.h` exposes scalar and runtime-dispatched GEMM, blocked/packed GEMM, INT8 quantization and FP16 conversion. Set `OPENMP=1` at build time for OpenMP in the blocked kernel.
- `ml_layer.h` implements FP32 affine layers and INT8 inference with per-channel or per-tensor weights. `ml_optim.h` provides SGD and gradient reset.
- `ml_io.h` saves and loads versioned weight files with shape validation and separate header and payload CRC32 checksums.
