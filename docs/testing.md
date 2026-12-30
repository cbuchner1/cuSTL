# Testing tiers

cuSTL separates fast correctness tests from longer-running concurrency
verification.

## Unit tier

The default CTest suite contains the fast host/device correctness and
concurrency smoke tests. It is labeled `unit` and runs with the normal build:

```sh
cmake --preset nvcc -DCMAKE_PREFIX_PATH=/path/to/cu_managed/install
cmake --build --preset nvcc
ctest --preset nvcc --output-on-failure
```

The tests build device code on every build. At runtime, a test uses the managed
heap if a CUDA device with managed memory is available and otherwise exercises
the host container logic on cuManaged's explicit host fallback. Device
tests skip cleanly when no GPU is present. The default suite contains 168
GoogleTest cases across 16 test binaries. The host-only preset builds the host
algorithm, header-structure, and host container-type tests; device tests are not
built in that mode. The full verification record is in
[Verification status](design.md#verification-status).

## Stress tier

The stress tier is opt-in because it is longer-running and scheduling-sensitive:

```sh
cmake -S . -B build/stress \
  -DCU_STL_BUILD_TESTS=ON \
  -DCU_STL_BUILD_STRESS_TESTS=ON \
  -DCMAKE_PREFIX_PATH=/path/to/cu_managed/install
cmake --build build/stress -j2
ctest --test-dir build/stress -L stress --output-on-failure
```

The stress binary adds five cases:

- multi-block CUDA `push_back` contention with 4×256 threads;
- duplicate-key contention across all associative containers;
- hash-collision pressure using a deliberately constant hasher;
- mixed concurrent insert/erase/find/copy/reserve/rehash on an unordered map;
- concurrent host/device insertion into ordered map/set/multimap/multiset.

`CU_STL_STRESS_REPETITIONS` controls the repetition count. The default is 3; a
scheduled or soak run can use a larger value:

```sh
CU_STL_STRESS_REPETITIONS=32 ctest --test-dir build/stress -L stress --output-on-failure
```

Device stress cases skip when no managed heap is active. They therefore do not
exercise CUDA threads on a machine without a GPU.

The host/device ordered-container stress case raises `cudaLimitStackSize` to
16 KiB. The ordered containers use recursive treap split/merge operations, so
deep device-side trees can exceed the default device stack. Applications that
build larger ordered trees in device kernels may need to raise the same limit.

The test targets keep system-scope locks so the host/device concurrency cases
remain valid even if the project-wide `CU_STL_DEVICE_SCOPE_LOCKS` option is
enabled. The pinned-stack example is built with `CU_STL_DEVICE_SCOPE_LOCKS=1`
and exercises the per-target device-scope lock opt-out.

## Sanitizer tier

When `compute-sanitizer` is available in the CUDA toolkit, the tests define an
opt-in target that runs the test binaries under memcheck:

```sh
cmake --build build/stress --target cu_stl_check_sanitizers
```

The target covers all default tests plus the stress binary when
`CU_STL_BUILD_STRESS_TESTS=ON`. It uses the `compute-sanitizer` found alongside
the configured CUDA compiler.

A matching opt-in target runs the same binaries under racecheck:

```sh
cmake --build build/stress --target cu_stl_check_racecheck
```

Memcheck is a memory-error check, not a complete race detector. Device-side
racecheck primarily targets shared-memory hazards and is not a substitute for
the container-lock contract or host-side stress testing.

## CPU compiler sanitizers

For a separate AddressSanitizer/UndefinedBehaviorSanitizer build of the
host-only tests, use the `host-sanitize` preset or set
`CU_STL_ENABLE_CPU_SANITIZERS=ON` together with `CU_STL_HOST_ONLY=ON`:

```sh
cmake --preset host-sanitize
cmake --build --preset host-sanitize
ctest --preset host-sanitize
```

This builds CPU C++ targets with `-fsanitize=address,undefined` and requires
GCC or Clang. It is distinct from the run-time Valgrind tier below and from the
CUDA compute-sanitizer targets.

## CPU Valgrind tier

For CPU-only host coverage, when `valgrind` is available CMake also defines an
opt-in target that runs the host test binaries under Valgrind memcheck:

```sh
cmake --build build --target cu_stl_check_cpu_memcheck
```

It covers `test_algorithm`, `test_headers`, and `test_host_types`, and fails on
definite leaks or memory errors. It is complementary to the CUDA
compute-sanitizer targets and is not part of the default CTest run.

## Benchmark

An optional performance benchmark uses Google Benchmark v1.10.0, pinned by
SHA-256. Build and run it with:

```sh
cmake -S . -B build-bench \
  -DCMAKE_PREFIX_PATH=/path/to/cu_managed/install \
  -DCU_STL_BUILD_TESTS=OFF \
  -DCU_STL_BUILD_BENCHMARKS=ON
cmake --build build-bench --target custl_benchmark
./build-bench/benchmarks/custl_benchmark
```

The optional launch-overhead benchmark compares the standard and prepared
paths for all scope tags:

```sh
cmake --build build-bench --target custl_launch_benchmark
./build-bench/benchmarks/custl_launch_benchmark [iterations]
```

## CI note

The project's GitHub-hosted runners have no GPU, so device stress and device
sanitizer coverage require a GPU workstation or a self-hosted GPU runner. The
host portions can still run on a GPU-less machine; device cases report as
skipped. The published documentation workflow does not run the C++ test tiers.
