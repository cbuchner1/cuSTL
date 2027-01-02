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
tests skip cleanly when no GPU is present. The default unit suite contains 208
GoogleTest cases across 21 test binaries. The opt-in stress binary adds 5
cases. The host-only preset builds the host
algorithm, header-structure, and host container-type tests; device tests are not
built in that mode. The full verification record is in
[Verification status](design.md#verification-status).

When Python 3 is available, CTest also runs `test_lock_site_source_check`. It
verifies that every device-capable container lock-guard declaration is wrapped
in a warp-serialized lock invocation, that host-only lock guards use
`CU_STL_DETAIL_HOST_LOCKED`, that the return-containing device blocks use
`CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN` with the result type in parentheses,
that plain device warp-lock blocks contain no return, that a return wrapper is
the last statement of its function, and that every invocation is followed by a
braced block.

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
enabled. The `test_warp_serialization_device_scope` and
`test_pascal_locking_device_scope` targets exercise device-scope locks for
device-only same-warp coverage, and the pinned-stack example is built with
`CU_STL_DEVICE_SCOPE_LOCKS=1` and exercises the per-target device-scope lock
opt-out.

## Pascal (sm_61) validation

Owning containers support compute capability 6.0 and newer, with sm_61 as the
first runtime-validated Pascal target. The `pascal` preset pins
`CMAKE_CUDA_ARCHITECTURES=61`; it is the explicit path for an sm_61 build. On a
P4000 or another sm_61 device, configure, build, and run:

```sh
cmake --preset pascal \
  -DCMAKE_PREFIX_PATH="/path/to/cu_managed/install;/path/to/cu_launch/install"
cmake --build --preset pascal
ctest --preset pascal --output-on-failure
```

On a host with an installed sm_61 GPU, the `nvcc` and `clang` presets also
auto-select sm_61; the `pascal` preset is the explicit override.

The Pascal coverage includes the low-level `test_warp_serialization` and
targeted `test_pascal_locking` suites, their `_device_scope` variants,
`test_device_algorithms` (single-thread, block, coalesced, tile sizes 1, 2, 4,
8, 16, and 32, and cooperative grid scopes), `test_launch_plan`,
`test_concurrency`, the opt-in stress suite, and
`examples/device/concurrent_push_back`. The macro path is selected by
`__CUDA_ARCH__ < 700`; on sm_70+ and the host it compiles to the ordinary lock
scope, so an sm_61 build is not a Volta+ regression test. A compile-only sm_61
build can run on a GPU-less host, but the failure mode is a runtime deadlock;
the release gate requires an actual sm_61 run. The concurrency and Pascal test
targets have process timeouts so a deadlock fails instead of hanging CTest.
The nvcc and Clang 20.1.8/22.1.8/23.1.7 sm_61 builds have been validated,
including the 45-test device-algorithm suite. See
[Device parallel algorithms](device-algorithms.md) for the pre-Volta
coalesced-group limits. Return-containing container operations use
`CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN`, which runs the guarded block in a
lambda on pre-Volta and returns only after the lane loop; the lock-site source
check enforces that split.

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

The project's GitHub-hosted runners have no GPU, so device stress, device
sanitizer coverage, and sm_61 runtime validation require a GPU workstation or
a self-hosted GPU runner. The host portions can still run on a GPU-less
machine; device cases report as skipped. A GPU-less sm_61 build verifies
compilation only. The published documentation workflow does not run the C++
test tiers.
