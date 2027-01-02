## cuSTL – STL subset for CUDA & CPU using a managed heap

<p align="center">
  <img src="images/cuSTL.png" alt="cuSTL logo" width="512">
</p>

<p align="center">
  cuSTL is an independent project and is not affiliated with nVidia or
  sponsored by nVidia.
</p>

<p align="center">
  <a href="https://cbuchner1.github.io/cuSTL/"><strong>Developer documentation</strong></a>
</p>

## Motivation

I have waited almost 20 years for a decent version of the Standard Template
Library to become available for CUDA. I am done waiting.

## Overview

cuSTL is a significant, header-only subset of the C++ STL for objects that live in
cuManaged's managed heap. Its public namespace is `cu_stl`, and its headers
follow the standard library spelling. Containers and their nodes derive from
`cu_managed::HostFallbackObject`. There is no standard allocator template
parameter: element and node storage is allocated from the managed heap (through
cuManaged), not through a user-supplied allocator.

## What cuSTL provides

- Owning containers: `vector`, `vector<bool>`, `deque`, `list`, `forward_list`,
  `map`/`multimap`, `set`/`multiset`, the four `unordered` containers,
  `basic_string`, `array`, `bitset`, `stack`, `queue`, and `priority_queue`.
- Host and device algorithms and numeric operations, including explicit device
  execution policies, cooperative launch helpers, and group-policy classic
  algorithms.
- Device-capable utilities: `optional`, `variant`, `span`, `string_view`,
  integer `charconv`, a ranges/views layer, callable utilities, `tuple`, and
  type-trait and iterator helpers.
- Operation-granularity container locking. The lock uses system-scope atomics by
  default; a target can opt out to device-scope atomics for device-only
  contention.
- cuManaged integration for managed object storage, host fallback, and
  host-only builds.

See the [feature overview](docs/feature-overview.md) for the full header and type
inventory, detailed API notes, and current implementation coverage.

## Comparison with libcu++

libcu++ is NVIDIA's CUDA C++ Standard Library (part of CCCL). It is an opt-in,
incremental host/device subset of the C++ standard library plus CUDA-specific
extensions, and it does not provide an owning dynamic container library. cuSTL
supplies the managed-heap container and algorithm layer that libcu++ does not
cover; the two libraries are complementary rather than supersets.

See [Comparison with libcu++](docs/standard-library-interop.md#comparison-with-libcu)
for the detailed scope table, header overlap, and version-dependent guidance.

## Status and requirements

cuSTL is still in a prototyping and experimental phase. Its API, container
coverage, concurrency behavior, and packaging are subject to change, including
incompatible changes. It is not production-ready; use it for evaluation,
experiments, and prototypes rather than as a stable dependency.

The current version is 0.5.4. See
[Implementation status](docs/design.md#implementation-status) for current
algorithm coverage and
[Verification status](docs/design.md#verification-status) for the verification
record.

Requirements:

- CMake 3.20 or newer; CMake 4.5 or newer when Clang is used with CUDA 13.x
- C++20 host and device code (CUDA 12.9 is the tested CUDA release)
- cuManaged 0.7.7 installed as the CMake package `cu_managed`
- cuLaunch 0.2.1 installed as the CMake package `cu_launch`
- CUDA compute capability 6.0 or newer for owning containers and device
  algorithms. sm_61 is the first runtime-validated Pascal target; sm_60 shares
  the same pre-Volta code path. Device algorithms are validated on sm_61 for
  single-thread, block, coalesced, thread-block tile sizes 1, 2, 4, 8, 16, and
  32, and cooperative grid scopes. See
  [Device parallel algorithms](docs/device-algorithms.md) for the remaining
  pre-Volta coalesced-group limits.
- Clang 20+ when Clang is the CUDA compiler; Clang 22+ with CUDA 13.x
- cuManaged's normal toolchain requirements, including relocatable device
  code (RDC)

On sm_60/sm_61, cuSTL serializes each container critical section at warp level
to avoid the pre-Volta same-warp lock deadlock. This does not make direct
same-warp use of `cu_managed::system_mutex` safe; that restriction remains in
cuManaged. Callbacks invoked by cuSTL while a container lock is held must not
use warp- or block-collective operations. See
[Concurrency contract](docs/design.md#concurrency-contract).

## Building

By default, a top-level source build prefers installed packages and fetches
pinned cuManaged/cuLaunch revisions only when they are missing. Set
`-DCU_STL_FETCH_DEPS=OFF` to require installed packages, or `ON` to enable the
fallback when cuSTL is included as a subproject. The cache variables
`CU_STL_CU_MANAGED_REVISION` and `CU_STL_CU_LAUNCH_REVISION` pin the fetched
release tags (`v0.7.7` and `v0.2.1` by default); use `FETCHCONTENT_SOURCE_DIR_*` for offline/local checkouts. Host-only
fallback configures the cuManaged repository root with
`CU_MANAGED_HOST_ONLY=ON`, so no `SOURCE_SUBDIR host` is needed.

You can instead install cuManaged 0.7.7 and cuLaunch 0.2.1 first. From their
checkouts:

```sh
cmake -S /path/to/cuManaged -B cuda-managed-build \
  -DCMAKE_INSTALL_PREFIX=/path/to/cu_managed/install
cmake --build cuda-managed-build --target install

cmake -S /path/to/cuLaunch -B cu-launch-build \
  -DCMAKE_INSTALL_PREFIX=/path/to/cu_launch/install
cmake --build cu-launch-build --target install
```

Then configure cuSTL with both prefixes:

```sh
cmake -S . -B build \
  -DCMAKE_PREFIX_PATH="/path/to/cu_managed/install;/path/to/cu_launch/install"
cmake --build build
ctest --test-dir build --output-on-failure
```

The repository includes presets for both supported CUDA compilers:

```sh
cmake --preset nvcc -DCMAKE_PREFIX_PATH="/path/to/cu_managed/install;/path/to/cu_launch/install"
cmake --build --preset nvcc
ctest --preset nvcc --output-on-failure

cmake --preset clang -DCMAKE_PREFIX_PATH="/path/to/cu_managed/install;/path/to/cu_launch/install"
cmake --build --preset clang
ctest --preset clang --output-on-failure
```

The `nvcc` preset uses g++ for host code and nvcc for CUDA, with g++ as the
CUDA host compiler, so host and device-link symbols share one ABI. The `clang`
preset uses Clang 20+ as both the C++ and CUDA compiler. C++20 and CUDA 12.9 are
the tested baseline. The `nvcc` and `clang` presets leave
`CMAKE_CUDA_ARCHITECTURES` unset: a top-level configure detects the installed
NVIDIA GPUs and selects every architecture supported by both the CUDA Toolkit
and cuSTL (compute capability 6.0 or newer). If detection is unavailable, the
build is cross-compiling, or no compatible GPU is found, the portable fallback
is 70 for CUDA 12.x and 75 for CUDA 13.x. Explicit `CMAKE_CUDA_ARCHITECTURES`
(including CMake's `native` value) and the `CUDAARCHS` environment variable
always win; detection is top-level only. The `pascal` preset pins sm_61 for
Pascal validation:

```sh
cmake --preset pascal -DCMAKE_PREFIX_PATH="/path/to/cu_managed/install;/path/to/cu_launch/install"
cmake --build --preset pascal
ctest --preset pascal --output-on-failure
```

For a CPU-only build without CUDA, install the host-only cuManaged and
cuLaunch packages and use the host preset:

```sh
cmake --preset host \
  -DCMAKE_PREFIX_PATH="/path/to/cu_managed_host/install;/path/to/cu_launch_host/install"
cmake --build --preset host
ctest --preset host --output-on-failure
```

`CU_STL_HOST_ONLY=ON` avoids the CUDA language and CUDAToolkit lookup and links
`cu_managed_host::host_only` and the host-mode `cu_launch::cu_launch` target.
The host-only test subset covers the host
algorithm, header-structure, and host container-type tests; device tests are not
built in that mode.

Testing tiers, sanitizer targets, and the optional benchmark are documented in
[Testing tiers](docs/testing.md). The verification record is in
[Verification status](docs/design.md#verification-status).

## Quick start

The managed heap must be initialized before constructing objects for device
use. A container object passed to a kernel must itself live in managed memory. A
normal stack object is host-only; the pinned-stack example is the exception,
because it uses a CUDA-mapped pinned stack with device-scope locks.

```cpp
#include <cu_managed/host.hpp>
#include <cu_managed/object.cuh>

#include <cooperative_groups.h>
#include <cu_stl/cooperative>
#include <cu_stl/execution>
#include <cu_stl/numeric>
#include <cu_stl/vector>

__global__ void initialize(cu_stl::vector<int>* values)
{
  auto policy =
      cu_stl::execution::device(cooperative_groups::this_thread_block());
  cu_stl::iota(policy, values->begin(), values->end(), 0);
}

// Host side, after cu_managed::host::initHeap():
auto values = cu_managed::make_host_unique<cu_stl::vector<int>>();
values->resize(8);
cu_stl::launch<cu_stl::execution::block_scope>(
    initialize, dim3(1), dim3(8), values.get());
```

The complete runnable version, including error handling and the follow-up
increment, is in [examples/device/vector.cu](examples/device/vector.cu). For
host fallback, managed smart pointers, and allocation rules, see the
[cuManaged integration notes](docs/cumanaged-integration.md).

## Examples

The [`examples/`](examples) tree contains 15 short host examples under
[`examples/host/`](examples/host) and device examples under
[`examples/device/`](examples/device). The host examples cover sequential and
associative containers, bitsets, text and adaptors, ranges, `variant`/`charconv`,
and other introductory use cases. The device examples cover host-prepared
device access, nested-container search, device execution policies, a concurrency
example, a group-policy score-filtering example, and the pinned-stack
device-scope case. See the [examples README](examples/README.md) for the
complete list, caveats, and run commands. CMake provides the aggregate targets
`cu_stl_examples_host`, `cu_stl_examples_device`, and `cu_stl_examples`.

## CMake integration

```cmake
find_package(cu_stl 0.5.4 CONFIG REQUIRED)

add_executable(my_app main.cu)
target_link_libraries(my_app PRIVATE cu_stl::cu_stl)

# Generates the cuManaged configuration, enables Object new/delete (RDC),
# and compiles cuManaged's host API for this target. Extra arguments are
# forwarded to cu_managed_configure().
cu_stl_configure(my_app)
```

`cu_stl_configure()` is the convenience wrapper around
`cu_managed_configure()`, `cu_managed_enable_managed_objects()`, and
`cu_managed_enable_host_api()`. See the
[cuManaged integration notes](docs/cumanaged-integration.md) for
heap layout parameters, device linking, managed ownership helpers, and the
global device `new`/`delete` replacement.

The container lock uses system-scope atomics by default. See
[Choosing a lock scope](docs/design.md#choosing-a-lock-scope) for the per-target
device-scope opt-out and its safety and performance tradeoff.

The installed cuSTL package reports the validated minimum compute capability as
`CU_STL_CONTAINER_MIN_COMPUTE_CAPABILITY=60` and
`CU_STL_COOPERATIVE_MIN_COMPUTE_CAPABILITY=60`. The pre-Volta algorithm
validation covers the scopes described in
[Device parallel algorithms](docs/device-algorithms.md); NVIDIA's general
coalesced-group API remains documented for sm_70+.

## Known limitations

cuSTL is deliberately not a complete C++ STL implementation. The main gaps are:

- No standard allocator parameter; all storage uses the managed heap.
- Device exceptions are not supported; device allocation and validation failures
  trap.
- Container operations are locked individually; references and iterators are not
  protected across a concurrent mutation.
- Owning containers and device algorithms support compute capability 6.0 and
  newer, with sm_61 as the first runtime-validated Pascal target; sm_60 shares
  the same code path but has not been runtime-validated. The device-algorithm
  suite passes on sm_61 for single-thread, block, coalesced, thread-block tile
  sizes 1, 2, 4, 8, 16, and 32, and cooperative grid scopes. NVIDIA specifies
  the general coalesced-group API for sm_70+ (independent thread scheduling);
  cuSTL forms coalesced groups only at warp-uniform points, so user-created
  coalesced groups formed under divergence and match-based partitioning
  (`match_any`, `match_all`, `labeled_partition`, `binary_partition`) remain
  outside the pre-Volta guarantee. On pre-Volta devices, direct same-warp use
  of `cu_managed::system_mutex` by user code remains unsupported.
- The utility and range layers have deliberate gaps: simplified `optional` and
  `variant` semantics, integer-only `charconv`, a small view layer, and no
  host-only forwarding wrappers.
- Some container implementations differ from the standard: treap-based ordered
  containers, a ring-buffer `deque`, no small-string optimization, and a
  non-aggregate `array`.
- cuManaged currently supports one process-global heap and one device per
  heap.

See [Limitations](docs/limitations.md) for the full list.

## Future work

See [Future targets](docs/design.md#future-targets) in the design notes.
Remaining candidates include:

- single-pass input/output iterator support;
- completion of the ranges concept hierarchy and adaptor composition;
- group-policy overloads for the remaining device algorithms;
- device-capable equivalents of remaining feasible host-only facilities.

## Documentation

The documentation site is published at
<https://cbuchner1.github.io/cuSTL/>. It is built from the Markdown and Doxygen
comments in this repository and is not versioned yet. The GitHub Actions
documentation workflow builds the site on pull requests and uploads the HTML as
the `docs-html` artifact. Pushes to `main` automatically deploy the site to
GitHub Pages; GitHub Pages and the `CU_STL_DEPLOY_PAGES` Actions variable are
enabled. A scheduled job checks external links.

- [Published documentation](https://cbuchner1.github.io/cuSTL/)
- [Feature overview](docs/feature-overview.md)
- [Limitations](docs/limitations.md)
- [Design notes and concurrency contract](docs/design.md)
- [Associative containers and custom keys](docs/associative-containers.md)
- [Algorithms](docs/algorithms.md)
- [Modern utility facilities](docs/modern-utilities.md)
- [Numeric algorithms](docs/numeric.md)
- [Device parallel algorithms](docs/device-algorithms.md)
- [Standard library interoperability](docs/standard-library-interop.md)
- [cuManaged integration notes](docs/cumanaged-integration.md)
- [Testing tiers](docs/testing.md)
- [cuManaged 0.7.7 documentation](https://github.com/cbuchner1/cuManaged)

## Author

Christian Buchner is the author and maintainer of cuSTL. The maintainer's
reference development environment is documented in
[CONTRIBUTING.md](CONTRIBUTING.md#reference-development-environment).

## License

cuSTL is licensed under the [MIT License](LICENSE). Copyright (C) 2026
Christian Buchner.

Contributions are accepted under the [Developer Certificate of Origin 1.1](CONTRIBUTING.md).
Every commit must be signed off; see [CONTRIBUTING.md](CONTRIBUTING.md) for the
full DCO text and instructions. Contributors retain copyright in their
contributions, and no separate CLA is required.

Third-party components retain their own licenses: cuManaged is
MIT-licensed with its original ScatterAlloc notices, GoogleTest is
BSD-3-Clause, and Google Benchmark is Apache-2.0.
