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

## About

cuSTL is a significant, header-only subset of the C++ STL for objects that live in
CUDAManagedHeap's managed heap. Its public namespace is `cu_stl`, and its
headers follow the standard library spelling:

```cpp
#include <cu_stl/vector>
#include <cu_stl/list>
#include <cu_stl/forward_list>
#include <cu_stl/deque>
#include <cu_stl/map>
#include <cu_stl/multimap>
#include <cu_stl/set>
#include <cu_stl/multiset>
#include <cu_stl/unordered_map>
#include <cu_stl/unordered_multimap>
#include <cu_stl/unordered_set>
#include <cu_stl/unordered_multiset>
#include <cu_stl/array>
#include <cu_stl/bitset>
#include <cu_stl/string>
#include <cu_stl/string_view>
#include <cu_stl/charconv>
#include <cu_stl/stack>
#include <cu_stl/queue>
#include <cu_stl/priority_queue>
#include <cu_stl/optional>
#include <cu_stl/variant>
#include <cu_stl/span>
#include <cu_stl/ranges>
#include <cu_stl/algorithm>
```

Containers and their nodes derive from `cu_managed::HostFallbackObject`. There is no
standard allocator template parameter: element and node storage is allocated
from the managed heap (through CUDAManagedHeap), not through a user-supplied
allocator.

Currently provided:

| Header | Type |
|---|---|
| `<cu_stl/vector>` | `cu_stl::vector<T>`, `cu_stl::vector<bool>`, `cu_stl::hash<vector<bool>>` |
| `<cu_stl/list>` | `cu_stl::list<T>` |
| `<cu_stl/forward_list>` | `cu_stl::forward_list<T>` |
| `<cu_stl/deque>` | `cu_stl::deque<T>` |
| `<cu_stl/map>` | `cu_stl::map<Key, T, Compare>`, `cu_stl::multimap<Key, T, Compare>` |
| `<cu_stl/set>` | `cu_stl::set<Key, Compare>`, `cu_stl::multiset<Key, Compare>` |
| `<cu_stl/unordered_map>` | `cu_stl::unordered_map<Key, T, Hash, KeyEqual>`, `cu_stl::unordered_multimap<Key, T, Hash, KeyEqual>` |
| `<cu_stl/unordered_set>` | `cu_stl::unordered_set<Key, Hash, KeyEqual>`, `cu_stl::unordered_multiset<Key, Hash, KeyEqual>` |
| `<cu_stl/array>` | `cu_stl::array<T, N>`, `get`, tuple protocol specializations, `to_array` |
| `<cu_stl/bitset>` | `cu_stl::bitset<N>`, `cu_stl::hash<bitset<N>>` |
| `<cu_stl/string>` | `cu_stl::basic_string<CharT, Traits>`, `string`, `wstring`, `u16string`, `u32string`, `u8string`; search family, `starts_with`/`ends_with`/`contains`, integer host/device `to_string` |
| `<cu_stl/string_view>` | `cu_stl::basic_string_view<CharT, Traits>`, `string_view`, `wstring_view`, `u16string_view`, `u32string_view`, `u8string_view` |
| `<cu_stl/charconv>` | `cu_stl::errc`, `to_chars_result`, `from_chars_result`, integer `to_chars`/`from_chars` with bases 2-36 (host/device); floating-point overloads are not implemented |
| `<cu_stl/optional>` | `cu_stl::optional<T>`, `nullopt`, `nullopt_t`, `make_optional` (host/device) |
| `<cu_stl/variant>` | `cu_stl::variant<Types...>`, `monostate`, `variant_size`, `variant_alternative`, `variant_npos`, `get`, `get_if`, `holds_alternative`, single-variant `visit`, `in_place_index`, `in_place_type`, `emplace` (host/device) |
| `<cu_stl/span>` | `cu_stl::span<T, Extent>`, `dynamic_extent` (host/device) |
| `<cu_stl/ranges>` | `ranges::begin/end/size/empty/data/distance`; `ranges::range`, `sized_range`, `view`, `borrowed_range`, `viewable_range`, `common_range`, range-category concepts, `sentinel_for`, `sized_sentinel_for`, and range type aliases; `views::all`, `views::iota`, `views::transform`, `views::filter`, `views::take`, `views::drop`, `views::reverse`; the view factories also accept lvalue ranges directly |
| `<cu_stl/stack>` | `cu_stl::stack<T, Container>` |
| `<cu_stl/queue>` | `cu_stl::queue<T, Container>`, `cu_stl::priority_queue<T, Container, Compare>` |
| `<cu_stl/algorithm>` | host-only `sort`, `stable_sort`, `partial_sort`, searching/bounds, copy/transform/fill/generate, remove/replace/reverse, `unique`, `partition`, `nth_element`, `rotate`, `merge`, `inplace_merge`, `shuffle`, `is_sorted`, search/set/permutation families, `clamp`/`minmax`, `copy_backward`, `for_each_n`; explicit device overloads for element-wise, replacement/reversal, compaction, count/predicate, search/bounds, element queries, comparison, and sort algorithms; serial `device_single_thread` overloads for the newer sequence/search/set/permutation algorithms |
| `<cu_stl/execution>` | device policies (`device_single_thread`, `device_scope<Group>`, `device_scratch`), host launch scope tags |
| `<cu_stl/cooperative>` | cooperative-kernel occupancy, scope-selected launch helpers |
| `<cu_stl/numeric>` | host/`device_single_thread` `accumulate`, `partial_sum`, `adjacent_difference`; host/device `iota`, `inner_product`, `reduce`, `inclusive_scan`, `exclusive_scan`, `transform_reduce`, `transform_inclusive_scan`, `transform_exclusive_scan`; host/device `gcd`, `lcm`, `midpoint` |
| `<cu_stl/iterator>` | iterator tags/traits, device-capable `iter_reference_t`, `reverse_iterator`, `move_iterator`, range access (`size`, `empty`, `data`), inserters, `advance`/`distance` |
| `<cu_stl/functional>` | comparison, arithmetic, logical and bitwise functors, `reference_wrapper`, `ref`/`cref`, `hash`, `invoke`, `invoke_r`, `not_fn`, `identity` |
| `<cu_stl/utility>`, `<cu_stl/tuple>` | `pair`, `tuple`, `move`/`forward`/`swap`, `exchange`, `as_const`, in-place tags, `apply`, `make_from_tuple`, `tuple_cat` |
| `<cu_stl/type_traits>`, `<cu_stl/initializer_list>` | standard type-trait aliases and the device-compatible initializer-list alias |

C++20 free `erase`/`erase_if` functions are provided for the sequence
containers and `basic_string`, on host and device. Additional classic
algorithms include `shift_left`, `shift_right`, `is_permutation`,
`lexicographical_compare`, `partition_copy`, `is_partitioned`, `swap_ranges`,
`sample`, `remove_copy*`, `replace_copy*`, and `reverse_copy`, with host and
`device_single_thread` overloads.

The unordered containers provide bucket-local iteration through
`local_iterator`/`const_local_iterator`, bucket-indexed `begin`/`end`, and
`bucket`/`bucket_size`/`max_bucket_count`. Cross-type unordered merge is
available for `unordered_map`/`unordered_multimap` and
`unordered_set`/`unordered_multiset` pairs, including different hash and
equality policies.

The paired types above are provided by the standard header; for example,
`<cu_stl/map>` provides both `map` and `multimap`, and `<cu_stl/queue>` provides
both `queue` and `priority_queue`. Sequence containers provide range
constructors, range `assign`, and range insertion; associative containers
provide range constructors and range insertion. Host-only initializer-list
overloads are provided where the standard offers them. Containers also
provide the standard value-comparison operators for the container types where
such comparisons are meaningful. Modern associative APIs include
`try_emplace`, `insert_or_assign`, hint insertion/emplacement, `value_comp`,
`extract`, node handles with mutable map keys, and `merge`. The spellings
`<cu_stl/multimap>`,
`<cu_stl/multiset>`, `<cu_stl/unordered_multimap>`,
`<cu_stl/unordered_multiset>`, and `<cu_stl/priority_queue>` remain available
as non-standard convenience headers.

Container operations are available in host and device code. Each owning
container serializes operations with a per-container lock. The default lock uses
system-scope atomics, so the containers can be used concurrently at operation
granularity from host threads and CUDA threads. A target that only contends from
one device can opt out of system-scope atomics with `CU_STL_DEVICE_SCOPE_LOCKS`;
the lock still serializes operations, but its atomics are coherent only within
one device. See the concurrency contract in the developer documentation. This is
**not** a lock-free STL and it does not make references or iterators safe to use
while another thread mutates the container. Algorithms
in `<cu_stl/algorithm>` have host overloads that operate directly on iterators
without acquiring container locks; device overloads use explicit execution
policies. Initializer-list constructors and insert overloads are host-only
because CUDA device code does not support `std::initializer_list`; the
`cu_stl::initializer_list` alias is provided for portable spelling. See
[Design notes](docs/design.md) for the concurrency contract, data-structure
details, and the feasibility discussion.

## Comparison with libcu++

libcu++ is NVIDIA's CUDA C++ Standard Library (part of CCCL). It is an opt-in,
incremental host/device subset of the C++ standard library plus CUDA-specific
extensions, and it does not provide an owning dynamic container library. cuSTL
supplies the managed-heap container and algorithm layer that libcu++ does not
cover; the two libraries are complementary rather than supersets.

| Area | cuSTL | libcu++ |
| --- | --- | --- |
| Owning dynamic containers | `vector`, `deque`, `list`, `forward_list`, ordered/unordered maps and sets, `string`, `stack`, `queue`, `priority_queue` | None |
| Fixed-size and non-owning containers | `array`, `bitset`, `span`, `string_view` | `array`, `inplace_vector`, `bitset`, `span`, `mdspan`, `string_view` |
| Standard utilities | `optional`, `variant`, `charconv`, `functional`, `tuple`, type traits, iterator utilities, and a small range/view layer | Broader: also `expected`, `bit`, `chrono`, `random`, `complex`, `ratio`, `source_location`, `memory`, and more |
| Algorithms and ranges | Host and device algorithms with explicit execution policies; includes `sort`, `stable_sort`, and `nth_element`; small view layer | Standard algorithms in newer CCCL, plus parallel GPU algorithms with `cuda::execution::gpu`; current docs still list `sort`, `stable_sort`, `nth_element`, `inplace_merge`, and `stable_partition` as unsupported; views are not implemented |
| Synchronization | Internal per-container lock only; system-scope atomics by default with a device-scope opt-out | Atomics with block/device/system scopes, barriers, latches, semaphores, fences, pipelines, and asynchronous copy |
| Memory model | Objects and containers live in CUDAManagedHeap's managed heap; host fallback and host-only builds supported | Standard/CUDA memory spaces; no managed-heap ownership layer |
| CUDA-specific facilities | Cooperative launch helpers, scope-selected execution policies, group algorithms, and device scratch management | PTX, TMA, memory-access properties, warp/thread-group utilities, and work stealing |

The libraries overlap mainly in standard utility headers such as `optional`,
`variant`, `span`, `string_view`, `charconv`, `tuple`, `functional`,
`type_traits`, `iterator`, and, in newer toolkits, `algorithm`. Shared header
names do not imply equal coverage: libcu++ provides range concepts and
`subrange` with limited range-algorithm support, while cuSTL provides a small
view layer.

libcu++ scope depends on the CUDA/CCCL version. In particular,
`<cuda/std/algorithm>` is documented as CCCL 3.2/CUDA 13.2 or newer, and
parallel GPU algorithms as CCCL 3.4/CUDA 13.4 or newer. cuSTL requires
CUDAManagedHeap 0.7.3. See the
[libcu++ documentation](https://nvidia.github.io/cccl/libcudacxx/) for its
current authoritative scope.

In short: libcu++ is the broader host/device standard-library and
CUDA-abstraction foundation; cuSTL is the managed-heap owning-container and
device-algorithm layer. Neither is a superset of the other.

## Development status

cuSTL is still in a prototyping and experimental phase. Its API, container
coverage, concurrency behavior, and packaging are subject to change, including
incompatible changes. It is not production-ready; use it for evaluation,
experiments, and prototypes rather than as a stable dependency.

The current version is 0.5.1. The host algorithm and numeric subsets are
available, and explicit device execution policies provide element-wise,
replacement/reversal, reduction, predicate, search, comparison, stable
compaction, and sorting algorithms; grid collectives use caller-provided
scratch. Device algorithm parallelism is based on CUDA's `cooperative_groups`
API. Element queries, device `inner_product`, device `reduce`, and device
`inclusive_scan`/`exclusive_scan` are available; generic device algorithms
accept forward iterators, `reverse` accepts bidirectional iterators, and
sorting remains random-access. `accumulate`, `partial_sum`, and
`adjacent_difference` are available on the device only with
`device_single_thread`; group-policy calls are rejected with a static_assert.
The newer sequence/search/set/permutation device algorithms are likewise
`device_single_thread`-only and reject group policies with a static_assert.

The current implementation adds container value comparisons, sequence range
constructor / `assign` / insertion APIs, list and forward-list member
algorithms, modern associative insertion, hint, node-handle, `extract`, and
`merge` APIs, `optional`, `variant`, and `span`, a ranges/views layer with
range concepts, callable utilities, and expanded string search and conversion
facilities. It also adds the C++20
container `erase`/`erase_if` free functions, the remaining classic algorithms,
integer `charconv`, `transform_reduce` and the transform scans, and the
device-capable `iter_reference_t` trait. Standard `<limits>`, `<numbers>`, and
standard iterator adaptors are used directly where they are device-usable; see
[Standard library interoperability](docs/standard-library-interop.md).

## Requirements

- CMake 3.20 or newer
- C++20 host and device code (CUDA 12.9 is the tested CUDA release)
- CUDAManagedHeap 0.7.3 installed as the CMake package `cu_managed`
- CUDA compute capability 7.0 or newer (CUDAManagedHeap requires system-scope
  atomics)
- CUDAManagedHeap's normal toolchain requirements, including relocatable device
  code (RDC)

## Building

Install CUDAManagedHeap 0.7.3 first. From its checkout:

```sh
cmake -S . -B build \
  -DCMAKE_INSTALL_PREFIX=/path/to/cu_managed/install
cmake --build build --target install
```

Then configure cuSTL with that prefix:

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/cu_managed/install
cmake --build build
ctest --test-dir build --output-on-failure
```

The repository includes presets for both supported CUDA compilers:

```sh
cmake --preset nvcc -DCMAKE_PREFIX_PATH=/path/to/cu_managed/install
cmake --build --preset nvcc
ctest --preset nvcc --output-on-failure

cmake --preset clang -DCMAKE_PREFIX_PATH=/path/to/cu_managed/install
cmake --build --preset clang
ctest --preset clang --output-on-failure
```

The `nvcc` preset uses g++ for host code and nvcc for CUDA, with g++ as the
CUDA host compiler, so host and device-link symbols share one ABI. The `clang`
preset uses Clang 20+ as both the C++ and CUDA compiler. C++20 and CUDA 12.9 are
the tested baseline.

The tests build device code on every build. At runtime, a test uses the managed
heap if a CUDA device with managed memory is available and otherwise exercises
the host container logic on CUDAManagedHeap's explicit host fallback. The device
tests skip cleanly when no GPU is present. The allocation split between
contiguous buffers and `Object` nodes is documented in
[Host fallback](docs/design.md#host-fallback).

For a CPU-only build without CUDA, use the host-only package and preset:

```sh
cmake --preset host
cmake --build --preset host
ctest --preset host --output-on-failure
```

`CU_STL_HOST_ONLY=ON` avoids the CUDA language and CUDAToolkit lookup and links
`cu_managed_host::host_only`. The host-only test subset covers the host
algorithm, header-structure, and host container-type tests; device tests are
not built in that mode.

The full suite has been run on an nVidia TITAN V (compute capability 7.0) with
CUDA 12.9 using both presets: all host and device tests passed, including the
host/device concurrency and cross-translation-unit device-link tests. The
concurrency suite exercises every owning container and the three adaptors on
both host and device, including the proxy containers and host/device concurrent
access to `unordered_map`. The complete nvcc test suite also passed
`compute-sanitizer --tool memcheck` with zero errors across all 16 test
binaries. The host-fallback test path is also covered by Valgrind with no
definite leaks. The default suite contains 168 GoogleTest cases across 16 test
binaries.

The opt-in stress and sanitizer tiers are documented in
[Testing tiers](docs/testing.md). The stress tier adds longer-running
multi-block, duplicate-key, hash-collision, mixed-operation, and host/device
ordered-container cases; the sanitizer tier runs the tests under
`compute-sanitizer`.

Device parallelism is built on CUDA's `cooperative_groups` API. Explicit
execution policies select a thread block, a thread-block tile, a coalesced
group, or a grid group; grid-scope collectives use the caller-provided scratch
buffer and a cooperative launch.

Tests use GoogleTest v1.18.0, fetched by URL with a pinned SHA-256. An optional
performance benchmark uses Google Benchmark v1.10.0, also pinned by SHA-256:

```sh
cmake -S . -B build-bench \
  -DCMAKE_PREFIX_PATH=/path/to/cu_managed/install \
  -DCU_STL_BUILD_TESTS=OFF \
  -DCU_STL_BUILD_BENCHMARKS=ON
cmake --build build-bench --target custl_benchmark
./build-bench/benchmarks/custl_benchmark
```

## Examples

[`examples/`](examples) separates 15 short host examples (each under 100 lines)
in [`examples/host/`](examples/host) from the device examples in
[`examples/device/`](examples/device). The host examples are introductory
sequential-container, associative-container, bit/text, and adaptor exercises,
plus a lazy range/view report and a typed-options example combining `variant`
and integer `charconv`. The device examples include host-prepared device
access, a pinned-stack variant of the vector example, a nested-container motif
search, a group-policy score-filtering example, a concurrency example
where 1024 threads append to one vector and the host sorts and verifies the
result, and the four-scope `gradebook_thread`/`tile`/`block`/`grid` and
`sieve_thread`/`tile`/`block`/`grid` families. The pinned-stack variant opts out
of system-scope container locks and uses device-scope atomics, so the kernel can
call the vector's methods directly on the CUDA-mapped host object. See the
[examples README](examples/README.md) for the
list, caveats, and run commands. CMake provides separate aggregate targets:
`cu_stl_examples_host`,
`cu_stl_examples_device`, and `cu_stl_examples`. The host examples use the
host `<cu_stl/algorithm>` subset where useful and otherwise operate directly
on the containers.

## Device linking

`cu_stl_configure()` calls CUDAManagedHeap's managed-object helper, which sets
`CUDA_SEPARABLE_COMPILATION ON` and applies the compiler-specific flags needed
for device-side `Object` allocation. Final targets that contain CUDA sources
are device-linked by CMake. cuSTL is header-only, so the final link belongs to
the consuming executable or shared library. The test suite includes a two-translation-unit device-link test that
fails if a device symbol from another CUDA translation unit is not resolved.

## CMake integration

```cmake
find_package(cu_stl 0.5.1 CONFIG REQUIRED)

add_executable(my_app main.cu)
target_link_libraries(my_app PRIVATE cu_stl::cu_stl)

# Generates the CUDAManagedHeap configuration, enables Object new/delete (RDC),
# and compiles CUDAManagedHeap's host API for this target. Extra arguments are
# forwarded to cu_managed_configure().
cu_stl_configure(my_app)
```

The container lock uses system-scope atomics by default. To use device-scope
atomics for one target, set its `CU_STL_DEVICE_SCOPE_LOCKS` target property before
`cu_stl_configure()`:

```cmake
cu_stl_set_device_scope_locks(my_app ON)
cu_stl_configure(my_app)
```

The `CU_STL_DEVICE_SCOPE_LOCKS` cache option selects the same scope for targets
that do not override it. All translation units in one program must agree. In a
host-only build the lock uses host atomics; there is no device-side atomic path.
See [Choosing a lock scope](docs/design.md#choosing-a-lock-scope) for the
measured tradeoff and guidance.

`cu_stl_configure()` is the convenience wrapper around
`cu_managed_configure()`, `cu_managed_enable_managed_objects()`, and
`cu_managed_enable_host_api()`. cuSTL itself only needs the managed-object mode.
If the rest of the application also expects CUDAManagedHeap's global device
`new`/`delete` replacement, additionally call
`cu_managed_enable_global_heap(my_app)`; that is independent of cuSTL.


### Matching another library's heap configuration

Heap layout parameters are compile-time settings, not runtime options selected
by `find_package()` or by `initHeap()`. cuSTL is an interface library and cannot
itself be configured; configure each consumer target through
`cu_stl_configure(target ...)`. Every argument after the target is forwarded to
`cu_managed_configure()`.

If the final device link also contains another library that uses CUDAManagedHeap
with non-default parameters, pass those same parameters to
`cu_stl_configure()`. For example, if another project uses this configuration:

```cmake
cu_stl_configure(my_app
    PAGESIZE 32768
    ACCESS_BLOCKS 8
    REGIONSIZE 16
    WASTEFACTOR 2
    MIN_CHUNK_SIZE 0x20
    DATA_ALIGNMENT 0x20
    RESET_FREED_PAGES ON
    LARGE_ALLOCATIONS ON
    USE_COALESCING ON)
```

Every target that compiles managed headers or contributes device code to the
final link must see the same generated `cu_managed::heap_config`. A mismatch is
normally rejected at link time by CUDAManagedHeap's configuration anchor; across
a shared-library boundary the runtime signature check in `initHeap()` is the
remaining guard. Two libraries with incompatible heap configurations cannot be
combined into one final device link; one must be reconfigured.

`cu_stl_configure(my_app)` with no arguments selects CUDAManagedHeap's defaults.
Do not use the no-argument form alongside a non-default library configuration.

Runtime `initHeap(memsize, maxmemsize)` only chooses the initial and maximum
arena sizes. The compile-time `heap_config` values must still match.

To run cuSTL's own test, example, or benchmark targets with another library's
configuration, pass the parameter list through the cache variable
`CU_STL_HEAP_PARAMETERS`:

```sh
cmake -S . -B build/another-project -DCMAKE_PREFIX_PATH=/path/to/cu_managed \
  -DCU_STL_HEAP_PARAMETERS='PAGESIZE;32768;ACCESS_BLOCKS;8;REGIONSIZE;16;WASTEFACTOR;2;MIN_CHUNK_SIZE;0x20;DATA_ALIGNMENT;0x20;RESET_FREED_PAGES;ON;LARGE_ALLOCATIONS;ON;USE_COALESCING;ON'
```

That variable affects only cuSTL's own targets; consumers still call
`cu_stl_configure()` explicitly.

## Using the containers

The managed heap must be initialized before constructing objects for device
use. A container object that is passed to a kernel must itself live in managed
memory. A normal stack object is host-only; the pinned-stack example is the
exception, because it uses a CUDA-mapped pinned stack with device-scope locks.
`new` on an `Object`-derived class uses the managed heap when one is active.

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
increment, is in [examples/device/vector.cu](examples/device/vector.cu).

A container allocated on the host stack is fine for host-only use. For a
device-visible object, use `new`, `cu_managed::make_host_unique<T>(...)`, or
another allocation mechanism that places the object in managed memory. A
container on a CUDA-mapped pinned stack can be device-visible when the target
opts into device-scope locks; see
[examples/device/vector_pinned_stack.cu](examples/device/vector_pinned_stack.cu).
Do not destroy the heap while container objects or iterators still reference it.

cuSTL itself does not use `std::unique_ptr` or `std::shared_ptr`. If you need a
smart pointer for a managed container or other managed data, use the managed
smart pointers from `<cu_managed/memory>` (for example
`cu_managed::make_host_unique`, `cu_managed::make_managed_shared`, and their
device-side counterparts). Host-owned managed objects are created with
`make_host_unique<T>(...)`; the returned pointer owns the object and the device
may use `get()` but does not own it.

## Deliberate limitations of this milestone

- No standard allocator parameter; all storage comes from the managed heap.
- No exceptions in device code: allocation failure traps. Host allocation
  failures throw `std::bad_alloc` through CUDAManagedHeap.
- References, pointers, `data()`, and iterators are not individually
  synchronized. Do not hold them across a mutation by another thread.
- Public operations are serialized; there is no parallel/readers-writer mode
  yet. The container lock uses system-scope atomics by default. A target can opt
  out to device-scope atomics with `CU_STL_DEVICE_SCOPE_LOCKS`; this is faster
  for device-only contention but is not coherent with host threads or other
  devices. The setting must be consistent across every translation unit in a
  program.
- `map` and `set` use a treap, giving expected `O(log n)` operations. They do
  not provide a worst-case complexity guarantee.
- Cross-type merge is available for `map`/`multimap`, `set`/`multiset`,
  `unordered_map`/`unordered_multimap`, and `unordered_set`/`unordered_multiset`,
  including different hash and equality policies.
- Most newer sequence/search/set/permutation device algorithms remain
  `device_single_thread`-only and reject group policies with a static_assert.
  The classic algorithms `is_partitioned`, `swap_ranges`, `replace_copy`,
  `replace_copy_if`, `reverse_copy`, `remove_copy`, `remove_copy_if`, and
  `partition_copy` have group-policy overloads; the compaction forms require
  `device_scratch`. `accumulate`, `partial_sum`, and `adjacent_difference`
  remain `device_single_thread`-only.
- `list::sort` and `forward_list::sort` use stable node-relinking merge sorts
  with `O(n log n)` worst-case cost. `nth_element` uses median-of-three
  quickselect with average linear cost; adversarial inputs can approach
  quadratic cost.
- cuSTL exposes device-capable implementations rather than host-only
  standard-library forwarding headers or aliases. Host-only forwarding
  wrappers for facilities such as timekeeping, randomness, type-erased
  callables, floating-point formatting, and string parsing are intentionally
  not provided.
- The utility layer retains deliberate gaps: `optional` lacks
  `bad_optional_access` and `value()` throws `std::out_of_range` on the host;
  ranges provide `all`, `iota`, `transform`, `filter`, `take`, `drop`, and
  `reverse` without pipeline adaptor composition. `filter` and `take` are
  forward-only views, `reverse` requires a bidirectional underlying range, and
  the range overloads operate on lvalue ranges rather than owning rvalue ranges.
  The concept layer covers the range-category, view, borrowed, common, sentinel,
  and iterator concepts listed in the `<cu_stl/ranges>` table entry, but not the
  complete C++20 concept hierarchy.
- `<cu_stl/variant>` stores alternatives inline and is device-capable, but it
  does not provide `bad_variant_access`, converting constructors between
  different variant types, multi-variant `visit`, or the full standard
  exception-safety model. Wrong-alternative access throws `std::out_of_range`
  on the host and traps on the device.
- Floating-point `charconv` overloads are not implemented. Integer
  `to_chars`/`from_chars` are device-capable, use `cu_stl::errc`, and support
  bases 2-36.
- Custom allocators and some less commonly used STL member functions are not
  implemented yet.
- `vector`, `list`, `forward_list`, `deque`, `map`, `multimap`, `set`,
  `multiset`, the unordered containers, `array`, `bitset`, `basic_string`,
  `vector<bool>`, and `basic_string_view` expose iterators and the common
  begin/end helpers. `forward_list` is forward-only. The unordered containers
  provide bucket-local iteration. Reverse and move iterators currently use
  cuSTL's adapters; standard `std::reverse_iterator` and `std::move_iterator`
  are also device-usable and are aliasing candidates.
- `basic_string` has no small-string optimization and no allocator. It allocates
  a managed character buffer for non-empty strings and is not ABI-compatible
  with `std::string`. `CharT` must be trivially copyable and trivially
  destructible.
- `deque` is a single managed ring buffer, not a block-map deque. Growth moves
  elements, so reallocation invalidates references and iterators; this is weaker
  than the reference-stability guarantee of `std::deque` at the two ends.
- `array` derives from `cu_managed::HostFallbackObject` and carries a lock, so it is not an
  aggregate like `std::array`. Exact-size brace construction is supported by a
  variadic constructor; `array<T, N> a{}` default-initializes the elements.
- `vector<bool>` uses bit-packed storage and proxy references/iterators.
  `string_view` is a non-owning, unlocked view; the referenced characters must
  outlive it and must not be mutated concurrently.
- The adaptors derive from `cu_managed::HostFallbackObject`. `stack` and `queue` delegate
  synchronization to their underlying container; `priority_queue` holds its own
  lock because a push or pop is a multi-step heap operation.
- There are no virtual functions. CUDA host and device vtables are not
  interchangeable.
- CUDAManagedHeap currently supports one process-global heap and one device per
  heap; cuSTL inherits that constraint.

## Future targets

The host algorithm and numeric subsets and the device algorithms are
implemented. Device element queries, `inner_product`, `reduce`, and
`inclusive_scan`/`exclusive_scan` are available; generic device algorithms
accept forward iterators, `reverse` accepts bidirectional iterators, and
sorting remains random-access. The exact-order `accumulate`, `partial_sum`, and
`adjacent_difference` operations have serial `device_single_thread` overloads;
group-policy calls are rejected by a static_assert. See the
[device algorithm notes](docs/device-algorithms.md#next-work).
Further possible targets include completion of the ranges concept hierarchy and
adaptor composition, and device-capable equivalents of currently absent
host-only facilities. See the [design notes](docs/design.md) for the concurrency
contract
before planning concurrent use of any container.

## Author

Christian Buchner is the author and maintainer of cuSTL.

### Author's Development Environment

* My development environment is currently Ubuntu 22.04 with the clang-22
  compiler and the CUDA 12.9 toolkit. I am using a powerful but somewhat dated
  nVidia Titan V GPU, which no longer supports CUDA 13. My development CPU is an
  Intel(R) Xeon(R) E3-1271 v3 with AVX/AVX2 support.

## License

cuSTL is licensed under the [MIT License](LICENSE). Copyright (C) 2026
Christian Buchner.

Contributions are accepted under the [Developer Certificate of Origin 1.1](CONTRIBUTING.md).
Every commit must be signed off; see [CONTRIBUTING.md](CONTRIBUTING.md) for the
full DCO text and instructions. Contributors retain copyright in their
contributions, and no separate CLA is required.

Third-party components retain their own licenses: CUDAManagedHeap is
MIT-licensed with its original ScatterAlloc notices, GoogleTest is
BSD-3-Clause, and Google Benchmark is Apache-2.0.

## Documentation

The documentation site is published at
<https://cbuchner1.github.io/cuSTL/>. It is built from the Markdown and Doxygen
comments in this repository and is not versioned yet. The GitHub Actions
documentation workflow builds the site on pull requests and uploads the HTML as
the `docs-html` artifact. Pushes to `main` automatically deploy the site to
GitHub Pages; GitHub Pages and the `CU_STL_DEPLOY_PAGES` Actions variable are
enabled. A scheduled job checks external links.

- [Published documentation](https://cbuchner1.github.io/cuSTL/)
- [Design notes and concurrency contract](docs/design.md)
- [Associative containers and custom keys](docs/associative-containers.md)
- [Algorithms](docs/algorithms.md)
- [Modern utility facilities](docs/modern-utilities.md)
- [Numeric algorithms](docs/numeric.md)
- [Device parallel algorithms](docs/device-algorithms.md)
- [Standard library interoperability](docs/standard-library-interop.md)
- [CUDAManagedHeap integration notes](docs/cudamanagedheap-integration.md)
- [Testing tiers](docs/testing.md)
- [CUDAManagedHeap 0.7.3 documentation](https://github.com/cbuchner1/CUDAManagedHeap)
