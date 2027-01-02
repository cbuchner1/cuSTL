# Design notes

## Scope

The [standard library interoperability](standard-library-interop.md) page
records which standard facilities are device-usable on both supported
toolchains and which implementations cuSTL must provide itself.

cuSTL is an STL-shaped library for objects that live in cuManaged's
managed heap. It implements `vector`, `vector<bool>`, `list`, `forward_list`,
`deque`, `map`, `multimap`, `set`, `multiset`, the four `unordered` containers,
`array`, `bitset`, `basic_string`/`string`, `string_view`, the adaptors
`stack`, `queue`, and `priority_queue`, `optional`, `variant`, `span`, a
ranges/views layer, host algorithm and numeric subsets, and explicit
cooperative device algorithms, with
a C++20 baseline and CUDA 12.9. It builds with either nvcc or Clang as the CUDA
compiler. Owning containers and their nodes derive from
`cu_managed::HostFallbackObject`; `string_view` is a non-owning view. There are no standard
allocator template parameters: the managed heap is the storage policy, as
requested for this project.

The headers deliberately use the STL spelling (`<cu_stl/vector>`, and so on) and
the public namespace is `cu_stl`.

### Header structure

The multi-component standard headers follow the C++ layout:

- `<cu_stl/map>` provides `map` and `multimap`;
- `<cu_stl/set>` provides `set` and `multiset`;
- `<cu_stl/unordered_map>` provides `unordered_map` and `unordered_multimap`;
- `<cu_stl/unordered_set>` provides `unordered_set` and `unordered_multiset`;
- `<cu_stl/queue>` provides `queue` and `priority_queue`.

Implementation helpers use the `cu_stl::detail` namespace and live in
`include/cu_stl/detail/*.hpp`. Device-algorithm partitioning and reduction
mechanics are in `detail/device_algorithm.hpp`; cooperative-launch mechanics
are in `detail/cooperative_launch.hpp`. Public headers remain the API facade.

`<cu_stl/multimap>`, `<cu_stl/multiset>`, `<cu_stl/unordered_multimap>`,
`<cu_stl/unordered_multiset>`, and `<cu_stl/priority_queue>` also exist as
non-standard convenience headers. Numeric operations (`accumulate`, `iota`,
`reduce`, `inclusive_scan`, `exclusive_scan`, and the other numeric functions)
live in `<cu_stl/numeric>`, not in `<cu_stl/algorithm>`; scalar `min`/`max`
live in `<cu_stl/algorithm>`, not in `<cu_stl/utility>`. `<cu_stl/execution>`
and `<cu_stl/cooperative>` are cuSTL device extensions, not standard headers.
Host-only standard-library forwarding headers are intentionally not provided;
cuSTL exposes facilities that are implemented for device use. See
[Modern utility facilities](modern-utilities.md).

`array`, `pair`, and `tuple` also provide the `std::tuple_size` and
`std::tuple_element` specializations needed for standard structured bindings.

## Verdict on the original plan

**Feasible as implemented**

- Container objects can be allocated with `Object`'s class-specific `new` and
  live in managed memory.
- Element and node storage can be allocated on either side: host paths use the
  host heap API, device paths use device-side heap allocation.
- Container methods can be compiled for host and device and called from both.
- Multiple host threads and multiple CUDA threads can mutate the same container
  safely when the container serializes its public operations. The first
  implementation does exactly that with a per-container lock; system-scope
  atomics are the default, and a target may opt out to device-scope atomics.
- A concurrent reader can take a consistent snapshot by copying the container.
  The copy constructor locks the source for the duration of the copy.

**Not feasible without changing the STL contract**

- Arbitrary concurrent access through references and iterators. Every standard
  container returns references, pointers, or iterators. Those objects outlive
  the call that produced them, so the container cannot hold a lock while the
  caller uses them. `data()`, `operator[]`, `find()`, `begin()`, and iterator
  traversal are therefore not safe against a concurrent mutation. Making them
  safe would require proxying/handles, atomics per element, hazard pointers, or
  a non-STL API.
- True parallel structural mutation of the same container. A `vector` or
  `deque` reallocation changes element addresses, a list insert changes
  neighboring links, a tree rotation changes several pointers, and a heap sift
  rewrites a path of elements. Fine-grained parallel mutation would require a
  different concurrency algorithm and usually different semantics.
- General custom allocators. Storage must be usable from both host and device;
  a normal `std::allocator` is host-only and cuManaged's own
  `cu_managed::stl_allocator` is also host-only. cuSTL therefore fixes the
  managed heap as its allocation policy.
- C++ exceptions on the device. Device allocation failure traps; host
  allocation/construction failure throws as usual.
- Virtual dispatch across the host/device boundary. cuSTL containers have no
  virtual functions; CUDA host and device vtables are separate objects.
- A portable, standard C++ concurrency guarantee for the lock itself. The
  default lock depends on CUDA system-scope atomics and concurrent
  managed-memory access. cuManaged already makes that requirement for its
  own heap metadata.

**Practical recommendation**

Keep the current serialized contract. It is honest, simple to reason about, and
gives correct concurrent writes from CUDA threads and from host threads. Use a
copy/snapshot for concurrent reads, or arrange execution phases with external
synchronization. If parallelism becomes the bottleneck, add dedicated
concurrent algorithms or a snapshot/`with_lock` API rather than trying to make
the ordinary STL reference/iterator interface safe after the call returns.

## Concurrency contract

The default configuration (`CU_STL_DEVICE_SCOPE_LOCKS=0`) serializes every
public container method, on both sides. Each owning container (`vector`,
`vector<bool>`, `list`, `forward_list`, `deque`, `map`, `multimap`, `set`,
`multiset`, the four unordered containers, `array`, `bitset`, `basic_string`,
and `priority_queue`) has a `cu_stl::detail::mutex` member; container state is
protected by it. `stack` and `queue` delegate to their underlying container.
`priority_queue` also has its own lock because its push/pop operations perform
several element accesses as one logical operation. `string_view` is non-owning
and does not lock.

The mutex word lives in the container object, which is usually in managed
memory. By default `cu_stl::detail::mutex` aliases `cu_managed::system_mutex`
from cuManaged 0.7.7. That mutex uses `std::atomic_ref` on the host and
`cuda::atomic_ref` with `cuda::thread_scope_system` on the device. Host
contenders call `std::this_thread::yield()`; device contenders use a short
`__nanosleep` backoff on sm_70+ and a bounded `clock64()` spin on sm_60/sm_61.

What is safe in the default configuration:

- Concurrent calls to methods on the same container, including `push_back`,
  `insert`, `erase`, `operator[]` invocation, `clear`, `size`, `copy`, move, and
  destruction when the caller has exclusive ownership.
- A host thread mutating a container while a CUDA kernel mutates the same
  container through its public methods.
- Concurrent mutation from several CUDA threads, serialized by the lock.
- A concurrent reader copying the container via its copy constructor; the copy
  holds the source lock and therefore observes a consistent state.

What is not safe:

- Concurrent mutation while a caller uses a reference, pointer, `data()`, or
  iterator obtained earlier (including via `begin()`, `find()`, `operator[]`,
  or `at()`).
- Concurrent iteration over the same container without external
  synchronization.
- Using a host-stack container through a device pointer. The pinned-stack
  example is the deliberate exception: it runs on a CUDA-mapped pinned stack and
  opts into device-scope locks, and the host and device phases do not overlap.
- Calling a blocking CUDA API (for example `cudaDeviceSynchronize`) while an
  internal lock could be held. cuSTL never does this inside an operation, but
  an application that blocks while a GPU thread waits for the lock can stall or
  deadlock itself.

The lock is a spin lock and is not fair. A host thread that is descheduled while
holding it stalls a GPU thread waiting on it, and a GPU thread that is
preempted/L2-resident stalls a host thread. This is acceptable for correctness
and for short critical sections, but it is not a throughput or latency
guarantee. If a CUDA kernel traps while holding the lock, the container can
remain locked; after a kernel trap the CUDA context is already in an error
state, so do not reuse the container.

### Pre-Volta same-warp serialization

On sm_60 and sm_61, lanes of a warp share a program counter and an active mask.
If one lane holds the container lock while another lane of the same warp spins
in `lock()`, the holder cannot run and release the lock; the warp deadlocks.
System-scope atomics are available on Pascal but do not provide independent
thread scheduling.

cuSTL wraps every device-capable container lock site (549 of the 573 sites) in
an internal macro from `include/cu_stl/detail/pascal_warp_serialization.hpp`,
which is included by `detail/synchronization.hpp`. Of those, 404 critical
sections return from the enclosing function and use
`CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN`; the remaining 145 use
`CU_STL_DETAIL_PASCAL_WARP_LOCKED`. On the pre-Volta device pass the plain
macro adds a warp-uniform lane loop around the complete lock-guard lifetime: it
snapshots the active lanes at the call site and activates one lane per
iteration. That lane constructs the guard, executes the critical section, and
releases the lock before the next lane is activated. The per-container lock is
unchanged and still provides inter-warp, host-thread, and multi-device
exclusion.

The return wrapper keeps the same lane loop but runs the guarded block in a
lambda and returns from a single exit after the loop. That avoids a ptxas/LLVM
rewrite of a return inside the lane loop that hangs on sm_60/sm_61; it was
observed with Clang 23 for member functions that return values. The lambda is
typed with the enclosing function's return type, passed as the macro's first
argument, so a reference result stays a reference and a value result is copied
while the lock is still held.

The remaining 24 lock sites are in `__host__`-only methods, which are never
device-executed. They use the plain `CU_STL_DETAIL_HOST_LOCKED` guard scope
instead, so a compiler that parses host-only methods during its device pass
does not see device intrinsics in them.

On sm_70+ and during the host compilation pass both macros expand to the
original lock-guard if scope and discard the return type. No warp loop, ballot,
lambda, or added memory ordering is emitted, so the wrappers add no code to
Volta+ or host builds.

The Pascal container contract has these limits:

- It applies to cuSTL's own owning-container operations. Direct same-warp use of
  `cu_managed::system_mutex` by application code remains unsupported, as
  documented by cuManaged.
- User callbacks that cuSTL invokes while a container lock is held (comparators,
  hashers, allocators, and similar operations) must not use warp-collective or
  block-collective primitives. Only one lane is active inside the guarded
  block.
- The wrapper is an internal implementation detail. Applications must not use
  the `CU_STL_DETAIL_PASCAL_*` macros directly and must still treat references
  and iterators as unsafe across concurrent mutation.
- Returning critical sections are supported through
  `CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN` and are covered by dedicated tests.
  Device-capable blocks that use the plain macro must not contain a return;
  `test_lock_site_source_check` enforces that and requires a return wrapper to
  be the last statement of its function. The return wrapper handles the lvalue
  reference and value results used by cuSTL containers; no container operation
  returns an rvalue reference. The pre-Volta lane predicate is an opaque
  noinline device call. Together with the single-exit return wrapper it keeps
  ptxas and LLVM from rewriting the lane loop into the hanging branch-out form.
  Neither detail is emitted on sm_70+ or the host. Container code does not use
  `break`, `continue`, or `goto` that would bind to the internal lane loop.
- The pre-Volta branch is selected by `__CUDA_ARCH__ < 700`, so sm_60 receives
  the same implementation as sm_61. sm_61 is the first runtime-validated Pascal
  target; sm_60 shares the code path but requires separate runtime validation.
- The device algorithms are also validated on sm_61 for single-thread, block,
  coalesced, thread-block tile sizes 1, 2, 4, 8, 16, and 32, and cooperative
  grid scopes. The algorithms construct coalesced groups only at warp-uniform
  points, so the pre-Volta active mask matches the intended group; grid
  cooperative launch is supported from sm_60. NVIDIA specifies the general
  coalesced-group API for sm_70+ (independent thread scheduling), so user-created
  coalesced groups formed under divergence and match-based partitioning remain
  outside the pre-Volta guarantee.
- `CU_STL_DEVICE_SCOPE_LOCKS=1` keeps its device-only atomic scope and host
  coherence limits. On sm_60/sm_61 that lock uses a bounded `clock64()` spin
  instead of `__nanosleep`, and the same warp wrapper applies.

### Device-scope opt-out

When the only contention is among threads on one device, define
`CU_STL_DEVICE_SCOPE_LOCKS=1` to replace the system-scope lock with a
cuSTL-local lock that uses `cuda::thread_scope_device` on the device and
`std::atomic_ref` on the host. Locking is still performed; only the atomic scope
changes. The device-side lock is faster where supported, but it is not coherent
with host threads or with other devices. Host and device phases must not access
the same container concurrently, and a container must not be shared concurrently
between devices. Ordinary host/device synchronization boundaries still apply.
The warp-serialized critical-section wrapper is independent of the lock scope,
so device-scope builds receive the same pre-Volta protection while retaining
the host/device coherence restriction.

A target can select the device-scope lock through CMake:

```cmake
cu_stl_set_device_scope_locks(my_app ON)  # call before cu_stl_configure()
cu_stl_configure(my_app)
```

The `CU_STL_DEVICE_SCOPE_LOCKS` target property is the underlying switch, and
the cache option of the same name provides the project-wide default. Callers
that do not use `cu_stl_configure()` can define
`CU_STL_DEVICE_SCOPE_LOCKS=1` directly. The setting must be identical in every
translation unit of a program. A per-target override is safe only when the
target is a separate final program, as with the pinned-stack example, or when
every shared object loaded into the process makes the same choice. In a
host-only build the lock uses host atomics; there is no device-side atomic path.

Lock coverage is consistent across the library. Every public method that reads
or writes mutable container state acquires the container lock. Methods that
deliberately do not lock either read only immutable state (fixed extents, and
sentinel-only `end()` in `list`, `forward_list`, and the tree containers), or
they return handles—iterators, references, `data()` pointers, and
`string_view`—whose use lies outside the operation and is unsafe during a
concurrent mutation. `stack` and `queue` delegate locking to their underlying
container. Algorithm overloads acquire no container lock; they operate on
iterators and inherit the iterator/reference caveat. `string_view` is a
non-owning, unlocked view; concurrent reads are safe.

### Choosing a lock scope

The choice is a correctness decision first and a performance decision second.

Keep the default system-scope lock when:

- host threads and CUDA threads may access the same container concurrently;
- a container may be accessed from more than one device;
- host and device phases are not separated by an explicit synchronization
  boundary that gives one side exclusive access; or
- the target is shared code whose consumers may use either pattern.

Use the device-scope opt-out only when all contention is confined to one device
and host/device phases are separated by synchronization. It is useful for
device-only hot loops and for a container that lives on a CUDA-mapped pinned
stack, as in `examples/device/vector_pinned_stack.cu`.

Measurements on a TITAN V (sm_70) with CUDA 12.9 used a standalone benchmark of
the `Stress.MultiBlockVectorPushBack` kernel shape: four blocks of 256 threads
each push one element into a reserved `vector<int>`, with 500 kernel launches
per run. Three runs produced:

| lock scope | mean per launch | median | relative throughput |
| --- | --- | --- | --- |
| system-scope (default) | 2.63 ms | 2.59 ms | 1.0x |
| device-scope | 1.18 ms | 1.17 ms | 2.24x |

The system-scope lock took about 2.24 times as long as the device-scope lock for
this device-only, highly contended workload, a reduction of roughly 55% in
kernel time with device-scope. Host-only contention is not affected by this
comparison because both configurations use `std::atomic_ref` on the host.
Host/device concurrent stress cannot be run with device-scope locks because they
are not coherent across the host/device boundary.

Do not switch to device-scope merely because a container is used on a device.
The lock still serializes every public operation, and the win is workload
dependent; measure the device-only path first. Changing the atomic scope does not
change algorithmic contention: partitioning work across containers, avoiding
per-element container operations in kernels, or using explicit parallel device
algorithms is usually more important. The main cuSTL test targets stay on
system-scope locks so their host/device concurrency cases remain valid. The
`test_warp_serialization_device_scope` and
`test_pascal_locking_device_scope` targets exercise device-scope locks for
device-only same-warp coverage, and the pinned-stack example exercises the
per-target opt-out.

## Allocation and lifetime

- Managed (device-capable) use requires the global managed heap to be
  initialized before any container storage, node, or raw buffer is constructed.
  Host-only use may instead run without an active heap through the explicit
  host fallback described below; that mode is not device-capable.
- cuSTL uses cuManaged 0.7.7's lifetime helpers (`construct_at`, `destroy_at`,
  `destroy_range`, `relocate_construct`) and RAII storage
  (`managed_raw_array<T, allocation_fallback::host_malloc>`, which delegates to
  the new `managed_raw_allocation`) directly from `<cu_managed/memory>`. The
  optional device-scope lock selection and cuSTL-specific exception/device-trap
  helpers remain local.
- A device-visible container must itself be allocated in managed memory (for
  example with `new`, which resolves to `Object::operator new`). A normal stack
  container is host-only. A container on a CUDA-mapped pinned stack can be
  device-visible when the target opts into device-scope locks; see the
  pinned-stack example.
- The heap must outlive every container and iterator that references it.
  cuManaged's one-global-heap and single-device constraints apply.
- Owning containers and nodes are deleted on whichever side owns the lifetime.
  cuManaged supports cross-deletion for `Object`s. Element/bucket buffers
  are released by `managed_raw_array` through the recorded allocation source;
  a host-malloc-backed buffer must be released on the host, matching upstream
  semantics.
- The container object itself has no virtual destructor; delete through the
  concrete type, not through `cu_managed::HostFallbackObject*` or a base container type.
- Element buffers, vector<bool> words, string storage, and unordered bucket
  arrays are owned by cuManaged's `managed_raw_array`; list/tree/hash nodes
  are `Object` allocations. cuSTL does not use `std::unique_ptr` or
  `std::shared_ptr` for these internal buffers. Callers that want ownership
  helpers should use cuManaged's managed smart pointers, such as
  `make_host_unique`.


### Host fallback

Host fallback is not a separate cuSTL build mode. It is cuManaged's
explicit policy for host allocations when the global managed heap is not
active.

- Contiguous storage (`vector`, `vector<bool>`, `deque`, `string`, and unordered
  bucket arrays) uses
  `managed_raw_array<T, allocation_fallback::host_malloc>`. On a host call the
  policy selects the active managed heap when available and otherwise uses
  `malloc`, or `aligned_alloc` for over-aligned requests. The allocation records
  whether it came from the heap or from the host, so `managed_raw_array` releases
  it through the matching path. On the device this policy still requires the
  managed heap; there is no device fallback.
- Node containers (`list`, `forward_list`, ordered-tree nodes, and unordered
  hash nodes) allocate their nodes through `Object::operator new`. The host path
  of that operator uses cuManaged's host fallback allocation path, so a
  node created without an active heap is an ordinary host allocation. The device
  path always uses the managed heap.
- The fallback allocation is ordinary host memory and cannot be accessed by a
  kernel. Device tests skip when the heap could not be initialized; they do not
  silently use fallback storage.
- `Object::operator delete` and cuManaged's host fallback deallocation
  path infer the allocation source from the current heap state. Keep the heap
  state stable while fallback-allocated `Object` nodes are alive, and create or
  destroy the heap only when no such nodes remain. The provenance-aware
  `managed_raw_array` can release a host allocation even after the heap state
  changes, but that does not relax the rule for nodes.
- Host fallback changes only the allocation source. It does not change
  synchronization: each owning container still holds and acquires its
  per-container lock. By default that lock uses system-scope atomics; a target
  may opt out to device-scope atomics. Locks are never compiled out.

## Failure semantics

Host allocation and host element construction throw through the normal C++
paths and use cleanup guards. Device allocation/construction cannot throw;
failure traps through cuManaged. The implementation avoids
`try`/`catch` in device paths, so a device failure is fatal to the kernel rather
than recoverable. Host methods that validate indices/iterators throw
`std::out_of_range`; the corresponding device methods trap.

## Implementation status

The host algorithm and numeric subsets are available, and explicit device
execution policies provide element-wise,
replacement/reversal, reduction, predicate, search, comparison, stable
compaction, and sorting algorithms; grid collectives use caller-provided
scratch. Element queries, device `inner_product`, device `reduce`, and device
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
[Standard library interoperability](standard-library-interop.md).

## Future targets

Remaining candidates include:

- single-pass input/output iterator support;
- completion of the ranges concept hierarchy and adaptor composition;
- group-policy overloads for the remaining device algorithms;
- device-capable equivalents of currently absent host-only facilities where
  practical.

See [device algorithm notes](device-algorithms.md#next-work) for algorithm-level
work.

## Verification status

GoogleTest v1.18.0 is pinned by release URL and SHA-256 in `tests/CMakeLists.txt`.
The host suites cover constructors, assignments, moves, swaps, const access,
reverse iteration, map/set bounds and range erase, randomized treap behavior
against `std::map` and `std::set`, host-thread concurrency, exception cleanup
with tracking and throwing element types, move-only and copy-only elements,
and custom comparators. The extension suite covers `array`, `deque`,
`basic_string`, `stack`, `queue`, and `priority_queue`, including wrap-around
ring behavior, self-referential string operations, heap ordering, stateful
comparators, and non-trivial lifetime tracking. Additional suites cover support
headers (`pair`, tuple, iterator traits, hashing), `multimap`/`multiset`,
`forward_list`, the unordered containers, `bitset`, `string_view`, and
`vector<bool>`, including host-device coverage. A host algorithm suite
covers the sorting, searching, mutating, and predicate entry points; a numeric
suite covers `accumulate`, `iota`, `reduce`, the scans, and the numeric
extensions from `<cu_stl/numeric>`. A device-algorithm suite covers single-thread, block, tile,
coalesced, and grid policies, including collective entry/exit synchronization,
small power-of-two tile sizes, block/coalesced/grid reductions (grid using
caller-provided scratch), stable compaction, sorting, element queries,
`inner_product`, `reduce`, `inclusive_scan`/`exclusive_scan`, serial
`accumulate`/`partial_sum`/`adjacent_difference`, forward and bidirectional
iterator coverage, device
`forward_list`/`list` iterators, the full algorithm/scope matrix, and the
cooperative/scope-selected launch helpers. Additional coverage exercises the
newer serial device algorithms, multi-container node handles, modern
associative insertion, optional/span/callable utilities, string search and
conversions, the ranges/views layer including `filter`, `take`, `drop`,
`reverse`, and range overloads, the C++20 container `erase`/`erase_if` free
functions, the additional classic algorithms, integer `charconv`, the transform
numeric operations, the device-capable iterator reference trait, bucket-local
unordered iteration, cross-type unordered merge, group-policy overloads for
the group-capable classic algorithms, stable merge-sort coverage for
linked-list containers, `nth_element` partition coverage, mutable map
node-handle keys, the range/iterator concept subset, and the device-capable
variant implementation. A
header-structure suite includes only
standard-compatible headers and verifies that paired container declarations are
exposed by the right headers. A device-link test across two CUDA translation
units verifies that the final executable is device-linked.

Device coverage is compiled by both supported toolchains:

- nvcc with g++ host code
- Clang 20+ as both C++ and CUDA compiler

The device suite exercises concurrent writes from CUDA threads, concurrent host
and CUDA writes to the same vector, local device-side container operations,
device-created containers, and reverse/custom lower-bound iterators. It also
runs the new containers locally on the device and exercises concurrent CUDA
writes to a deque, priority queue, and string. Device tests skip themselves when
the test environment could not initialize the managed heap.

The host suites pass in both managed-heap mode and cuManaged's malloc
fallback mode. The concurrency suite exercises every owning container and
adaptor on host and device, and includes host/device concurrent access to
`unordered_map`. Host-fallback runs were also checked under Valgrind with no
definite leaks or memory errors; the only remaining report is a CUDA-runtime
TLS block classified as possibly lost.

On an nVidia TITAN V (compute capability 7.0, driver 580.196.11, CUDA 12.9),
both compiler presets build and all CTest binaries pass. That includes the
CUDA-thread concurrent writes, host/device concurrent vector writes and
snapshots, local device-side container operations, device-created containers,
and the two-translation-unit device-link test. The default unit suite contains
168 GoogleTest cases across 16 test binaries at the time of that run. The
complete nvcc test suite also passes `compute-sanitizer --tool memcheck` with
zero errors.

On an NVIDIA Quadro P4000 (compute capability 6.1, driver 580.196.11, CUDA
12.9, GCC 14.3.1, Clang 20.1.8/22.1.8/23.1.7, CMake 4.5.2), the top-level
configure auto-detected sm_61 and the nvcc and all three Clang builds passed all
23 CTest tests. The current default unit suite contains 208 GoogleTest cases
across 21 test binaries, the opt-in stress binary adds 5 cases, and a separate
source check verifies the 573 container lock sites (145 plain device warp-lock,
404 returning device warp-lock, and 24 host-only). The run covered the low-level
warp-serialization suite, the targeted Pascal container tests in both lock-scope
variants, the 45-test device-algorithm suite (single-thread, block, coalesced,
tile sizes 1, 2, 4, 8, 16, and 32, and cooperative grid scopes), the
concurrency and stress suites, the two-translation-unit device-link test, and
the lock-site source check. The `examples/device/concurrent_push_back` example
reported the expected sorted range for 4x256 threads, and 20-repetition stress
runs passed with nvcc and Clang. Clang 23 previously hung on container methods
that returned from inside the lane loop; those sites now use the single-exit
return wrapper and the full suite passes under Clang 20.1.8, 22.1.8, and
23.1.7.

Pre-change and post-change nvcc sm_70 PTX/SASS for a representative container
kernel are byte-identical; the new return wrapper and the 404 return sites
expand to the original lock-guard if on sm_70 and the host. The six `splice`
methods whose early returns were replaced by guarded calls are the only Volta+
source change. For a kernel exercising those splices, the sm_70 SASS went from
14688 to 14656 instructions and the .b32 register count from 3556 to 3548, so
the change did not increase code size or register pressure. sm_60 uses the same
pre-Volta code path; the Pascal test sources compile for sm_60, but runtime
validation on sm_60 hardware is still required.

The CMake architecture selection was also checked on CUDA 13.5 without a GPU
for nvcc and Clang 22 (portable fallback 75), with CMake 4.2.9 rejecting the
Clang + CUDA 13 combination, and with a fake multi-GPU `nvidia-smi` input
selecting `89;120` while warning about unsupported `61;50`. `CUDAARCHS=80` was
preserved. An nvcc fat binary containing both sm_61 and sm_70 code also compiled
from the Pascal test sources.

Repeat the verification with:

```sh
ctest --preset nvcc --output-on-failure
ctest --preset clang --output-on-failure
```

The cross-domain lock is the least conventional part of the design, so keep
the host/device concurrency test in any future GPU validation. See
[cuManaged integration notes](cumanaged-integration.md).
