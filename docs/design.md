# Design notes

## Scope

The [standard library interoperability](standard-library-interop.md) page
records which standard facilities are device-usable on both supported
toolchains and which implementations cuSTL must provide itself.

cuSTL is an STL-shaped library for objects that live in CUDAManagedHeap's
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
  implementation does exactly that with a system-scope lock.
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
  a normal `std::allocator` is host-only and CUDAManagedHeap's own
  `cu_managed::stl_allocator` is also host-only. cuSTL therefore fixes the
  managed heap as its allocation policy.
- C++ exceptions on the device. Device allocation failure traps; host
  allocation/construction failure throws as usual.
- Virtual dispatch across the host/device boundary. cuSTL containers have no
  virtual functions; CUDA host and device vtables are separate objects.
- A portable, standard C++ concurrency guarantee for the lock itself. The lock
  depends on CUDA system-scope atomics and concurrent managed-memory access.
  CUDAManagedHeap already makes that requirement for its own heap metadata.

**Practical recommendation**

Keep the current serialized contract. It is honest, simple to reason about, and
gives correct concurrent writes from CUDA threads and from host threads. Use a
copy/snapshot for concurrent reads, or arrange execution phases with external
synchronization. If parallelism becomes the bottleneck, add dedicated
concurrent algorithms or a snapshot/`with_lock` API rather than trying to make
the ordinary STL reference/iterator interface safe after the call returns.

## Concurrency contract

The default configuration (`CU_STL_ENABLE_SYNCHRONIZATION=1`) serializes every
public container method, on both sides. Each owning container (`vector`, `vector<bool>`, `list`, `forward_list`,
`deque`, `map`, `multimap`, `set`, `multiset`, the four unordered containers,
`array`, `bitset`, `basic_string`, and `priority_queue`) has a
`cu_managed::system_mutex` member; container state is protected by it. `stack`
and `queue` delegate to their underlying container. `priority_queue` also has
its own lock because its push/pop operations perform several element accesses
as one logical operation. `string_view` is non-owning and does not lock.

The mutex word lives in the container's managed allocation. It is
`cu_managed::system_mutex` from CUDAManagedHeap 0.7.0. That mutex is implemented
through the public `system_atomic_ref<unsigned int, true>` facade, which uses
`std::atomic_ref` on the host and `cuda::atomic_ref` with system scope on the
device. Host contenders call `std::this_thread::yield()`; device contenders use
a short `__nanosleep` backoff on SM 7x and newer.

What is safe:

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
- Using a container object through a device pointer when the object itself was
  allocated on the host stack or with ordinary malloc.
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

For phase-separated use, exploit the ordinary host/device synchronization
boundaries and optionally compile the lock out:

```cmake
target_compile_definitions(my_app PRIVATE CU_STL_ENABLE_SYNCHRONIZATION=0)
```

That setting must be identical in every translation unit of the process. It is
not an allocator or ABI switch, but changing it changes the lock behavior and
violates ODR if mixed.

Lock coverage is consistent across the library. Every public method that reads
or writes mutable container state acquires the container's system mutex.
Methods that deliberately do not lock either read only immutable state (fixed
extents, and sentinel-only `end()` in `list`, `forward_list`, and the tree
containers), or they return handles—iterators, references, `data()` pointers,
and `string_view`—whose use lies outside the operation and is unsafe during a
concurrent mutation. `stack` and `queue` delegate locking to their underlying
container. Algorithm overloads acquire no container lock; they operate on
iterators and inherit the iterator/reference caveat. `string_view` is a
non-owning, unlocked view; concurrent reads are safe
only while the referenced storage is not mutated.

## Data structures

### vector

Contiguous managed storage with size and capacity. The element buffer is owned
by `cu_managed::managed_raw_array<T, allocation_fallback::host_malloc>` and the
container keeps only a non-owning view into it. Growth allocates a new managed
block, relocates elements with `std::is_nothrow_move_constructible` / copy
fallback, then releases the old block. `insert` and `erase` currently build a
new block rather than shifting in place; this keeps exception safety simple at
the cost of extra allocation. Capacity is retained by `erase`.

### vector<bool>

A bit-packed specialization stored in 64-bit words owned by
`managed_raw_array<std::uint64_t, host_malloc>`. References and iterators are
proxies that read and write through the container lock. The container provides
the same core operations as `vector<T>`; the proxy reference distinguishes
`operator[]`/`front`/`back` from the const overloads that return `bool`.

### bitset

Fixed-size `std::bitset`-style container with an inline array of 64-bit words.
No allocation occurs after construction. Element access returns a proxy that
reads and writes through the bitset lock; whole-container operations support
tests, bitwise operators, shifts, count/any/none/all, and comparison.

### forward_list

Singly-linked nodes allocated with `Object::new`. The container stores a
sentinel and a cached size. Iterators are forward-only; `before_begin`,
`insert_after`, `emplace_after`, `erase_after`, front operations, resize,
remove, remove_if, `sort`, `merge`, `splice_after`, `unique`, `reverse`,
copy/move, and swap are provided. `sort` uses a stable node-relinking merge
sort with `O(n log n)` worst-case cost; `merge` and `splice_after` relink nodes
without allocation.

### list

Doubly linked nodes. Each node derives from `cu_managed::HostFallbackObject` and is
allocated with `new`; node allocation therefore follows the active heap from
host or device. The list object itself also derives from `Object`. Member
algorithms `sort`, `merge`, `splice`, `unique`, `remove`, `remove_if`, and
`reverse` are provided. `sort` is a stable node-relinking merge sort with
`O(n log n)` worst-case cost; `merge` and `splice` relink nodes without allocation.

### map, set, multimap, and multiset

All four use a treap (`detail/treap.hpp`). Insertion uses split/merge and
deletion merges the two child subtrees, so nodes are moved structurally and a
`cu_stl::pair<const Key, T>` or const set key never has to be assigned. `multimap`
and `multiset` store duplicate keys as separate nodes and expose `count` and
`equal_range`. Expected cost is `O(log n)`; the public API does not promise
worst-case `O(log n)` in the way a red-black tree would. If worst-case
guarantees matter more than implementation simplicity, replace the treap with
an AVL or red-black tree behind the existing container interfaces.

### Unordered containers

`unordered_map`, `unordered_set`, and their multi variants use a separate
`managed_raw_array<node*, host_malloc>` bucket array plus `Object`-allocated
nodes. Rehashing re-links nodes into a new bucket array. Equivalent keys in the
multi variants are kept adjacent so `equal_range` returns a contiguous range.
The containers provide `find`, `count`, `contains`, `equal_range`, `erase`
(single iterator, range, and key), `clear`, `reserve`, `rehash`, load-factor
accessors, and the standard insert/emplace entry points. Average complexity is
`O(1)`; there is no worst-case guarantee. Local bucket iterators are not
implemented.

The key comparator defaults to `cu_stl::less<T>` because standard library
function objects are not necessarily device-callable without compiler-specific
help. Custom comparators must be host/device callable and device-compatible.
The unordered containers likewise use `cu_stl::hash<Key>` and
`cu_stl::equal_to<Key>` by default and accept custom hash/equality policies. See
[Associative containers and custom keys](associative-containers.md) for the
custom-key contracts and examples.

`map` and `set` expose `lower_bound`, `upper_bound`, and `equal_range`; both
support range `erase` and reverse iteration. The tree operations for these
queries walk one root-to-leaf path, so they retain the treap's expected
`O(log n)` cost.

The treap traverses its subtrees recursively. On device code, a large or
unlucky tree can exceed the default device stack; increase
`cudaLimitStackSize` for kernels that build large ordered containers. See
[Device stack size](device-algorithms.md#device-stack-size) for the device-wide
limit pattern and why launch helpers cannot detect stack overflow in advance.

### array

Fixed-size inline storage with no allocation. `array<T, N>` derives from
`Object` and mutex-serializes public methods, so it is not an aggregate; exact
size brace construction is provided by a variadic constructor and the default
constructor default-initializes the elements. `array<T, 0>` is supported.
`begin`/`end` use contiguous pointers.

### deque

A single managed ring buffer with a `head` offset. End operations are amortized
`O(1)` and indexing is `O(1)`. Reallocation relocates all elements into a fresh
buffer and resets the head, so references and iterators are not stable across
growth. This is weaker than `std::deque`'s end-reference stability and is an
intentional simplification of the first implementation. Insert and erase
rebuild the buffer; the ring structure handles wrap-around in indexing and
iteration.

### basic_string

Managed character buffer (owned by `managed_raw_array<CharT, host_malloc>`)
plus a one-character inline terminator for the empty case. Non-empty strings
store `size + 1` characters including the terminator.
There is no small-string optimization. `CharT` must be trivially copyable and
trivially destructible. The default `cu_stl::char_traits<CharT>` provides
device-callable character operations. The public template is
`basic_string<CharT, Traits>`; the `string`, `wstring`, `u16string`, `u32string`,
and `u8string` aliases use the default traits.

Common operations include assignment, append, insert, erase, resize, find,
substr, compare, relational operators, concatenation, reverse iteration, and
`c_str`/`data`. All mutable buffer growth creates a new managed block; no
steady-state capacity guarantee is made. Initializer-list constructors and
assignment are host-only. `hash<basic_string<...>>` is provided.

### string_view

Non-owning `const CharT*` plus length. It is a trivially copyable value, is
host/device callable, does not derive from `Object`, and does not lock. It provides
begin/end and reverse iterators, element access, `remove_prefix`/`remove_suffix`,
`substr`, `compare`, `find`/`rfind`, `starts_with`/`ends_with`, relational
operators, and a `hash` specialization. The referenced storage must outlive the
view and must not be mutated while the view is in use.

### stack, queue, and priority_queue

`stack` and `queue` are thin adaptors over a cuSTL container (default
`deque<T>`). Their operations delegate to one underlying container operation, so
the underlying lock serializes them. `priority_queue` defaults to
`cu_stl::vector<T>` and `Compare = cu_stl::less<T>`. Its push, emplace, and pop
perform multi-step sift operations and therefore hold an adaptor-level lock in
addition to the container lock. The container parameter is not restricted to a
specific type; it must provide the operations required by the adaptor.

### Algorithms, numeric operations, and device algorithms

`<cu_stl/algorithm>` provides the host algorithm subset and explicit device
overloads described in [Algorithms](algorithms.md): sorting,
searching/bounds, copying/transforming, filling,
removing/replacing/reversing, min/max, `for_each`, counting, and
predicate/comparison helpers. `<cu_stl/numeric>` provides `accumulate`,
`iota`, `reduce`, and the remaining numeric operations described in
[Numeric algorithms](numeric.md). Host algorithms do not acquire a container
lock; they operate on the iterators they are given.

Device algorithms use explicit policies from `<cu_stl/execution>` and a runtime
cooperative-group handle. The current set covers element-wise operations
(`for_each`, `copy`, `copy_n`, `transform`, `fill`, `fill_n`, `generate`,
`generate_n`, `replace`, `replace_if`, `reverse`), collective
reductions/predicates (`count`, `count_if`, `all_of`, `any_of`, `none_of`),
searches/bounds (`find`, `find_if`, `find_if_not`, `lower_bound`, `upper_bound`,
`binary_search`, `equal_range`), comparisons (`equal`, `mismatch`), stable
compaction (`copy_if`, `remove`, `remove_if`), sorting (`sort`, `stable_sort`,
`partial_sort`), element queries (`min_element`, `max_element`,
`minmax_element`), and device `iota`/`inner_product`/`reduce`/
`inclusive_scan`/`exclusive_scan`; the newer sequence/search/set/permutation
algorithms are serial `device_single_thread` overloads and group policies are
rejected by a static_assert; see
[Device parallel algorithms](device-algorithms.md). The exact-order
`accumulate`, `partial_sum`, and `adjacent_difference` operations have serial
`device_single_thread` overloads; group-policy calls are rejected by a
static_assert. Grid
policies require the cooperative launch helper in `<cu_stl/cooperative>`.
Grid-scope collectives use the caller-provided opaque `device_scratch` buffer.
Generic device algorithms accept forward iterators, `reverse` accepts
bidirectional iterators, and sorting remains random-access.

### Iterators

`vector`, `array`, and `basic_string` use contiguous pointers; `vector<bool>`
uses a random-access proxy iterator; `deque` uses an index-based random-access
iterator; `list`, `map`, `multimap`, `set`, and `multiset` use dedicated
bidirectional iterators with standard typedefs, conversion to const iterators,
and `operator++`/`operator--` (including decrement from `end()`). `forward_list`
uses forward-only iterators. The unordered containers use forward iterators.
The containers expose `begin`/`end`, `cbegin`/`cend`, `rbegin`/`rend`, and
`crbegin`/`crend` where the container supports them.

Iterators and iterator adaptors are non-owning value types. They are not
`cu_managed::HostFallbackObject`s: they do not own managed storage, are normally copied by
value, and must remain cheap and device-callable. Only owning containers and
their individually allocated nodes derive from `cu_managed::HostFallbackObject`. Deriving
an iterator from `cu_managed::HostFallbackObject` would route `new` to the managed heap and
make the iterator non-trivially copyable, which is neither needed nor desirable.

Reverse iteration uses `cu_stl::reverse_iterator` from `<cu_stl/iterator>`.
This is currently the container-facing API. Standard `std::reverse_iterator`
and `std::move_iterator` have since been verified device-usable with both
supported toolchains, so the cuSTL adapters are aliasing candidates rather than
device-support requirements; see
[Standard library interoperability](standard-library-interop.md).

Iterator invalidation follows the container's mutation rules, with the
additional concurrency caveat that an iterator is never a lock. `forward_list`
iterators are forward-only, unordered-container iterators are forward
iterators, and `vector<bool>` iterators are proxy iterators. `cu_stl::advance`
dispatches by category, so forward-only iterators are never required to
decrement. See the concurrency contract above.

## Allocation and lifetime

- Managed (device-capable) use requires the global managed heap to be
  initialized before any container storage, node, or raw buffer is constructed.
  Host-only use may instead run without an active heap through the explicit
  host fallback described below; that mode is not device-capable.
- cuSTL uses CUDAManagedHeap 0.7.0's lifetime helpers (`construct_at`, `destroy_at`,
  `destroy_range`, `relocate_construct`) and RAII storage
  (`managed_raw_array<T, allocation_fallback::host_malloc>`, which delegates to
  the new `managed_raw_allocation`) directly from `<cu_managed/memory>`. The
  optional synchronization compile-out and cuSTL-specific exception/device-trap
  helpers remain local.
- A device-visible container must itself be allocated in managed memory (for
  example with `new`, which resolves to `Object::operator new`). A stack
  container is host-only. This is the most common mistake when using an
  `Object`-derived container on the device.
- The heap must outlive every container and iterator that references it.
  CUDAManagedHeap's one-global-heap and single-device constraints apply.
- Owning containers and nodes are deleted on whichever side owns the lifetime.
  CUDAManagedHeap supports cross-deletion for `Object`s. Element/bucket buffers
  are released by `managed_raw_array` through the recorded allocation source;
  a host-malloc-backed buffer must be released on the host, matching upstream
  semantics.
- The container object itself has no virtual destructor; delete through the
  concrete type, not through `cu_managed::HostFallbackObject*` or a base container type.
- Element buffers, vector<bool> words, string storage, and unordered bucket
  arrays are owned by CUDAManagedHeap's `managed_raw_array`; list/tree/hash nodes
  are `Object` allocations. cuSTL does not use `std::unique_ptr` or
  `std::shared_ptr` for these internal buffers. Callers that want ownership
  helpers should use CUDAManagedHeap's managed smart pointers, such as
  `make_host_unique`.


### Host fallback

Host fallback is not a separate cuSTL build mode. It is CUDAManagedHeap's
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
  of that operator uses `allocate_or_malloc`, so a node created without an
  active heap is an ordinary host allocation. The device path always uses the
  managed heap.
- The fallback allocation is ordinary host memory and cannot be accessed by a
  kernel. Device tests skip when the heap could not be initialized; they do not
  silently use fallback storage.
- `Object::operator delete` and the compatibility
  `host::deallocate_or_free` path infer the allocation source from the current
  heap state. Keep the heap state stable while fallback-allocated `Object` nodes
  are alive, and create or destroy the heap only when no such nodes remain. The
  provenance-aware `managed_raw_array` can release a host allocation even after
  the heap state changes, but that does not relax the rule for nodes.
- Host fallback changes only the allocation source. It does not disable
  synchronization: each owning container still holds and acquires its
  per-container `system_mutex`. On the host that mutex uses `std::atomic_ref`
  and serializes host threads. The separate
  `CU_STL_ENABLE_SYNCHRONIZATION=0` compile-time switch is the only way to
  compile out locking, independent of whether a managed heap is active.

## Failure semantics

Host allocation and host element construction throw through the normal C++
paths and use cleanup guards. Device allocation/construction cannot throw;
failure traps through CUDAManagedHeap. The implementation avoids
`try`/`catch` in device paths, so a device failure is fatal to the kernel rather
than recoverable. Host methods that validate indices/iterators throw
`std::out_of_range`; the corresponding device methods trap.

## Future targets

The requested extension set, the host algorithm and numeric subsets, and the
device algorithms are implemented. Generic device algorithms accept forward
iterators, `reverse` accepts bidirectional iterators, and sorting remains
random-access. Further possible targets include single-pass input/output
iterator support, completion of the ranges concept hierarchy and adaptor
composition, and device-capable equivalents of currently absent host-only
facilities.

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

The host suites pass in both managed-heap mode and CUDAManagedHeap's malloc
fallback mode. The concurrency suite exercises every owning container and
adaptor on host and device, and includes host/device concurrent access to
`unordered_map`. Host-fallback runs were also checked under Valgrind with no
definite leaks or memory errors; the only remaining report is a CUDA-runtime
TLS block classified as possibly lost.

On an nVidia TITAN V (compute capability 7.0, driver 580.196.11, CUDA 12.9),
both compiler presets build and all CTest binaries pass. That includes the
CUDA-thread concurrent writes, host/device concurrent vector writes and
snapshots, local device-side container operations, device-created containers,
and the two-translation-unit device-link test. The complete nvcc test suite
also passes `compute-sanitizer --tool memcheck` with zero errors.

Repeat the verification with:

```sh
ctest --preset nvcc --output-on-failure
ctest --preset clang --output-on-failure
```

The cross-domain lock is the least conventional part of the design, so keep
the host/device concurrency test in any future GPU validation. See
[CUDAManagedHeap integration notes](cudamanagedheap-integration.md).
