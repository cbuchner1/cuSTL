# cuManaged integration

cuSTL requires cuManaged 0.7.7 exactly as the CMake package `cu_managed`.
That version provides the helper implementations cuSTL previously carried
locally:

- `cu_managed::system_mutex`, `system_lock_guard`, and `dual_system_lock` from
  `<cu_managed/sync.cuh>`.
- `cu_managed::system_atomic_ref<T, Local>` and `cu_managed::system_fence` from
  `<cu_managed/atomic.cuh>`.
- `construct_at`, `default_construct_at`, `destroy_at`, `destroy_range`, and
  `relocate_construct` from `<cu_managed/memory>`.
- Provenance-aware `allocate_raw` / `deallocate_raw`,
  `managed_raw_allocation`, and `managed_raw_array`.
- `is_heap_aligned_v<T>` / `is_heap_aligned<T>()` for compile-time alignment
  diagnostics.

cuSTL containers currently require their element and node types to satisfy
`is_heap_aligned_v<T>` for the configured heap alignment. Over-aligned
container element or node types are therefore rejected at compile time;
over-aligned raw allocations available from cuManaged 0.7.7 are not yet
used by cuSTL containers.

For Pascal, cuManaged 0.7.7 supplies the pre-Volta device backoff, the
per-warp serialization of direct heap allocations, and the documented
one-lane-per-warp restriction for `system_mutex`. cuSTL's owning containers
combine that heap behavior with their own warp-serialized critical sections;
direct same-warp use of `system_mutex` by application code remains unsupported.

## System-scope atomics

cuManaged 0.7.7's public system-scope atomic facade has two modes:

- `system_atomic_ref<T>` (`Local = true`, the default) uses
  `std::atomic_ref` on the host and `cuda::atomic_ref<T, thread_scope_system>`
  on the device. It honors memory order and supports device-local storage.
- `system_atomic_ref<T, false>` is the relaxed direct-intrinsic mode for
  unsigned allocator metadata. It is intentionally narrow.

cuSTL does not use `system_atomic_ref` directly in its container code. In the
default configuration its container lock is `cu_managed::system_mutex`, which
cuManaged 0.7.7 implements through `system_atomic_ref<unsigned int, true>`.
That is the correct layer for a lock shared between host and device. The
`std::atomic<bool>` used by one host test to coordinate host threads
intentionally remains a host-only test primitive.

The optional device-scope container lock in
`include/cu_stl/detail/synchronization.hpp` uses
`cuda::atomic_ref<unsigned int, cuda::thread_scope_device>` directly, because
the upstream facade is system-scope only. It is a per-target opt-out from
system-scope locking, not a replacement for cuManaged's allocator and
managed-object atomics.

If cuSTL later adds lock-free or shared metadata that must be visible across
host and device, it should use `system_atomic_ref<T, true>` and `system_fence`.
The relaxed `Local = false` mode should not be used by general cuSTL code.

## Use of upstream helpers

cuSTL uses the lock and lifetime helpers directly. The remaining local code in
this area is:

- `include/cu_stl/detail/synchronization.hpp` aliases the upstream system-scope
  lock and guard types by default. With `CU_STL_DEVICE_SCOPE_LOCKS=1` it provides
  a local device-scope mutex and matching guard types; locking is still
  performed, only the atomic scope changes. It also includes
  `detail/pascal_warp_serialization.hpp`, the cuSTL-local pre-Volta
  warp-serialization wrapper; cuSTL does not include cuManaged's private
  `warp_serial` helpers.
- `include/cu_stl/detail/errors.hpp` contains cuSTL-specific host exceptions
  and device traps.
- `cu_stl::vector`, `cu_stl::deque`, `cu_stl::basic_string`,
  `cu_stl::vector<bool>`, and the unordered bucket arrays now use
  `cu_managed::managed_raw_array<T, allocation_fallback::host_malloc>` for
  element/bucket storage. The array owner delegates to the
  `managed_raw_allocation`, so source provenance survives heap initialization
  and destruction, and host fallback uses aligned host allocation.
- `cu_stl::forward_list`, list/tree nodes, and unordered hash nodes still use
  `Object`-based per-node allocation.

Remaining upstream suggestions, none required for this cuSTL milestone:

- add a host-only CI configuration (the tests already support no-GPU runs).

A transparent host-heap initialization mode for machines without a CUDA device
remains a separate future idea.

cuManaged continues to supply the `Object` allocation path, host API, RDC
helpers, and heap lifetime rules used by cuSTL. cuSTL links
`cu_managed::library` for the library-facing headers; targets configured with
`cu_stl_configure()` also receive `cu_managed::runtime` for the application host
API. The one-global-heap and single-device constraints still apply.

For a CPU-only build, set `CU_STL_HOST_ONLY=ON`. cuSTL then links
`cu_managed_host::host_only` from the same cuManaged release and builds
the host test subset with `CU_STL_HOST_ONLY` in effect; no CUDA Toolkit or
managed heap is required. The host fallback still needs the normal lifetime
rules for `Object` nodes and arrays.


## Configure helper

`cu_stl_configure()` is the convenience wrapper around
`cu_managed_configure()`, `cu_managed_enable_managed_objects()`, and
`cu_managed_enable_host_api()`. cuSTL itself only needs the managed-object mode.
If the rest of the application also expects cuManaged's global device
`new`/`delete` replacement, additionally call
`cu_managed_enable_global_heap(my_app)`; that is independent of cuSTL.

## Device linking

`cu_stl_configure()` calls cuManaged's managed-object helper, which sets
`CUDA_SEPARABLE_COMPILATION ON` and applies the compiler-specific flags needed
for device-side `Object` allocation. Final targets that contain CUDA sources are
device-linked by CMake. cuSTL is header-only, so the final link belongs to the
consuming executable or shared library. The test suite includes a
two-translation-unit device-link test that fails if a device symbol from another
CUDA translation unit is not resolved.

## Managed object and container ownership

A container object passed to a kernel must live in managed memory. A normal
stack object is host-only; the pinned-stack example is the exception, because it
uses a CUDA-mapped pinned stack with device-scope locks.

A container allocated on the host stack is fine for host-only use. For a
device-visible object, use `new`, `cu_managed::make_host_unique<T>(...)`, or
another allocation mechanism that places the object in managed memory. Do not
destroy the heap while container objects or iterators still reference it.

cuSTL itself does not use `std::unique_ptr` or `std::shared_ptr`. If you need a
smart pointer for a managed container or other managed data, use the managed
smart pointers from `<cu_managed/memory>` (for example
`cu_managed::make_host_unique`, `cu_managed::make_managed_shared`, and their
device-side counterparts). Host-owned managed objects are created with
`make_host_unique<T>(...)`; the returned pointer owns the object and the device
may use `get()` but does not own it. See
[Host fallback](design.md#host-fallback) for the allocation split between
contiguous buffers and `Object` nodes.

## Heap configuration

Heap layout parameters are compile-time settings, not runtime options selected by
`find_package()` or by `initHeap()`. cuSTL is an interface library and cannot
itself be configured; configure each consumer target through
`cu_stl_configure(target ...)`. Every argument after the target is forwarded to
`cu_managed_configure()`, which generates that target's
`cu_managed::heap_config`.

If the final device link also contains another library that uses cuManaged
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
normally rejected at link time by cuManaged's configuration anchor; across
a shared-library boundary the runtime signature check in `initHeap()` is the
remaining guard. Two libraries with incompatible heap configurations cannot be
combined into one final device link; one must be reconfigured.

`cu_stl_configure(my_app)` with no arguments selects cuManaged's defaults.
Do not use the no-argument form alongside a non-default library configuration.

`find_package(cu_stl)` does not accept heap parameters, and cuSTL's interface
target cannot be passed to `cu_managed_configure()`. Configure the executable or
shared library that compiles the managed code, using the same parameter list as
the other library. Runtime `initHeap(memsize, maxmemsize)` arguments select only
arena sizes and do not replace the compile-time configuration.

To run cuSTL's own test, example, or benchmark targets with another library's
configuration, pass the parameter list through the cache variable
`CU_STL_HEAP_PARAMETERS`:

```sh
cmake -S . -B build/another-project -DCMAKE_PREFIX_PATH=/path/to/cu_managed \
  -DCU_STL_HEAP_PARAMETERS='PAGESIZE;32768;ACCESS_BLOCKS;8;REGIONSIZE;16;WASTEFACTOR;2;MIN_CHUNK_SIZE;0x20;DATA_ALIGNMENT;0x20;RESET_FREED_PAGES;ON;LARGE_ALLOCATIONS;ON;USE_COALESCING;ON'
```

That variable affects only cuSTL's own targets; consumers still call
`cu_stl_configure()` explicitly. It is only a convenience for validating cuSTL
under another configuration; it does not change the requirement that an
application's final target call `cu_stl_configure()` explicitly.
