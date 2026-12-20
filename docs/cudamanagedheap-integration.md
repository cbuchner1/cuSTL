# CUDAManagedHeap integration

cuSTL requires CUDAManagedHeap 0.6.6 exactly as the CMake package `cu_managed`.
That version provides the helper implementations cuSTL previously carried
locally:

- `cu_managed::system_mutex`, `system_lock_guard`, and `dual_system_lock` from
  `<cu_managed/sync.cuh>`.
- `cu_managed::system_atomic_ref<T, Local>` and `cu_managed::system_fence` from
  `<cu_managed/atomic.cuh>`.
- `construct_at`, `default_construct_at`, `destroy_at`, `destroy_range`, and
  `relocate_construct` from `<cu_managed/memory>`.
- `allocate_bytes` / `deallocate_bytes`, provenance-aware `allocate_raw` /
  `deallocate_raw`, `managed_raw_allocation`, and `managed_raw_array`.
- `is_heap_aligned_v<T>` / `is_heap_aligned<T>()` for compile-time alignment
  diagnostics.

## System-scope atomics

CUDAManagedHeap 0.6.6's public system-scope atomic facade has two modes:

- `system_atomic_ref<T>` (`Local = true`, the default) uses
  `std::atomic_ref` on the host and `cuda::atomic_ref<T, thread_scope_system>`
  on the device. It honors memory order and supports device-local storage.
- `system_atomic_ref<T, false>` is the relaxed direct-intrinsic mode for
  unsigned allocator metadata. It is intentionally narrow.

cuSTL does not currently use `system_atomic_ref` directly. Its only atomic
consumer is `cu_managed::system_mutex`, which CUDAManagedHeap 0.6.6 implements
through `system_atomic_ref<unsigned int, true>`; that is the correct layer for
cuSTL's container lock. The `std::atomic<bool>` used by one host test to
coordinate host threads intentionally remains a host-only test primitive.

If cuSTL later adds lock-free or shared metadata that must be visible across
host and device, it should use `system_atomic_ref<T, true>` and `system_fence`.
The relaxed `Local = false` mode should not be used by general cuSTL code.

## Use of upstream helpers

cuSTL uses the lock and lifetime helpers directly. The remaining local code in
this area is:

- `include/cu_stl/detail/synchronization.hpp` aliases the upstream lock and
  guard types. It preserves `CU_STL_ENABLE_SYNCHRONIZATION=0` by substituting
  no-op guard types while keeping the same upstream mutex member type.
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

CUDAManagedHeap continues to supply the `Object` allocation path, host API, RDC
helpers, and heap lifetime rules used by cuSTL. The one-global-heap and
single-device constraints still apply.

For a CPU-only build, set `CU_STL_HOST_ONLY=ON`. cuSTL then links
`cu_managed_host::host_only` from the same CUDAManagedHeap release and builds
the host test subset with `CU_STL_HOST_ONLY` in effect; no CUDA Toolkit or
managed heap is required. The host fallback still needs the normal lifetime
rules for `Object` nodes and arrays.


## Heap configuration

cuSTL is header-only and does not own a heap configuration of its own. Each
consuming target must call `cu_stl_configure(target ...)`; the extra arguments
are forwarded to `cu_managed_configure(target ...)` and generate that target's
`cu_managed::heap_config`.

This matters when the final device link also contains a library with different
heap parameters, such as another project. All targets contributing device code to one
final link must use the same generated configuration. Passing a different
configuration to `cu_stl_configure()` produces a configuration-anchor mismatch
at link time (or a runtime signature mismatch across a shared-library boundary
when `initHeap()` is called).

`find_package(cu_stl)` does not accept heap parameters, and cuSTL's interface
target cannot be passed to `cu_managed_configure()`. Configure the executable or
shared library that compiles the managed code, using the same parameter list as
the other library. Runtime `initHeap(memsize, maxmemsize)` arguments select only
arena sizes and do not replace the compile-time configuration.

For cuSTL's own tests, examples, and benchmarks, the cache variable
`CU_STL_HEAP_PARAMETERS` applies the same parameter list to every cuSTL target.
It is only a convenience for validating cuSTL under another configuration; it
does not change the requirement that an application's final target call
`cu_stl_configure()` explicitly.
