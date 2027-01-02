# Limitations

cuSTL is a device-capable STL subset for the managed heap, not a complete
implementation of the C++ standard library. The following limitations are
deliberate or reflect the current implementation.

- No standard allocator parameter; all storage comes from the managed heap.
- Containers and their node types require `alignof(T) <=
  cu_managed::heap_config::dataAlignment` (16 bytes by default). Over-aligned
  element or node types are rejected at compile time by static assertions.
  cuManaged 0.7.7 can over-align raw allocations, but cuSTL containers do
  not use that path yet. Raise the configured heap alignment if a container
  needs a larger alignment.
- No exceptions in device code: allocation failure traps. Host allocation
  failures throw `std::bad_alloc` through cuManaged.
- References, pointers, `data()`, and iterators are not individually
  synchronized. Do not hold them across a mutation by another thread.
- Public operations are serialized; there is no parallel/readers-writer mode
  yet. The container lock uses system-scope atomics by default. A target can opt
  out to device-scope atomics with `CU_STL_DEVICE_SCOPE_LOCKS`; this is faster
  for device-only contention but is not coherent with host threads or other
  devices. The setting must be consistent across every translation unit in a
  program.
- Owning containers and device algorithms support compute capability 6.0 and
  newer. sm_61 is the first runtime-validated Pascal target; sm_60 shares the
  same pre-Volta code path but has not been runtime-validated. The device
  algorithms are validated on sm_61 for single-thread, block, coalesced,
  thread-block tile sizes 1, 2, 4, 8, 16, and 32, and cooperative grid scopes.
  NVIDIA specifies the general coalesced-group API for sm_70+ (independent
  thread scheduling); cuSTL forms coalesced groups only at warp-uniform points,
  so user-created coalesced groups formed under divergence and match-based
  partitioning (`match_any`, `match_all`, `labeled_partition`,
  `binary_partition`) remain outside the pre-Volta guarantee. On sm_60/sm_61,
  cuSTL's internal warp-serialized critical sections avoid the same-warp lock
  deadlock, but direct same-warp use of `cu_managed::system_mutex` by
  application code remains unsupported. User callbacks invoked while a
  container lock is held must not use warp- or block-collective operations.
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
- cuManaged currently supports one process-global heap and one device per
  heap; cuSTL inherits that constraint.
