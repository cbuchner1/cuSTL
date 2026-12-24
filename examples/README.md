# cuSTL examples

Examples are grouped by execution category:

- [`host/`](host) contains programs that execute entirely on the host. They
  initialize the managed heap when a CUDA device is available and otherwise use
  CUDAManagedHeap's host `malloc` fallback.
- [`device/`](device) contains programs that use a device-visible container and
  launch at least one CUDA kernel.

Every source file is under 100 lines.

## Sequential containers and algorithms (host)

| Example | Concepts |
|---|---|
| [host/gradebook.cpp](host/gradebook.cpp) | `vector`, `array`, `copy`, `nth_element`, `sort`, `accumulate`, `transform_reduce`, min/max, `count_if`, `for_each` |
| [host/playlist.cpp](host/playlist.cpp) | `list`, `string`, insert/erase, `reverse` |
| [host/warehouse.cpp](host/warehouse.cpp) | `forward_list`, `insert_after`/`erase_after`, `remove`, `find` |
| [host/printer_queue.cpp](host/printer_queue.cpp) | `deque`, front/back insertion, FIFO removal |

## Associative containers (host)

| Example | Concepts |
|---|---|
| [host/library_catalog.cpp](host/library_catalog.cpp) | ordered `map` and `set` |
| [host/course_rosters.cpp](host/course_rosters.cpp) | `multimap`, `multiset`, `for_each`, `equal_range` |
| [host/inverted_index.cpp](host/inverted_index.cpp) | `unordered_multimap`, `unordered_set`, `string`, `string_view` |
| [host/graph_reachability.cpp](host/graph_reachability.cpp) | `unordered_map`, `unordered_set`, `vector`, `queue` BFS |

## Bit containers, text and adaptors (host)

| Example | Concepts |
|---|---|
| [host/sieve.cpp](host/sieve.cpp) | bit-packed `vector<bool>`, `iota`, `erase_if`, Eratosthenes sieve |
| [host/attendance.cpp](host/attendance.cpp) | fixed-size `bitset`, `array` |
| [host/command_parser.cpp](host/command_parser.cpp) | `string_view`, `string`, `unordered_multiset` duplicate counts |
| [host/bracket_check.cpp](host/bracket_check.cpp) | `stack`, `string_view` |
| [host/priority_tasks.cpp](host/priority_tasks.cpp) | `priority_queue` with a user-defined ordering |

## Ranges, variants, and parsing (host)

| Example | Concepts |
|---|---|
| [host/ranges_report.cpp](host/ranges_report.cpp) | lazy `views::filter`, `take`, `drop`, `reverse`; range concepts |
| [host/typed_options.cpp](host/typed_options.cpp) | `variant`, integer `from_chars`/`to_chars`, `string_view`, `visit` |

## Device examples

| Example | Concepts |
|---|---|
| [device/vector.cu](device/vector.cu) | a host-created device-visible `vector` initialized and modified by a block-scope device kernel |
| [device/vector_pinned_stack.cu](device/vector_pinned_stack.cu) | a host-created `vector` object on the `cu_managed_main` pinned stack, used directly by a block-scope kernel with device-scope container locks |
| [device/motif_search.cu](device/motif_search.cu) | a nested `vector<vector<string>>` genome searched with thread-scope `find_if`; results returned in a `vector<Hit>` |
| [device/gradebook_thread.cu](device/gradebook_thread.cu) | batched gradebook: many small cohorts, one single-thread policy per cohort |
| [device/gradebook_tile.cu](device/gradebook_tile.cu) | batched gradebook: one 8-lane tile per cohort, four cohorts per block |
| [device/gradebook_block.cu](device/gradebook_block.cu) | batched gradebook: one 64-thread block per larger cohort |
| [device/gradebook_grid.cu](device/gradebook_grid.cu) | batched gradebook: one cooperative grid per large cohort |
| [device/sieve_thread.cu](device/sieve_thread.cu) | batched segmented sieve: many small segments, one single-thread policy per segment |
| [device/sieve_tile.cu](device/sieve_tile.cu) | batched segmented sieve: one 8-lane tile per segment, four segments per block |
| [device/sieve_block.cu](device/sieve_block.cu) | batched segmented sieve: one 64-thread block per larger segment |
| [device/sieve_grid.cu](device/sieve_grid.cu) | batched segmented sieve: one cooperative grid per large segment |

## Device concurrency

| Example | Concepts |
|---|---|
| [device/concurrent_push_back.cu](device/concurrent_push_back.cu) | 4×256 CUDA threads call `push_back` concurrently through the launch helper; the host sorts and verifies `0..1023` |
| [device/score_filters.cu](device/score_filters.cu) | block-policy `remove_copy`, `partition_copy`, and `reverse_copy` with `device_scratch` |

**Pinned-stack caveat:** the pinned-stack example runs on the CUDA-mapped host
stack and opts the target into device-scope container locks. That lets the kernel
call device-callable `vector` methods directly on the pinned-stack object.
Device-scope locks are not coherent with host threads or other devices, so host
and device phases must not overlap; the example initializes the vector before
the kernel and reads it only after synchronization. The element storage remains
in managed memory. Do not use the pinned stack for large or frequently accessed
objects.

The host examples use the host algorithm and numeric facilities from
`<cu_stl/algorithm>` and `<cu_stl/numeric>`, plus the ranges, variant, and
integer `charconv` facilities where useful. Device examples use explicit
device policies and cooperative scopes. The four `gradebook_*` files are the
device-parallel port of the host `gradebook` workload: all process 65,536
scores with per-cohort totals, best/lowest scores, pass counts, and sorted
copies, but they change the cohort granularity from thread to tile to block to
one cooperative grid. The four `sieve_*` files are the device-parallel port of
the host `sieve` workload, using `iota`/`remove_if` over 131,072 candidates;
`sieve_common.hpp` holds the shared base-prime helper and composite predicate.

## Build and run

Build everything with the normal preset. Build one category with the aggregate
targets:

```sh
cmake --build --preset nvcc
cmake --build --preset nvcc --target cu_stl_examples_host
cmake --build --preset nvcc --target cu_stl_examples_device
cmake --build --preset nvcc --target cu_stl_examples
```

Run a host example:

```sh
./build/nvcc/examples/custl_gradebook_example
```

Run a device example:

```sh
./build/nvcc/examples/custl_vector_example
```

The executable target names are `custl_<name>_example`; the aggregate targets
are `cu_stl_examples_host`, `cu_stl_examples_device`, and `cu_stl_examples`.
The Clang preset uses the same names under `build/clang`.
