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
| [host/gradebook.cpp](host/gradebook.cpp) | `vector`, `array`, `copy`, `sort`, `accumulate`, min/max, `count_if`, `for_each` |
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
| [host/sieve.cpp](host/sieve.cpp) | bit-packed `vector<bool>`, `iota`, `remove_if`, Eratosthenes sieve |
| [host/attendance.cpp](host/attendance.cpp) | fixed-size `bitset`, `array` |
| [host/command_parser.cpp](host/command_parser.cpp) | `string_view`, `string`, `unordered_multiset` duplicate counts |
| [host/bracket_check.cpp](host/bracket_check.cpp) | `stack`, `string_view` |
| [host/priority_tasks.cpp](host/priority_tasks.cpp) | `priority_queue` with a user-defined ordering |

## Device examples

| Example | Concepts |
|---|---|
| [device/vector.cu](device/vector.cu) | a device-visible `vector` initialized with `iota` on the host and modified by a kernel |
| [device/vector_pinned_stack.cu](device/vector_pinned_stack.cu) | a `vector` object on the `cu_managed_main` zero-copy pinned stack, modified by a kernel |
| [device/motif_search.cu](device/motif_search.cu) | a nested `vector<vector<string>>` genome searched on the device for a DNA motif; results returned in a `vector<Hit>` |

## Device concurrency

| Example | Concepts |
|---|---|
| [device/concurrent_push_back.cu](device/concurrent_push_back.cu) | 4×256 CUDA threads call `push_back` concurrently; the host sorts and verifies `0..1023` |

**Zero-copy caveat:** the pinned-stack example places the vector object and its
lock on the CUDA-mapped host stack. GPU accesses to those fields go over
PCIe/NVLink and are significantly slower than managed or device-memory access.
The vector's element storage still lives in managed memory. Do not use the
pinned stack for large or frequently accessed objects.

The host examples use the host-only algorithm and numeric facilities from
`<cu_stl/algorithm>` and `<cu_stl/numeric>`. Device
algorithms are deferred; the design direction is described in
[the algorithm notes](../docs/algorithms.md#future-work). Matching device
versions of the host examples are a later milestone.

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
