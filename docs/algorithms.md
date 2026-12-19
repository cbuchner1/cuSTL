# Algorithms

## Current scope

`<cu_stl/algorithm>` provides a host-only algorithm subset. The entry points are
intentionally not `__device__` functions: device algorithms need a safe,
explicit model for parallelism scope, and that design is deferred to a later
milestone. A host caller can use the algorithms with cuSTL containers, raw
pointers and arrays, and other host-side iterators.

The current release includes:

- sorting: `sort`, `stable_sort`, `partial_sort`;
- searching and bounds: `find`, `find_if`, `find_if_not`, `binary_search`,
  `lower_bound`, `upper_bound`, `equal_range`;
- copying, transforming and filling: `copy`, `copy_n`, `copy_if`, `transform`,
  `fill`, `fill_n`, `generate`, `generate_n`;
- mutating sequence operations: `remove`, `remove_if`, `replace`, `replace_if`,
  `reverse`;
- reduction and element queries: `min`, `max`, `min_element`, `max_element`,
  `minmax_element`, `for_each`, `count`, `count_if`;
- predicates and comparison: `all_of`, `any_of`, `none_of`, `equal`, `mismatch`.

`accumulate` and `iota` are provided by the separate `<cu_stl/numeric>` header;
see [Numeric algorithms](numeric.md).

The overloads with a comparator, predicate or binary operation accept the
corresponding caller-supplied function object. `vector<bool>` proxy iterators
are supported by the internal swap path.

## Requirements and behavior

Algorithms retain their standard iterator-category requirements. Sorting and
`partial_sort` require random-access iterators; the bound searches require
forward iterators; `reverse` requires bidirectional iterators. Some operations
need move-assignable or equality-comparable element types, as in the
corresponding standard algorithms.

The implementations are intentionally modest and allocation-free:

- `sort` uses an in-place heapsort, `O(n log n)`.
- `stable_sort` uses a stable insertion sort, `O(n^2)`.
- `partial_sort` uses selection of the smallest elements, with cost
  proportional to the selected prefix times the remaining range.

These are correctness-first choices for the first host release. They can be
improved later without changing the public signatures.

Algorithms operate directly on iterators and do **not** acquire container
locks. The same rule as for references and iterators applies: do not run an
algorithm over a container while another host or device thread mutates that
container. Use a phase boundary, external locking, or a copied snapshot.

## Future work

Device algorithms are deliberately deferred. The unresolved question is not
syntax but execution scope: a CUDA kernel can execute an algorithm from one
thread, from every thread of a block, from a warp tile, or collectively from a
cooperative grid, and each scope has different synchronization and progress
requirements. That scope has to be communicated explicitly and safely.

The intended direction is **not** to make the parallelism scope a required
template argument. A template parameter can encode the group type, but it
cannot carry the runtime group identity, rank, size, or `sync()` operation. The
recommended shape is a runtime execution policy passed as the first function
argument, analogous to the standard execution-policy overloads:

```cpp
cu_stl::sort(first, last);                    // host, no policy
cu_stl::sort(first, last, compare);           // host, no policy

// Future device API sketch:
cu_stl::sort(cu_stl::execution::device_single_thread{}, first, last);
cu_stl::sort(cu_stl::execution::device(cg), first, last, compare);
```

A policy type such as `execution::device_scope<Group>` would hold the
cooperative-group handle by value. The algorithm template would deduce `Group`
from the policy, so callers would not spell a group template argument. The
policy supplies the group for `thread_rank()`, `size()`, and `sync()`.

Important decisions for that future work:

- Host execution and device single-thread execution are not equivalent. Host
  error handling, memory reachability, and compilation rules differ. The host
  default should not silently stand in for a device single-thread call.
- A no-policy call should remain the host API for now. When device support is
  introduced, use explicit device policies first (`device_single_thread` and a
  cooperative-group policy) so device call sites are auditable. Whether a
  later release also treats a no-policy device call as single-threaded is a
  separate ergonomic decision.
- A cooperative-group policy is collective: all threads in the group must call
  the algorithm with compatible arguments. The implementation must define
  group synchronization points, return-value semantics for all participants,
  and behavior when the group is larger than the available work.
- A grid-group policy requires a cooperative launch. A block or warp-tile
  policy has narrower scope. The policy must state these launch requirements.
- Algorithms that need temporary storage need a separate scratch-allocation
  decision; a group handle does not provide storage.
- The implementation should begin with a small set of well-understood
  algorithms and a conservative group concept rather than promising full
  standard-algorithm parity.

This keeps the current host API clean and leaves room for an explicit,
reviewable execution-scope design later.
