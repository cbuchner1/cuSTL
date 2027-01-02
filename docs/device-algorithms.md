# Device parallel algorithms

Device algorithms use an explicit execution policy passed as the first argument.
They are separate from the host-only overloads; a no-policy call remains the
host API. Generic device algorithms require at least forward iterators and
forward output iterators. `reverse` requires bidirectional iterators, and
`sort`, `stable_sort`, and `partial_sort` require random-access iterators.
Single-pass input-only and output-only iterators are not supported.

Device parallelism is built on CUDA's `cooperative_groups` API. Explicit
execution policies select a thread block, a thread-block tile, a coalesced
group, or a grid group; grid-scope collectives use the caller-provided scratch
buffer and a cooperative launch.

```cpp
#include <cooperative_groups.h>
#include <cu_stl/algorithm>
#include <cu_stl/execution>

namespace cg = cooperative_groups;

__global__ void kernel(int* values, int count)
{
  auto block = cg::this_thread_block();
  auto policy = cu_stl::execution::device(block);
  cu_stl::for_each(policy, values, values + count, [](int& value) { ++value; });
}
```

## Policies

- `cu_stl::execution::device_single_thread{}` — one device thread processes the
  full range. Calling it from multiple threads duplicates the work.
- `cu_stl::execution::device(group)` — wraps an existing cooperative-group
  handle in `device_scope<Group>`.
- `cu_stl::execution::device_scratch(group, buffer, bytes)` — carries the group
  plus an opaque pointer and byte count for caller-provided device-accessible
  scratch storage. The required size depends on the algorithm: count, predicate,
  and search reductions use the first `sizeof(unsigned long long)` bytes, while
  typed reductions, element queries, compaction, and sorting use larger
  documented layouts.

The policy supplies `thread_rank()`, `size()`, and `sync()` through its group.
The current hardware supports `thread_block`, `thread_block_tile<Size>`
(power-of-two sizes 1, 2, 4, 8, 16, and 32), `coalesced_group`, and
`grid_group`; all are usable through `device(group)`. A `multi_grid_group`
policy is not part of the initial support.

A one-thread group skips `group.sync()` and reduction collectives because there
are no other group participants. It remains an explicit cooperative-group
policy; it does not silently become `device_single_thread` or change the
memory scope.

## Compute capability

The device algorithms are validated on compute capability 6.1 (Quadro P4000)
with nvcc and Clang 20.1.8, 22.1.8, and 23.1.7 for `device_single_thread`,
block, coalesced, thread-block tile sizes 1, 2, 4, 8, 16, and 32, and
cooperative grid scopes. `thread_block`, `thread_block_tile<Size>`, `grid_group`,
and cooperative launch are available from sm_60. sm_60 shares the same
pre-Volta code path but has not been runtime-validated.

The CUDA coalesced-group API is documented for compute capability 7.0 and newer
because it relies on independent thread scheduling. cuSTL's algorithms construct
coalesced groups only at warp-uniform points, so the pre-Volta active mask
matches the intended group and the validated scopes work on sm_61. The pre-Volta
guarantee does not cover user-created coalesced groups formed under divergent
branches, or the match-based partitioning APIs (`match_any`, `match_all`,
`labeled_partition`, `binary_partition`), which are unavailable below sm_70.
`multi_grid_group` is not supported.

## Algorithm set

The device overloads currently cover element-wise operations:

- `for_each`
- `copy`, `copy_n`
- `transform` (unary and binary)
- `fill`, `fill_n`
- `generate`, `generate_n`
- `replace`, `replace_if`
- `reverse`
- `copy_if`, `remove`, `remove_if`
- `sort`, `stable_sort`, `partial_sort`

In addition, the newer classic algorithms have group-policy parallel
overloads where their semantics allow it:

- `is_partitioned`, `swap_ranges`, `replace_copy`, `replace_copy_if`, and
  `reverse_copy` support group policies directly. `is_partitioned` uses group
  reductions, so grid-scope use requires `device_scratch`; the other four need
  no scratch.
- `remove_copy`, `remove_copy_if`, and `partition_copy` support
  `device_scratch` group policies and preserve stable output order. They require
  forward input and output iterators.
- The remaining newer sequence/search/set/permutation algorithms (`unique`,
  `partition`, `stable_partition`, `nth_element`, `rotate`, `merge`,
  `inplace_merge`, `shuffle`, `is_sorted`, `search`, set operations,
  permutations, `shift_left`, `shift_right`, `is_permutation`,
  `lexicographical_compare`, `sample`, `copy_backward`, `for_each_n`, `clamp`,
  and `minmax`) are available with `device_single_thread`. They are serial by
  design; group-policy calls are rejected by a static_assert. The scalar
  helpers are host/device callable.

`copy`, `copy_n`, `copy_if`, `transform`, `fill_n`, and `generate_n` return the
output end iterator, matching the host overloads. `for_each` returns the
function object after application. `remove` and `remove_if` return the new end
iterator. `fill`, `generate`, `replace`, `replace_if`, and `reverse` return
`void`. The generic algorithms require forward or stronger iterators, while
the output-taking forms require forward output iterators. They acquire no
container locks.

Stable compaction uses the `device_single_thread` policy directly, or a
`device_scratch` policy for parallel scopes. `copy_if`, `remove_copy`,
`remove_copy_if`, and `partition_copy` need prefix-count scratch only;
`remove`/`remove_if` stage surviving elements in scratch to avoid overwriting
unread input. For a group of `G` threads and a range of `N` elements:

- `copy_if`, `remove_copy`, `remove_copy_if`, and `partition_copy` require
  `(G + 1) * sizeof(std::size_t)` bytes;
- `remove` and `remove_if` require
  `align_up((G + 1) * sizeof(std::size_t), alignof(T)) + N * sizeof(T)`
  bytes.

The scratch base must be aligned to at least
`max(alignof(std::size_t), alignof(T))`. The algorithms trap if the buffer is
too small or misaligned.

`sort` and `stable_sort` both use a stable bottom-up merge sort and require
`N * sizeof(T)` bytes of aligned scratch. `partial_sort` currently sorts the
full range. `device_single_thread` uses an in-place serial stable sort and needs
no scratch. They also cover collective reductions, predicates, searches, and
comparisons:

- `count`, `count_if` returning the iterator difference type;
- `all_of`, `any_of`, `none_of` returning `bool`;
- `find`, `find_if`, `find_if_not` returning the first matching iterator;
- `lower_bound`, `upper_bound`, `binary_search`, `equal_range` on sorted ranges;
- `min_element`, `max_element`, `minmax_element` returning the first matching
  iterator or pair of iterators;
- `equal` returning `bool`;
- `mismatch` returning the first mismatching pair of iterators.

`iota`, `inner_product`, `reduce`, `inclusive_scan`, and `exclusive_scan` are
available from `<cu_stl/numeric>` with policy-first device overloads for all
group scopes. Device `inner_product` and `reduce` combine per-thread
contributions in an unspecified order, matching the parallel reduction
semantics. Device scans define a prefix order but require an associative
operation. The exact-order `accumulate`, `partial_sum`, and
`adjacent_difference` functions have serial `device_single_thread` overloads;
group-policy calls are rejected with a static_assert. Use `reduce` or the scan
algorithms for parallel execution.

Every participant in the group receives the same returned value. These
algorithms are available for `device_single_thread`, `thread_block`,
`thread_block_tile<Size>`, `coalesced_group`, and `grid_group`. Grid-scope
reductions and searches require `device_scratch(group, buffer, bytes)` and a
caller-provided scratch buffer in device-accessible memory. The buffer is
initialized by the algorithm, so it can be reused across sequential collective
calls, but must not be shared by concurrent groups. Its required size and
alignment are documented per algorithm; algorithms fail with a device trap when
the supplied buffer is too small. Grid-scope element queries require
`device_scratch`; `min_element`/`max_element` need `G * sizeof(std::size_t)`
bytes and `minmax_element` needs `G * 2 * sizeof(std::size_t)` bytes. Grid-scope
`inner_product` and `reduce` require `G * (sizeof(T) + alignof(T))` bytes as a
safe bound for their internal optional reduction state. Grid-scope scans use
one optional state per block and require
`block_count * (sizeof(T) + alignof(T))` bytes as a safe bound.

Block-scope reductions use a fixed internal shared-memory reduction over up to
32 warps. Blocks smaller than 32 threads and partial warps are supported. Tile
and coalesced reductions use the cooperative-groups reduction primitives.
Grid-scope count, predicate, and search reductions use atomics on the first
caller-provided scratch word; typed reductions and element queries use
group-sized scratch state, and sorting/compaction use their staging layouts.
Block scans use cooperative-groups scans within each warp and shared memory for
the cross-warp offsets; tile and coalesced scans use cooperative-groups scans
directly. Grid scans scan per-block totals through the caller-provided scratch.
Device scans require an associative operation, forward input and output
iterators, and non-overlapping input and output ranges. For group scopes the
scan value type must be trivially copyable and default constructible.

The scalar helpers `min`, `max`, `gcd`, `lcm`, and `midpoint` are host/device
callable. `iota`, `inner_product`, `reduce`, `inclusive_scan`, and
`exclusive_scan` have policy-first device overloads for all group scopes.
`accumulate`, `partial_sum`, and `adjacent_difference` have serial
`device_single_thread` overloads only, with group-policy calls rejected by a
static_assert; see [Numeric algorithms](numeric.md).

Parallel numeric alternatives for the exact-order `device_single_thread`
operations are `reduce` for `accumulate`, `inclusive_scan`/`exclusive_scan` for
`partial_sum`, and a composition of a first-element write with a shifted binary
`transform` for `adjacent_difference`. `adjacent_difference` has no direct
group-policy overload. See [Numeric algorithms](numeric.md#parallel-alternatives).

## Collective semantics

- All threads in the cooperative group must call the same algorithm with
  compatible args.
- The group synchronizes at algorithm entry and exit, except for a group of
  size one, where there are no other participants.
- The range is split into contiguous slices by group rank. If the group is
  larger than the range, ranks without work still participate in the
  synchronization.
- A block, tile, or coalesced policy is scoped to its group. If multiple groups
  in a grid use the same policy, each group processes the full range unless the
  caller selects one group or gives the groups disjoint ranges.
- A grid policy is collective across the entire grid and requires a cooperative
  launch. Grid reductions and searches additionally require `device_scratch`.
- Do not mutate the same range concurrently through another host or device
  thread. Use a phase boundary or external synchronization.

## Launch helpers

`<cu_stl/cooperative>` provides:

```cpp
int maximum = cu_stl::cooperative_max_blocks(kernel, dim3(256));
cudaError_t error = cu_stl::launch<cu_stl::execution::grid_scope>(
    kernel, dim3(blocks), dim3(256), args...);
```

- `cooperative_max_blocks(kernel, block, dynamic_shared)` returns the maximum
  cooperative grid size, or zero if cooperative launch is unavailable.
- `launch<Scope>(kernel, grid, block, args...)` selects ordinary launch for
  `block_scope`, `coalesced_scope`, `thread_scope`, and `tile_scope<Size>`,
  and validated cooperative launch for `grid_scope`.
- `launch_ex<Scope>(kernel, grid, block, stream, dynamic_shared, args...)`
  adds explicit stream and shared-memory arguments.
- `launch<Scope>(kernel, plan, args...)` accepts any launch-plan-like object
  with public `grid` and `block` fields. The plan type is not coupled to
  cuSTL; cuDense's `LaunchPlan` or an application-owned plan can be passed
  directly without adding a package dependency. If the plan object also has a
  `dynamicSharedBytes` field, that dynamic shared-memory request is forwarded
  to the launch; plans without the field use zero dynamic shared memory.
- `launch_with_plan(kernel, plan, stream, args...)` consumes a neutral
  `cu_launch::LaunchPlan`, validates its target device, scope/shape, scratch
  metadata, opt-in state, carveout, and cooperative-grid occupancy, and applies
  the required attributes before launching. The
  `launch_with_plan<Scope>(kernel, plan, stream, args...)` overload also
  rejects a plan whose recorded scope does not match the host scope tag.
- `prepare_launch<Scope>(kernel, grid, block, dynamic_shared, prepared)`
  prepares a cached `cu_launch::PreparedLaunch` for a raw shape. The prepared
  object can be reused with
  `launch<Scope>(kernel, prepared, args...)`,
  `launch_ex<Scope>(kernel, prepared, stream, args...)`, and
  `launch_with_plan(kernel, prepared, stream, args...)`.
  `prepare_launch<Scope>(kernel, plan, prepared)` provides the same caching for
  a neutral plan, and prepared launches are scope-checked.
- `execution::thread_scope` maps to cuDense's Thread execution scope: one
  independent work item per thread with ordinary launch semantics. It is
  distinct from `coalesced_scope`, which remains a cooperative-group execution
  policy and is not accepted as a neutral Thread-scope alias.

The legacy shape helpers produce a neutral cuLaunch plan and delegate
validation and launch to `<cu_launch/launcher.hpp>`; they no longer keep a
parallel occupancy/cooperative launch implementation. For a neutral cuLaunch
plan, `launch_with_plan()` remains the primary entry point and applies the full
device/opt-in/carveout/cooperative contract. The scope tags are host-side
declarations; the kernel still creates its own `cooperative_groups` handle and
execution policy.

The legacy shape mapping is `thread_scope` to Thread, `tile_scope<Size>` to
Tile, `block_scope` to Block, `grid_scope` to Grid, and `coalesced_scope` to
the neutral Unspecified scope. Coalesced is represented as Unspecified because
it describes a cooperative-group policy rather than a team-size mapping; it
still uses an ordinary launch.

Block, tile, and coalesced policies use ordinary kernel launches. Only grid
policies require the cooperative launch helper. The scope tags make the launch
choice explicit on the host side while the kernel still constructs its own
group:

```cpp
auto error = cu_stl::launch<cu_stl::execution::grid_scope>(
    grid_kernel, dim3(2), dim3(64), values, count);
```

The launch helpers live in `<cu_stl/cooperative>` in namespace `cu_stl`; the
scope tags and execution policies live in `<cu_stl/execution>` in namespace
`cu_stl::execution`.

## Device stack size

CUDA kernel launch APIs have no per-launch stack-size parameter, so `launch` and
`launch_ex` do not change the stack size. The device stack limit is device-wide
and is raised with the CUDA runtime before launching:

```cpp
if(cudaDeviceSetLimit(cudaLimitStackSize, 16384) != cudaSuccess)
{
  // report the failure
}
auto error = cu_stl::launch<cu_stl::execution::grid_scope>(
    kernel, grid, block, args...);
```

This affects every kernel on the current device, is not stream-ordered, and
should be set once during initialization rather than per launch. The current
value can be queried with `cudaDeviceGetLimit(cudaLimitStackSize, &bytes)`.

Stack overflow is an execution-time fault, not a launch-time error. Because the
launch helpers return before the kernel runs, they cannot detect it or suggest
a larger limit. After synchronization, a stack overflow may appear as
`cudaErrorHardwareStackError` or as a more general fault such as
`cudaErrorIllegalAddress`; after such a fault the CUDA context is poisoned and
the process must be terminated. `cudaFuncGetAttributes` exposes local memory
and register usage but not worst-case call-stack usage. Static stack-frame
information from the compiler (`ptxas -v`) is useful at build time, but the
required limit can still depend on runtime call depth.


## Iterator categories

Forward iterators are processed in the same contiguous slices as random-access
iterators. The difference is that the slice position and offset are found by
traversal rather than constant-time arithmetic, so a forward path pays O(n)
distance/offset work per participant. The random-access path is unchanged and
remains the fast path. Forward output iterators are advanced to the matching
output offset; counted forms return the advanced iterator.

Device containers with forward iterators (`forward_list` and the unordered
containers) can be used with the forward-capable algorithms. `list`, `map`,
`set`, and the other bidirectional containers can be used with read-only
algorithms, and `reverse` accepts their bidirectional iterators. Mutating
algorithms on ordered associative containers can invalidate container
invariants, so use them only where the container contract permits it.

## Next work

Single-pass input-only and output-only iterators are not supported. Sorting
remains random-access by standard. `accumulate`, `partial_sum`, and
`adjacent_difference` are available with `device_single_thread` for exact serial
order; group-policy calls are rejected with a static_assert, and parallel group
use goes through `reduce` or the scan algorithms. The
current implementation covers element-wise operations, replacements/reversal, stable
compaction/removal, sorting, reductions, scans, predicates, searches/bounds,
element queries, comparisons, and device `iota`/`inner_product`/`reduce`; the
newer sequence/search/set/permutation algorithms are available serially with
`device_single_thread`, and group-policy calls are rejected by a static_assert.
