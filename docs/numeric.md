# Numeric algorithms

`<cu_stl/numeric>` provides a numeric subset:

- `accumulate(first, last, initial)` folds a range with `+`;
- `accumulate(first, last, initial, operation)` folds a range with a caller
  supplied binary operation;
- `inclusive_scan(first, last, result)` writes an inclusive prefix scan with
  `+`;
- `inclusive_scan(first, last, result, operation)` writes an inclusive prefix
  scan, starting with the first input element;
- `inclusive_scan(first, last, result, operation, initial)` writes an inclusive
  prefix scan with an initial value;
- `exclusive_scan(first, last, result, initial)` writes an exclusive prefix
  scan with `+`;
- `exclusive_scan(first, last, result, initial, operation)` writes an exclusive
  prefix scan with an initial value and a caller-supplied operation;
- `iota(first, last, value)` assigns consecutive values to a range;
- `inner_product(first1, last1, first2, initial)` forms an inner product;
- `transform_reduce(first, last, initial, operation, transform)` transforms
  and reduces one range;
- `transform_reduce(first1, last1, first2, initial)` and its operation
  overloads form a transformed binary reduction;
- `transform_inclusive_scan` and `transform_exclusive_scan` write transformed
  prefix scans;
- `reduce(first, last, initial)` reduces a range with `+`;
- `reduce(first, last, initial, operation)` reduces with a caller-supplied
  operation;
- `partial_sum(first, last, result)` writes partial sums;
- `partial_sum(first, last, result, operation)` writes partial sums with a
  caller-supplied operation;
- `adjacent_difference(first, last, result)` writes adjacent differences;
- `adjacent_difference(first, last, result, operation)` writes adjacent
  differences with a caller-supplied operation;
- `gcd(m, n)` and `lcm(m, n)` operate on integral types;
- `midpoint(a, b)` returns the midpoint of arithmetic values or pointers.

The scalar helpers `gcd`, `lcm`, and `midpoint` are host/device callable.

## Device availability

- `iota`, `inner_product`, `reduce`, `inclusive_scan`, `exclusive_scan`,
  `transform_reduce`, `transform_inclusive_scan`, and
  `transform_exclusive_scan` have policy-first device overloads for all
  supported group scopes.
- `accumulate`, `partial_sum`, and `adjacent_difference` have serial
  `device_single_thread` overloads. Group-policy calls are rejected at compile
  time with a static_assert because their serial order is part of the operation
  contract. For parallel device semantics use `reduce` or the scan algorithms.
- The host overloads remain exact-order implementations.

Device `accumulate`, `partial_sum`, and `adjacent_difference` execute on one
thread and process the full range. They do not use group state and do not
require group participation.

## Parallel semantics

Device `inner_product` and `reduce` accumulate per-thread contributions and
combine them with the supplied operation, so their reduction order is
unspecified. Use them with associative/commutative operations. For the exact
serial order, use the host overloads or the serial device overloads.

Device `inclusive_scan`, `exclusive_scan`, `transform_inclusive_scan`, and
`transform_exclusive_scan` define the output order, but the binary operation
must be associative for the parallel implementation. The initial value is
included once. As with other parallel algorithms, do not pass a non-associative
operation if the device and host results must agree.

## Parallel alternatives

The exact-order functions that have only `device_single_thread` overloads have
these parallel device alternatives:

| Exact-order function | Parallel device option |
| --- | --- |
| `accumulate` | `reduce(policy, first, last, initial)` or `reduce(policy, first, last, initial, operation)` |
| `partial_sum` | `inclusive_scan(policy, first, last, result)` or `inclusive_scan(policy, first, last, result, operation)`; `exclusive_scan` adds a leading initial value |
| `adjacent_difference` | No direct group overload. For a non-empty range, write `result[0] = *first` once, then use the binary `transform` over `[next(first), last)` and `[first, ...)` to write `[next(result), ...)` with the difference operation. This is a composition, not a single collective API. |

`reduce` uses unspecified parallel reduction order. `inclusive_scan` and
`exclusive_scan` define output order but require an associative operation. For
non-associative operations, differences between the exact serial overload and
the parallel alternative are expected.

## Device requirements

- Device algorithms require at least forward input iterators and forward output
  iterators.
- For group scopes, scan state must be trivially copyable and default
  constructible. The implementation uses an internal optional value state and
  cooperative-groups scans.
- Input and output ranges must not overlap for device scans. The serial
  `device_single_thread` overloads for `partial_sum` and
  `adjacent_difference` support in-place operation; group scans do not.
- Grid-scope scans require `device_scratch`. The required buffer is
  `block_count * (sizeof(T) + alignof(T))` bytes as a safe bound, where
  `block_count` is the number of blocks in the grid. The buffer must be aligned
  to at least `alignof(T)`. Grid scans require a cooperative launch.
- Grid-scope `inner_product` and `reduce` require scratch sized for the group,
  not for the total number of blocks: `G * (sizeof(T) + alignof(T))` bytes.
- Block scans use shared memory and support block sizes up to 1024; partial
  warps and blocks smaller than 32 threads are supported.
- Tile and coalesced scans use the cooperative-groups scan primitives, which are
  available for `thread_block_tile<Size>` and `coalesced_group`.

## Exact-order functions

`accumulate`, `partial_sum`, and `adjacent_difference` are available on the
device only with `device_single_thread`. Their order is:

- `accumulate`: left fold `(((initial op e0) op e1) ...)`;
- `partial_sum`: `partial_sum[0] = e0`, then
  `partial_sum[i] = op(partial_sum[i-1], e_i)`;
- `adjacent_difference`: `result[0] = e0`, then
  `result[i] = op(e_i, e_{i-1})`.

If a group scope is required, call `reduce` for a commutative/associative fold,
or `inclusive_scan`/`exclusive_scan` for a prefix scan. Those APIs make the
parallel semantics explicit.

Numeric functions operate directly on iterators and do not acquire container
locks. The same rule as for references and iterators applies: do not run them
over a container while another host or device thread mutates that container.
