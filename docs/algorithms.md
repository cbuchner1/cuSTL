# Algorithms

## Current scope

`<cu_stl/algorithm>` provides a host algorithm subset and explicit
device-policy overloads. A no-policy call remains the host API. A host caller
can use the algorithms with cuSTL containers, raw pointers and arrays, and
other host-side iterators.

The current implementation includes:

- sorting: `sort`, `stable_sort`, `partial_sort`;
- searching and bounds: `find`, `find_if`, `find_if_not`, `binary_search`,
  `lower_bound`, `upper_bound`, `equal_range`;
- copying, transforming and filling: `copy`, `copy_n`, `copy_if`, `transform`,
  `fill`, `fill_n`, `generate`, `generate_n`;
- mutating sequence operations: `remove`, `remove_if`, `replace`, `replace_if`,
  `reverse`;
- reduction and element queries: `min`, `max`, `min_element`, `max_element`,
  `minmax_element`, `for_each`, `count`, `count_if`;
- predicates and comparison: `all_of`, `any_of`, `none_of`, `equal`, `mismatch`;
- additional sequence operations: `unique`, `partition`, `stable_partition`,
  `nth_element`, `rotate`, `merge`, `inplace_merge`, `shuffle`,
  `is_sorted`, `is_sorted_until`, `copy_backward`, `for_each_n`;
- search and set families: `search`, `find_end`, `search_n`, `includes`,
  `set_union`, `set_intersection`, `set_difference`,
  `set_symmetric_difference`;
- permutations and scalar helpers: `next_permutation`, `prev_permutation`,
  `clamp`, `minmax`;
- additional classic algorithms: `shift_left`, `shift_right`,
  `is_permutation`, `lexicographical_compare`, `partition_copy`,
  `is_partitioned`, `swap_ranges`, `sample`, `remove_copy*`,
  `replace_copy*`, `reverse_copy`.

`accumulate`, `iota`, `inner_product`, `reduce`, and the scan algorithms
`inclusive_scan`/`exclusive_scan` are provided by the separate
`<cu_stl/numeric>` header; see [Numeric algorithms](numeric.md).

The overloads with a comparator, predicate or binary operation accept the
corresponding caller-supplied function object. `vector<bool>` proxy iterators
are supported by the internal swap path.

## Requirements and behavior

Algorithms retain their standard iterator-category requirements. Sorting and
`partial_sort` require random-access iterators; the bound searches require
forward iterators; `reverse` requires bidirectional iterators. Some operations
need move-assignable or equality-comparable element types, as in the
corresponding standard algorithms. Device overloads honor the same minimum
categories, but require forward output iterators for the output-taking forms;
single-pass input-only and output-only iterators are not supported.

The host implementations are intentionally modest and allocation-free:

- `sort` uses an in-place heapsort, `O(n log n)`.
- `stable_sort` uses a stable insertion sort, `O(n^2)`.
- `partial_sort` uses selection of the smallest elements, with cost
  proportional to the selected prefix times the remaining range.
- `nth_element` uses median-of-three quickselect with average linear cost.
  Adversarial inputs can approach quadratic cost.

These are correctness-first choices for the host implementation. They can be improved
later without changing the public signatures.

Algorithms operate directly on iterators and do **not** acquire container
locks. The same rule as for references and iterators applies: do not run an
algorithm over a container while another host or device thread mutates that
container. Use a phase boundary, external locking, or a copied snapshot.

## Device algorithms

Device overloads take an explicit execution policy from `<cu_stl/execution>`
as their first argument. They are separate from the host overloads. The
current device set covers:

- element-wise operations: `for_each`, `copy`, `copy_n`, `copy_if`, `transform`,
  `fill`, `fill_n`, `generate`, `generate_n`, `replace`, `replace_if`,
  `reverse`;
- stable compaction: `remove`, `remove_if`;
- sorting: `sort`, `stable_sort`, `partial_sort`;
- reductions and predicates: `count`, `count_if`, `all_of`, `any_of`,
  `none_of`;
- searches and bounds: `find`, `find_if`, `find_if_not`, `lower_bound`,
  `upper_bound`, `binary_search`, `equal_range`;
- element queries: `min_element`, `max_element`, `minmax_element`;
- comparisons: `equal`, `mismatch`.

The newer sequence, search, set, permutation, classic-copy, and scalar
operations listed in the host scope above have `device_single_thread` overloads.
They execute
serially in the device thread and deliberately do not add group-policy parallel
implementations; group-policy calls are rejected by a static_assert with a
serial-algorithm message.

Device `iota`, `inner_product`, `reduce`, `inclusive_scan`, and
`exclusive_scan` are in `<cu_stl/numeric>`. The scalar helpers `min`, `max`,
`gcd`, `lcm`, and `midpoint` are host/device callable.

`copy`, `copy_n`, `copy_if`, `transform`, `fill_n`, and `generate_n` return the
output end iterator; `for_each` returns the function object; `remove` and
`remove_if` return the new end iterator; the element queries return iterators;
and `sort`/`stable_sort`/`partial_sort` return `void`.

Device policies wrap a cooperative-group handle by value, synchronize at
algorithm entry and exit, and partition the range by group rank. Grid-scope
collectives require a cooperative launch. Grid reductions, searches, element
queries, `inner_product`, scans, compaction, and sorting require
caller-provided scratch through `device_scratch`; the required sizes are
documented in
[Device parallel algorithms](device-algorithms.md).

`sort` and `stable_sort` share a stable bottom-up merge sort that requires
`N * sizeof(T)` bytes of aligned scratch; `partial_sort` currently sorts the
full range. `device_single_thread` uses a serial in-place stable sort and needs
no scratch. See [Device parallel algorithms](device-algorithms.md) for the API,
supported scopes, launch requirements, and collective semantics.

## Future work

Device generic algorithms accept forward iterators, `reverse` accepts
bidirectional iterators, and sorting remains random-access by standard.
Single-pass input-only and output-only iterators are not supported.
`accumulate`, `partial_sum`, and `adjacent_difference` have serial
`device_single_thread` overloads and reject group policies with a static_assert
because their order is part of the operation contract. Further host algorithm
improvements can proceed without changing the device policy model.
