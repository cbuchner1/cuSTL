# Numeric algorithms

`<cu_stl/numeric>` provides a small numeric subset:

- `accumulate(first, last, initial)` folds a range with `+`;
- `accumulate(first, last, initial, operation)` folds a range with a caller
  supplied binary operation;
- `iota(first, last, value)` assigns consecutive values to a range;
- `inner_product(first1, last1, first2, initial)` forms an inner product;
- `reduce(first, last, initial)` reduces a range with `+`;
- `reduce(first, last, initial, operation)` reduces with a caller-supplied
  operation;
- `partial_sum(first, last, result)` writes partial sums;
- `adjacent_difference(first, last, result)` writes adjacent differences;
- `gcd(m, n)` and `lcm(m, n)` operate on integral types;
- `midpoint(a, b)` returns the midpoint of arithmetic values or pointers.

The scalar helpers `gcd`, `lcm`, and `midpoint` are host/device callable.
`iota`, `inner_product`, and `reduce` have policy-first device overloads in
addition to their host overloads. `accumulate`, `partial_sum`, and
`adjacent_difference` remain host-only because their serial order is part of
the operation contract.

The device `inner_product` and `reduce` accumulate per-thread contributions and
combine them with the supplied operation, so their reduction order is
unspecified. Use them with associative/commutative operations; for the exact
serial order, use the host overloads. Device `iota`, `inner_product`, and
`reduce` require forward iterators. See
[Device algorithms](device-algorithms.md).

Numeric functions operate directly on iterators and do not acquire container
locks. The same rule as for references and iterators applies: do not run them
over a container while another host or device thread mutates that container.
