# Numeric algorithms

`<cu_stl/numeric>` provides numeric reductions, scans, and scalar helpers.
`iota`, `inner_product`, `reduce`, `inclusive_scan`, and `exclusive_scan` have
policy-first device overloads for all supported group scopes. `accumulate`,
`partial_sum`, and `adjacent_difference` have serial `device_single_thread`
overloads only; group-policy calls are rejected by a static_assert because
their serial order is part of their contract. Device parallel alternatives are
`reduce` for `accumulate`, `inclusive_scan`/`exclusive_scan` for `partial_sum`,
and a shifted `transform` composition for `adjacent_difference`. See the
[numeric algorithm notes](../numeric.md) and
[device algorithm notes](../device-algorithms.md).

```{doxygengroup} cu_stl_numeric
:project: cuSTL
:members:
```
