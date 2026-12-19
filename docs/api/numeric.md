# Numeric algorithms

`<cu_stl/numeric>` provides numeric reductions, scans, and scalar helpers.
`iota`, `inner_product`, and `reduce` have policy-first device overloads;
`accumulate`, `partial_sum`, and `adjacent_difference` remain host-only because
their serial order is part of their contract. See the
[numeric algorithm notes](../numeric.md) and
[device algorithm notes](../device-algorithms.md).

```{doxygengroup} cu_stl_numeric
:project: cuSTL
:members:
```
