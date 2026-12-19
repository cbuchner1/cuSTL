# Device algorithms

Device algorithms cover element-wise operations, replacement/reversal, stable
compaction, sorting, reductions, predicates, searches, element queries, and
comparisons; grid-scope collectives use caller-provided scratch. Generic
algorithms accept forward iterators, `reverse` accepts bidirectional iterators,
and sorting requires random access. Device `inner_product` and `reduce` are
also available; see the
[device algorithm notes](../device-algorithms.md).

```{doxygengroup} cu_stl_device_algorithms
:project: cuSTL
:members:
```
