# Numeric algorithms

`<cu_stl/numeric>` provides a small, host-only numeric subset:

- `accumulate(first, last, initial)` folds a range with `+`;
- `accumulate(first, last, initial, operation)` folds a range with a caller
  supplied binary operation;
- `iota(first, last, value)` assigns consecutive values to a range.

These functions are intentionally not `__device__` functions. Device numeric
algorithms are deferred together with the device-algorithm work; see
[Algorithms](algorithms.md#future-work).

Numeric functions operate directly on iterators and do not acquire container
locks. The same rule as for references and iterators applies: do not run them
over a container while another host or device thread mutates that container.
