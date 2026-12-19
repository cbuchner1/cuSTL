# cuSTL

cuSTL is a small, header-only subset of the C++ STL for objects that live in
CUDAManagedHeap's managed heap. It provides host/device containers and a
host-only algorithm and numeric subset.

cuSTL is still in a prototyping and experimental phase. Its API, container
coverage, concurrency behavior, and packaging may change incompatibly. See the repository README for the current status and the
[design notes](design.md) for the concurrency contract.

```{toctree}
:maxdepth: 2
:caption: Guides

design
associative-containers
algorithms
numeric
cudamanagedheap-integration
testing
api/index
```
