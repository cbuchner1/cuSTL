# cuSTL

cuSTL is a significant, header-only subset of the C++ STL for objects that live in
CUDAManagedHeap's managed heap. It provides host/device containers, host and
device algorithm and numeric subsets, and explicit cooperative device
algorithms.

cuSTL is still in a prototyping and experimental phase. Its API, container
coverage, concurrency behavior, and packaging may change incompatibly. See the
repository README for the current status, the [feature overview](feature-overview.md)
for the detailed header and type inventory, the [limitations](limitations.md)
page for known gaps, and the [design notes](design.md) for the concurrency
contract.

```{toctree}
:maxdepth: 2
:caption: Guides

feature-overview
design
associative-containers
algorithms
numeric
modern-utilities
device-algorithms
standard-library-interop
cudamanagedheap-integration
limitations
testing
api/index
```
