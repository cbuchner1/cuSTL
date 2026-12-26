# Standard library interoperability

cuSTL deliberately reuses the C++ standard library where the standard facility
is usable from both host and device code with both supported compilers. This
page records what has been verified, what cuSTL replaces, and the rules for
adding aliases.

## Policy

- A standard facility is reused directly only after it has been verified for
  both host and device use with nvcc 12.9 and Clang. Constant expressions and
  type traits may be verified by compilation; stateful facilities need runtime
  evidence too.
- cuSTL implements a replacement only when the standard facility is not
  device-callable on a supported toolchain, or when the facility is inherently
  tied to the managed heap.
- Do not add a cuSTL alias, wrapper, or forwarding header for a host-only
  facility. An alias is allowed only when the underlying facility is usable on
  both host and device and the alias adds a concrete API benefit.
- Use qualified `std::` names for reusable standard facilities unless an alias
  has been deliberately added. Do not assume that a standard class works in
  device code merely because it compiles on the host.

The current CUDA build receives `--expt-relaxed-constexpr` from the
`cu_managed` CMake target for nvcc. That flag is required for the nvcc device
uses of `std::numeric_limits` and other constexpr standard functions described
below.

## Verified standard facilities

| Facility | Host/device status | Guidance |
| --- | --- | --- |
| `<limits>`, `std::numeric_limits` | Verified with nvcc 12.9 and Clang 22. Basic queries compile and run on the device, including `max`, `min`, `digits`, `infinity`, and `quiet_NaN`. | Use `std::numeric_limits` directly. cuSTL does not provide a `numeric_limits` port. |
| `<numbers>`, `std::numbers` | Verified with nvcc 12.9 and Clang 22. | Use `std::numbers` directly. cuSTL does not provide a `numbers` port. |
| `std::counted_iterator`, `std::common_iterator`, `std::default_sentinel`, `std::move_sentinel`, `std::unreachable_sentinel` (`<iterator>`) | Verified with nvcc 12.9 and Clang 22. Counted and common iteration, sentinel comparison, and `move_sentinel` comparison were compiled and run on the device. | Use the standard adaptors directly. cuSTL does not duplicate them. |
| `std::iter_value_t`, `std::iter_difference_t`, `std::iter_rvalue_reference_t` | Verified as device-usable with nvcc 12.9 and Clang 22. | Use the standard aliases directly. |
| `std::iter_reference_t` | Not usable from Clang device code: its definition expands through host-only `std::declval`. It works with nvcc. | Use `cu_stl::iter_reference_t` in host/device code. |
| Iterator tags (`std::input_iterator_tag` and related tags) | Verified and already aliased in `cu_stl`. | Tags may be named through `cu_stl` or `std`. |
| `<type_traits>`, `<utility>`, `<cstddef>`, `<cstdint>` | Used throughout cuSTL host/device code with both toolchains. | Use the standard facilities directly. |
| `std::iterator_traits`, `std::advance`, `std::distance` | Verified as device-usable with both toolchains. | Use the standard facilities directly where no cuSTL API is involved. cuSTL currently retains its own versions for its container API; they are aliasing candidates. |
| `std::reverse_iterator`, `std::move_iterator` | Verified with nvcc 12.9 and Clang 22 by running reverse traversal and move-iterator queries on the device. | Standard versions can be used directly. cuSTL containers currently expose `cu_stl::reverse_iterator` and `cu_stl::move_iterator`; those are aliasing candidates, not device-support requirements. |

## cuSTL-required implementations

| Facility | Why cuSTL provides it |
| --- | --- |
| Containers (`vector`, `deque`, `list`, `forward_list`, `map`, `set`, `unordered_*`, `string`, and others) | The standard containers are not device-capable containers for managed-heap storage and do not provide cuSTL's concurrency contract. |
| Algorithms, numeric operations, and device algorithms | Standard algorithm implementations are not device-callable in the required forms and do not accept cuSTL device policies. |
| `cu_stl::iter_reference_t` | The standard alias is not device-callable with Clang CUDA because it uses host-only `std::declval`. This is the one iterator trait cuSTL still has to provide. |
| Integer `charconv` (`<cu_stl/charconv>`) | cuSTL provides a device-capable integer subset. Floating-point `charconv` is deliberately out of scope. |
| `cu_stl::optional`, `cu_stl::variant`, spans, string views, ranges/views, and device utilities | These are part of cuSTL's managed-heap-compatible utility layer. Standard equivalents are not relied on for device code. |
| `cu_stl::function` is not provided; `<chrono>`, `<random>`, and complex numbers are out of scope | cuSTL does not add host-only forwarding layers for these facilities. |

## Existing cuSTL implementations eligible for aliasing

The following cuSTL facilities duplicate standard facilities that are now
verified device-usable on both toolchains. They remain in the current API, but
they are candidates for replacing with `using` aliases or for removal after an
API review:

- `cu_stl::reverse_iterator` -> `std::reverse_iterator`
- `cu_stl::move_iterator` -> `std::move_iterator`
- `cu_stl::iterator_traits` -> `std::iterator_traits`
- `cu_stl::advance` -> `std::advance`
- `cu_stl::distance` -> `std::distance`

They are not required for device support. `cu_stl::iter_reference_t` is
different: it is required because the standard alias is not usable from device
code with Clang.

## Aliasing rules

Aliasing a standard facility into the `cu_stl` namespace is possible when the
facility has been verified on both host and device with both toolchains. Any
such alias must remain usable on both sides; a host-only alias is not
acceptable.

For now the default is to leave verified standard facilities under `std::` and
use them directly. Existing iterator-tag aliases are the exception: they are
device-capable and already part of the cuSTL iterator API. Before adding a new
alias, record the verification in the table above and confirm that the alias
does not imply device support for a facility that only works on the host.

## Comparison with libcu++

libcu++ is NVIDIA's CUDA C++ Standard Library (part of CCCL). It is an opt-in,
incremental host/device subset of the C++ standard library plus CUDA-specific
extensions, and it does not provide an owning dynamic container library. cuSTL
supplies the managed-heap container and algorithm layer that libcu++ does not
cover; the two libraries are complementary rather than supersets.

| Area | cuSTL | libcu++ |
| --- | --- | --- |
| Owning dynamic containers | `vector`, `deque`, `list`, `forward_list`, ordered/unordered maps and sets, `string`, `stack`, `queue`, `priority_queue` | None |
| Fixed-size and non-owning containers | `array`, `bitset`, `span`, `string_view` | `array`, `inplace_vector`, `bitset`, `span`, `mdspan`, `string_view` |
| Standard utilities | `optional`, `variant`, `charconv`, `functional`, `tuple`, type traits, iterator utilities, and a small range/view layer | Broader: also `expected`, `bit`, `chrono`, `random`, `complex`, `ratio`, `source_location`, `memory`, and more |
| Algorithms and ranges | Host and device algorithms with explicit execution policies; includes `sort`, `stable_sort`, and `nth_element`; small view layer | Standard algorithms in newer CCCL, plus parallel GPU algorithms with `cuda::execution::gpu`; current docs still list `sort`, `stable_sort`, `nth_element`, `inplace_merge`, and `stable_partition` as unsupported; views are not implemented |
| Synchronization | Internal per-container lock only; system-scope atomics by default with a device-scope opt-out | Atomics with block/device/system scopes, barriers, latches, semaphores, fences, pipelines, and asynchronous copy |
| Memory model | Objects and containers live in CUDAManagedHeap's managed heap; host fallback and host-only builds supported | Standard/CUDA memory spaces; no managed-heap ownership layer |
| CUDA-specific facilities | Cooperative launch helpers, scope-selected execution policies, group algorithms, and device scratch management | PTX, TMA, memory-access properties, warp/thread-group utilities, and work stealing |

The libraries overlap mainly in standard utility headers such as `optional`,
`variant`, `span`, `string_view`, `charconv`, `tuple`, `functional`,
`type_traits`, `iterator`, and, in newer toolkits, `algorithm`. Shared header
names do not imply equal coverage: libcu++ provides range concepts and
`subrange` with limited range-algorithm support, while cuSTL provides a small
view layer.

libcu++ scope depends on the CUDA/CCCL version. In particular,
`<cuda/std/algorithm>` is documented as CCCL 3.2/CUDA 13.2 or newer, and
parallel GPU algorithms as CCCL 3.4/CUDA 13.4 or newer. cuSTL requires
CUDAManagedHeap 0.7.4. See the
[libcu++ documentation](https://nvidia.github.io/cccl/libcudacxx/) for its
current authoritative scope.

In short: libcu++ is the broader host/device standard-library and
CUDA-abstraction foundation; cuSTL is the managed-heap owning-container and
device-algorithm layer. Neither is a superset of the other.

## Verification record

The current entries were checked with CUDA 12.9 and Clang 22 for
`sm_70` (TITAN V). The probes compiled the facilities in device code and, for
the runtime-capable entries, launched a kernel and checked the results. This
record should be updated whenever a compiler or standard-library baseline
changes.
