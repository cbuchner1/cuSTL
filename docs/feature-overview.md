# Feature overview

cuSTL is a significant, header-only subset of the C++ STL for objects that live
in CUDAManagedHeap's managed heap. Its public namespace is `cu_stl`, and its
headers follow the standard library spelling. The repository README provides
the quick start and scope summary; this page is the detailed feature inventory.

```cpp
#include <cu_stl/vector>
#include <cu_stl/list>
#include <cu_stl/forward_list>
#include <cu_stl/deque>
#include <cu_stl/map>
#include <cu_stl/multimap>
#include <cu_stl/set>
#include <cu_stl/multiset>
#include <cu_stl/unordered_map>
#include <cu_stl/unordered_multimap>
#include <cu_stl/unordered_set>
#include <cu_stl/unordered_multiset>
#include <cu_stl/array>
#include <cu_stl/bitset>
#include <cu_stl/string>
#include <cu_stl/string_view>
#include <cu_stl/charconv>
#include <cu_stl/stack>
#include <cu_stl/queue>
#include <cu_stl/priority_queue>
#include <cu_stl/optional>
#include <cu_stl/variant>
#include <cu_stl/span>
#include <cu_stl/ranges>
#include <cu_stl/algorithm>
```

Containers and their nodes derive from `cu_managed::HostFallbackObject`. There is
no standard allocator template parameter: element and node storage is allocated
from the managed heap (through CUDAManagedHeap), not through a user-supplied
allocator.

## Currently provided

| Header | Type |
|---|---|
| `<cu_stl/vector>` | `cu_stl::vector<T>`, `cu_stl::vector<bool>`, `cu_stl::hash<vector<bool>>` |
| `<cu_stl/list>` | `cu_stl::list<T>` |
| `<cu_stl/forward_list>` | `cu_stl::forward_list<T>` |
| `<cu_stl/deque>` | `cu_stl::deque<T>` |
| `<cu_stl/map>` | `cu_stl::map<Key, T, Compare>`, `cu_stl::multimap<Key, T, Compare>` |
| `<cu_stl/set>` | `cu_stl::set<Key, Compare>`, `cu_stl::multiset<Key, Compare>` |
| `<cu_stl/unordered_map>` | `cu_stl::unordered_map<Key, T, Hash, KeyEqual>`, `cu_stl::unordered_multimap<Key, T, Hash, KeyEqual>` |
| `<cu_stl/unordered_set>` | `cu_stl::unordered_set<Key, Hash, KeyEqual>`, `cu_stl::unordered_multiset<Key, Hash, KeyEqual>` |
| `<cu_stl/array>` | `cu_stl::array<T, N>`, `get`, tuple protocol specializations, `to_array` |
| `<cu_stl/bitset>` | `cu_stl::bitset<N>`, `cu_stl::hash<bitset<N>>` |
| `<cu_stl/string>` | `cu_stl::basic_string<CharT, Traits>`, `string`, `wstring`, `u16string`, `u32string`, `u8string`; search family, `starts_with`/`ends_with`/`contains`, integer host/device `to_string` |
| `<cu_stl/string_view>` | `cu_stl::basic_string_view<CharT, Traits>`, `string_view`, `wstring_view`, `u16string_view`, `u32string_view`, `u8string_view` |
| `<cu_stl/charconv>` | `cu_stl::errc`, `to_chars_result`, `from_chars_result`, integer `to_chars`/`from_chars` with bases 2-36 (host/device); floating-point overloads are not implemented |
| `<cu_stl/optional>` | `cu_stl::optional<T>`, `nullopt`, `nullopt_t`, `make_optional` (host/device) |
| `<cu_stl/variant>` | `cu_stl::variant<Types...>`, `monostate`, `variant_size`, `variant_alternative`, `variant_npos`, `get`, `get_if`, `holds_alternative`, single-variant `visit`, `in_place_index`, `in_place_type`, `emplace` (host/device) |
| `<cu_stl/span>` | `cu_stl::span<T, Extent>`, `dynamic_extent` (host/device) |
| `<cu_stl/ranges>` | `ranges::begin/end/size/empty/data/distance`; `ranges::range`, `sized_range`, `view`, `borrowed_range`, `viewable_range`, `common_range`, range-category concepts, `sentinel_for`, `sized_sentinel_for`, and range type aliases; `views::all`, `views::iota`, `views::transform`, `views::filter`, `views::take`, `views::drop`, `views::reverse`; the view factories also accept lvalue ranges directly |
| `<cu_stl/stack>` | `cu_stl::stack<T, Container>` |
| `<cu_stl/queue>` | `cu_stl::queue<T, Container>`, `cu_stl::priority_queue<T, Container, Compare>` |
| `<cu_stl/algorithm>` | host-only `sort`, `stable_sort`, `partial_sort`, searching/bounds, copy/transform/fill/generate, remove/replace/reverse, `unique`, `partition`, `nth_element`, `rotate`, `merge`, `inplace_merge`, `shuffle`, `is_sorted`, search/set/permutation families, `clamp`/`minmax`, `copy_backward`, `for_each_n`; explicit device overloads for element-wise, replacement/reversal, compaction, count/predicate, search/bounds, element queries, comparison, and sort algorithms; serial `device_single_thread` overloads for the newer sequence/search/set/permutation algorithms |
| `<cu_stl/execution>` | device policies (`device_single_thread`, `device_scope<Group>`, `device_scratch`), host launch scope tags |
| `<cu_stl/cooperative>` | cooperative-kernel occupancy, scope-selected launch helpers |
| `<cu_stl/numeric>` | host/`device_single_thread` `accumulate`, `partial_sum`, `adjacent_difference`; host/device `iota`, `inner_product`, `reduce`, `inclusive_scan`, `exclusive_scan`, `transform_reduce`, `transform_inclusive_scan`, `transform_exclusive_scan`; host/device `gcd`, `lcm`, `midpoint` |
| `<cu_stl/iterator>` | iterator tags/traits, device-capable `iter_reference_t`, `reverse_iterator`, `move_iterator`, range access (`size`, `empty`, `data`), inserters, `advance`/`distance` |
| `<cu_stl/functional>` | comparison, arithmetic, logical and bitwise functors, `reference_wrapper`, `ref`/`cref`, `hash`, `invoke`, `invoke_r`, `not_fn`, `identity` |
| `<cu_stl/utility>`, `<cu_stl/tuple>` | `pair`, `tuple`, `move`/`forward`/`swap`, `exchange`, `as_const`, in-place tags, `apply`, `make_from_tuple`, `tuple_cat` |
| `<cu_stl/type_traits>`, `<cu_stl/initializer_list>` | standard type-trait aliases and the device-compatible initializer-list alias |

C++20 free `erase`/`erase_if` functions are provided for the sequence
containers and `basic_string`, on host and device. Additional classic
algorithms include `shift_left`, `shift_right`, `is_permutation`,
`lexicographical_compare`, `partition_copy`, `is_partitioned`, `swap_ranges`,
`sample`, `remove_copy*`, `replace_copy*`, and `reverse_copy`, with host and
`device_single_thread` overloads.

The unordered containers provide bucket-local iteration through
`local_iterator`/`const_local_iterator`, bucket-indexed `begin`/`end`, and
`bucket`/`bucket_size`/`max_bucket_count`. Cross-type unordered merge is
available for `unordered_map`/`unordered_multimap` and
`unordered_set`/`unordered_multiset` pairs, including different hash and
equality policies.

The paired types above are provided by the standard header; for example,
`<cu_stl/map>` provides both `map` and `multimap`, and `<cu_stl/queue>` provides
both `queue` and `priority_queue`. Sequence containers provide range
constructors, range `assign`, and range insertion; associative containers
provide range constructors and range insertion. Host-only initializer-list
overloads are provided where the standard offers them. Containers also provide
the standard value-comparison operators for the container types where such
comparisons are meaningful. Modern associative APIs include `try_emplace`,
`insert_or_assign`, hint insertion/emplacement, `value_comp`, `extract`, node
handles with mutable map keys, and `merge`. The spellings
`<cu_stl/multimap>`, `<cu_stl/multiset>`, `<cu_stl/unordered_multimap>`,
`<cu_stl/unordered_multiset>`, and `<cu_stl/priority_queue>` remain available as
non-standard convenience headers.

Container operations are available in host and device code. Each owning
container serializes operations with a per-container lock. The default lock uses
system-scope atomics, so the containers can be used concurrently at operation
granularity from host threads and CUDA threads. A target that only contends from
one device can opt out of system-scope atomics with `CU_STL_DEVICE_SCOPE_LOCKS`;
the lock still serializes operations, but its atomics are coherent only within
one device. See the [concurrency contract](design.md#concurrency-contract) for
the full locking behavior. This is **not** a lock-free STL and it does not make
references or iterators safe to use while another thread mutates the container.
Algorithms in `<cu_stl/algorithm>` have host overloads that operate directly on
iterators without acquiring container locks; device overloads use explicit
execution policies. Initializer-list constructors and insert overloads are
host-only because CUDA device code does not support `std::initializer_list`; the
`cu_stl::initializer_list` alias is provided for portable spelling.

Standard `<limits>`, `<numbers>`, and standard iterator adaptors are used
directly where they are device-usable; see
[Standard library interoperability](standard-library-interop.md).
