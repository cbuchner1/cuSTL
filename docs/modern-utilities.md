# Modern utility facilities

cuSTL now provides a host/device utility layer in the standard header
spelling. These facilities provide focused subsets of their standard
counterparts; the limits are listed at the end of this page.

## Optional

`<cu_stl/optional>` provides:

- `cu_stl::optional<T>`
- `cu_stl::nullopt` and `cu_stl::nullopt_t`
- `cu_stl::make_optional`

`optional` is usable in host and device code. It stores the value inline, so
it has no heap allocation and works with managed and local objects. Copy, move,
assignment, `emplace`, `reset`, `swap`, `value`, `value_or`, dereference, and
the usual comparison operators are available.

`value()` on an empty optional throws `std::out_of_range` on the host and traps
in device code through the shared error helper. The standard
`std::bad_optional_access` exception type is not provided.

```cpp
cu_stl::optional<int> value;
value = 7;
if(value)
  use(*value);
value.reset();
```

## Variant

`<cu_stl/variant>` provides a device-capable subset of `std::variant` with
inline storage:

- `cu_stl::variant<Types...>`
- `cu_stl::monostate`, `cu_stl::variant_npos`
- `cu_stl::get`, `cu_stl::get_if`, `cu_stl::holds_alternative`
- single-variant `cu_stl::visit`
- `emplace`, `swap`, `index`, and `valueless_by_exception`
- `in_place_index`, `in_place_type`, `variant_size`, and
  `variant_alternative`

```cpp
cu_stl::variant<int, double> value(2.5);
double doubled = cu_stl::visit(
    [](const auto& alternative) {
      return static_cast<double>(alternative) * 2.0;
    },
    value);
```

The implementation does not provide `bad_variant_access`, converting
constructors between different variant types, or multi-variant `visit`.
Wrong-alternative access throws `std::out_of_range` on the host and traps on the
device. These are deliberate scope limits rather than host-only forwarding
wrappers.

## Container free functions

`<cu_stl/vector>`, `<cu_stl/deque>`, `<cu_stl/list>`,
`<cu_stl/forward_list>`, and `<cu_stl/string>` provide the C++20 free
`erase` and `erase_if` functions:

```cpp
cu_stl::vector<int> values{1, 2, 1, 3};
cu_stl::erase(values, 1);          // removes both 1s
cu_stl::erase_if(values, [](int value) { return value > 2; });
```

They are host/device callable and operate through the container's own
operations. `vector<bool>` is covered by the vector overloads. For linked lists
the implementations use the member `remove`/`remove_if` operations; the
sequence and string implementations compact in place and then erase the tail.
`basic_string` also provides substring `erase`.

## Span

`<cu_stl/span>` provides `cu_stl::span<T, Extent>`, with
`cu_stl::dynamic_extent` as the default extent. A span is a non-owning view over
contiguous storage. Constructors accept a pointer and count, a pointer range, a
C array, and `cu_stl::array`. `begin`, `end`, `size`, `empty`, `data`, `front`,
`back`, `operator[]`, `first`, `last`, `subspan`, and `size_bytes` are provided.

`first`, `last`, and `subspan` return a dynamic-extent span. Fixed-extent spans
check their extent when a size is supplied; a mismatch throws on the host or
traps on the device.

```cpp
int values[4] = {1, 2, 3, 4};
cu_stl::span<int> view(values);
cu_stl::span<int, 4> fixed(values);
auto middle = view.subspan(1, 2);
```

## Callables

`<cu_stl/functional>` adds:

- `cu_stl::invoke`
- `cu_stl::invoke_r`
- `cu_stl::not_fn`
- `cu_stl::identity`

`invoke` is device-callable and supports ordinary callables, function
pointers, pointers to member functions, pointers to data members, and
`reference_wrapper` objects. `invoke_r` performs the explicit result
conversion. `not_fn` returns a forwarding call wrapper.

## String search and conversions

`<cu_stl/string>` and `<cu_stl/string_view>` now include the string search
family:

- `find_first_of`, `find_last_of`
- `find_first_not_of`, `find_last_not_of`
- `rfind` (on `basic_string`)
- `starts_with`, `ends_with`, `contains`

Search operations have the usual string and character overloads. The string
forms acquire the container locks; the string-view forms are `constexpr`.

Integer `to_string` overloads are host/device callable and use a fixed local
digit buffer. String parsing and floating-point formatting remain
host-standard-library facilities and are not forwarded through cuSTL.

```cpp
cu_stl::string number = cu_stl::to_string(42);
```

## Iterator traits

`<cu_stl/iterator>` supplies the standard iterator tags and traits plus a
device-capable `cu_stl::iter_reference_t`. On Clang CUDA,
`std::iter_reference_t` expands through host-only `std::declval`, so it cannot
be used from device code. The standard `std::iter_value_t`,
`std::iter_difference_t`, and `std::iter_rvalue_reference_t` aliases do work on
both nvcc and Clang and are not re-exported.

The standard adaptors `std::counted_iterator`, `std::common_iterator`,
`std::default_sentinel`, `std::move_sentinel`, and `std::unreachable_sentinel`
also work directly in device code with both supported toolchains. cuSTL does
not duplicate them. The [standard library interoperability](standard-library-interop.md)
page records the verified split between reusable standard facilities and the
implementations cuSTL still provides.

## Integer charconv

`<cu_stl/charconv>` provides a device-capable integer subset of the standard
character-conversion interface:

- `cu_stl::errc`
- `cu_stl::to_chars_result` and `cu_stl::from_chars_result`
- integer `to_chars(first, last, value, base)` and
  `from_chars(first, last, value, base)`

The supported bases are 2 through 36. Conversion is locale-independent.
`from_chars` follows the standard input conventions: no leading whitespace or
`+` sign, optional `-` for signed types, and a returned pointer to the first
unconsumed character. Overflow returns `errc::result_out_of_range` without
modifying the destination; invalid input returns `errc::invalid_argument`.
`to_chars` returns `errc::value_too_large` when the destination buffer is too
small.

Floating-point `to_chars`/`from_chars` and `chars_format` are not implemented;
they remain a deliberate scope limit rather than a host-only forwarding layer.

## Ranges and views

`<cu_stl/ranges>` provides device-callable range access:

- `ranges::begin`, `end`, `cbegin`, `cend`
- `ranges::size`, `empty`, `data`, `distance`

a device-capable subset of the C++20 range concept layer:

- `range`, `sized_range`, `view`, `borrowed_range`, `viewable_range`, and
  `common_range`
- `input_range`, `forward_range`, `bidirectional_range`,
  `random_access_range`, `contiguous_range`, and `output_range`
- `sentinel_for`, `sized_sentinel_for`, and `input_or_output_iterator`
- `iterator_t`, `sentinel_t`, `range_value_t`, `range_reference_t`,
  `range_rvalue_reference_t`, `range_difference_t`, and `range_size_t`

and a view layer:

- `views::all` wraps an existing range by reference (`ref_view`);
- `views::iota(first, last)` produces a bounded integer sequence;
- `views::transform(view, function)` lazily applies a function;
- `views::filter(view, predicate)` yields matching elements;
- `views::take(view, count)` yields at most `count` elements;
- `views::drop(view, count)` skips at most `count` elements;
- `views::reverse(view)` traverses a bidirectional range in reverse.

Each view factory takes a view by value. The factories also have range overloads
that accept an lvalue range directly and wrap it with `views::all`:

```cpp
auto all = cu_stl::ranges::views::all(values);
auto doubled = cu_stl::ranges::views::transform(
    all, [](int value) { return value * 2; });
auto evens = cu_stl::ranges::views::filter(
    values, [](int value) { return value % 2 == 0; });
auto first_two = cu_stl::ranges::views::take(evens, 2);
for(int value : first_two)
  use(value);
for(int value : cu_stl::ranges::views::reverse(values))
  use(value);
for(int value : cu_stl::ranges::views::iota(1, 5))
  use(value);
```

The views are lightweight and support range-based `for`. The view types satisfy
the `view` concept, and `ref_view`, `iota_view`, and the borrowing view
adaptors participate in `borrowed_range`. The concept layer is a focused subset
of C++20 ranges, not the complete hierarchy. The views do not provide pipeline
`|` adaptor closure objects. `filter` and `take` currently expose forward
iteration only. `reverse` requires a bidirectional underlying range; for
example, a `filter` or `take` view cannot be reversed in this layer. The range
overloads accept lvalue ranges; they do not take ownership of rvalue ranges.
Chaining is supported when the iterator category is sufficient, for example
filtering then taking, or dropping then reversing.

## Device-capable policy

cuSTL does not provide forwarding-only headers or aliases for host-only
standard-library facilities. Such facilities are intentionally absent rather
than re-exporting the host standard library. Any future support must be
implemented for device use.

## Deliberate scope limits

The following are not provided in this layer:

- a device-callable type-erased `function` class;
- `std::optional`'s reference specialization or `bad_optional_access`;
- the complete C++20 range/iterator concept hierarchy beyond the listed subset,
  the full `std::ranges` algorithm set, pipeline adaptor composition, owning
  rvalue-range views, and bidirectional `filter`/`take` views;
- `bad_variant_access`, converting constructors between different variant
  types, multi-variant `visit`, and the full standard variant exception-safety
  model;
- host-only standard-library forwarding headers and alias wrappers.

These limits keep the utility layer focused on device-capable
implementations.
