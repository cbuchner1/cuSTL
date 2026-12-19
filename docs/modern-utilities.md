# Modern utility facilities

cuSTL now provides a small host/device utility layer in the standard header
spelling. These facilities are intentionally smaller than their standard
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
- `cu_stl::function` and `cu_stl::bad_function_call`

`invoke` is device-callable and supports ordinary callables, function
pointers, pointers to member functions, pointers to data members, and
`reference_wrapper` objects. `invoke_r` performs the explicit result
conversion. `not_fn` returns a forwarding call wrapper.

`cu_stl::function` is a **host-only** alias for `std::function`. It is
convenient for host callbacks, but it is not device-callable and should not be
captured by device kernels. Use a template callable or a small function object
for device code.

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
digit buffer. Floating-point `to_string` overloads and the
`stoi`/`stol`/`stoll`/`stoul`/`stoull`/`stof`/`stod`/`stold` parsing family are
host-only. The parsing functions delegate to the host standard library and
therefore throw the standard `std::invalid_argument` and `std::out_of_range`
exceptions.

```cpp
cu_stl::string number = cu_stl::to_string(42);
int value = cu_stl::stoi("42");
```

## Minimal ranges and views

`<cu_stl/ranges>` provides device-callable range access:

- `ranges::begin`, `end`, `cbegin`, `cend`
- `ranges::size`, `empty`, `data`, `distance`

and a minimal view layer:

- `views::all` wraps an existing range by reference (`ref_view`);
- `views::iota(first, last)` produces a bounded integer sequence;
- `views::transform(view, function)` lazily applies a function.

`transform` takes a view by value. For a container, wrap it first:

```cpp
auto all = cu_stl::ranges::views::all(values);
auto doubled = cu_stl::ranges::views::transform(
    all, [](int value) { return value * 2; });
for(int value : doubled)
  use(value);
for(int value : cu_stl::ranges::views::iota(1, 5))
  use(value);
```

The views are lightweight and support range-based `for`. They do not require
the full C++20 `range` concept hierarchy, nor do they provide pipeline `|`
adaptor closure objects.

## Host-only general-purpose facilities

`<cu_stl/chrono>` is a host-only namespace alias for `std::chrono`, including
durations, time points, clocks, and `duration_cast`.

`<cu_stl/random>` exports the host standard random engines and distributions
under `cu_stl::random`, including `mt19937`, `mt19937_64`, `random_device`,
`uniform_int_distribution`, `uniform_real_distribution`, and the other common
engines and distributions.

These headers are for host-side timing, simulation, and testing. Device code
should use explicit counters and deterministic generators. The earlier
`cu_stl::function` alias is also in this host-only category.

## Deliberate scope limits

The following are not provided in this layer:

- a device-callable `function` implementation;
- `std::optional`'s reference specialization or `bad_optional_access`;
- the complete `std::ranges` concepts, algorithms, and adaptor set (for
  example `views::filter`, `views::take`, and pipeline composition);
- `<cu_stl/filesystem>`, `<cu_stl/regex>`, and `<cu_stl/format>`;
- general-purpose host facilities beyond the `chrono` and `random` exports.

These limits keep the utility layer small and avoid claiming device support for
host-only standard facilities.
