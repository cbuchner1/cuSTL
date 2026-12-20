# Associative containers and custom keys

The ordered containers (`map`, `multimap`, `set`, `multiset`) and the four
unordered containers accept caller-supplied comparison and hashing policy
objects. This page describes the contracts for custom key types.

## Ordered containers

The ordered containers use a comparator to establish a strict weak ordering:

```cpp
template<class Key, class T, class Compare = less<Key>>
class map;

template<class Key, class Compare = less<Key>>
class set;
```

`multimap` and `multiset` use the same `Compare` parameter. The default
`cu_stl::less<Key>` calls the key's `operator<`.

A key type can therefore define `operator<` directly:

```cpp
struct Point
{
  int x;
  int y;

  __host__ __device__ bool operator<(const Point& other) const
  {
    return x < other.x || (x == other.x && y < other.y);
  }
};

cu_stl::map<Point, int> points;
```

Alternatively, supply a comparator type and, for stateful comparators, pass an
instance to the container constructor:

```cpp
struct PointLess
{
  __host__ __device__ bool operator()(const Point& lhs,
                                      const Point& rhs) const
  {
    return lhs.x < rhs.x || (lhs.x == rhs.x && lhs.y < rhs.y);
  }
};

cu_stl::set<Point, PointLess> points;
```

The comparator must define a strict weak ordering. If the container is used
from device code, the comparator must be `__host__ __device__` and
const-callable. The default container constructor requires a
default-constructible comparator; use `map(compare)` or `set(compare)` for a
stateful comparator that cannot be default-constructed.

`map` and `set` expose `key_comp()`, and their bounds and equal-range operations
use the same comparator.

## Unordered containers

The unordered containers use separate hash and equality policies:

```cpp
template<class Key, class T,
         class Hash = hash<Key>,
         class KeyEqual = equal_to<Key>>
class unordered_map;

template<class Key,
         class Hash = hash<Key>,
         class KeyEqual = equal_to<Key>>
class unordered_set;
```

The multi variants use the same parameters. cuSTL uses `cu_stl::hash<Key>`, not
`std::hash<Key>`. The default hash supports integral, enum, and pointer types,
and the string headers provide string specializations. A user-defined key can
supply a custom hasher and equality type:

```cpp
struct PointHash
{
  __host__ __device__ std::size_t operator()(const Point& point) const noexcept
  {
    return static_cast<std::size_t>(point.x) * 1315423911u ^
           static_cast<std::size_t>(point.y);
  }
};

struct PointEqual
{
  __host__ __device__ bool operator()(const Point& lhs,
                                      const Point& rhs) const noexcept
  {
    return lhs.x == rhs.x && lhs.y == rhs.y;
  }
};

cu_stl::unordered_map<Point, int, PointHash, PointEqual> points;
```

Alternatively, specialize `cu_stl::hash<Point>` and give the key an
`operator==` for the default equality policy:

```cpp
namespace cu_stl
{
  template<>
  struct hash<Point>
  {
    __host__ __device__ std::size_t operator()(const Point& point) const noexcept
    {
      return static_cast<std::size_t>(point.x) * 1315423911u ^
             static_cast<std::size_t>(point.y);
    }
  };
}
```

The hasher and equality policies must satisfy the usual unordered-container
requirements:

- equal keys must produce equal hashes;
- the hash must be stable while the container holds the key;
- both policies must be copyable;
- both policies must be `__host__ __device__` and const-callable when the
  container is used from device code;
- the default container constructor requires both policies to be
  default-constructible. Otherwise construct with explicit hash/equality
  objects.

The unordered containers expose `hash_function()` and `key_eq()`. The wrapper
constructors accept explicit hash and equality instances, including the
`(bucket_count, hash, equal)` and `(hash, equal)` forms.

Bucket-local iteration is available through `local_iterator` and
`const_local_iterator`. The containers provide `bucket(key)`, `bucket_size(n)`,
`bucket_count()`, `max_bucket_count()`, and `begin`/`end`/`cbegin`/`cend`
overloads that take a bucket index. A local iterator traverses only the bucket
it was created for; it does not advance to later buckets.

## Modern insertion and node handles

The ordered and unordered containers support modern C++17-style insertion and
node management:

- `try_emplace` and `insert_or_assign` for the unique map types;
- hint-based `insert` and `emplace_hint`;
- `value_comp` on the ordered containers;
- `extract(iterator)` and `extract(key)`;
- `node_type`, `insert(node_type&&)`, and the unique-container
  `insert_return_type`;
- `merge` for compatible ordered and unordered containers.

Node handles are device-callable. An extracted node keeps its allocated node
storage, so moving it into another compatible container does not allocate a
replacement. `merge` transfers nodes whose keys are absent from a unique
destination; for multi containers all nodes are transferred. Cross-type merge
is available for `map`/`multimap`, `set`/`multiset`,
`unordered_map`/`unordered_multimap`, and `unordered_set`/`unordered_multiset`,
including containers with different hash and equality policies. Extracted
unordered node handles can be inserted into another unordered container with a
different hash or equality policy.

Map node handles (`map`, `multimap`, `unordered_map`, and
`unordered_multimap`) expose a mutable `key()` accessor and a mutable
`mapped()` accessor. The key may be changed while the node is detached from its
container; insertion into a container later uses the modified key. If a unique
container already contains the modified key, insertion fails and returns the
node in the result. Set and multiset node handles expose mutable `value()`
access.

## See also

- [Design notes](design.md) for the treap and hash-table implementations.
- [CUDAManagedHeap integration notes](cudamanagedheap-integration.md) for the
  device-callable requirements inherited from the managed-object model.
