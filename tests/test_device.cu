// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Device-side tests for cuSTL. These compile on every build and run only when
// the shared test environment has initialized a managed heap.

#include <cu_managed/host.hpp>

#include <cu_stl/array>
#include <cu_stl/charconv>
#include <cu_stl/deque>
#include <cu_stl/forward_list>
#include <cu_stl/functional>
#include <cu_stl/iterator>
#include <cu_stl/list>
#include <cu_stl/map>
#include <cu_stl/priority_queue>
#include <cu_stl/optional>
#include <cu_stl/queue>
#include <cu_stl/ranges>
#include <cu_stl/set>
#include <cu_stl/span>
#include <cu_stl/stack>
#include <cu_stl/string>
#include <cu_stl/string_view>
#include <cu_stl/unordered_map>
#include <cu_stl/unordered_set>
#include <cu_stl/utility>
#include <cu_stl/variant>
#include <cu_stl/vector>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <cstdio>
#include <utility>

namespace
{
  struct device_invoke_target
  {
    int value;

    __host__ __device__ int add(int input) const
    {
      return value + input;
    }
  };

  __global__ void push_vector(cu_stl::vector<int>* values, int offset, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index < count)
      values->push_back(offset + index);
  }

  __global__ void push_vector_range(cu_stl::vector<int>* values, int offset,
                                    int count)
  {
    const int thread = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    for(int i = 0; i < count; ++i)
      values->push_back(offset + thread * count + i);
  }

  __global__ void push_list(cu_stl::list<int>* values, int offset, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index < count)
      values->push_back(offset + index);
  }

  __global__ void insert_map(cu_stl::map<int, int>* values, int offset, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index < count)
      values->emplace(offset + index, offset + index);
  }

  __global__ void insert_set(cu_stl::set<int>* values, int offset, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index < count)
      values->insert(offset + index);
  }

  __global__ void local_container_operations(int* output)
  {
    cu_stl::vector<int> vector_values;
    vector_values.emplace_back(1);
    vector_values.emplace_back(2);
    vector_values.insert(vector_values.begin(), 0);
    vector_values.erase(vector_values.begin() + 1);
    vector_values.reserve(32);
    vector_values.resize(4, 9);
    vector_values.pop_back();
    const int vector_reverse = *vector_values.rbegin();
    vector_values.clear();
    output[0] = static_cast<int>(vector_values.size());
    output[9] = vector_reverse;

    cu_stl::list<int> list_values;
    list_values.push_back(1);
    list_values.emplace_front(0);
    list_values.emplace_back(2);
    list_values.insert(list_values.begin(), -1);
    list_values.erase(list_values.begin());
    list_values.pop_back();
    output[1] = static_cast<int>(list_values.size());
    output[4] = *list_values.rbegin();

    cu_stl::map<int, int> map_values;
    map_values.emplace(1, 10);
    map_values[2] = 20;
    map_values.insert(std::pair<const int, int>(3, 30));
    map_values.erase(1);
    auto found = map_values.find(2);
    if(found != map_values.end())
      found->second = 21;
    output[2] = static_cast<int>(map_values.size());
    auto lower = map_values.lower_bound(2);
    auto upper = map_values.upper_bound(2);
    auto range = map_values.equal_range(2);
    output[5] = lower == map_values.end() ? -1 : lower->first;
    output[6] = upper == map_values.end() ? -1 : upper->first;
    output[7] = range.first == range.second ? -1 : range.first->first;

    cu_stl::set<int> set_values;
    set_values.insert(1);
    set_values.emplace(2);
    set_values.insert(2);
    set_values.erase(1);
    output[3] = static_cast<int>(set_values.size());
    output[8] = *set_values.rbegin();
  }

  __global__ void local_new_container_operations(int* output)
  {
    cu_stl::array<int, 4> array_values{1, 2, 3, 4};
    array_values.fill(5);
    array_values[1] = 7;
    output[0] = array_values[0] + array_values[1] + array_values[2] +
                array_values[3];

    cu_stl::deque<int> deque_values;
    deque_values.push_back(1);
    deque_values.push_back(2);
    deque_values.push_front(0);
    deque_values.emplace_back(3);
    deque_values.erase(deque_values.begin() + 1);
    output[1] = deque_values.front();
    output[2] = static_cast<int>(deque_values.size());
    output[3] = deque_values[1];

    cu_stl::string text("abc");
    text += "def";
    text.insert(3, "X");
    text.erase(1, 1);
    output[4] = static_cast<int>(text.size());
    output[5] = static_cast<int>(text.find("Xde"));
    output[6] = text == "acXdef" ? 1 : 0;

    cu_stl::stack<int> stack_values;
    stack_values.push(1);
    stack_values.push(2);
    cu_stl::queue<int> queue_values;
    queue_values.push(1);
    queue_values.push(2);
    queue_values.pop();
    cu_stl::priority_queue<int> heap_values;
    heap_values.push(3);
    heap_values.push(1);
    heap_values.push(2);
    output[7] = stack_values.top() * 100 + queue_values.front() * 10 +
                heap_values.top();
  }

  __global__ void push_deque(cu_stl::deque<int>* values, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index < count)
      values->push_back(index);
  }

  __global__ void push_priority_queue(cu_stl::priority_queue<int>* values,
                                      int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index < count)
      values->push(index);
  }

  __global__ void append_string(cu_stl::string* values, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index < count)
      values->push_back(static_cast<char>('a' + index % 26));
  }

  __global__ void create_vector(cu_stl::vector<int>** output)
  {
    cu_stl::vector<int>* values = new cu_stl::vector<int>();
    for(int i = 0; i < 5; ++i)
      values->push_back(i);
    *output = values;
  }

  __global__ void sequence_comparisons(int* results)
  {
    cu_stl::vector<int> vector_a;
    vector_a.push_back(1);
    vector_a.push_back(2);
    cu_stl::vector<int> vector_b;
    vector_b.push_back(1);
    vector_b.push_back(2);
    cu_stl::vector<int> vector_c;
    vector_c.push_back(1);
    vector_c.push_back(3);
    results[0] = (vector_a == vector_b) ? 1 : 0;
    results[1] = (vector_a != vector_b) ? 1 : 0;
    results[2] = (vector_a < vector_c) ? 1 : 0;
    results[3] = (vector_a <= vector_b) ? 1 : 0;
    results[4] = (vector_c > vector_a) ? 1 : 0;

    cu_stl::array<int, 3> array_a{1, 2, 3};
    cu_stl::array<int, 3> array_b{1, 2, 3};
    cu_stl::array<int, 3> array_c{1, 2, 4};
    results[5] = (array_a == array_b) ? 1 : 0;
    results[6] = (array_a < array_c) ? 1 : 0;

    cu_stl::vector<bool> bits_a;
    bits_a.push_back(true);
    bits_a.push_back(false);
    cu_stl::vector<bool> bits_b;
    bits_b.push_back(true);
    bits_b.push_back(false);
    cu_stl::vector<bool> bits_c;
    bits_c.push_back(true);
    bits_c.push_back(true);
    results[7] = (bits_a == bits_b) ? 1 : 0;
    results[8] = (bits_a != bits_c) ? 1 : 0;
  }

  __global__ void ordered_associative_comparisons(int* results)
  {
    cu_stl::map<int, int> map_a;
    map_a.emplace(1, 10);
    map_a.emplace(2, 20);
    cu_stl::map<int, int> map_b;
    map_b.emplace(1, 10);
    map_b.emplace(2, 20);
    results[0] = (map_a == map_b) ? 1 : 0;
    map_b[2] = 21;
    results[1] = (map_a < map_b) ? 1 : 0;

    cu_stl::set<int> set_a;
    set_a.insert(2);
    set_a.insert(1);
    cu_stl::set<int> set_b;
    set_b.insert(1);
    set_b.insert(2);
    results[2] = (set_a == set_b) ? 1 : 0;

    cu_stl::multimap<int, int> multimap_a;
    multimap_a.emplace(1, 10);
    multimap_a.emplace(1, 11);
    cu_stl::multimap<int, int> multimap_b;
    multimap_b.emplace(1, 10);
    multimap_b.emplace(1, 11);
    cu_stl::multimap<int, int> multimap_c;
    multimap_c.emplace(1, 10);
    multimap_c.emplace(1, 12);
    results[3] = (multimap_a == multimap_b) ? 1 : 0;
    results[4] = (multimap_a < multimap_c) ? 1 : 0;

    cu_stl::multiset<int> multiset_a;
    multiset_a.insert(1);
    multiset_a.insert(1);
    multiset_a.insert(2);
    cu_stl::multiset<int> multiset_b;
    multiset_b.insert(1);
    multiset_b.insert(2);
    multiset_b.insert(1);
    results[5] = (multiset_a == multiset_b) ? 1 : 0;
  }

  __global__ void unordered_comparisons(int* results)
  {
    cu_stl::unordered_map<int, int> unordered_a;
    unordered_a[1] = 10;
    unordered_a[2] = 20;
    cu_stl::unordered_map<int, int> unordered_b;
    unordered_b[2] = 20;
    unordered_b[1] = 10;
    cu_stl::unordered_map<int, int> unordered_c;
    unordered_c[1] = 10;
    unordered_c[2] = 21;
    results[0] = (unordered_a == unordered_b) ? 1 : 0;
    results[1] = (unordered_a != unordered_c) ? 1 : 0;

    cu_stl::unordered_multimap<int, int> multi_a;
    multi_a.emplace(1, 10);
    multi_a.emplace(1, 11);
    cu_stl::unordered_multimap<int, int> multi_b;
    multi_b.emplace(1, 11);
    multi_b.emplace(1, 10);
    results[2] = (multi_a == multi_b) ? 1 : 0;
  }

  __global__ void vector_range_operations(int* results)
  {
    int source[3] = {3, 4, 5};
    cu_stl::vector<int> values(source, source + 3);
    results[0] = static_cast<int>(values.size());
    results[1] = values[0];
    results[2] = values[2];

    values.assign(source, source + 3);
    results[3] = static_cast<int>(values.size());
    values.assign(2, 9);
    results[4] = static_cast<int>(values.size());
    results[5] = values[1];

    values.assign(source, source + 3);
    auto inserted = values.insert(values.begin() + 1, source, source + 3);
    results[6] = static_cast<int>(values.size());
    results[7] = *inserted;
    results[8] = values[2];
    inserted = values.insert(values.end(), 2, 7);
    results[9] = static_cast<int>(values.size());
    results[10] = values[6];
  }

  __global__ void sequence_range_operations(int* results)
  {
    int source[3] = {3, 4, 5};

    cu_stl::deque<int> deque_values(source, source + 3);
    results[0] = static_cast<int>(deque_values.size());
    deque_values.assign(2, 9);
    results[1] = deque_values[1];
    deque_values.assign(source, source + 3);
    auto deque_inserted =
        deque_values.insert(deque_values.begin() + 1, source, source + 3);
    results[2] = static_cast<int>(deque_values.size());
    results[3] = *deque_inserted;
    results[4] = deque_values[2];

    cu_stl::list<int> list_values(source, source + 3);
    results[5] = static_cast<int>(list_values.size());
    list_values.assign(2, 9);
    results[6] = static_cast<int>(list_values.size());
    list_values.assign(source, source + 3);
    auto list_inserted =
        list_values.insert(cu_stl::next(list_values.begin()), source, source + 3);
    results[7] = *list_inserted;
    results[8] = static_cast<int>(list_values.size());

    cu_stl::forward_list<int> forward_values(source, source + 3);
    results[9] = static_cast<int>(forward_values.size());
    forward_values.assign(2, 9);
    results[10] = forward_values.front();
    forward_values.assign(source, source + 3);
    auto forward_inserted = forward_values.insert_after(
        forward_values.before_begin(), source, source + 3);
    results[11] = *forward_inserted;
    results[12] = static_cast<int>(forward_values.size());

    const char characters[3] = {'a', 'b', 'c'};
    cu_stl::string text(characters, characters + 3);
    results[13] = static_cast<int>(text.size());
    results[14] = text[1];
    text.assign(characters, characters + 3);
    results[15] = text[2];

    bool bits[3] = {true, false, true};
    cu_stl::vector<bool> bool_values(bits, bits + 3);
    results[16] = static_cast<int>(bool_values.size());
    results[17] = bool_values[1] ? 1 : 0;
    bool_values.assign(bits, bits + 3);
    auto bool_inserted =
        bool_values.insert(bool_values.begin() + 1, bits, bits + 3);
    results[18] = bool_values.size();
    results[19] = *bool_inserted ? 1 : 0;
    bool_values.insert(bool_values.end(), 2, false);
    results[20] = static_cast<int>(bool_values.size());
  }

  __global__ void ordered_associative_range_operations(int* results)
  {
    int keys[3] = {3, 1, 2};
    cu_stl::set<int> set_values(keys, keys + 3);
    results[0] = static_cast<int>(set_values.size());
    set_values.insert(keys, keys + 3);
    results[1] = static_cast<int>(set_values.size());

    cu_stl::multiset<int> multiset_values;
    multiset_values.insert(keys, keys + 3);
    results[2] = static_cast<int>(multiset_values.size());

    cu_stl::pair<const int, int> entries[2] = {{1, 10}, {2, 20}};
    cu_stl::map<int, int> map_values(entries, entries + 2);
    results[3] = static_cast<int>(map_values.size());
    map_values.insert(entries, entries + 2);
    results[4] = static_cast<int>(map_values.size());

    cu_stl::multimap<int, int> multimap_values(entries, entries + 2);
    multimap_values.insert(entries, entries + 2);
    results[5] = static_cast<int>(multimap_values.size());
  }

  __global__ void unordered_associative_range_operations(int* results)
  {
    int keys[3] = {3, 1, 2};
    cu_stl::unordered_set<int> set_values(keys, keys + 3);
    results[0] = static_cast<int>(set_values.size());
    set_values.insert(keys, keys + 3);
    results[1] = static_cast<int>(set_values.size());

    cu_stl::unordered_multiset<int> multiset_values;
    multiset_values.insert(keys, keys + 3);
    results[2] = static_cast<int>(multiset_values.size());

    cu_stl::pair<const int, int> entries[2] = {{1, 10}, {2, 20}};
    cu_stl::unordered_map<int, int> map_values(entries, entries + 2);
    results[3] = static_cast<int>(map_values.size());
    map_values.insert(entries, entries + 2);
    results[4] = static_cast<int>(map_values.size());

    cu_stl::unordered_multimap<int, int> multimap_values(entries,
                                                         entries + 2);
    multimap_values.insert(entries, entries + 2);
    results[5] = static_cast<int>(multimap_values.size());
  }

  struct pair_first_less
  {
    __device__ bool operator()(const cu_stl::pair<int, int>& lhs,
                               const cu_stl::pair<int, int>& rhs) const
    {
      return lhs.first < rhs.first;
    }
  };

  struct variant_visitor
  {
    __device__ int operator()(int value) const { return value; }
    __device__ int operator()(double value) const
    {
      return static_cast<int>(value * 10.0);
    }
  };

  __global__ void variant_operations(int* results)
  {
    cu_stl::variant<int, double, cu_stl::monostate> value;
    static_assert(cu_stl::variant_size_v<decltype(value)> == 3);
    static_assert(cu_stl::is_same<
                  cu_stl::variant_alternative_t<1, decltype(value)>,
                  double>::value);
    results[0] = static_cast<int>(value.index());
    results[1] = cu_stl::get<int>(value);
    value = 7;
    results[2] = cu_stl::get<int>(value);
    value = 2.5;
    results[3] = static_cast<int>(value.index());
    results[4] = static_cast<int>(cu_stl::get<double>(value) * 2.0);
    results[5] = cu_stl::get_if<int>(&value) == nullptr ? 1 : 0;
    results[6] = cu_stl::get_if<double>(&value) != nullptr ? 1 : 0;

    cu_stl::variant<int, double> other(cu_stl::in_place_index<1>, 3.5);
    results[7] = static_cast<int>(cu_stl::get<1>(other) * 2.0);
    other.emplace<0>(9);
    results[8] = cu_stl::get<0>(other);
    other.emplace<double>(4.5);
    results[9] = static_cast<int>(cu_stl::get<double>(other) * 2.0);

    cu_stl::variant<int, double> copied(other);
    results[10] = static_cast<int>(cu_stl::get<double>(copied) * 2.0);
    cu_stl::variant<int, double> assigned;
    assigned = copied;
    results[11] = static_cast<int>(assigned.index());
    cu_stl::variant<int, double> moved(cu_stl::move(assigned));
    results[12] = static_cast<int>(cu_stl::get<double>(moved) * 2.0);

    cu_stl::variant<int, double> swapped;
    swapped.emplace<int>(10);
    moved.swap(swapped);
    results[13] = cu_stl::get<int>(moved);
    results[14] = static_cast<int>(cu_stl::get<double>(swapped) * 2.0);
    results[15] = cu_stl::visit(variant_visitor{}, moved);
    const auto& const_swapped = swapped;
    results[16] = cu_stl::visit(variant_visitor{}, const_swapped);

    cu_stl::variant<cu_stl::monostate, int> monostate_first;
    results[17] =
        cu_stl::holds_alternative<cu_stl::monostate>(monostate_first) ? 1 : 0;
    monostate_first = 42;
    results[18] = cu_stl::get<int>(monostate_first);

    cu_stl::variant<int, cu_stl::string> text_value(
        cu_stl::in_place_type<cu_stl::string>, "hello");
    results[19] = static_cast<int>(
        cu_stl::get<cu_stl::string>(text_value).size());
    text_value = 7;
    results[20] = cu_stl::get<int>(text_value);
    text_value.emplace<cu_stl::string>("world");
    results[21] = static_cast<int>(
        cu_stl::get<cu_stl::string>(text_value).size());
    results[22] = cu_stl::get<cu_stl::string>(text_value)[0];
  }

  __global__ void mutable_node_handle_keys(int* results)
  {
    cu_stl::map<int, int> map_values;
    map_values.emplace(1, 10);
    auto map_handle = map_values.extract(1);
    map_handle.key() = 3;
    map_handle.mapped() = 30;
    auto map_inserted = map_values.insert(cu_stl::move(map_handle));
    results[0] = map_inserted.inserted ? 1 : 0;
    results[1] = map_inserted.position->first;
    results[2] = map_values.at(3);

    cu_stl::map<int, int> duplicate_map;
    duplicate_map.emplace(1, 10);
    duplicate_map.emplace(2, 20);
    auto duplicate_handle = duplicate_map.extract(1);
    duplicate_handle.key() = 2;
    auto duplicate_inserted =
        duplicate_map.insert(cu_stl::move(duplicate_handle));
    results[3] = duplicate_inserted.inserted ? 1 : 0;
    results[4] = duplicate_inserted.node.key();
    results[5] = static_cast<int>(duplicate_map.size());

    cu_stl::multimap<int, int> multimap_values;
    multimap_values.emplace(1, 10);
    auto multimap_handle = multimap_values.extract(1);
    multimap_handle.key() = 4;
    multimap_handle.mapped() = 40;
    auto multimap_inserted =
        multimap_values.insert(cu_stl::move(multimap_handle));
    results[6] = multimap_inserted->first;
    results[7] = multimap_inserted->second;

    cu_stl::unordered_map<int, int> unordered_map_values;
    unordered_map_values.emplace(1, 10);
    auto unordered_map_handle = unordered_map_values.extract(1);
    unordered_map_handle.key() = 5;
    unordered_map_handle.mapped() = 50;
    auto unordered_map_inserted =
        unordered_map_values.insert(cu_stl::move(unordered_map_handle));
    results[8] = unordered_map_inserted.inserted ? 1 : 0;
    results[9] = unordered_map_inserted.position->first;
    results[10] = unordered_map_values.at(5);

    cu_stl::unordered_multimap<int, int> unordered_multimap_values;
    unordered_multimap_values.emplace(1, 10);
    auto unordered_multimap_handle = unordered_multimap_values.extract(1);
    unordered_multimap_handle.key() = 6;
    unordered_multimap_handle.mapped() = 60;
    auto unordered_multimap_inserted = unordered_multimap_values.insert(
        cu_stl::move(unordered_multimap_handle));
    results[11] = unordered_multimap_inserted->first;
    results[12] = unordered_multimap_inserted->second;
  }

  __global__ void list_member_algorithms(int* results)
  {
    cu_stl::list<int> values;
    values.push_back(4);
    values.push_back(1);
    values.push_back(3);
    values.push_back(2);
    values.push_back(3);
    values.sort();
    results[0] = values.front();
    results[1] = values.back();
    values.unique();
    results[2] = static_cast<int>(values.size());
    values.reverse();
    results[3] = values.front();
    results[4] = values.back();
    values.remove(3);
    results[5] = static_cast<int>(values.size());

    cu_stl::list<int> left;
    left.push_back(1);
    left.push_back(3);
    left.push_back(5);
    cu_stl::list<int> right;
    right.push_back(2);
    right.push_back(4);
    right.push_back(6);
    left.merge(right);
    results[6] = static_cast<int>(left.size());
    results[7] = static_cast<int>(right.size());
    results[8] = left.front();
    results[9] = left.back();

    cu_stl::list<int> descending;
    descending.push_back(1);
    descending.push_back(3);
    descending.push_back(2);
    descending.sort(cu_stl::greater<int>());
    results[10] = descending.front();
    results[11] = descending.back();

    using stable_item = cu_stl::pair<int, int>;
    cu_stl::list<stable_item> stable_list;
    for(int index = 0; index < 64; ++index)
      stable_list.push_back(stable_item{index % 8, index});
    stable_list.sort(pair_first_less{});
    int stable_key = 0;
    int stable_order = 0;
    bool stable_ok = true;
    for(const stable_item& item : stable_list)
    {
      if(item.first != stable_key || item.second != stable_order)
        stable_ok = false;
      stable_order += 8;
      if(stable_order >= 64)
      {
        stable_order = stable_key + 1;
        ++stable_key;
      }
    }
    results[12] = static_cast<int>(stable_list.size());
    results[13] = stable_ok && stable_key == 8 ? 1 : 0;
  }

  __global__ void forward_list_member_algorithms(int* results)
  {
    cu_stl::forward_list<int> values;
    values.push_front(3);
    values.push_front(2);
    values.push_front(3);
    values.push_front(1);
    values.push_front(4);
    values.sort();
    results[0] = values.front();
    values.unique();
    results[1] = static_cast<int>(values.size());
    values.reverse();
    results[2] = values.front();
    values.remove(3);
    results[3] = static_cast<int>(values.size());
    results[4] = values.front();

    cu_stl::forward_list<int> left;
    left.push_front(5);
    left.push_front(3);
    left.push_front(1);
    cu_stl::forward_list<int> right;
    right.push_front(6);
    right.push_front(4);
    right.push_front(2);
    left.merge(right);
    results[5] = static_cast<int>(left.size());
    results[6] = static_cast<int>(right.size());
    results[7] = left.front();

    using stable_item = cu_stl::pair<int, int>;
    cu_stl::forward_list<stable_item> stable_forward;
    for(int index = 63; index >= 0; --index)
      stable_forward.push_front(stable_item{index % 8, index});
    stable_forward.sort(pair_first_less{});
    int stable_key = 0;
    int stable_order = 0;
    bool stable_ok = true;
    for(const stable_item& item : stable_forward)
    {
      if(item.first != stable_key || item.second != stable_order)
        stable_ok = false;
      stable_order += 8;
      if(stable_order >= 64)
      {
        stable_order = stable_key + 1;
        ++stable_key;
      }
    }
    results[8] = static_cast<int>(stable_forward.size());
    results[9] = stable_ok && stable_key == 8 ? 1 : 0;
  }

  __global__ void list_splice_algorithms(int* results)
  {
    cu_stl::list<int> first;
    first.push_back(1);
    first.push_back(2);
    first.push_back(3);
    cu_stl::list<int> second;
    second.push_back(4);
    second.push_back(5);
    first.splice(first.end(), second);
    results[0] = static_cast<int>(first.size());
    results[1] = static_cast<int>(second.size());
    results[2] = first.back();

    cu_stl::list<int> single;
    single.push_back(10);
    single.push_back(20);
    single.push_back(30);
    single.splice(single.begin(), single, cu_stl::next(single.begin()));
    results[3] = single.front();
    results[4] = single.back();
    results[5] = static_cast<int>(single.size());

    cu_stl::list<int> range;
    range.push_back(1);
    range.push_back(2);
    range.push_back(3);
    cu_stl::list<int> moved;
    moved.push_back(6);
    moved.push_back(7);
    range.splice(range.begin(), moved, moved.begin(), moved.end());
    results[6] = static_cast<int>(range.size());
    results[7] = range.front();
    results[8] = static_cast<int>(moved.size());
  }

  __global__ void forward_list_splice_algorithms(int* results)
  {
    cu_stl::forward_list<int> first;
    first.push_front(3);
    first.push_front(2);
    first.push_front(1);
    cu_stl::forward_list<int> second;
    second.push_front(5);
    second.push_front(4);
    first.splice_after(first.before_begin(), second);
    results[0] = static_cast<int>(first.size());
    results[1] = static_cast<int>(second.size());
    results[2] = first.front();

    cu_stl::forward_list<int> single;
    single.push_front(3);
    single.push_front(2);
    single.push_front(1);
    single.splice_after(single.before_begin(), single, single.begin());
    results[3] = single.front();
    results[4] = static_cast<int>(single.size());

    cu_stl::forward_list<int> range;
    range.push_front(5);
    range.push_front(4);
    range.push_front(3);
    range.push_front(2);
    range.push_front(1);
    cu_stl::forward_list<int> moved;
    moved.push_front(7);
    moved.push_front(6);
    range.splice_after(range.before_begin(), moved, moved.before_begin(),
                       moved.end());
    results[5] = static_cast<int>(range.size());
    results[6] = range.front();
    results[7] = static_cast<int>(moved.size());
  }

  __global__ void modern_associative_insertion(int* results)
  {
    cu_stl::map<int, int> map_values;
    auto result = map_values.try_emplace(1, 10);
    results[0] = result.second ? 1 : 0;
    results[1] = map_values[1];
    result = map_values.try_emplace(1, 20);
    results[2] = result.second ? 1 : 0;
    results[3] = map_values[1];
    map_values.insert_or_assign(1, 30);
    results[4] = map_values[1];
    auto hint = map_values.emplace_hint(map_values.end(), 2, 40);
    results[5] = hint->second;
    auto inserted = map_values.insert(
        map_values.end(), cu_stl::pair<const int, int>(3, 50));
    results[6] = inserted->second;
    results[7] = static_cast<int>(map_values.size());

    cu_stl::set<int> set_values;
    auto set_hint = set_values.emplace_hint(set_values.end(), 5);
    results[8] = *set_hint;
    auto set_inserted = set_values.insert(set_values.end(), 6);
    results[9] = *set_inserted;

    cu_stl::unordered_map<int, int> unordered_values;
    auto unordered_result = unordered_values.try_emplace(1, 10);
    results[10] = unordered_result.second ? 1 : 0;
    unordered_values.insert_or_assign(1, 20);
    results[11] = unordered_values[1];
    auto unordered_hint =
        unordered_values.emplace_hint(unordered_values.end(), 2, 30);
    results[12] = unordered_hint->second;
  }

  __global__ void ordered_node_handles_and_merge(int* results)
  {
    cu_stl::map<int, int> map_values;
    map_values.emplace(1, 10);
    map_values.emplace(2, 20);
    auto handle = map_values.extract(1);
    results[0] = handle.empty() ? 0 : 1;
    results[1] = handle.mapped();
    handle.mapped() = 11;
    auto inserted = map_values.insert(cu_stl::move(handle));
    results[2] = inserted.inserted ? 1 : 0;
    results[3] = map_values[1];

    cu_stl::map<int, int> map_left;
    map_left.emplace(1, 10);
    map_left.emplace(2, 20);
    cu_stl::map<int, int> map_right;
    map_right.emplace(2, 200);
    map_right.emplace(3, 30);
    map_left.merge(map_right);
    results[4] = static_cast<int>(map_left.size());
    results[5] = static_cast<int>(map_right.size());
    results[6] = map_left[3];
    results[7] = map_right[2];

    cu_stl::set<int> set_left;
    set_left.insert(1);
    set_left.insert(2);
    cu_stl::set<int> set_right;
    set_right.insert(2);
    set_right.insert(3);
    auto set_handle = set_left.extract(1);
    results[8] = set_handle.value();
    auto set_inserted = set_right.insert(cu_stl::move(set_handle));
    results[9] = set_inserted.inserted ? 1 : 0;
    set_left.merge(set_right);
    results[10] = static_cast<int>(set_left.size());
    results[11] = static_cast<int>(set_right.size());

    cu_stl::multimap<int, int> multimap_left;
    multimap_left.emplace(1, 10);
    multimap_left.emplace(2, 20);
    cu_stl::multimap<int, int> multimap_right;
    multimap_right.emplace(2, 30);
    multimap_right.emplace(2, 40);
    multimap_left.merge(multimap_right);
    results[12] = static_cast<int>(multimap_left.size());
    results[13] = static_cast<int>(multimap_right.size());
  }

  __global__ void unordered_node_handles_and_merge(int* results)
  {
    cu_stl::unordered_map<int, int> map_values;
    map_values.emplace(1, 10);
    map_values.emplace(2, 20);
    auto handle = map_values.extract(1);
    results[0] = handle.empty() ? 0 : 1;
    results[1] = handle.mapped();
    handle.mapped() = 11;
    auto inserted = map_values.insert(cu_stl::move(handle));
    results[2] = inserted.inserted ? 1 : 0;
    results[3] = map_values[1];

    cu_stl::unordered_map<int, int> map_left;
    map_left.emplace(1, 10);
    map_left.emplace(2, 20);
    cu_stl::unordered_map<int, int> map_right;
    map_right.emplace(2, 200);
    map_right.emplace(3, 30);
    map_left.merge(map_right);
    results[4] = static_cast<int>(map_left.size());
    results[5] = static_cast<int>(map_right.size());
    results[6] = map_left[3];
    results[7] = map_right[2];

    cu_stl::unordered_set<int> set_left;
    set_left.insert(1);
    set_left.insert(2);
    cu_stl::unordered_set<int> set_right;
    set_right.insert(2);
    set_right.insert(3);
    auto set_handle = set_left.extract(1);
    results[8] = set_handle.empty() ? 0 : 1;
    auto set_inserted = set_right.insert(cu_stl::move(set_handle));
    results[9] = set_inserted.inserted ? 1 : 0;
    set_left.merge(set_right);
    results[10] = static_cast<int>(set_left.size());
    results[11] = static_cast<int>(set_right.size());
  }

  __global__ void cross_type_ordered_merge(int* results)
  {
    cu_stl::map<int, int> map_values;
    map_values.emplace(1, 10);
    cu_stl::multimap<int, int> multimap_values;
    multimap_values.emplace(2, 20);
    multimap_values.emplace(2, 30);
    map_values.merge(multimap_values);
    results[0] = static_cast<int>(map_values.size());
    results[1] = static_cast<int>(multimap_values.size());

    cu_stl::multimap<int, int> multimap_destination;
    multimap_destination.emplace(1, 10);
    cu_stl::map<int, int> map_source;
    map_source.emplace(2, 20);
    multimap_destination.merge(map_source);
    results[2] = static_cast<int>(multimap_destination.size());
    results[3] = static_cast<int>(map_source.size());

    cu_stl::set<int> set_values;
    set_values.insert(1);
    cu_stl::multiset<int> multiset_values;
    multiset_values.insert(2);
    multiset_values.insert(2);
    set_values.merge(multiset_values);
    results[4] = static_cast<int>(set_values.size());
    results[5] = static_cast<int>(multiset_values.size());
  }

  __global__ void optional_operations(int* results)
  {
    cu_stl::optional<int> value;
    results[0] = value.has_value() ? 1 : 0;
    value = 7;
    results[1] = *value;
    results[2] = value.value_or(9);
    value.reset();
    results[3] = value.value_or(9);
    cu_stl::optional<int> other = cu_stl::make_optional(11);
    results[4] = *other;
    results[5] = (other == cu_stl::optional<int>(11)) ? 1 : 0;
  }

  __global__ void span_operations(int* results)
  {
    int data[4] = {1, 2, 3, 4};
    cu_stl::span<int> view(data);
    results[0] = static_cast<int>(view.size());
    results[1] = view[2];
    results[2] = view.first(2).back();
    results[3] = view.last(2).front();
    results[4] = view.subspan(1, 2)[1];
    cu_stl::array<int, 3> values{5, 6, 7};
    cu_stl::span<int> from_array(values);
    results[5] = from_array[1];
  }

  __global__ void invoke_operations(int* results)
  {
    auto lambda = [](int value) { return value * 2; };
    results[0] = cu_stl::invoke(lambda, 5);
    device_invoke_target target{3};
    int (device_invoke_target::*method)(int) const = &device_invoke_target::add;
    results[1] = cu_stl::invoke(method, target, 4);
    int device_invoke_target::*member = &device_invoke_target::value;
    results[2] = cu_stl::invoke(member, target);
    auto negated = cu_stl::not_fn([](int value) { return value > 0; });
    results[3] = negated(-1) ? 1 : 0;
    results[4] = cu_stl::invoke_r<int>(lambda, 5);
  }

  __global__ void string_search_and_conversions(int* results)
  {
    cu_stl::string text("hello world");
    results[0] = static_cast<int>(text.find_first_of("ol"));
    results[1] = static_cast<int>(text.find_last_of("ol"));
    results[2] = static_cast<int>(text.find_first_not_of("hel"));
    results[3] = static_cast<int>(text.find_last_not_of("dl"));
    results[4] = static_cast<int>(text.rfind('l'));
    results[5] = text.starts_with("hello") ? 1 : 0;
    results[6] = text.ends_with("world") ? 1 : 0;
    results[7] = text.contains("lo w") ? 1 : 0;

    cu_stl::string negative = cu_stl::to_string(-123);
    results[8] = static_cast<int>(negative.size());
    results[9] = negative[0] == '-' ? 1 : 0;
    results[10] = negative[1];
    cu_stl::string positive = cu_stl::to_string(456);
    results[11] = positive[0];
    results[12] = positive[2];

    cu_stl::string_view view(text.data(), text.size());
    results[13] = static_cast<int>(view.find_first_of("ol"));
    results[14] = static_cast<int>(view.find_last_not_of("dl"));
    results[15] = view.contains('w') ? 1 : 0;
  }

  __global__ void ranges_operations(int* results)
  {
    int values[4] = {1, 2, 3, 4};
    static_assert(cu_stl::ranges::range<int[4]>);
    static_assert(cu_stl::ranges::sized_range<int[4]>);
    static_assert(cu_stl::ranges::contiguous_range<int[4]>);
    static_assert(cu_stl::ranges::view<decltype(
                  cu_stl::ranges::views::all(values))>);
    static_assert(cu_stl::ranges::common_range<decltype(
                  cu_stl::ranges::views::all(values))>);
    static_assert(cu_stl::ranges::borrowed_range<decltype(
                  cu_stl::ranges::views::all(values))>);
    static_assert(!cu_stl::ranges::view<int[4]>);
    auto all = cu_stl::ranges::views::all(values);
    results[0] = static_cast<int>(cu_stl::ranges::size(all));
    int total = 0;
    for(const int value : all)
      total += value;
    results[1] = total;
    int transformed_total = 0;
    auto transformed = cu_stl::ranges::views::transform(
        all, [](int value) { return value * 2; });
    for(const int value : transformed)
      transformed_total += value;
    results[2] = transformed_total;
    int iota_total = 0;
    for(const int value : cu_stl::ranges::views::iota(1, 5))
      iota_total += value;
    results[3] = iota_total;
    results[4] = cu_stl::ranges::empty(all) ? 1 : 0;

    auto is_even = [](int value) { return value % 2 == 0; };
    int filtered_total = 0;
    for(const int value : cu_stl::ranges::views::filter(values, is_even))
      filtered_total += value;
    results[5] = filtered_total;

    int taken_total = 0;
    for(const int value : cu_stl::ranges::views::take(values, 2))
      taken_total += value;
    results[6] = taken_total;

    int dropped_total = 0;
    for(const int value : cu_stl::ranges::views::drop(values, 1))
      dropped_total += value;
    results[7] = dropped_total;

    auto reversed = cu_stl::ranges::views::reverse(values);
    int reversed_total = 0;
    for(const int value : reversed)
      reversed_total += value;
    results[8] = reversed_total;
    results[9] = *reversed.begin();

    int chained_total = 0;
    for(const int value : cu_stl::ranges::views::take(
            cu_stl::ranges::views::filter(values, is_even), 1))
      chained_total += value;
    results[10] = chained_total;

    int reverse_drop_total = 0;
    for(const int value : cu_stl::ranges::views::reverse(
            cu_stl::ranges::views::drop(values, 1)))
      reverse_drop_total += value;
    results[11] = reverse_drop_total;

    auto negative_take = cu_stl::ranges::views::take(values, -1);
    results[12] = static_cast<int>(cu_stl::ranges::distance(
        negative_take.begin(), negative_take.end()));

    const int const_values[4] = {1, 2, 3, 4};
    int const_filtered_total = 0;
    for(const int value :
        cu_stl::ranges::views::filter(const_values, is_even))
      const_filtered_total += value;
    results[13] = const_filtered_total;

    int all_taken_total = 0;
    for(const int value : cu_stl::ranges::views::take(values, 10))
      all_taken_total += value;
    results[14] = all_taken_total;

    int transformed_range_total = 0;
    for(const int value : cu_stl::ranges::views::transform(
            values, [](int value) { return value * 2; }))
      transformed_range_total += value;
    results[15] = transformed_range_total;
  }

  __global__ void multi_node_handles(int* results)
  {
    cu_stl::multimap<int, int> multimap_values;
    multimap_values.emplace(1, 10);
    multimap_values.emplace(2, 20);
    auto multimap_handle = multimap_values.extract(1);
    results[0] = multimap_handle.empty() ? 0 : 1;
    results[1] = multimap_handle.mapped();
    multimap_handle.mapped() = 11;
    auto multimap_inserted =
        multimap_values.insert(cu_stl::move(multimap_handle));
    results[2] = multimap_inserted->second;
    results[3] = static_cast<int>(multimap_values.size());

    cu_stl::multiset<int> multiset_values;
    multiset_values.insert(1);
    multiset_values.insert(2);
    auto multiset_handle = multiset_values.extract(1);
    results[4] = multiset_handle.value();
    auto multiset_inserted =
        multiset_values.insert(cu_stl::move(multiset_handle));
    results[5] = *multiset_inserted;
    results[6] = static_cast<int>(multiset_values.size());

    cu_stl::unordered_multimap<int, int> unordered_multimap_values;
    unordered_multimap_values.emplace(1, 10);
    unordered_multimap_values.emplace(2, 20);
    auto unordered_multimap_handle = unordered_multimap_values.extract(1);
    results[7] = unordered_multimap_handle.mapped();
    unordered_multimap_handle.mapped() = 11;
    auto unordered_multimap_inserted =
        unordered_multimap_values.insert(cu_stl::move(unordered_multimap_handle));
    results[8] = unordered_multimap_inserted->second;
    results[9] = static_cast<int>(unordered_multimap_values.size());

    cu_stl::unordered_multiset<int> unordered_multiset_values;
    unordered_multiset_values.insert(1);
    unordered_multiset_values.insert(2);
    auto unordered_multiset_handle = unordered_multiset_values.extract(1);
    results[10] = unordered_multiset_handle.value();
    auto unordered_multiset_inserted =
        unordered_multiset_values.insert(cu_stl::move(unordered_multiset_handle));
    results[11] = *unordered_multiset_inserted;
    results[12] = static_cast<int>(unordered_multiset_values.size());
  }

  __global__ void free_erase_operations(int* results)
  {
    cu_stl::vector<int> vector_values;
    vector_values.push_back(1);
    vector_values.push_back(2);
    vector_values.push_back(1);
    vector_values.push_back(3);
    results[0] = static_cast<int>(cu_stl::erase(vector_values, 1));
    results[1] = static_cast<int>(vector_values.size());
    results[2] = vector_values[0];
    results[3] = vector_values[1];

    cu_stl::vector<int> filter_values;
    filter_values.push_back(1);
    filter_values.push_back(2);
    filter_values.push_back(3);
    filter_values.push_back(4);
    results[4] = static_cast<int>(cu_stl::erase_if(
        filter_values, [](int value) { return value % 2 == 0; }));
    results[5] = static_cast<int>(filter_values.size());
    results[6] = filter_values[1];

    cu_stl::list<int> list_values;
    list_values.push_back(1);
    list_values.push_back(2);
    list_values.push_back(1);
    results[7] = static_cast<int>(cu_stl::erase(list_values, 1));
    results[8] = static_cast<int>(list_values.size());

    cu_stl::forward_list<int> forward_values;
    forward_values.push_front(1);
    forward_values.push_front(2);
    forward_values.push_front(1);
    results[9] = static_cast<int>(cu_stl::erase(forward_values, 1));
    results[10] = static_cast<int>(forward_values.size());

    cu_stl::string text("abracadabra");
    results[11] = static_cast<int>(cu_stl::erase(text, 'a'));
    results[12] = static_cast<int>(text.size());
    cu_stl::string repeated("aaaa");
    results[13] =
        static_cast<int>(cu_stl::erase(repeated, cu_stl::string("aa")));
    results[14] = static_cast<int>(repeated.size());

    cu_stl::vector<bool> bool_values;
    bool_values.push_back(true);
    bool_values.push_back(false);
    bool_values.push_back(true);
    results[15] = static_cast<int>(cu_stl::erase(bool_values, false));
    results[16] = static_cast<int>(bool_values.size());
  }

  __global__ void integer_charconv_operations(int* results)
  {
    char buffer[32];
    auto to_result = cu_stl::to_chars(buffer, buffer + 32, 12345);
    results[0] = static_cast<int>(to_result.ptr - buffer);
    results[1] = buffer[0] - '0';
    results[2] = buffer[4] - '0';
    results[3] = to_result.ec == cu_stl::errc{} ? 1 : 0;

    to_result = cu_stl::to_chars(buffer, buffer + 32, -255, 16);
    results[4] = static_cast<int>(to_result.ptr - buffer);
    results[5] = buffer[0];
    results[6] = buffer[1];

    char small[2];
    to_result = cu_stl::to_chars(small, small + 2, 12345);
    results[7] = static_cast<int>(to_result.ptr - small);
    results[8] =
        to_result.ec == cu_stl::errc::value_too_large ? 1 : 0;

    int value = 0;
    const char* input = "12345";
    auto from_result = cu_stl::from_chars(input, input + 5, value);
    results[9] = value;
    results[10] = static_cast<int>(from_result.ptr - input);
    results[11] = from_result.ec == cu_stl::errc{} ? 1 : 0;

    const char* hex = "-ff";
    value = 0;
    from_result = cu_stl::from_chars(hex, hex + 3, value, 16);
    results[12] = value;

    const char* invalid = " 42";
    value = 0;
    from_result = cu_stl::from_chars(invalid, invalid + 3, value);
    results[13] = value;
    results[14] =
        from_result.ec == cu_stl::errc::invalid_argument ? 1 : 0;
    results[15] = static_cast<int>(from_result.ptr - invalid);

    const char* overflow = "999999999999999999999";
    value = 7;
    from_result = cu_stl::from_chars(overflow, overflow + 21, value);
    results[16] = value;
    results[17] =
        from_result.ec == cu_stl::errc::result_out_of_range ? 1 : 0;
    results[18] = static_cast<int>(from_result.ptr - overflow);
  }

  __global__ void iterator_traits_operations(int* results)
  {
    static_assert(
        cu_stl::is_same<cu_stl::iter_reference_t<int*>, int&>::value,
        "cu_stl::iter_reference_t");
    static_assert(cu_stl::is_same<std::iter_value_t<int*>, int>::value,
                  "std::iter_value_t");
    static_assert(cu_stl::is_same<std::iter_difference_t<int*>,
                                  std::ptrdiff_t>::value,
                  "std::iter_difference_t");
    static_assert(
        cu_stl::is_same<std::iter_rvalue_reference_t<int*>, int&&>::value,
        "std::iter_rvalue_reference_t");
    int values[1] = {1};
    cu_stl::iter_reference_t<int*> reference = values[0];
    reference = 2;
    results[0] = values[0];
  }

  bool synchronize(const char* what)
  {
    const cudaError_t error = cudaDeviceSynchronize();
    if(error != cudaSuccess)
    {
      std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(error));
      return false;
    }
    return true;
  }

  bool managed_heap_available()
  {
    if(!cu_managed::host::heapInitialized())
    {
      std::fprintf(stderr, "skipping: no managed heap is active\n");
      return false;
    }
    return true;
  }
} // namespace

TEST(DeviceContainers, ConcurrentWrites)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr int thread_count = 256;

  // A container handed to the device must itself live in memory reachable from
  // the device. Allocating it with new uses cu_managed::HostFallbackObject::operator new.
  cu_stl::vector<int>* vector_values = new cu_stl::vector<int>();
  cu_stl::list<int>* list_values = new cu_stl::list<int>();
  cu_stl::map<int, int>* map_values = new cu_stl::map<int, int>();
  cu_stl::set<int>* set_values = new cu_stl::set<int>();

  push_vector<<<1, thread_count>>>(vector_values, 0, thread_count);
  push_list<<<1, thread_count>>>(list_values, 0, thread_count);
  insert_map<<<1, thread_count>>>(map_values, 0, thread_count);
  insert_set<<<1, thread_count>>>(set_values, 0, thread_count);

  ASSERT_TRUE(synchronize("container kernels"));

  EXPECT_EQ(vector_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(list_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(map_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(set_values->size(), static_cast<std::size_t>(thread_count));

  long long sum = 0;
  for(int value : *vector_values)
    sum += value;
  EXPECT_EQ(sum,
            static_cast<long long>(thread_count - 1) * thread_count / 2);

  for(int i = 0; i < thread_count; ++i)
  {
    EXPECT_TRUE(map_values->contains(i));
    EXPECT_TRUE(set_values->contains(i));
  }

  delete vector_values;
  delete list_values;
  delete map_values;
  delete set_values;
}

TEST(DeviceContainers, HostDeviceConcurrentVector)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr int device_threads = 64;
  constexpr int per_thread = 200;
  constexpr int device_count = device_threads * per_thread;
  constexpr int host_count = device_count;
  cu_stl::vector<int>* shared = new cu_stl::vector<int>();

  push_vector_range<<<1, device_threads>>>(shared, 0, per_thread);
  for(int i = 0; i < host_count; ++i)
    shared->push_back(device_count + i);

  // A copy is a consistent snapshot: the copy constructor takes the same
  // system-scope lock as the writer, so this is a concurrent host read while
  // the kernel may still be writing.
  bool snapshot_valid = true;
  for(int round = 0; round < 4 && snapshot_valid; ++round)
  {
    cu_stl::vector<int> snapshot(*shared);
    for(int value : snapshot)
    {
      if(value < 0 || value >= device_count + host_count)
      {
        snapshot_valid = false;
        break;
      }
    }
  }
  ASSERT_TRUE(synchronize("host/device vector concurrency"));
  EXPECT_TRUE(snapshot_valid);

  EXPECT_EQ(shared->size(),
            static_cast<std::size_t>(device_count + host_count));
  long long total = 0;
  for(int value : *shared)
    total += value;
  const long long expected =
      static_cast<long long>(device_count + host_count - 1) *
      static_cast<long long>(device_count + host_count) / 2;
  EXPECT_EQ(total, expected);
  delete shared;
}

TEST(DeviceContainers, LocalContainerOperations)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(&output, 10 * sizeof(int)), cudaSuccess);
  for(int i = 0; i < 10; ++i)
    output[i] = -1;

  local_container_operations<<<1, 1>>>(output);
  ASSERT_TRUE(synchronize("local container operations"));

  EXPECT_EQ(output[0], 0);
  EXPECT_EQ(output[1], 2);
  EXPECT_EQ(output[2], 2);
  EXPECT_EQ(output[3], 1);
  EXPECT_EQ(output[4], 1);
  EXPECT_EQ(output[5], 2);
  EXPECT_EQ(output[6], 3);
  EXPECT_EQ(output[7], 2);
  EXPECT_EQ(output[8], 2);
  EXPECT_EQ(output[9], 9);
  EXPECT_EQ(cudaFree(output), cudaSuccess);
}

TEST(DeviceContainers, DeviceCreatedVector)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  cu_stl::vector<int>** slot = static_cast<cu_stl::vector<int>**>(
      cu_managed::host::allocate(sizeof(cu_stl::vector<int>*)));
  *slot = nullptr;

  create_vector<<<1, 1>>>(slot);
  ASSERT_TRUE(synchronize("device-created vector"));

  cu_stl::vector<int>* device_vector = *slot;
  ASSERT_NE(device_vector, nullptr);
  EXPECT_EQ(device_vector->size(), 5u);
  for(int i = 0; i < 5; ++i)
    EXPECT_EQ((*device_vector)[i], i);
  delete device_vector;
  cu_managed::host::deallocate(slot);
}

TEST(DeviceContainers, LocalNewContainerOperations)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(&output, 8 * sizeof(int)), cudaSuccess);
  for(int i = 0; i < 8; ++i)
    output[i] = -1;

  local_new_container_operations<<<1, 1>>>(output);
  ASSERT_TRUE(synchronize("new local container operations"));

  EXPECT_EQ(output[0], 22);
  EXPECT_EQ(output[1], 0);
  EXPECT_EQ(output[2], 3);
  EXPECT_EQ(output[3], 2);
  EXPECT_EQ(output[4], 6);
  EXPECT_EQ(output[5], 2);
  EXPECT_EQ(output[6], 1);
  EXPECT_EQ(output[7], 223);
  EXPECT_EQ(cudaFree(output), cudaSuccess);
}

TEST(DeviceContainers, ConcurrentNewContainers)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr int thread_count = 128;
  cu_stl::deque<int>* deque_values = new cu_stl::deque<int>();
  cu_stl::priority_queue<int>* heap_values =
      new cu_stl::priority_queue<int>();
  cu_stl::string* text = new cu_stl::string();

  push_deque<<<1, thread_count>>>(deque_values, thread_count);
  push_priority_queue<<<1, thread_count>>>(heap_values, thread_count);
  append_string<<<1, thread_count>>>(text, thread_count);
  ASSERT_TRUE(synchronize("new container kernels"));

  EXPECT_EQ(deque_values->size(), static_cast<std::size_t>(thread_count));
  long long sum = 0;
  for(int value : *deque_values)
    sum += value;
  EXPECT_EQ(sum,
            static_cast<long long>(thread_count - 1) * thread_count / 2);
  EXPECT_EQ(heap_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(heap_values->top(), thread_count - 1);
  EXPECT_EQ(text->size(), static_cast<std::size_t>(thread_count));
  for(char character : *text)
    EXPECT_GE(character, 'a');
  for(char character : *text)
    EXPECT_LE(character, 'z');

  delete deque_values;
  delete heap_values;
  delete text;
}


TEST(DeviceContainers, ValueComparisons)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 14 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 14; ++index)
    results[index] = -1;

  sequence_comparisons<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("sequence comparisons"));
  const int expected_sequence[9] = {1, 0, 1, 1, 1, 1, 1, 1, 1};
  for(int index = 0; index < 9; ++index)
    EXPECT_EQ(results[index], expected_sequence[index])
        << "sequence result index " << index;

  for(int index = 0; index < 14; ++index)
    results[index] = -1;
  ordered_associative_comparisons<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("ordered associative comparisons"));
  for(int index = 0; index < 6; ++index)
    EXPECT_EQ(results[index], 1)
        << "ordered associative result index " << index;

  for(int index = 0; index < 14; ++index)
    results[index] = -1;
  unordered_comparisons<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("unordered comparisons"));
  for(int index = 0; index < 3; ++index)
    EXPECT_EQ(results[index], 1) << "unordered result index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, VectorRangeOperations)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 14 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 14; ++index)
    results[index] = -1;

  vector_range_operations<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("vector range operations"));

  const int expected[11] = {3, 3, 5, 3, 2, 9, 6, 3, 4, 8, 7};
  for(int index = 0; index < 11; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;
  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, SequenceRangeOperations)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 21 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 21; ++index)
    results[index] = -1;

  sequence_range_operations<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("sequence range operations"));

  const int expected[21] = {3, 9, 6, 3, 4, 3, 2, 3, 6, 3, 9, 5, 6, 3, 98,
                            99, 3, 0, 6, 1, 8};
  for(int index = 0; index < 21; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;
  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, AssociativeRangeOperations)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 6 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 6; ++index)
    results[index] = -1;

  ordered_associative_range_operations<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("ordered associative range operations"));
  const int expected[6] = {3, 3, 3, 2, 2, 4};
  for(int index = 0; index < 6; ++index)
    EXPECT_EQ(results[index], expected[index]) << "ordered result index "
                                               << index;

  for(int index = 0; index < 6; ++index)
    results[index] = -1;
  unordered_associative_range_operations<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("unordered associative range operations"));
  for(int index = 0; index < 6; ++index)
    EXPECT_EQ(results[index], expected[index]) << "unordered result index "
                                               << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, ListAndForwardListAlgorithms)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 14 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 14; ++index)
    results[index] = -1;

  list_member_algorithms<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("list member algorithms"));
  const int expected_list[14] = {1, 4, 4, 4, 1, 3, 6, 0,
                                 1, 6, 3, 1, 64, 1};
  for(int index = 0; index < 14; ++index)
    EXPECT_EQ(results[index], expected_list[index]) << "list index " << index;

  for(int index = 0; index < 14; ++index)
    results[index] = -1;
  forward_list_member_algorithms<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("forward_list member algorithms"));
  const int expected_forward[10] = {1, 4, 4, 3, 4, 6, 0, 1, 64, 1};
  for(int index = 0; index < 10; ++index)
    EXPECT_EQ(results[index], expected_forward[index])
        << "forward_list index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, ListSpliceAlgorithms)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 9 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 9; ++index)
    results[index] = -1;

  list_splice_algorithms<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("list splice algorithms"));
  const int expected_list[9] = {5, 0, 5, 20, 30, 3, 5, 6, 0};
  for(int index = 0; index < 9; ++index)
    EXPECT_EQ(results[index], expected_list[index]) << "list index " << index;

  for(int index = 0; index < 9; ++index)
    results[index] = -1;
  forward_list_splice_algorithms<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("forward_list splice algorithms"));
  const int expected_forward[8] = {5, 0, 4, 2, 3, 7, 6, 0};
  for(int index = 0; index < 8; ++index)
    EXPECT_EQ(results[index], expected_forward[index])
        << "forward_list index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, ModernAssociativeInsertion)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 13 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 13; ++index)
    results[index] = -1;

  modern_associative_insertion<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("modern associative insertion"));
  const int expected[13] = {1, 10, 0, 10, 30, 40, 50, 3, 5, 6, 1, 20, 30};
  for(int index = 0; index < 13; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, OrderedNodeHandlesAndMerge)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 14 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 14; ++index)
    results[index] = -1;

  ordered_node_handles_and_merge<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("ordered node handles and merge"));

  const int expected[14] = {1, 10, 1, 11, 3, 1, 30, 200, 1, 1, 3, 1, 4, 0};
  for(int index = 0; index < 14; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, UnorderedNodeHandlesAndMerge)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 12 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 12; ++index)
    results[index] = -1;

  unordered_node_handles_and_merge<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("unordered node handles and merge"));

  const int expected[12] = {1, 10, 1, 11, 3, 1, 30, 200, 1, 1, 3, 1};
  for(int index = 0; index < 12; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, CrossTypeOrderedMerge)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 6 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 6; ++index)
    results[index] = -1;

  cross_type_ordered_merge<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("cross-type ordered merge"));

  const int expected[6] = {2, 1, 2, 0, 2, 1};
  for(int index = 0; index < 6; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, OptionalOperations)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 6 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 6; ++index)
    results[index] = -1;

  optional_operations<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("optional operations"));

  const int expected[6] = {0, 7, 7, 9, 11, 1};
  for(int index = 0; index < 6; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, SpanOperations)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 6 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 6; ++index)
    results[index] = -1;

  span_operations<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("span operations"));

  const int expected[6] = {4, 3, 2, 3, 3, 6};
  for(int index = 0; index < 6; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, InvokeOperations)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 5 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 5; ++index)
    results[index] = -1;

  invoke_operations<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("invoke operations"));

  const int expected[5] = {10, 7, 3, 1, 10};
  for(int index = 0; index < 5; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, StringSearchAndConversions)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 16 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 16; ++index)
    results[index] = -1;

  string_search_and_conversions<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("string search and conversions"));

  const int expected[16] = {2, 9, 4, 8, 9, 1, 1, 1, 4, 1, 49, 52, 54, 2, 8, 1};
  for(int index = 0; index < 16; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, RangesOperations)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 16 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 16; ++index)
    results[index] = -1;

  ranges_operations<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("ranges operations"));

  const int expected[16] = {4, 10, 20, 10, 0, 6, 3, 9, 10,
                            4, 2,  9,  0,  6, 10, 20};
  for(int index = 0; index < 16; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, Variant)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 23 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 23; ++index)
    results[index] = -1;

  variant_operations<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("variant operations"));
  const int expected[23] = {0, 0, 7, 1, 5, 1, 1, 7, 9, 9, 9, 1,
                            9, 10, 9, 10, 45, 1, 42, 5, 7, 5, 119};
  for(int index = 0; index < 23; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}

TEST(DeviceContainers, MutableNodeHandleKeys)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 13 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 13; ++index)
    results[index] = -1;

  mutable_node_handle_keys<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("mutable node handle keys"));
  const int expected[13] = {1, 3, 30, 0, 2, 1, 4, 40, 1, 5, 50, 6, 60};
  for(int index = 0; index < 13; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}

TEST(DeviceContainers, MultiNodeHandles)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 13 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 13; ++index)
    results[index] = -1;

  multi_node_handles<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("multi node handles"));

  const int expected[13] = {1, 10, 11, 2, 1, 1, 2, 10, 11, 2, 1, 1, 2};
  for(int index = 0; index < 13; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, FreeEraseOperations)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 17 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 17; ++index)
    results[index] = -1;

  free_erase_operations<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("free erase operations"));

  const int expected[17] = {2, 2, 2, 3, 2, 2, 3, 2, 1, 2, 1, 5, 6, 2, 0, 1, 2};
  for(int index = 0; index < 17; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, IntegerCharconv)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, 19 * sizeof(int)), cudaSuccess);
  for(int index = 0; index < 19; ++index)
    results[index] = -1;

  integer_charconv_operations<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("integer charconv"));

  const int expected[19] = {5, 1, 5, 1, 3, 45, 102, 2, 1, 12345, 5, 1,
                            -255, 0, 1, 0, 7, 1, 21};
  for(int index = 0; index < 19; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}


TEST(DeviceContainers, IteratorTraits)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(&results, sizeof(int)), cudaSuccess);
  results[0] = -1;

  iterator_traits_operations<<<1, 1>>>(results);
  ASSERT_TRUE(synchronize("iterator traits"));

  EXPECT_EQ(results[0], 2);
  EXPECT_EQ(cudaFree(results), cudaSuccess);
}
