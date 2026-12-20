// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Host-side correctness tests for cuSTL. These tests run against the managed
// heap when a CUDA device with managed memory is available, and against the
// malloc fallback otherwise. The latter lets the sequential container logic be
// exercised on machines without a GPU.

#include <cu_stl/array>
#include <cu_stl/deque>
#include <cu_stl/forward_list>
#include <cu_stl/list>
#include <cu_stl/map>
#include <cu_stl/set>
#include <cu_stl/string>
#include <cu_stl/string_view>
#include <cu_stl/type_traits>
#include <cu_stl/unordered_map>
#include <cu_stl/unordered_set>
#include <cu_stl/vector>

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>

static_assert(
    cu_stl::is_same<cu_stl::map<int, int>::value_type,
                    cu_stl::pair<const int, int>>::value,
    "cu_stl::map must use cu_stl::pair for its value_type");

namespace
{
#define CHECK(expression) EXPECT_TRUE(expression)

  void test_vector()
  {
    cu_stl::vector<int> values;
    CHECK(values.empty());
    CHECK(values.size() == 0);
    CHECK(values.max_size() > 0);

    for(int i = 0; i < 100; ++i)
      values.push_back(i);

    CHECK(values.size() == 100);
    CHECK(values.front() == 0);
    CHECK(values.back() == 99);
    CHECK(values[42] == 42);
    CHECK(values.at(42) == 42);
    CHECK(values.data()[17] == 17);

    values.emplace_back(100);
    CHECK(values.size() == 101);
    CHECK(values.back() == 100);

    values.insert(values.begin() + 10, 999);
    CHECK(values.size() == 102);
    CHECK(values[10] == 999);
    CHECK(values[11] == 10);

    values.erase(values.begin() + 10);
    CHECK(values.size() == 101);
    CHECK(values[10] == 10);

    values.erase(values.begin() + 20, values.begin() + 30);
    CHECK(values.size() == 91);
    CHECK(values[20] == 30);

    values.pop_back();
    CHECK(values.size() == 90);
    CHECK(values.back() == 99);

    values.resize(120, -1);
    CHECK(values.size() == 120);
    CHECK(values[119] == -1);
    values.resize(110);
    CHECK(values.size() == 110);
    CHECK(values[109] == -1);

    values.reserve(300);
    CHECK(values.capacity() >= 300);
    values.shrink_to_fit();
    CHECK(values.capacity() >= values.size());

    cu_stl::vector<int> copy(values);
    CHECK(copy.size() == values.size());
    for(std::size_t i = 0; i < values.size(); ++i)
      CHECK(copy[i] == values[i]);

    cu_stl::vector<int> assigned;
    assigned = copy;
    CHECK(assigned.size() == copy.size());
    CHECK(assigned[42] == copy[42]);

    cu_stl::vector<int> moved(std::move(assigned));
    CHECK(moved.size() == copy.size());
    CHECK(assigned.empty());
    CHECK(moved[42] == copy[42]);

    cu_stl::vector<int> initializer{1, 2, 3, 4};
    CHECK(initializer.size() == 4);
    CHECK(initializer[2] == 3);

    cu_stl::vector<int> swapped{7, 8};
    initializer.swap(swapped);
    CHECK(initializer.size() == 2);
    CHECK(initializer[0] == 7);
    CHECK(swapped.size() == 4);

    bool threw = false;
    try
    {
      (void)values.at(1000);
    }
    catch(const std::out_of_range&)
    {
      threw = true;
    }
    CHECK(threw);

    values.clear();
    CHECK(values.empty());
    CHECK(values.size() == 0);
  }

  void test_list()
  {
    cu_stl::list<int> values;
    values.push_back(1);
    values.push_back(2);
    values.push_front(0);
    values.emplace_back(3);
    values.emplace_front(-1);

    CHECK(values.size() == 5);
    CHECK(values.front() == -1);
    CHECK(values.back() == 3);

    auto position = values.begin();
    ++position;
    CHECK(*position == 0);

    values.insert(position, 42);
    CHECK(values.size() == 6);
    CHECK(*position == 0);
    CHECK(values.front() == -1);

    auto after_erase = values.erase(values.begin());
    CHECK(values.size() == 5);
    CHECK(*after_erase == 42);

    values.pop_front();
    CHECK(values.front() == 0);
    values.pop_back();
    CHECK(values.back() == 2);

    auto reverse = values.end();
    --reverse;
    CHECK(*reverse == 2);
    --reverse;
    CHECK(*reverse == 1);
    --reverse;
    CHECK(*reverse == 0);

    cu_stl::list<int> copy(values);
    CHECK(copy.size() == values.size());
    CHECK(copy.front() == values.front());
    CHECK(copy.back() == values.back());

    cu_stl::list<int> assigned;
    assigned = copy;
    CHECK(assigned.size() == copy.size());

    cu_stl::list<int> moved(std::move(assigned));
    CHECK(moved.size() == copy.size());
    CHECK(assigned.empty());

    cu_stl::list<int> initializer{4, 5, 6};
    CHECK(initializer.size() == 3);
    CHECK(initializer.front() == 4);

    initializer.clear();
    CHECK(initializer.empty());
  }

  void test_map()
  {
    cu_stl::map<int, int> values;
    values[3] = 30;
    values[1] = 10;
    values[5] = 50;
    values[7] = 70;
    CHECK(values.size() == 4);
    CHECK(values[3] == 30);
    CHECK(values.at(1) == 10);

    auto duplicate = values.insert(std::pair<const int, int>(5, 999));
    CHECK(!duplicate.second);
    CHECK(duplicate.first->second == 50);

    auto inserted = values.emplace(2, 20);
    CHECK(inserted.second);
    CHECK(inserted.first->first == 2);
    CHECK(inserted.first->second == 20);

    CHECK(values.count(2) == 1);
    CHECK(values.contains(2));
    CHECK(!values.contains(9));
    CHECK(values.find(9) == values.end());

    const int expected_keys[] = {1, 2, 3, 5, 7};
    std::size_t index = 0;
    for(const auto& entry : values)
    {
      CHECK(index < 5);
      if(index < 5)
        CHECK(entry.first == expected_keys[index]);
      ++index;
    }
    CHECK(index == 5);

    auto ranged = values.find(3);
    CHECK(ranged != values.end());
    if(ranged != values.end())
      ranged->second = 33;
    CHECK(values.at(3) == 33);

    values.erase(5);
    CHECK(values.count(5) == 0);
    values.erase(values.find(2));
    CHECK(values.count(2) == 0);
    CHECK(values.size() == 3);

    cu_stl::map<int, int> copy(values);
    CHECK(copy.size() == values.size());
    CHECK(copy.at(3) == 33);

    cu_stl::map<int, int> assigned;
    assigned = copy;
    CHECK(assigned.size() == copy.size());

    cu_stl::map<int, int> moved(std::move(assigned));
    CHECK(moved.size() == copy.size());
    CHECK(assigned.empty());

    cu_stl::map<int, int> initializer{{10, 100}, {20, 200}};
    CHECK(initializer.size() == 2);
    CHECK(initializer[10] == 100);

    bool threw = false;
    try
    {
      (void)values.at(1000);
    }
    catch(const std::out_of_range&)
    {
      threw = true;
    }
    CHECK(threw);

    values.clear();
    CHECK(values.empty());
  }

  void test_set()
  {
    cu_stl::set<int> values;
    CHECK(values.insert(5).second);
    CHECK(!values.insert(5).second);
    CHECK(values.emplace(1).second);
    CHECK(values.insert(3).second);

    const int expected[] = {1, 3, 5};
    std::size_t index = 0;
    for(int value : values)
    {
      CHECK(index < 3);
      if(index < 3)
        CHECK(value == expected[index]);
      ++index;
    }
    CHECK(index == 3);

    CHECK(values.count(3) == 1);
    CHECK(values.contains(3));
    CHECK(!values.contains(9));
    CHECK(values.find(9) == values.end());

    values.erase(3);
    CHECK(values.size() == 2);
    values.erase(values.find(1));
    CHECK(values.size() == 1);

    cu_stl::set<int> copy(values);
    CHECK(copy.size() == values.size());
    CHECK(copy.contains(5));

    cu_stl::set<int> assigned;
    assigned = copy;
    CHECK(assigned.size() == copy.size());

    cu_stl::set<int> moved(std::move(assigned));
    CHECK(moved.size() == copy.size());
    CHECK(assigned.empty());

    cu_stl::set<int> initializer{4, 2, 4, 1};
    CHECK(initializer.size() == 3);
    CHECK(initializer.find(2) != initializer.end());

    values.clear();
    CHECK(values.empty());
  }

  void test_vector_more()
  {
    cu_stl::vector<int> counted(5);
    CHECK(counted.size() == 5);
    CHECK(counted.capacity() >= 5);
    for(int value : counted)
      CHECK(value == 0);

    cu_stl::vector<int> filled(4, 7);
    CHECK(filled.size() == 4);
    for(int value : filled)
      CHECK(value == 7);

    cu_stl::vector<int> source{1, 2, 3};
    cu_stl::vector<int> target;
    target = std::move(source);
    CHECK(target.size() == 3);
    CHECK(target[1] == 2);
    CHECK(source.empty());

    cu_stl::vector<int> values{4, 5, 6};
    int lvalue = 11;
    values.push_back(std::move(lvalue));
    values.emplace(values.begin(), 9);
    values.insert(values.begin() + 1, 8);
    CHECK(values.size() == 6);

    const cu_stl::vector<int>& const_values = values;
    CHECK(const_values.front() == 9);
    CHECK(const_values.back() == 11);
    CHECK(const_values[1] == 8);
    CHECK(const_values.at(2) == 4);
    CHECK(const_values.data()[3] == 5);
    CHECK(const_values.begin() + const_values.size() == const_values.end());

    std::size_t visited = 0;
    for(int value : const_values)
    {
      CHECK(value >= 0);
      ++visited;
    }
    CHECK(visited == const_values.size());

    auto const_iterator = const_values.cbegin();
    CHECK(*const_iterator == 9);
    ++const_iterator;
    CHECK(*const_iterator == 8);

    CHECK(*const_values.crbegin() == 11);
    CHECK(*(const_values.rbegin() + 1) == 6);
    CHECK(const_values.rbegin()[2] == 5);
    cu_stl::vector<int>::const_reverse_iterator converted_reverse =
        values.rbegin();
    CHECK(*converted_reverse == 11);
    auto reverse_iterator = const_values.rbegin();
    CHECK(*reverse_iterator == 11);
    ++reverse_iterator;
    CHECK(*reverse_iterator == 6);
    std::size_t reverse_count = 0;
    for(auto it = values.rbegin(); it != values.rend(); ++it)
    {
      CHECK(*it >= 0);
      ++reverse_count;
    }
    CHECK(reverse_count == values.size());

    auto erased = values.erase(values.begin());
    CHECK(erased == values.begin());
    CHECK(*erased == 8);

    auto range_end = values.begin() + 2;
    auto after_range = values.erase(values.begin() + 1, range_end);
    CHECK(values.size() == 4);
    CHECK(*after_range == 5);

    target = {7, 8, 9};
    CHECK(target.size() == 3);
    CHECK(target[0] == 7);
    CHECK(target.max_size() > 10);
  }

  void test_list_more()
  {
    cu_stl::list<int> counted(3);
    CHECK(counted.size() == 3);
    CHECK(counted.front() == 0);
    CHECK(counted.back() == 0);

    cu_stl::list<int> values(4, 7);
    CHECK(values.size() == 4);
    for(int value : values)
      CHECK(value == 7);

    values = {1, 2, 3};
    CHECK(values.size() == 3);

    values.emplace_front(0);
    values.emplace(values.end(), 4);
    CHECK(values.size() == 5);

    auto position = values.begin();
    ++position;
    CHECK(*position == 1);

    auto last = position;
    ++last;
    ++last;
    auto after_range = values.erase(position, last);
    CHECK(values.size() == 3);
    CHECK(*after_range == 3);

    cu_stl::list<int> other{7, 8};
    values.swap(other);
    CHECK(values.size() == 2);
    CHECK(values.front() == 7);
    CHECK(values.back() == 8);
    CHECK(other.size() == 3);
    CHECK(other.front() == 0);

    cu_stl::list<int> source{9};
    cu_stl::list<int> target;
    target = std::move(source);
    CHECK(target.size() == 1);
    CHECK(target.front() == 9);
    CHECK(source.empty());

    const cu_stl::list<int>& const_values = values;
    CHECK(const_values.front() == 7);
    CHECK(const_values.back() == 8);
    auto const_iterator = const_values.cbegin();
    CHECK(*const_iterator == 7);
    ++const_iterator;
    CHECK(*const_iterator == 8);
    ++const_iterator;
    CHECK(const_iterator == const_values.cend());

    CHECK(*const_values.crbegin() == 8);
    auto reverse_iterator = values.rbegin();
    CHECK(*reverse_iterator == 8);
    ++reverse_iterator;
    CHECK(*reverse_iterator == 7);
    ++reverse_iterator;
    CHECK(reverse_iterator == values.rend());

    values = {4, 5, 6};
    CHECK(values.size() == 3);
    CHECK(values.front() == 4);
  }

  void test_map_more()
  {
    using map_type = cu_stl::map<int, int>;
    map_type values{{1, 10}, {2, 20}};
    CHECK(values.size() == 2);

    values = {{3, 30}, {4, 40}};
    CHECK(values.size() == 2);
    CHECK(values.contains(3));
    CHECK(!values.contains(1));

    map_type other{{7, 70}, {8, 80}, {9, 90}};
    values.swap(other);
    CHECK(values.size() == 3);
    CHECK(values.contains(7));
    CHECK(other.size() == 2);
    CHECK(other.contains(3));

    const map_type& const_values = values;
    CHECK(!const_values.empty());
    CHECK(const_values.size() == 3);
    auto found = const_values.find(8);
    CHECK(found != const_values.cend());
    if(found != const_values.cend())
      CHECK(found->second == 80);
    CHECK(const_values.count(8) == 1);
    CHECK(const_values.contains(8));
    CHECK(!const_values.contains(100));
    CHECK(const_values.at(7) == 70);
    CHECK(const_values.key_comp()(7, 8));
    CHECK(!const_values.key_comp()(8, 7));

    auto const_iterator = const_values.cbegin();
    CHECK(const_iterator->first == 7);
    ++const_iterator;
    CHECK(const_iterator->first == 8);
    ++const_iterator;
    CHECK(const_iterator->first == 9);
    ++const_iterator;
    CHECK(const_iterator == const_values.cend());

    auto duplicate = values.emplace(7, 700);
    CHECK(!duplicate.second);
    CHECK(values.at(7) == 70);

    auto inserted = values.insert(map_type::value_type(10, 100));
    CHECK(inserted.second);
    auto inserted_rvalue = values.insert(std::pair<const int, int>(11, 110));
    CHECK(inserted_rvalue.second);
    CHECK(values.size() == 5);

    const int reverse_keys[] = {11, 10, 9, 8, 7};
    std::size_t reverse_index = 0;
    for(auto it = const_values.crbegin(); it != const_values.crend(); ++it)
    {
      CHECK(reverse_index < 5);
      if(reverse_index < 5)
        CHECK(it->first == reverse_keys[reverse_index]);
      ++reverse_index;
    }
    CHECK(reverse_index == 5);

    CHECK(const_values.lower_bound(8)->first == 8);
    CHECK(const_values.lower_bound(6)->first == 7);
    CHECK(const_values.upper_bound(8)->first == 9);
    CHECK(const_values.upper_bound(11) == const_values.cend());
    auto range = const_values.equal_range(8);
    CHECK(range.first != range.second);
    CHECK(range.first->first == 8);
    CHECK(range.second->first == 9);

    auto range_first = values.lower_bound(8);
    auto range_last = values.upper_bound(10);
    auto after_range = values.erase(range_first, range_last);
    CHECK(values.size() == 2);
    CHECK(after_range->first == 11);

    map_type source{{12, 120}};
    map_type target;
    target = std::move(source);
    CHECK(target.size() == 1);
    CHECK(target.at(12) == 120);
    CHECK(source.empty());
    CHECK(values.max_size() > 10);

    values = {{1, 1}, {2, 2}};
    const map_type::iterator begin = values.begin();
    const map_type::const_iterator converted = begin;
    CHECK(converted->first == 1);
    values.clear();
    CHECK(values.empty());
  }

  void test_set_more()
  {
    using set_type = cu_stl::set<int>;
    set_type values{1, 3, 5};
    CHECK(values.size() == 3);

    values = {2, 4};
    CHECK(values.size() == 2);
    CHECK(!values.contains(1));

    set_type other{7, 8};
    values.swap(other);
    CHECK(values.size() == 2);
    CHECK(values.contains(7));
    CHECK(other.size() == 2);
    CHECK(other.contains(2));

    const set_type& const_values = values;
    CHECK(!const_values.empty());
    CHECK(const_values.count(7) == 1);
    CHECK(const_values.contains(7));
    CHECK(!const_values.contains(100));
    CHECK(const_values.find(7) != const_values.cend());
    CHECK(const_values.key_comp()(7, 8));
    CHECK(!const_values.key_comp()(8, 7));
    CHECK(const_values.max_size() > 10);

    auto duplicate = values.emplace(7);
    CHECK(!duplicate.second);
    CHECK(values.insert(9).second);
    CHECK(values.size() == 3);

    CHECK(const_values.lower_bound(8) != const_values.cend());
    CHECK(*const_values.lower_bound(8) == 8);
    CHECK(const_values.lower_bound(6) != const_values.cend());
    CHECK(*const_values.lower_bound(6) == 7);
    CHECK(*const_values.upper_bound(8) == 9);
    CHECK(const_values.upper_bound(9) == const_values.cend());
    auto range = const_values.equal_range(8);
    CHECK(range.first != range.second);
    CHECK(*range.first == 8);
    CHECK(*range.second == 9);

    const int reverse_values[] = {9, 8, 7};
    std::size_t reverse_index = 0;
    for(auto it = const_values.crbegin(); it != const_values.crend(); ++it)
    {
      CHECK(reverse_index < 3);
      if(reverse_index < 3)
        CHECK(*it == reverse_values[reverse_index]);
      ++reverse_index;
    }
    CHECK(reverse_index == 3);

    auto const_iterator = const_values.cbegin();
    CHECK(*const_iterator == 7);
    ++const_iterator;
    CHECK(*const_iterator == 8);
    ++const_iterator;
    CHECK(*const_iterator == 9);
    ++const_iterator;
    CHECK(const_iterator == const_values.cend());

    set_type source{11};
    set_type target;
    target = std::move(source);
    CHECK(target.size() == 1);
    CHECK(target.contains(11));
    CHECK(source.empty());
  }

  void test_random_map()
  {
    cu_stl::map<int, int> values;
    std::map<int, int> reference;
    std::uint32_t state = 0x12345678u;

    auto next = [&state]() {
      state = state * 1664525u + 1013904223u;
      return state;
    };

    for(int operation = 0; operation < 20000; ++operation)
    {
      const int key = static_cast<int>(next() % 2000u);
      const int value = static_cast<int>(next() % 1000u);
      switch(next() % 3u)
      {
      case 0u:
      {
        const auto inserted =
            values.insert(std::pair<const int, int>(key, value));
        const auto expected_result =
            reference.insert(std::pair<const int, int>(key, value));
        CHECK(inserted.second == expected_result.second);
        break;
      }
      case 1u:
        values[key] = value;
        reference[key] = value;
        break;
      default:
        CHECK(values.erase(key) == reference.erase(key));
        break;
      }

      CHECK(values.size() == reference.size());
    }

    CHECK(values.size() == reference.size());
    auto actual = values.begin();
    auto expected = reference.begin();
    while(actual != values.end() && expected != reference.end())
    {
      CHECK(actual->first == expected->first);
      CHECK(actual->second == expected->second);
      ++actual;
      ++expected;
    }
    CHECK(actual == values.end());
    CHECK(expected == reference.end());

    cu_stl::map<int, int> copy(values);
    CHECK(copy.size() == values.size());
    for(const auto& entry : reference)
    {
      auto found = copy.find(entry.first);
      CHECK(found != copy.end());
      if(found != copy.end())
        CHECK(found->second == entry.second);
    }
  }

  void test_random_set()
  {
    cu_stl::set<int> values;
    std::set<int> reference;
    std::uint32_t state = 0x87654321u;

    auto next = [&state]() {
      state = state * 1664525u + 1013904223u;
      return state;
    };

    for(int operation = 0; operation < 20000; ++operation)
    {
      const int key = static_cast<int>(next() % 2000u);
      if((next() & 1u) != 0u)
      {
        const auto inserted = values.insert(key);
        const auto expected = reference.insert(key);
        CHECK(inserted.second == expected.second);
      }
      else
      {
        CHECK(values.erase(key) == reference.erase(key));
      }
      CHECK(values.size() == reference.size());
    }

    auto actual = values.begin();
    auto expected = reference.begin();
    while(actual != values.end() && expected != reference.end())
    {
      CHECK(*actual == *expected);
      ++actual;
      ++expected;
    }
    CHECK(actual == values.end());
    CHECK(expected == reference.end());
  }

  void test_concurrent_vector()
  {
    constexpr int thread_count = 4;
    constexpr int per_thread = 500;
    cu_stl::vector<int> values;
    std::thread workers[thread_count];

    for(int thread = 0; thread < thread_count; ++thread)
    {
      workers[thread] = std::thread([&values, thread]() {
        for(int i = 0; i < per_thread; ++i)
          values.push_back(thread * per_thread + i);
      });
    }
    for(auto& worker : workers)
      worker.join();

    CHECK(values.size() ==
          static_cast<std::size_t>(thread_count * per_thread));

    long long sum = 0;
    for(int value : values)
      sum += value;
    const long long expected =
        static_cast<long long>(thread_count * per_thread - 1) *
        static_cast<long long>(thread_count * per_thread) / 2;
    CHECK(sum == expected);
  }

  void test_concurrent_vector_snapshot()
  {
    constexpr int writer_count = 2000;
    constexpr int reader_rounds = 50;
    cu_stl::vector<int> values;
    std::atomic<bool> valid{true};

    std::thread writer([&values]() {
      for(int i = 0; i < writer_count; ++i)
        values.push_back(i);
    });

    std::thread reader([&values, &valid]() {
      for(int round = 0; round < reader_rounds && valid.load(); ++round)
      {
        cu_stl::vector<int> snapshot(values);
        for(std::size_t i = 0; i < snapshot.size(); ++i)
        {
          if(snapshot[i] != static_cast<int>(i))
          {
            valid.store(false);
            break;
          }
        }
      }
    });

    writer.join();
    reader.join();

    CHECK(valid.load());
    CHECK(values.size() == static_cast<std::size_t>(writer_count));
    if(!values.empty())
      CHECK(values.back() == writer_count - 1);
  }

  void test_concurrent_map()
  {
    constexpr int thread_count = 4;
    constexpr int per_thread = 250;
    cu_stl::map<int, int> values;
    std::thread workers[thread_count];

    for(int thread = 0; thread < thread_count; ++thread)
    {
      workers[thread] = std::thread([&values, thread]() {
        for(int i = 0; i < per_thread; ++i)
          values[thread * per_thread + i] = i;
      });
    }
    for(auto& worker : workers)
      worker.join();

    CHECK(values.size() ==
          static_cast<std::size_t>(thread_count * per_thread));
    for(int thread = 0; thread < thread_count; ++thread)
    {
      for(int i = 0; i < per_thread; ++i)
      {
        const int key = thread * per_thread + i;
        CHECK(values.contains(key));
      }
    }
  }
} // namespace

TEST(HostContainers, Vector)
{
  test_vector();
}

TEST(HostContainers, List)
{
  test_list();
}

TEST(HostContainers, Map)
{
  test_map();
}

TEST(HostContainers, Set)
{
  test_set();
}

TEST(HostContainers, VectorMore)
{
  test_vector_more();
}

TEST(HostContainers, ListMore)
{
  test_list_more();
}

TEST(HostContainers, MapMore)
{
  test_map_more();
}

TEST(HostContainers, SetMore)
{
  test_set_more();
}

TEST(HostContainers, RandomMap)
{
  test_random_map();
}

TEST(HostContainers, RandomSet)
{
  test_random_set();
}

TEST(HostContainers, ConcurrentVector)
{
  test_concurrent_vector();
}

TEST(HostContainers, ConcurrentVectorSnapshot)
{
  test_concurrent_vector_snapshot();
}

TEST(HostContainers, ConcurrentMap)
{
  test_concurrent_map();
}


TEST(HostContainers, ValueComparisons)
{
  cu_stl::vector<int> vector_a{1, 2, 3};
  cu_stl::vector<int> vector_b{1, 2, 3};
  cu_stl::vector<int> vector_c{1, 2, 4};
  EXPECT_TRUE(vector_a == vector_b);
  EXPECT_FALSE(vector_a != vector_b);
  EXPECT_TRUE(vector_a < vector_c);
  EXPECT_TRUE(vector_a <= vector_b);
  EXPECT_TRUE(vector_c > vector_a);
  EXPECT_TRUE(vector_c >= vector_b);

  cu_stl::array<int, 3> array_a{1, 2, 3};
  cu_stl::array<int, 3> array_b{1, 2, 3};
  cu_stl::array<int, 3> array_c{1, 2, 4};
  EXPECT_TRUE(array_a == array_b);
  EXPECT_TRUE(array_a < array_c);
  EXPECT_TRUE(array_c >= array_b);

  cu_stl::deque<int> deque_a;
  deque_a.push_back(1);
  deque_a.push_back(2);
  cu_stl::deque<int> deque_b;
  deque_b.push_back(1);
  deque_b.push_back(2);
  EXPECT_TRUE(deque_a == deque_b);

  cu_stl::list<int> list_a;
  list_a.push_back(1);
  list_a.push_back(2);
  cu_stl::list<int> list_b;
  list_b.push_back(1);
  list_b.push_back(2);
  EXPECT_TRUE(list_a == list_b);

  cu_stl::forward_list<int> forward_a{1, 2};
  cu_stl::forward_list<int> forward_b{1, 2};
  EXPECT_TRUE(forward_a == forward_b);

  cu_stl::map<int, int> map_a;
  map_a.emplace(1, 10);
  map_a.emplace(2, 20);
  cu_stl::map<int, int> map_b;
  map_b.emplace(1, 10);
  map_b.emplace(2, 20);
  cu_stl::map<int, int> map_c;
  map_c.emplace(1, 10);
  map_c.emplace(2, 21);
  EXPECT_TRUE(map_a == map_b);
  EXPECT_TRUE(map_a < map_c);

  cu_stl::set<int> set_a;
  set_a.insert(2);
  set_a.insert(1);
  cu_stl::set<int> set_b;
  set_b.insert(1);
  set_b.insert(2);
  EXPECT_TRUE(set_a == set_b);

  cu_stl::unordered_map<int, int> unordered_a;
  unordered_a[1] = 10;
  unordered_a[2] = 20;
  cu_stl::unordered_map<int, int> unordered_b;
  unordered_b[2] = 20;
  unordered_b[1] = 10;
  cu_stl::unordered_map<int, int> unordered_c;
  unordered_c[1] = 10;
  unordered_c[2] = 21;
  EXPECT_TRUE(unordered_a == unordered_b);
  EXPECT_TRUE(unordered_a != unordered_c);

  cu_stl::multimap<int, int> multimap_a;
  multimap_a.emplace(1, 10);
  multimap_a.emplace(1, 11);
  cu_stl::multimap<int, int> multimap_b;
  multimap_b.emplace(1, 10);
  multimap_b.emplace(1, 11);
  cu_stl::multimap<int, int> multimap_c;
  multimap_c.emplace(1, 10);
  multimap_c.emplace(1, 12);
  EXPECT_TRUE(multimap_a == multimap_b);
  EXPECT_TRUE(multimap_a < multimap_c);

  cu_stl::multiset<int> multiset_a{1, 1, 2};
  cu_stl::multiset<int> multiset_b{1, 2, 1};
  cu_stl::multiset<int> multiset_c{1, 2, 2};
  EXPECT_TRUE(multiset_a == multiset_b);
  EXPECT_TRUE(multiset_a < multiset_c);

  cu_stl::unordered_multimap<int, int> unordered_multimap_a;
  unordered_multimap_a.emplace(1, 10);
  unordered_multimap_a.emplace(1, 11);
  cu_stl::unordered_multimap<int, int> unordered_multimap_b;
  unordered_multimap_b.emplace(1, 11);
  unordered_multimap_b.emplace(1, 10);
  EXPECT_TRUE(unordered_multimap_a == unordered_multimap_b);

  cu_stl::unordered_multiset<int> multi_a{1, 1, 2};
  cu_stl::unordered_multiset<int> multi_b{1, 2, 1};
  cu_stl::unordered_multiset<int> multi_c{1, 2, 2};
  EXPECT_TRUE(multi_a == multi_b);
  EXPECT_TRUE(multi_a != multi_c);
}


TEST(HostContainers, VectorRangeOperations)
{
  int source[] = {3, 4, 5};
  cu_stl::vector<int> values(source, source + 3);
  ASSERT_EQ(values.size(), 3U);
  EXPECT_TRUE(values == cu_stl::vector<int>({3, 4, 5}));

  values.assign(source, source + 3);
  EXPECT_TRUE(values == cu_stl::vector<int>({3, 4, 5}));

  values.assign(2, 9);
  EXPECT_TRUE(values == cu_stl::vector<int>({9, 9}));

  values.assign(cu_stl::initializer_list<int>{1, 2, 3});
  EXPECT_TRUE(values == cu_stl::vector<int>({1, 2, 3}));

  auto inserted = values.insert(values.begin() + 1, source, source + 3);
  EXPECT_EQ(inserted, values.begin() + 1);
  EXPECT_TRUE(values == cu_stl::vector<int>({1, 3, 4, 5, 2, 3}));

  inserted = values.insert(values.end(), 2, 7);
  EXPECT_EQ(inserted, values.begin() + 6);
  EXPECT_TRUE(values == cu_stl::vector<int>({1, 3, 4, 5, 2, 3, 7, 7}));

  inserted = values.insert(values.end(), cu_stl::initializer_list<int>{8, 9});
  EXPECT_EQ(inserted, values.begin() + 8);
  EXPECT_TRUE(values ==
              cu_stl::vector<int>({1, 3, 4, 5, 2, 3, 7, 7, 8, 9}));

  values.assign(cu_stl::initializer_list<int>{});
  EXPECT_TRUE(values.empty());
}


TEST(HostContainers, SequenceRangeOperations)
{
  int source[] = {3, 4, 5};

  cu_stl::deque<int> deque_values(source, source + 3);
  ASSERT_EQ(deque_values.size(), 3U);
  deque_values.assign(2, 9);
  EXPECT_TRUE(deque_values == cu_stl::deque<int>({9, 9}));
  deque_values.assign(source, source + 3);
  auto deque_inserted =
      deque_values.insert(deque_values.begin() + 1, source, source + 3);
  EXPECT_EQ(*deque_inserted, 3);
  EXPECT_TRUE(deque_values == cu_stl::deque<int>({3, 3, 4, 5, 4, 5}));

  cu_stl::list<int> list_values(source, source + 3);
  ASSERT_EQ(list_values.size(), 3U);
  list_values.assign(2, 9);
  EXPECT_EQ(list_values.size(), 2U);
  list_values.assign(source, source + 3);
  auto list_inserted =
      list_values.insert(cu_stl::next(list_values.begin()), source, source + 3);
  EXPECT_EQ(*list_inserted, 3);
  EXPECT_EQ(list_values.size(), 6U);
  list_values.insert(list_values.end(), 2, 7);
  EXPECT_EQ(list_values.size(), 8U);
  list_values.insert(list_values.end(), cu_stl::initializer_list<int>{8, 9});
  EXPECT_EQ(list_values.size(), 10U);

  cu_stl::forward_list<int> forward_values(source, source + 3);
  ASSERT_EQ(forward_values.size(), 3U);
  forward_values.assign(2, 9);
  EXPECT_EQ(forward_values.size(), 2U);
  forward_values.assign(source, source + 3);
  auto forward_inserted = forward_values.insert_after(
      forward_values.before_begin(), source, source + 3);
  EXPECT_EQ(*forward_inserted, 5);
  EXPECT_EQ(forward_values.size(), 6U);
  forward_values.insert_after(forward_values.before_begin(),
                              cu_stl::initializer_list<int>{1, 2});
  EXPECT_EQ(forward_values.size(), 8U);

  const char characters[] = {'a', 'b', 'c'};
  cu_stl::string text(characters, characters + 3);
  EXPECT_EQ(text, cu_stl::string("abc"));
  text.assign(characters, characters + 3);
  EXPECT_EQ(text, cu_stl::string("abc"));

  bool bits[] = {true, false, true};
  cu_stl::vector<bool> bool_values(bits, bits + 3);
  ASSERT_EQ(bool_values.size(), 3U);
  bool_values.assign(2, true);
  EXPECT_TRUE(bool_values == cu_stl::vector<bool>({true, true}));
  bool_values.assign(bits, bits + 3);
  auto bool_inserted =
      bool_values.insert(bool_values.begin() + 1, bits, bits + 3);
  EXPECT_TRUE(*bool_inserted);
  EXPECT_EQ(bool_values.size(), 6U);
  bool_values.insert(bool_values.end(), 2, false);
  EXPECT_EQ(bool_values.size(), 8U);
}


TEST(HostContainers, AssociativeRangeOperations)
{
  int keys[] = {3, 1, 2};
  cu_stl::set<int> set_values(keys, keys + 3);
  EXPECT_EQ(set_values.size(), 3U);
  set_values.insert(keys, keys + 3);
  EXPECT_EQ(set_values.size(), 3U);
  set_values.insert(cu_stl::initializer_list<int>{4, 5});
  EXPECT_EQ(set_values.size(), 5U);

  cu_stl::multiset<int> multiset_values;
  multiset_values.insert(keys, keys + 3);
  EXPECT_EQ(multiset_values.size(), 3U);
  multiset_values.insert(cu_stl::initializer_list<int>{3, 3});
  EXPECT_EQ(multiset_values.size(), 5U);

  cu_stl::pair<const int, int> entries[] = {{1, 10}, {2, 20}};
  cu_stl::map<int, int> map_values(entries, entries + 2);
  EXPECT_EQ(map_values.size(), 2U);
  map_values.insert(entries, entries + 2);
  EXPECT_EQ(map_values.size(), 2U);
  map_values.insert(cu_stl::initializer_list<cu_stl::pair<const int, int>>{
      {3, 30}});
  EXPECT_EQ(map_values.size(), 3U);

  cu_stl::multimap<int, int> multimap_values(entries, entries + 2);
  multimap_values.insert(entries, entries + 2);
  EXPECT_EQ(multimap_values.size(), 4U);

  cu_stl::unordered_set<int> unordered_set_values(keys, keys + 3);
  EXPECT_EQ(unordered_set_values.size(), 3U);
  unordered_set_values.insert(keys, keys + 3);
  EXPECT_EQ(unordered_set_values.size(), 3U);
  unordered_set_values.insert(cu_stl::initializer_list<int>{4, 5});
  EXPECT_EQ(unordered_set_values.size(), 5U);

  cu_stl::unordered_multiset<int> unordered_multiset_values;
  unordered_multiset_values.insert(keys, keys + 3);
  EXPECT_EQ(unordered_multiset_values.size(), 3U);
  unordered_multiset_values.insert(cu_stl::initializer_list<int>{3, 3});
  EXPECT_EQ(unordered_multiset_values.size(), 5U);

  cu_stl::unordered_map<int, int> unordered_map_values(entries, entries + 2);
  EXPECT_EQ(unordered_map_values.size(), 2U);
  unordered_map_values.insert(entries, entries + 2);
  EXPECT_EQ(unordered_map_values.size(), 2U);
  unordered_map_values.insert(
      cu_stl::initializer_list<cu_stl::pair<const int, int>>{{3, 30}});
  EXPECT_EQ(unordered_map_values.size(), 3U);

  cu_stl::unordered_multimap<int, int> unordered_multimap_values(
      entries, entries + 2);
  unordered_multimap_values.insert(entries, entries + 2);
  EXPECT_EQ(unordered_multimap_values.size(), 4U);
}


TEST(HostContainers, ListAndForwardListAlgorithms)
{
  auto check = [](const auto& container, const int* expected, int count) {
    int index = 0;
    for(const int value : container)
    {
      ASSERT_LT(index, count);
      EXPECT_EQ(value, expected[index]);
      ++index;
    }
    EXPECT_EQ(index, count);
  };

  cu_stl::list<int> list_values{4, 1, 3, 2, 3};
  list_values.sort();
  const int expected_sorted[] = {1, 2, 3, 3, 4};
  check(list_values, expected_sorted, 5);
  list_values.unique();
  const int expected_unique[] = {1, 2, 3, 4};
  check(list_values, expected_unique, 4);
  list_values.reverse();
  const int expected_reversed[] = {4, 3, 2, 1};
  check(list_values, expected_reversed, 4);
  list_values.remove(3);
  const int expected_removed[] = {4, 2, 1};
  check(list_values, expected_removed, 3);

  cu_stl::list<int> list_left{1, 3, 5};
  cu_stl::list<int> list_right{2, 4, 6};
  list_left.merge(list_right);
  const int expected_merged[] = {1, 2, 3, 4, 5, 6};
  check(list_left, expected_merged, 6);
  EXPECT_TRUE(list_right.empty());

  cu_stl::list<int> descending{1, 3, 2};
  descending.sort(cu_stl::greater<int>());
  const int expected_descending[] = {3, 2, 1};
  check(descending, expected_descending, 3);

  cu_stl::forward_list<int> forward_values{4, 1, 3, 2, 3};
  forward_values.sort();
  check(forward_values, expected_sorted, 5);
  forward_values.unique();
  check(forward_values, expected_unique, 4);
  forward_values.reverse();
  check(forward_values, expected_reversed, 4);
  forward_values.remove(3);
  check(forward_values, expected_removed, 3);

  cu_stl::forward_list<int> forward_left{1, 3, 5};
  cu_stl::forward_list<int> forward_right{2, 4, 6};
  forward_left.merge(forward_right);
  check(forward_left, expected_merged, 6);
  EXPECT_TRUE(forward_right.empty());

  using stable_item = cu_stl::pair<int, int>;
  cu_stl::list<stable_item> stable_list;
  for(int index = 0; index < 64; ++index)
    stable_list.push_back(stable_item{index % 8, index});
  stable_list.sort([](const stable_item& lhs, const stable_item& rhs) {
    return lhs.first < rhs.first;
  });
  int stable_key = 0;
  int stable_order = 0;
  for(const stable_item& item : stable_list)
  {
    EXPECT_EQ(item.first, stable_key);
    EXPECT_EQ(item.second, stable_order);
    stable_order += 8;
    if(stable_order >= 64)
    {
      stable_order = stable_key + 1;
      ++stable_key;
    }
  }
  EXPECT_EQ(stable_key, 8);

  cu_stl::forward_list<stable_item> stable_forward;
  for(int index = 63; index >= 0; --index)
    stable_forward.push_front(stable_item{index % 8, index});
  stable_forward.sort([](const stable_item& lhs, const stable_item& rhs) {
    return lhs.first < rhs.first;
  });
  stable_key = 0;
  stable_order = 0;
  for(const stable_item& item : stable_forward)
  {
    EXPECT_EQ(item.first, stable_key);
    EXPECT_EQ(item.second, stable_order);
    stable_order += 8;
    if(stable_order >= 64)
    {
      stable_order = stable_key + 1;
      ++stable_key;
    }
  }
  EXPECT_EQ(stable_key, 8);
}


TEST(HostContainers, ListSpliceAlgorithms)
{
  cu_stl::list<int> list_a{1, 2, 3};
  cu_stl::list<int> list_b{4, 5};
  list_a.splice(list_a.end(), list_b);
  EXPECT_EQ(list_a.size(), 5U);
  EXPECT_TRUE(list_b.empty());
  EXPECT_EQ(list_a.front(), 1);
  EXPECT_EQ(list_a.back(), 5);

  cu_stl::list<int> list_c{10, 20, 30};
  list_c.splice(list_c.begin(), list_c, cu_stl::next(list_c.begin()));
  EXPECT_EQ(list_c.front(), 20);
  EXPECT_EQ(list_c.back(), 30);
  EXPECT_EQ(list_c.size(), 3U);

  cu_stl::list<int> list_d{1, 2, 3, 4, 5};
  cu_stl::list<int> list_e{6, 7};
  list_d.splice(list_d.begin(), list_e, list_e.begin(), list_e.end());
  EXPECT_EQ(list_d.size(), 7U);
  EXPECT_TRUE(list_e.empty());
  EXPECT_EQ(list_d.front(), 6);
  EXPECT_EQ(list_d.back(), 5);

  cu_stl::forward_list<int> forward_a{1, 2, 3};
  cu_stl::forward_list<int> forward_b{4, 5};
  forward_a.splice_after(forward_a.before_begin(), forward_b);
  EXPECT_EQ(forward_a.size(), 5U);
  EXPECT_TRUE(forward_b.empty());
  EXPECT_EQ(forward_a.front(), 4);

  cu_stl::forward_list<int> forward_c{1, 2, 3};
  forward_c.splice_after(forward_c.before_begin(), forward_c,
                         forward_c.begin());
  EXPECT_EQ(forward_c.front(), 2);
  EXPECT_EQ(forward_c.size(), 3U);

  cu_stl::forward_list<int> forward_d{1, 2, 3, 4, 5};
  cu_stl::forward_list<int> forward_e{6, 7};
  forward_d.splice_after(forward_d.before_begin(), forward_e,
                         forward_e.before_begin(), forward_e.end());
  EXPECT_EQ(forward_d.size(), 7U);
  EXPECT_TRUE(forward_e.empty());
  EXPECT_EQ(forward_d.front(), 6);
}


TEST(HostContainers, ModernAssociativeInsertion)
{
  cu_stl::map<int, int> map_values;
  auto result = map_values.try_emplace(1, 10);
  EXPECT_TRUE(result.second);
  EXPECT_EQ(result.first->second, 10);
  result = map_values.try_emplace(1, 20);
  EXPECT_FALSE(result.second);
  EXPECT_EQ(map_values[1], 10);
  result = map_values.insert_or_assign(1, 30);
  EXPECT_FALSE(result.second);
  EXPECT_EQ(map_values[1], 30);
  result = map_values.insert_or_assign(2, 40);
  EXPECT_TRUE(result.second);
  auto hint_iterator = map_values.emplace_hint(map_values.end(), 3, 50);
  EXPECT_EQ(hint_iterator->first, 3);
  EXPECT_EQ(hint_iterator->second, 50);
  auto inserted_iterator = map_values.insert(
      map_values.end(), cu_stl::pair<const int, int>(4, 60));
  EXPECT_EQ(inserted_iterator->second, 60);
  EXPECT_TRUE(map_values.value_comp()(cu_stl::pair<const int, int>(1, 0),
                                      cu_stl::pair<const int, int>(2, 0)));

  cu_stl::set<int> set_values;
  auto set_inserted = set_values.insert(set_values.end(), 5);
  EXPECT_EQ(*set_inserted, 5);
  auto set_emplaced = set_values.emplace_hint(set_values.end(), 6);
  EXPECT_EQ(*set_emplaced, 6);
  EXPECT_TRUE(set_values.value_comp()(5, 6));

  cu_stl::multimap<int, int> multimap_values;
  multimap_values.insert(multimap_values.end(),
                         cu_stl::pair<const int, int>(1, 10));
  multimap_values.emplace_hint(multimap_values.end(), 1, 20);
  EXPECT_EQ(multimap_values.size(), 2U);
  EXPECT_TRUE(multimap_values.value_comp()(
      cu_stl::pair<const int, int>(1, 0),
      cu_stl::pair<const int, int>(2, 0)));

  cu_stl::multiset<int> multiset_values;
  multiset_values.insert(multiset_values.end(), 4);
  multiset_values.emplace_hint(multiset_values.end(), 4);
  EXPECT_EQ(multiset_values.size(), 2U);
  EXPECT_TRUE(multiset_values.value_comp()(4, 5));

  cu_stl::unordered_map<int, int> unordered_map_values;
  auto unordered_result = unordered_map_values.try_emplace(1, 10);
  EXPECT_TRUE(unordered_result.second);
  unordered_result = unordered_map_values.try_emplace(1, 20);
  EXPECT_FALSE(unordered_result.second);
  EXPECT_EQ(unordered_map_values[1], 10);
  unordered_result = unordered_map_values.insert_or_assign(1, 30);
  EXPECT_FALSE(unordered_result.second);
  EXPECT_EQ(unordered_map_values[1], 30);
  auto unordered_hint =
      unordered_map_values.emplace_hint(unordered_map_values.end(), 2, 40);
  EXPECT_EQ(unordered_hint->second, 40);
  auto unordered_inserted = unordered_map_values.insert(
      unordered_map_values.end(), cu_stl::pair<const int, int>(3, 50));
  EXPECT_EQ(unordered_inserted->second, 50);

  cu_stl::unordered_set<int> unordered_set_values;
  unordered_set_values.insert(unordered_set_values.end(), 5);
  unordered_set_values.emplace_hint(unordered_set_values.end(), 6);
  EXPECT_EQ(unordered_set_values.size(), 2U);
}


TEST(HostContainers, OrderedNodeHandlesAndMerge)
{
  cu_stl::map<int, int> map_values;
  map_values.emplace(1, 10);
  map_values.emplace(2, 20);
  auto handle = map_values.extract(1);
  ASSERT_FALSE(handle.empty());
  EXPECT_EQ(handle.key(), 1);
  EXPECT_EQ(handle.mapped(), 10);
  handle.mapped() = 11;
  auto inserted = map_values.insert(cu_stl::move(handle));
  EXPECT_TRUE(inserted.inserted);
  EXPECT_TRUE(handle.empty());
  EXPECT_EQ(map_values[1], 11);

  auto other_handle = map_values.extract(map_values.begin());
  auto hint_inserted = map_values.insert(map_values.end(),
                                         cu_stl::move(other_handle));
  EXPECT_EQ(hint_inserted->first, 1);

  cu_stl::map<int, int> map_left;
  map_left.emplace(1, 10);
  map_left.emplace(2, 20);
  cu_stl::map<int, int> map_right;
  map_right.emplace(2, 200);
  map_right.emplace(3, 30);
  map_left.merge(map_right);
  EXPECT_EQ(map_left.size(), 3U);
  EXPECT_EQ(map_right.size(), 1U);
  EXPECT_EQ(map_left[3], 30);
  EXPECT_EQ(map_right[2], 200);

  cu_stl::set<int> set_left{1, 2};
  cu_stl::set<int> set_right{2, 3};
  auto set_handle = set_left.extract(1);
  EXPECT_EQ(set_handle.value(), 1);
  auto set_inserted = set_right.insert(cu_stl::move(set_handle));
  EXPECT_TRUE(set_inserted.inserted);
  set_left.merge(set_right);
  EXPECT_EQ(set_left.size(), 3U);
  EXPECT_EQ(set_right.size(), 1U);

  cu_stl::multimap<int, int> multimap_left;
  multimap_left.emplace(1, 10);
  multimap_left.emplace(2, 20);
  cu_stl::multimap<int, int> multimap_right;
  multimap_right.emplace(2, 30);
  multimap_right.emplace(2, 40);
  multimap_left.merge(multimap_right);
  EXPECT_EQ(multimap_left.size(), 4U);
  EXPECT_EQ(multimap_right.size(), 0U);

  cu_stl::multiset<int> multiset_left{1, 2};
  cu_stl::multiset<int> multiset_right{2, 3};
  multiset_left.merge(multiset_right);
  EXPECT_EQ(multiset_left.size(), 4U);
  EXPECT_EQ(multiset_right.size(), 0U);

  cu_stl::map<int, int> cross_map;
  cross_map.emplace(1, 10);
  cu_stl::multimap<int, int> cross_multimap;
  cross_multimap.emplace(2, 20);
  cross_multimap.emplace(2, 30);
  cross_map.merge(cross_multimap);
  EXPECT_EQ(cross_map.size(), 2U);
  EXPECT_EQ(cross_multimap.size(), 1U);

  cu_stl::multimap<int, int> multimap_destination;
  multimap_destination.emplace(1, 10);
  cu_stl::map<int, int> map_source;
  map_source.emplace(2, 20);
  multimap_destination.merge(map_source);
  EXPECT_EQ(multimap_destination.size(), 2U);
  EXPECT_TRUE(map_source.empty());

  cu_stl::set<int> cross_set{1};
  cu_stl::multiset<int> cross_multiset{2, 2};
  cross_set.merge(cross_multiset);
  EXPECT_EQ(cross_set.size(), 2U);
  EXPECT_EQ(cross_multiset.size(), 1U);

  cu_stl::multiset<int> multiset_destination{1};
  cu_stl::set<int> set_source{2};
  multiset_destination.merge(set_source);
  EXPECT_EQ(multiset_destination.size(), 2U);
  EXPECT_TRUE(set_source.empty());
}


TEST(HostContainers, UnorderedNodeHandlesAndMerge)
{
  cu_stl::unordered_map<int, int> map_values;
  map_values.emplace(1, 10);
  map_values.emplace(2, 20);
  auto handle = map_values.extract(1);
  ASSERT_FALSE(handle.empty());
  EXPECT_EQ(handle.mapped(), 10);
  handle.mapped() = 11;
  auto inserted = map_values.insert(cu_stl::move(handle));
  EXPECT_TRUE(inserted.inserted);
  EXPECT_TRUE(handle.empty());
  EXPECT_EQ(map_values[1], 11);

  cu_stl::unordered_map<int, int> map_left;
  map_left.emplace(1, 10);
  map_left.emplace(2, 20);
  cu_stl::unordered_map<int, int> map_right;
  map_right.emplace(2, 200);
  map_right.emplace(3, 30);
  map_left.merge(map_right);
  EXPECT_EQ(map_left.size(), 3U);
  EXPECT_EQ(map_right.size(), 1U);
  EXPECT_EQ(map_left[3], 30);
  EXPECT_EQ(map_right[2], 200);

  cu_stl::unordered_set<int> set_left{1, 2};
  cu_stl::unordered_set<int> set_right{2, 3};
  auto set_handle = set_left.extract(1);
  ASSERT_FALSE(set_handle.empty());
  auto set_inserted = set_right.insert(cu_stl::move(set_handle));
  EXPECT_TRUE(set_inserted.inserted);
  set_left.merge(set_right);
  EXPECT_EQ(set_left.size(), 3U);
  EXPECT_EQ(set_right.size(), 1U);

  cu_stl::unordered_multimap<int, int> multimap_left;
  multimap_left.emplace(1, 10);
  multimap_left.emplace(2, 20);
  cu_stl::unordered_multimap<int, int> multimap_right;
  multimap_right.emplace(2, 30);
  multimap_left.merge(multimap_right);
  EXPECT_EQ(multimap_left.size(), 3U);
  EXPECT_TRUE(multimap_right.empty());

  cu_stl::unordered_multiset<int> multiset_left{1, 2};
  cu_stl::unordered_multiset<int> multiset_right{2, 3};
  multiset_left.merge(multiset_right);
  EXPECT_EQ(multiset_left.size(), 4U);
  EXPECT_TRUE(multiset_right.empty());
}


TEST(HostContainers, StringSearchAndConversions)
{
  cu_stl::string text("hello world");
  EXPECT_EQ(text.find_first_of("ol"), 2U);
  EXPECT_EQ(text.find_first_of('o'), 4U);
  EXPECT_EQ(text.find_last_of("ol"), 9U);
  EXPECT_EQ(text.find_last_of('o'), 7U);
  EXPECT_EQ(text.find_first_not_of("hel"), 4U);
  EXPECT_EQ(text.find_last_not_of("dl"), 8U);
  EXPECT_EQ(text.rfind("l"), 9U);
  EXPECT_EQ(text.rfind('o'), 7U);
  EXPECT_TRUE(text.starts_with("hello"));
  EXPECT_TRUE(text.ends_with("world"));
  EXPECT_TRUE(text.starts_with('h'));
  EXPECT_TRUE(text.ends_with('d'));
  EXPECT_TRUE(text.contains("lo w"));
  EXPECT_TRUE(text.contains('w'));

  cu_stl::string_view view(text.c_str(), text.size());
  EXPECT_EQ(view.find_first_of("ol"), 2U);
  EXPECT_EQ(view.find_last_of("ol"), 9U);
  EXPECT_EQ(view.find_first_not_of("hel"), 4U);
  EXPECT_EQ(view.find_last_not_of("dl"), 8U);
  EXPECT_TRUE(view.contains("lo w"));
  EXPECT_TRUE(view.contains('w'));

  EXPECT_EQ(cu_stl::to_string(0), cu_stl::string("0"));
  EXPECT_EQ(cu_stl::to_string(123), cu_stl::string("123"));
  EXPECT_EQ(cu_stl::to_string(-45), cu_stl::string("-45"));
  EXPECT_EQ(cu_stl::to_string(0ULL), cu_stl::string("0"));
}


TEST(HostContainers, MultiNodeHandles)
{
  cu_stl::multimap<int, int> multimap_values;
  multimap_values.emplace(1, 10);
  multimap_values.emplace(2, 20);
  auto multimap_handle = multimap_values.extract(1);
  ASSERT_FALSE(multimap_handle.empty());
  EXPECT_EQ(multimap_handle.mapped(), 10);
  multimap_handle.mapped() = 11;
  auto multimap_inserted = multimap_values.insert(cu_stl::move(multimap_handle));
  EXPECT_EQ(multimap_inserted->first, 1);
  EXPECT_EQ(multimap_inserted->second, 11);
  EXPECT_EQ(multimap_values.size(), 2U);

  cu_stl::multiset<int> multiset_values{1, 2};
  auto multiset_handle = multiset_values.extract(1);
  ASSERT_FALSE(multiset_handle.empty());
  EXPECT_EQ(multiset_handle.value(), 1);
  auto multiset_inserted = multiset_values.insert(cu_stl::move(multiset_handle));
  EXPECT_EQ(*multiset_inserted, 1);
  EXPECT_EQ(multiset_values.size(), 2U);

  cu_stl::unordered_multimap<int, int> unordered_multimap_values;
  unordered_multimap_values.emplace(1, 10);
  unordered_multimap_values.emplace(2, 20);
  auto unordered_multimap_handle = unordered_multimap_values.extract(1);
  ASSERT_FALSE(unordered_multimap_handle.empty());
  EXPECT_EQ(unordered_multimap_handle.mapped(), 10);
  unordered_multimap_handle.mapped() = 11;
  auto unordered_multimap_inserted =
      unordered_multimap_values.insert(cu_stl::move(unordered_multimap_handle));
  EXPECT_EQ(unordered_multimap_inserted->second, 11);
  EXPECT_EQ(unordered_multimap_values.size(), 2U);

  cu_stl::unordered_multiset<int> unordered_multiset_values{1, 2};
  auto unordered_multiset_handle = unordered_multiset_values.extract(1);
  ASSERT_FALSE(unordered_multiset_handle.empty());
  EXPECT_EQ(unordered_multiset_handle.value(), 1);
  auto unordered_multiset_inserted =
      unordered_multiset_values.insert(cu_stl::move(unordered_multiset_handle));
  EXPECT_EQ(*unordered_multiset_inserted, 1);
  EXPECT_EQ(unordered_multiset_values.size(), 2U);
}


TEST(HostContainers, MutableNodeHandleKeys)
{
  cu_stl::map<int, int> map_values;
  map_values.emplace(1, 10);
  auto map_handle = map_values.extract(1);
  ASSERT_FALSE(map_handle.empty());
  map_handle.key() = 3;
  map_handle.mapped() = 30;
  auto map_inserted = map_values.insert(cu_stl::move(map_handle));
  EXPECT_TRUE(map_inserted.inserted);
  EXPECT_EQ(map_inserted.position->first, 3);
  EXPECT_EQ(map_values.at(3), 30);
  EXPECT_EQ(map_values.count(1), 0U);

  cu_stl::map<int, int> duplicate_map;
  duplicate_map.emplace(1, 10);
  duplicate_map.emplace(2, 20);
  auto duplicate_handle = duplicate_map.extract(1);
  ASSERT_FALSE(duplicate_handle.empty());
  duplicate_handle.key() = 2;
  auto duplicate_inserted =
      duplicate_map.insert(cu_stl::move(duplicate_handle));
  EXPECT_FALSE(duplicate_inserted.inserted);
  EXPECT_EQ(duplicate_inserted.node.key(), 2);
  EXPECT_EQ(duplicate_map.size(), 1U);

  cu_stl::multimap<int, int> multimap_values;
  multimap_values.emplace(1, 10);
  auto multimap_handle = multimap_values.extract(1);
  ASSERT_FALSE(multimap_handle.empty());
  multimap_handle.key() = 4;
  multimap_handle.mapped() = 40;
  auto multimap_inserted =
      multimap_values.insert(cu_stl::move(multimap_handle));
  EXPECT_EQ(multimap_inserted->first, 4);
  EXPECT_EQ(multimap_inserted->second, 40);

  cu_stl::unordered_map<int, int> unordered_map_values;
  unordered_map_values.emplace(1, 10);
  auto unordered_map_handle = unordered_map_values.extract(1);
  ASSERT_FALSE(unordered_map_handle.empty());
  unordered_map_handle.key() = 5;
  unordered_map_handle.mapped() = 50;
  auto unordered_map_inserted =
      unordered_map_values.insert(cu_stl::move(unordered_map_handle));
  EXPECT_TRUE(unordered_map_inserted.inserted);
  EXPECT_EQ(unordered_map_inserted.position->first, 5);
  EXPECT_EQ(unordered_map_values.at(5), 50);
  EXPECT_EQ(unordered_map_values.count(1), 0U);

  cu_stl::unordered_multimap<int, int> unordered_multimap_values;
  unordered_multimap_values.emplace(1, 10);
  auto unordered_multimap_handle = unordered_multimap_values.extract(1);
  ASSERT_FALSE(unordered_multimap_handle.empty());
  unordered_multimap_handle.key() = 6;
  unordered_multimap_handle.mapped() = 60;
  auto unordered_multimap_inserted = unordered_multimap_values.insert(
      cu_stl::move(unordered_multimap_handle));
  EXPECT_EQ(unordered_multimap_inserted->first, 6);
  EXPECT_EQ(unordered_multimap_inserted->second, 60);
}

TEST(HostContainers, FreeEraseOperations)
{
  cu_stl::vector<int> vector_values{1, 2, 1, 3, 1};
  EXPECT_EQ(cu_stl::erase(vector_values, 1), 3U);
  EXPECT_TRUE(vector_values == cu_stl::vector<int>({2, 3}));
  EXPECT_EQ(cu_stl::erase_if(vector_values,
                            [](int value) { return value % 2 == 0; }),
            1U);
  EXPECT_EQ(vector_values.size(), 1U);
  EXPECT_EQ(vector_values.front(), 3);

  cu_stl::deque<int> deque_values;
  deque_values.push_back(1);
  deque_values.push_back(2);
  deque_values.push_back(1);
  EXPECT_EQ(cu_stl::erase(deque_values, 1), 2U);
  EXPECT_EQ(deque_values.size(), 1U);
  EXPECT_EQ(deque_values.front(), 2);

  cu_stl::list<int> list_values;
  list_values.push_back(1);
  list_values.push_back(2);
  list_values.push_back(1);
  EXPECT_EQ(cu_stl::erase(list_values, 1), 2U);
  EXPECT_EQ(list_values.size(), 1U);
  EXPECT_EQ(list_values.front(), 2);
  EXPECT_EQ(cu_stl::erase_if(list_values,
                            [](int value) { return value == 2; }),
            1U);
  EXPECT_TRUE(list_values.empty());

  cu_stl::forward_list<int> forward_values;
  forward_values.push_front(1);
  forward_values.push_front(2);
  forward_values.push_front(1);
  EXPECT_EQ(cu_stl::erase(forward_values, 1), 2U);
  EXPECT_EQ(forward_values.size(), 1U);
  EXPECT_EQ(forward_values.front(), 2);
  EXPECT_EQ(cu_stl::erase_if(forward_values,
                            [](int value) { return value == 2; }),
            1U);
  EXPECT_TRUE(forward_values.empty());

  cu_stl::string text("abracadabra");
  EXPECT_EQ(cu_stl::erase(text, 'a'), 5U);
  EXPECT_EQ(text, cu_stl::string("brcdbr"));
  EXPECT_EQ(cu_stl::erase_if(text,
                             [](char character) { return character == 'r'; }),
            2U);
  EXPECT_EQ(text, cu_stl::string("bcdb"));

  cu_stl::string repeated("aaaa");
  EXPECT_EQ(cu_stl::erase(repeated, cu_stl::string("aa")), 2U);
  EXPECT_TRUE(repeated.empty());

  cu_stl::vector<bool> bool_values{true, false, true, false};
  EXPECT_EQ(cu_stl::erase(bool_values, false), 2U);
  EXPECT_EQ(bool_values.size(), 2U);
  EXPECT_EQ(cu_stl::erase_if(bool_values,
                             [](bool value) { return value; }),
            2U);
  EXPECT_TRUE(bool_values.empty());
}
