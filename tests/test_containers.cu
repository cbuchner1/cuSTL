// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Host-side correctness tests for cuSTL. These tests run against the managed
// heap when a CUDA device with managed memory is available, and against the
// malloc fallback otherwise. The latter lets the sequential container logic be
// exercised on machines without a GPU.

#include <cu_stl/list>
#include <cu_stl/map>
#include <cu_stl/set>
#include <cu_stl/type_traits>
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
