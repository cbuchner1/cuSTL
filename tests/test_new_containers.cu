// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Host-side tests for array, deque, basic_string, stack, queue, and
// priority_queue. The same headers are compiled for device code by the test
// build; GPU execution is covered by tests/test_device.cu.

#include <cu_stl/array>
#include <cu_stl/deque>
#include <cu_stl/list>
#include <cu_stl/priority_queue>
#include <cu_stl/queue>
#include <cu_stl/stack>
#include <cu_stl/string>

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace
{
#define CHECK(expression) EXPECT_TRUE(expression)

  struct greater_int
  {
    __host__ __device__ bool operator()(int lhs, int rhs) const
    {
      return lhs > rhs;
    }
  };

  struct stateful_compare
  {
    __host__ __device__ explicit stateful_compare(int input) : bias(input) {}
    __host__ __device__ bool operator()(int lhs, int rhs) const
    {
      return lhs + bias < rhs + bias;
    }

    int bias;
  };

  void test_array_host()
  {
    cu_stl::array<int, 3> values{1, 2, 3};
    CHECK(values.size() == 3);
    CHECK(values.max_size() == 3);
    CHECK(!values.empty());
    CHECK(values[0] == 1);
    CHECK(values.at(1) == 2);
    CHECK(values.front() == 1);
    CHECK(values.back() == 3);
    CHECK(values.data()[2] == 3);
    CHECK(values.begin() + 3 == values.end());

    const cu_stl::array<int, 3>& const_values = values;
    CHECK(const_values[1] == 2);
    CHECK(const_values.at(2) == 3);
    CHECK(const_values.data()[0] == 1);
    CHECK(*const_values.begin() == 1);
    CHECK(*(const_values.end() - 1) == 3);
    CHECK(*const_values.rbegin() == 3);
    CHECK(*(const_values.rbegin() + 1) == 2);
    CHECK(const_values.rend() == const_values.rbegin() + 3);

    cu_stl::array<int, 3> copy(values);
    CHECK(copy[0] == 1);
    copy.fill(7);
    CHECK(copy[0] == 7);
    CHECK(copy[2] == 7);
    CHECK(values[0] == 1);
    copy.swap(values);
    CHECK(values[0] == 7);
    CHECK(copy[0] == 1);

    cu_stl::array<int, 3> assigned;
    assigned = copy;
    CHECK(assigned[1] == 2);
    cu_stl::array<int, 3> moved(std::move(assigned));
    CHECK(moved[2] == 3);
    cu_stl::array<int, 3> move_assigned;
    move_assigned = std::move(moved);
    CHECK(move_assigned[1] == 2);

    bool threw = false;
    try
    {
      (void)values.at(3);
    }
    catch(const std::out_of_range&)
    {
      threw = true;
    }
    CHECK(threw);

    cu_stl::array<int, 0> empty;
    CHECK(empty.size() == 0);
    CHECK(empty.max_size() == 0);
    CHECK(empty.empty());
    CHECK(empty.data() == nullptr);
    CHECK(empty.begin() == empty.end());
    CHECK(empty.rbegin() == empty.rend());

    cu_stl::array<int, 3> tuple_values{1, 2, 3};
    CHECK(cu_stl::get<0>(tuple_values) == 1);
    const cu_stl::array<int, 3>& const_tuple_values = tuple_values;
    CHECK(cu_stl::get<1>(const_tuple_values) == 2);
    CHECK(cu_stl::get<2>(cu_stl::array<int, 3>{4, 5, 6}) == 6);

    auto& [first, second, third] = tuple_values;
    CHECK(first == 1);
    CHECK(second == 2);
    CHECK(third == 3);

    static_assert(cu_stl::tuple_size<cu_stl::array<int, 3>>::value == 3, "");
    static_assert(
        cu_stl::is_same<
            cu_stl::tuple_element<1, cu_stl::array<int, 3>>::type,
            int>::value,
        "");

    int source[] = {8, 9, 10};
    auto copied_array = cu_stl::to_array(source);
    CHECK(copied_array[0] == 8);
    CHECK(copied_array[2] == 10);
    int moved_source[] = {11, 12, 13};
    auto moved_array = cu_stl::to_array(std::move(moved_source));
    CHECK(moved_array[1] == 12);
  }

  void test_deque_host()
  {
    cu_stl::deque<int> values;
    CHECK(values.empty());

    values.push_back(1);
    values.push_back(2);
    values.push_front(0);
    values.emplace_back(3);
    values.emplace_front(-1);
    CHECK(values.size() == 5);
    CHECK(values.front() == -1);
    CHECK(values.back() == 3);
    CHECK(values[0] == -1);
    CHECK(values.at(2) == 1);

    values.insert(values.begin() + 2, 42);
    CHECK(values.size() == 6);
    CHECK(values[2] == 42);
    auto erased = values.erase(values.begin() + 2);
    CHECK(values.size() == 5);
    CHECK(*erased == 1);

    values.insert(values.end(), 10);
    CHECK(values.back() == 10);
    auto after_range = values.erase(values.begin() + 1, values.begin() + 3);
    CHECK(values.size() == 4);
    CHECK(*after_range == 2);

    values.pop_front();
    CHECK(values.front() == 2);
    values.pop_back();
    CHECK(values.back() == 3);

    values.resize(4, 9);
    CHECK(values.size() == 4);
    CHECK(values[2] == 9);
    values.resize(2);
    CHECK(values.size() == 2);

    cu_stl::deque<int> emplace_values{1, 3};
    emplace_values.emplace(emplace_values.begin() + 1, 2);
    CHECK(emplace_values.size() == 3);
    CHECK(emplace_values[1] == 2);

    cu_stl::deque<int> copy(values);
    CHECK(copy.size() == values.size());
    cu_stl::deque<int> assigned;
    assigned = copy;
    CHECK(assigned[0] == values[0]);
    cu_stl::deque<int> moved(std::move(assigned));
    CHECK(moved.size() == copy.size());
    cu_stl::deque<int> move_assigned;
    move_assigned = std::move(moved);
    CHECK(move_assigned[1] == copy[1]);

    cu_stl::deque<int> swapped{7, 8};
    move_assigned.swap(swapped);
    CHECK(move_assigned.front() == 7);
    CHECK(swapped.size() == copy.size());
    move_assigned = {4, 5, 6};
    CHECK(move_assigned.size() == 3);

    const cu_stl::deque<int>& const_values = values;
    CHECK(const_values.front() == 2);
    CHECK(const_values.back() == 3);
    CHECK(*const_values.cbegin() == 2);
    CHECK(*const_values.crbegin() == 3);
    CHECK(const_values.rbegin() + 2 == const_values.rend());

    bool threw = false;
    try
    {
      (void)values.at(10);
    }
    catch(const std::out_of_range&)
    {
      threw = true;
    }
    CHECK(threw);

    cu_stl::deque<int> wrap;
    for(int i = 0; i < 1000; ++i)
      wrap.push_back(i);
    for(int i = 0; i < 1000; ++i)
      wrap.push_front(-1 - i);
    CHECK(wrap.size() == 2000);
    CHECK(wrap.front() == -1000);
    CHECK(wrap[0] == -1000);
    CHECK(wrap[999] == -1);
    CHECK(wrap[1000] == 0);
    CHECK(wrap[1999] == 999);

    wrap.clear();
    CHECK(wrap.empty());
    CHECK(wrap.max_size() > 10);
  }

  void test_stack_host()
  {
    cu_stl::stack<int> values;
    CHECK(values.empty());
    values.push(1);
    values.push(2);
    CHECK(&values.emplace(3) == &values.top());
    CHECK(values.size() == 3);
    CHECK(values.top() == 3);
    values.pop();
    CHECK(values.top() == 2);

    cu_stl::stack<int> copy(values);
    cu_stl::stack<int> assigned;
    assigned = copy;
    cu_stl::stack<int> moved(std::move(assigned));
    CHECK(moved.top() == 2);

    cu_stl::stack<int> other;
    other.push(7);
    values.swap(other);
    CHECK(values.top() == 7);
    CHECK(other.top() == 2);

    cu_stl::deque<int> input{4, 5, 6};
    cu_stl::stack<int> from_container(input);
    CHECK(from_container.size() == 3);
    CHECK(from_container.top() == 6);

    cu_stl::stack<int, cu_stl::vector<int>> vector_stack;
    vector_stack.push(10);
    vector_stack.emplace(11);
    CHECK(vector_stack.top() == 11);

    const cu_stl::stack<int>& const_values = values;
    CHECK(const_values.top() == 7);
  }

  void test_queue_host()
  {
    cu_stl::queue<int> values;
    CHECK(values.empty());
    values.push(1);
    values.push(2);
    CHECK(&values.emplace(3) == &values.back());
    CHECK(values.size() == 3);
    CHECK(values.front() == 1);
    CHECK(values.back() == 3);
    values.pop();
    CHECK(values.front() == 2);

    cu_stl::queue<int> copy(values);
    cu_stl::queue<int> assigned;
    assigned = copy;
    cu_stl::queue<int> moved(std::move(assigned));
    CHECK(moved.front() == 2);

    cu_stl::queue<int> other;
    other.push(7);
    values.swap(other);
    CHECK(values.front() == 7);
    CHECK(other.front() == 2);

    cu_stl::list<int> input{4, 5, 6};
    cu_stl::queue<int, cu_stl::list<int>> from_container(input);
    CHECK(from_container.size() == 3);
    CHECK(from_container.front() == 4);

    cu_stl::queue<int, cu_stl::list<int>> list_queue;
    list_queue.push(10);
    list_queue.emplace(11);
    CHECK(list_queue.front() == 10);
    CHECK(list_queue.back() == 11);

    const cu_stl::queue<int>& const_values = values;
    CHECK(const_values.front() == 7);
    CHECK(const_values.back() == 7);
  }

  void test_priority_queue_host()
  {
    cu_stl::priority_queue<int> values;
    CHECK(values.empty());
    values.push(3);
    values.push(1);
    values.push(4);
    values.emplace(2);
    CHECK(values.size() == 4);
    CHECK(values.top() == 4);
    values.pop();
    CHECK(values.top() == 3);
    values.pop();
    CHECK(values.top() == 2);

    cu_stl::priority_queue<int> copy(values);
    cu_stl::priority_queue<int> assigned;
    assigned = copy;
    cu_stl::priority_queue<int> moved(std::move(assigned));
    CHECK(moved.top() == 2);
    cu_stl::priority_queue<int> other;
    other.push(9);
    values.swap(other);
    CHECK(values.top() == 9);
    CHECK(other.top() == 2);

    cu_stl::priority_queue<int, cu_stl::vector<int>, greater_int> minimum;
    minimum.push(3);
    minimum.push(1);
    minimum.push(2);
    CHECK(minimum.top() == 1);
    minimum.pop();
    CHECK(minimum.top() == 2);
    minimum.pop();
    CHECK(minimum.top() == 3);
    minimum.pop();
    CHECK(minimum.empty());

    cu_stl::vector<int> input{1, 3, 2};
    cu_stl::priority_queue<int> heap(cu_stl::less<int>(), input);
    CHECK(heap.top() == 3);
    heap.pop();
    CHECK(heap.top() == 2);
    heap.pop();
    CHECK(heap.top() == 1);

    cu_stl::priority_queue<int, cu_stl::vector<int>, stateful_compare> stateful(
        stateful_compare(5));
    stateful.push(3);
    stateful.push(1);
    stateful.push(2);
    cu_stl::priority_queue<int, cu_stl::vector<int>, stateful_compare>
        stateful_copy(stateful);
    CHECK(stateful_copy.top() == 3);
    cu_stl::priority_queue<int, cu_stl::vector<int>, stateful_compare>
        stateful_move(std::move(stateful_copy));
    CHECK(stateful_move.top() == 3);

    cu_stl::priority_queue<int, cu_stl::deque<int>> deque_heap;
    deque_heap.push(4);
    deque_heap.push(1);
    deque_heap.push(5);
    CHECK(deque_heap.top() == 5);
  }

  void test_string_host()
  {
    cu_stl::string empty;
    CHECK(empty.empty());
    CHECK(empty.size() == 0);
    CHECK(empty.length() == 0);
    CHECK(empty.c_str()[0] == '\0');
    CHECK(empty.data()[0] == '\0');
    CHECK(empty == "");
    CHECK(empty == cu_stl::string());

    cu_stl::string hello("hello");
    CHECK(hello.size() == 5);
    CHECK(hello == "hello");
    CHECK(hello.compare("hello") == 0);
    CHECK(hello[1] == 'e');
    CHECK(hello.at(4) == 'o');
    CHECK(hello.front() == 'h');
    CHECK(hello.back() == 'o');
    CHECK(hello.c_str()[5] == '\0');

    cu_stl::string repeated(3, 'x');
    CHECK(repeated == "xxx");
    cu_stl::string from_count("abcdef", 3);
    CHECK(from_count == "abc");
    cu_stl::string initializer{'a', 'b', 'c'};
    CHECK(initializer == "abc");

    cu_stl::string copy(hello);
    cu_stl::string assigned;
    assigned = copy;
    cu_stl::string moved(std::move(assigned));
    CHECK(moved == "hello");
    assigned = moved;
    CHECK(assigned == "hello");
    assigned = "world";
    CHECK(assigned == "world");
    assigned = 'x';
    CHECK(assigned == "x");
    assigned = {'q', 'r'};
    CHECK(assigned == "qr");
    assigned.assign(3, 'z');
    CHECK(assigned == "zzz");
    assigned.assign("abcdef", 2);
    CHECK(assigned == "ab");

    cu_stl::string text("foo");
    text.push_back('!');
    text.append("bar");
    text.append("12", 1);
    text += "3";
    text += '4';
    text += cu_stl::string("5");
    CHECK(text == "foo!bar1345");
    text.insert(0, ">");
    text.insert(3, cu_stl::string("ZZ"));
    text.insert(text.size(), 2, '?');
    CHECK(text == ">foZZo!bar1345??");
    text.erase(1, 2);
    CHECK(text == ">ZZo!bar1345??");
    auto erased_begin = text.erase(text.begin());
    CHECK(*erased_begin == 'Z');
    CHECK(text == "ZZo!bar1345??");
    text.append(2, '!');
    CHECK(text == "ZZo!bar1345??" "!!");

    cu_stl::string self("ab");
    self += self;
    CHECK(self == "abab");
    self.insert(1, self);
    CHECK(self == "aababbab");
    self.append(self);
    CHECK(self == "aababbabaababbab");
    self = self.c_str();
    CHECK(self == "aababbabaababbab");

    cu_stl::string haystack("the quick brown fox");
    CHECK(haystack.find("quick") == 4);
    CHECK(haystack.find("quick", 5) == cu_stl::string::npos);
    CHECK(haystack.find("the", 1) == cu_stl::string::npos);
    CHECK(haystack.find('b') == 10);
    CHECK(haystack.find("brown", 10) == 10);
    CHECK(haystack.find("missing") == cu_stl::string::npos);
    CHECK(haystack.find(cu_stl::string("quick")) == 4);
    CHECK(haystack.find(cu_stl::string(""), 3) == 3);
    CHECK(haystack.substr(4, 5) == "quick");
    CHECK(haystack.substr(4) == "quick brown fox");

    CHECK(cu_stl::string("abc").compare("abc") == 0);
    CHECK(cu_stl::string("abc").compare("abd") < 0);
    CHECK(cu_stl::string("abc").compare(cu_stl::string("ab")) > 0);
    CHECK(cu_stl::string("abcdef").compare(2, 3, cu_stl::string("cde")) == 0);
    CHECK("abc" < cu_stl::string("abd"));
    CHECK(cu_stl::string("abc") <= "abc");
    CHECK("abd" != cu_stl::string("abc"));

    CHECK(cu_stl::string("a") + "bc" == "abc");
    CHECK("ab" + cu_stl::string("c") == "abc");
    CHECK(cu_stl::string("x") + 'y' == "xy");
    CHECK('x' + cu_stl::string("y") == "xy");
    CHECK(cu_stl::string("a") + cu_stl::string("b") == "ab");

    cu_stl::string grow;
    grow.reserve(100);
    CHECK(grow.capacity() >= 100);
    grow.append("abc");
    grow.shrink_to_fit();
    CHECK(grow.capacity() == grow.size());
    grow.resize(5, 'z');
    CHECK(grow == "abczz");
    grow.resize(2);
    CHECK(grow == "ab");
    grow.push_back('c');
    CHECK(grow == "abc");
    grow.pop_back();
    CHECK(grow == "ab");
    grow.clear();
    CHECK(grow.empty());

    cu_stl::string reverse_text("abc");
    CHECK(*reverse_text.rbegin() == 'c');
    CHECK(*(reverse_text.rbegin() + 1) == 'b');
    CHECK(reverse_text.rbegin() + 3 == reverse_text.rend());

    cu_stl::string left("left");
    cu_stl::string right("right");
    left.swap(right);
    CHECK(left == "right");
    CHECK(right == "left");

    bool threw = false;
    try
    {
      (void)hello.at(5);
    }
    catch(const std::out_of_range&)
    {
      threw = true;
    }
    CHECK(threw);

    cu_stl::wstring wide(L"wide");
    CHECK(wide.size() == 4);
    CHECK(wide == L"wide");
  }
} // namespace

TEST(NewContainers, Array)
{
  test_array_host();
}

TEST(NewContainers, Deque)
{
  test_deque_host();
}

TEST(NewContainers, Stack)
{
  test_stack_host();
}

TEST(NewContainers, Queue)
{
  test_queue_host();
}

TEST(NewContainers, PriorityQueue)
{
  test_priority_queue_host();
}

TEST(NewContainers, String)
{
  test_string_host();
}
