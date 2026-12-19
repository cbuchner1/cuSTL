# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

find_package(Threads REQUIRED)

include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.zip
  URL_HASH SHA256=63b9c77751a5b8f492486005f67533fdc58682b67476fcb91650be5958d5195a
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

function(cu_stl_add_test target)
  add_executable(${target} ${ARGN} test_main.cpp)
  target_link_libraries(${target} PRIVATE
    cu_stl::cu_stl
    GTest::gtest
    Threads::Threads)
  cu_stl_configure(${target} ${CU_STL_HEAP_PARAMETERS})
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES RUN_SERIAL TRUE)
endfunction()

cu_stl_add_test(test_containers test_containers.cu)
cu_stl_add_test(test_support test_support.cu)
cu_stl_add_test(test_ordered_multi test_ordered_multi.cu)
cu_stl_add_test(test_forward_list test_forward_list.cu)
cu_stl_add_test(test_unordered test_unordered.cu)
cu_stl_add_test(test_bitset test_bitset.cu)
cu_stl_add_test(test_string_view test_string_view.cu)
cu_stl_add_test(test_vector_bool test_vector_bool.cu)
cu_stl_add_test(test_algorithm test_algorithm.cpp)
cu_stl_add_test(test_concurrency test_concurrency.cu)
cu_stl_add_test(test_host_types test_host_types.cpp)
cu_stl_add_test(test_new_containers test_new_containers.cu)
cu_stl_add_test(test_device test_device.cu)
cu_stl_add_test(test_device_link device_link_a.cu device_link_b.cu)
