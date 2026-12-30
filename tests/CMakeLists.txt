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
  # The suite validates the default host/device concurrency contract, so its
  # targets stay on system-scope locks independently of the project-wide option.
  cu_stl_set_device_scope_locks(${target} OFF)
  cu_stl_configure(${target} ${CU_STL_HEAP_PARAMETERS})
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES
    RUN_SERIAL TRUE
    LABELS "unit")
endfunction()

if(CU_STL_HOST_ONLY)
  cu_stl_add_test(test_algorithm test_algorithm.cpp)
  cu_stl_add_test(test_headers test_headers.cpp)
  cu_stl_add_test(test_host_types test_host_types.cpp)
else()
  cu_stl_add_test(test_containers test_containers.cu)
  cu_stl_add_test(test_support test_support.cu)
  cu_stl_add_test(test_ordered_multi test_ordered_multi.cu)
  cu_stl_add_test(test_forward_list test_forward_list.cu)
  cu_stl_add_test(test_unordered test_unordered.cu)
  cu_stl_add_test(test_bitset test_bitset.cu)
  cu_stl_add_test(test_string_view test_string_view.cu)
  cu_stl_add_test(test_vector_bool test_vector_bool.cu)
  cu_stl_add_test(test_algorithm test_algorithm.cpp)
  cu_stl_add_test(test_headers test_headers.cpp)
  cu_stl_add_test(test_concurrency test_concurrency.cu)
  cu_stl_add_test(test_host_types test_host_types.cpp)
  cu_stl_add_test(test_new_containers test_new_containers.cu)
  cu_stl_add_test(test_device test_device.cu)
  cu_stl_add_test(test_device_algorithms test_device_algorithms.cu)
  cu_stl_add_test(test_device_link device_link_a.cu device_link_b.cu)
  cu_stl_add_test(test_launch_plan test_launch_plan.cu)
endif()

if(CU_STL_BUILD_STRESS_TESTS AND NOT CU_STL_HOST_ONLY)
  cu_stl_add_test(test_concurrency_stress test_concurrency_stress.cu)
  set_tests_properties(test_concurrency_stress PROPERTIES LABELS "stress")
endif()

if(CU_STL_HOST_ONLY)
  set(CU_STL_TEST_TARGETS
    test_algorithm
    test_headers
    test_host_types)
else()
  set(CU_STL_TEST_TARGETS
    test_containers
    test_support
    test_ordered_multi
    test_forward_list
    test_unordered
    test_bitset
    test_string_view
    test_vector_bool
    test_algorithm
    test_headers
    test_concurrency
    test_host_types
    test_new_containers
    test_device
    test_device_algorithms
    test_device_link
    test_launch_plan)
  if(CU_STL_BUILD_STRESS_TESTS)
    list(APPEND CU_STL_TEST_TARGETS test_concurrency_stress)
  endif()
endif()

if(NOT CU_STL_HOST_ONLY)
get_filename_component(_custl_cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
find_program(CU_STL_COMPUTE_SANITIZER
  NAMES compute-sanitizer
  HINTS "${_custl_cuda_bin}")
if(CU_STL_COMPUTE_SANITIZER)
  set(_custl_sanitizer_commands)
  foreach(_custl_test IN LISTS CU_STL_TEST_TARGETS)
    list(APPEND _custl_sanitizer_commands
      COMMAND "${CU_STL_COMPUTE_SANITIZER}" --tool memcheck
              --error-exitcode=99 "$<TARGET_FILE:${_custl_test}>"
              --gtest_color=no)
  endforeach()
  add_custom_target(cu_stl_check_sanitizers
    ${_custl_sanitizer_commands}
    DEPENDS ${CU_STL_TEST_TARGETS}
    USES_TERMINAL
    VERBATIM)
  set(_custl_racecheck_commands)
  foreach(_custl_test IN LISTS CU_STL_TEST_TARGETS)
    list(APPEND _custl_racecheck_commands
      COMMAND "${CU_STL_COMPUTE_SANITIZER}" --tool racecheck
              --racecheck-report hazard --error-exitcode=99
              "$<TARGET_FILE:${_custl_test}>" --gtest_color=no)
  endforeach()
  add_custom_target(cu_stl_check_racecheck
    ${_custl_racecheck_commands}
    DEPENDS ${CU_STL_TEST_TARGETS}
    USES_TERMINAL
    VERBATIM)
else()
  message(STATUS "compute-sanitizer not found; cu_stl sanitizer targets are unavailable")
endif()
endif()

# Opt-in Valgrind memcheck targets for the CPU-only test executables.
find_program(CU_STL_VALGRIND_EXECUTABLE NAMES valgrind)
set(_custl_cpu_test_targets test_algorithm test_headers test_host_types)
set(_custl_cpu_memcheck_commands)
foreach(_custl_test IN LISTS _custl_cpu_test_targets)
  if(TARGET ${_custl_test})
    list(APPEND _custl_cpu_memcheck_commands
      COMMAND "${CU_STL_VALGRIND_EXECUTABLE}" --tool=memcheck
              --leak-check=full --errors-for-leak-kinds=definite
              --error-exitcode=99 "$<TARGET_FILE:${_custl_test}>"
              --gtest_color=no)
  endif()
endforeach()
if(CU_STL_VALGRIND_EXECUTABLE AND _custl_cpu_memcheck_commands)
  add_custom_target(cu_stl_check_cpu_memcheck
    ${_custl_cpu_memcheck_commands}
    DEPENDS test_algorithm test_headers test_host_types
    USES_TERMINAL
    VERBATIM)
else()
  message(STATUS "Valgrind not found; cu_stl_check_cpu_memcheck target is unavailable")
endif()
