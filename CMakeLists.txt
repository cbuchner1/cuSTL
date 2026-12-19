# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

cmake_minimum_required(VERSION 3.20)

project(cuSTL VERSION 0.2.0 LANGUAGES CXX CUDA)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 70 CACHE STRING "CUDA architectures for cuSTL")
endif()

find_package(CUDAToolkit REQUIRED)

# CUDAManagedHeap installs its package under the name cu_managed. The package
# version is 0.6.3; cuSTL intentionally requires that exact release because the
# managed object and system-atomic behavior is part of its correctness model.
find_package(cu_managed 0.6.3 EXACT CONFIG QUIET)
if(NOT cu_managed_FOUND)
  message(FATAL_ERROR
    "CUDAManagedHeap 0.6.3 (CMake package 'cu_managed') was not found.\n"
    "Build and install CUDAManagedHeap 0.6.3, then configure cuSTL with "
    "CMAKE_PREFIX_PATH pointing at that install prefix, for example:\n"
    "  cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/cu_managed/install\n"
    "If CUDAManagedHeap is a source checkout, its install target places the "
    "package in its CMAKE_INSTALL_PREFIX.")
endif()

add_library(cu_stl INTERFACE)
add_library(cu_stl::cu_stl ALIAS cu_stl)

target_include_directories(cu_stl INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

target_compile_features(cu_stl INTERFACE
  cxx_std_20
  cuda_std_20)

# Public headers include <cu_managed/sync.cuh> (and transitively
# <cu_managed/atomic.cuh>) for the host/device system-scope lock, and
# <cu_managed/...> for allocation and object lifetime.
target_link_libraries(cu_stl INTERFACE
  cu_managed::allocator
  CUDA::cudart)

configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/cu_stlHelpers.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/cu_stlHelpers.cmake
  COPYONLY)
include(${CMAKE_CURRENT_BINARY_DIR}/cu_stlHelpers.cmake)

install(TARGETS cu_stl EXPORT cu_stlTargets)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/cu_stl)
install(FILES cmake/cu_stlHelpers.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cu_stl)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/cu_stlConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion)

configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/cu_stlConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/cu_stlConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cu_stl)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/cu_stlConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/cu_stlConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cu_stl)

install(EXPORT cu_stlTargets
  FILE cu_stlTargets.cmake
  NAMESPACE cu_stl::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cu_stl)

# Make the build tree usable with find_package(cu_stl CONFIG ...).
export(EXPORT cu_stlTargets
  FILE ${CMAKE_CURRENT_BINARY_DIR}/cu_stlTargets.cmake
  NAMESPACE cu_stl::)

include(CTest)
option(CU_STL_BUILD_TESTS "Build cuSTL tests" ${BUILD_TESTING})
option(CU_STL_BUILD_EXAMPLES "Build cuSTL examples" ON)
option(CU_STL_BUILD_BENCHMARKS "Build cuSTL benchmarks" OFF)
option(CU_STL_BUILD_STRESS_TESTS "Build long-running concurrency stress tests" OFF)
set(CU_STL_HEAP_PARAMETERS "" CACHE STRING
  "Optional CMake argument list forwarded to cu_stl_configure() for cuSTL's own test, example, and benchmark targets")

if(CU_STL_BUILD_TESTS AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  add_subdirectory(tests)
endif()

if(CU_STL_BUILD_EXAMPLES AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  add_subdirectory(examples)
endif()

if(CU_STL_BUILD_BENCHMARKS AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  add_subdirectory(benchmarks)
endif()
