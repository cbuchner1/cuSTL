# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

cmake_minimum_required(VERSION 3.20)

option(CU_STL_HOST_ONLY "Build cuSTL for host-only use without CUDA" OFF)
option(CU_STL_DEVICE_SCOPE_LOCKS
  "Use device-scope atomics for per-container locks instead of system-scope atomics"
  OFF)

if(CU_STL_HOST_ONLY)
  project(cuSTL VERSION 0.5.2 LANGUAGES CXX)
else()
  project(cuSTL VERSION 0.5.2 LANGUAGES CXX CUDA)
endif()

option(CU_STL_ENABLE_CPU_SANITIZERS
  "Build host-only C++ targets with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

if(CU_STL_ENABLE_CPU_SANITIZERS)
  if(NOT CU_STL_HOST_ONLY)
    message(FATAL_ERROR
      "CU_STL_ENABLE_CPU_SANITIZERS requires a host-only build; set CU_STL_HOST_ONLY=ON.")
  endif()
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    message(FATAL_ERROR "CU_STL_ENABLE_CPU_SANITIZERS requires GCC or Clang.")
  endif()
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer
                      -fno-sanitize-recover=undefined)
  add_link_options(-fsanitize=address,undefined)
  message(STATUS
    "cuSTL: CPU sanitizers enabled (AddressSanitizer + UndefinedBehaviorSanitizer)")
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(NOT CU_STL_HOST_ONLY)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 70 CACHE STRING "CUDA architectures for cuSTL")
  endif()
  find_package(CUDAToolkit REQUIRED)
endif()

# cuManaged installs its packages under the names cu_managed (CUDA) and
# cu_managed_host (CPU-only). The exact release is part of the correctness/ABI
# contract because the managed object and synchronization behavior is shared.
# Installed packages are always preferred. For source builds, a missing
# dependency can be fetched from its pinned immutable revision.
include(FetchContent)
set(CU_STL_FETCH_DEPS "AUTO" CACHE STRING
  "Fetch pinned cuManaged/cuLaunch when not installed (AUTO/ON/OFF)")
set_property(CACHE CU_STL_FETCH_DEPS PROPERTY STRINGS AUTO ON OFF)

set(_cu_stl_fetch_deps OFF)
if(CU_STL_FETCH_DEPS STREQUAL "AUTO")
  if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(_cu_stl_fetch_deps ON)
  endif()
elseif(CU_STL_FETCH_DEPS STREQUAL "ON")
  set(_cu_stl_fetch_deps ON)
elseif(NOT CU_STL_FETCH_DEPS STREQUAL "OFF")
  message(FATAL_ERROR
    "CU_STL_FETCH_DEPS must be AUTO, ON, or OFF (got '${CU_STL_FETCH_DEPS}').")
endif()

set(CU_STL_CU_MANAGED_REVISION
  "v0.7.6"
  CACHE STRING "Pinned cuManaged release tag used when fetching")
set(CU_STL_CU_LAUNCH_REVISION
  "v0.2.0"
  CACHE STRING "Pinned cuLaunch release tag used when fetching")

find_package(cu_launch 0.2.0 CONFIG QUIET)
if(NOT TARGET cu_launch::cu_launch)
  if(NOT _cu_stl_fetch_deps)
    message(FATAL_ERROR
      "cuLaunch 0.2.0 (CMake package 'cu_launch') was not found.\n"
      "Install cuLaunch or configure with -DCU_STL_FETCH_DEPS=ON to fetch "
      "the pinned revision.")
  endif()
  message(STATUS "cuSTL: fetching pinned cuLaunch revision")
  set(CU_LAUNCH_HOST_ONLY ${CU_STL_HOST_ONLY} CACHE BOOL
      "Build cuLaunch for host-only planning" FORCE)
  FetchContent_Declare(cu_launch_dependency
    GIT_REPOSITORY https://github.com/cbuchner1/cuLaunch.git
    GIT_TAG ${CU_STL_CU_LAUNCH_REVISION}
    GIT_SHALLOW FALSE)
  FetchContent_MakeAvailable(cu_launch_dependency)
endif()

if(CU_STL_HOST_ONLY)
  find_package(cu_managed_host 0.7.6 EXACT CONFIG QUIET)
  if(NOT TARGET cu_managed_host::host_only)
    if(NOT _cu_stl_fetch_deps)
      message(FATAL_ERROR
        "cuManaged host package 0.7.6 (CMake package 'cu_managed_host') was not found.\n"
        "Install cuManaged 0.7.6 or configure with -DCU_STL_FETCH_DEPS=ON.")
    endif()
    message(STATUS "cuSTL: fetching pinned cuManaged host package revision")
    set(CU_MANAGED_HOST_ONLY ON CACHE BOOL
        "Configure only cuManaged's host package" FORCE)
    FetchContent_Declare(cu_managed_host_dependency
      GIT_REPOSITORY https://github.com/cbuchner1/cuManaged.git
      GIT_TAG ${CU_STL_CU_MANAGED_REVISION}
      GIT_SHALLOW FALSE)
    FetchContent_MakeAvailable(cu_managed_host_dependency)
  endif()
else()
  find_package(cu_managed 0.7.6 EXACT CONFIG QUIET)
  if(NOT TARGET cu_managed::library)
    if(NOT _cu_stl_fetch_deps)
      message(FATAL_ERROR
        "cuManaged 0.7.6 (CMake package 'cu_managed') was not found.\n"
        "Install cuManaged 0.7.6 or configure with -DCU_STL_FETCH_DEPS=ON.")
    endif()
    message(STATUS "cuSTL: fetching pinned cuManaged revision")
    set(CU_MANAGED_HOST_ONLY OFF CACHE BOOL
        "Configure only cuManaged's host package" FORCE)
    FetchContent_Declare(cu_managed_dependency
      GIT_REPOSITORY https://github.com/cbuchner1/cuManaged.git
      GIT_TAG ${CU_STL_CU_MANAGED_REVISION}
      GIT_SHALLOW FALSE)
    FetchContent_MakeAvailable(cu_managed_dependency)
  endif()
endif()

add_library(cu_stl INTERFACE)
add_library(cu_stl::cu_stl ALIAS cu_stl)

target_include_directories(cu_stl INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

target_compile_features(cu_stl INTERFACE cxx_std_20)
if(NOT CU_STL_HOST_ONLY)
  target_compile_features(cu_stl INTERFACE cuda_std_20)
endif()

# Public headers include <cu_managed/sync.cuh> (and transitively
# <cu_managed/atomic.cuh>) for the default host/device system-scope lock, and
# <cu_managed/...> for allocation and object lifetime.
if(CU_STL_HOST_ONLY)
  target_link_libraries(cu_stl INTERFACE
    $<BUILD_INTERFACE:cu_managed_host::host_only>
    $<BUILD_INTERFACE:cu_launch::cu_launch>
    $<INSTALL_INTERFACE:cu_managed_host::host_only>
    $<INSTALL_INTERFACE:cu_launch::cu_launch>)
else()
  target_link_libraries(cu_stl INTERFACE
    $<BUILD_INTERFACE:cu_managed::library>
    $<BUILD_INTERFACE:cu_launch::cu_launch>
    $<BUILD_INTERFACE:CUDA::cudart>
    $<INSTALL_INTERFACE:cu_managed::library>
    $<INSTALL_INTERFACE:cu_launch::cu_launch>
    $<INSTALL_INTERFACE:CUDA::cudart>)
endif()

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

if(NOT CU_STL_HOST_ONLY AND CU_STL_BUILD_EXAMPLES
   AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  add_subdirectory(examples)
endif()

if(NOT CU_STL_HOST_ONLY AND CU_STL_BUILD_BENCHMARKS
   AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  add_subdirectory(benchmarks)
endif()
