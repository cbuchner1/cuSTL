# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

cmake_minimum_required(VERSION 3.20)

option(CU_STL_HOST_ONLY "Build cuSTL for host-only use without CUDA" OFF)
option(CU_STL_DEVICE_SCOPE_LOCKS
  "Use device-scope atomics for per-container locks instead of system-scope atomics"
  OFF)

if(NOT CU_STL_HOST_ONLY)
  # CMake initializes CMAKE_CUDA_ARCHITECTURES to the compiler default after
  # project() when the caller did not set it. Record whether it was supplied
  # directly (or through CMake's CUDAARCHS environment variable, which CMake
  # applies after project()) so the cuSTL default can be applied below.
  if(DEFINED CMAKE_CUDA_ARCHITECTURES AND
     NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(_cu_stl_cuda_arch_explicit TRUE)
  elseif(DEFINED ENV{CUDAARCHS} AND NOT "$ENV{CUDAARCHS}" STREQUAL "")
    set(_cu_stl_cuda_arch_explicit TRUE)
  else()
    set(_cu_stl_cuda_arch_explicit FALSE)
  endif()

  # Clang's CMake CUDA integration locates clang-linker-wrapper during
  # compiler identification. Check for it early so a missing tool reports an
  # actionable error rather than an internal CMake failure.
  if(CMAKE_CUDA_COMPILER)
    get_filename_component(_cu_stl_cuda_compiler_name
        "${CMAKE_CUDA_COMPILER}" NAME)
    if(_cu_stl_cuda_compiler_name MATCHES "^clang(\\+\\+)?(-[0-9.]+)?$")
      find_program(_CU_STL_CLANG_LINKER_WRAPPER NAMES clang-linker-wrapper)
      if(NOT _CU_STL_CLANG_LINKER_WRAPPER)
        message(FATAL_ERROR
            "Clang as CMAKE_CUDA_COMPILER requires clang-linker-wrapper on "
            "PATH (part of the LLVM clang-tools package). Add the LLVM bin "
            "directory to PATH, or use nvcc as CMAKE_CUDA_COMPILER.")
      endif()
    endif()
  endif()
endif()

if(CU_STL_HOST_ONLY)
  project(cuSTL VERSION 0.5.4 LANGUAGES CXX)
else()
  project(cuSTL VERSION 0.5.4 LANGUAGES CXX CUDA)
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
  find_package(CUDAToolkit REQUIRED)

  if(CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 20)
      message(FATAL_ERROR
        "Clang 20 or newer is required for CUDA. Found Clang "
        "${CMAKE_CUDA_COMPILER_VERSION} at ${CMAKE_CUDA_COMPILER}.")
    endif()
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.0)
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 22)
        message(FATAL_ERROR
          "Clang 22 or newer is required with CUDA Toolkit "
          "${CUDAToolkit_VERSION}. Found Clang "
          "${CMAKE_CUDA_COMPILER_VERSION} at ${CMAKE_CUDA_COMPILER}. Clang 21 "
          "and older cannot compile the CUDA 13 headers; use nvcc or a newer "
          "Clang.")
      endif()
      if(CMAKE_VERSION VERSION_LESS 4.5)
        message(FATAL_ERROR
          "CMake 4.5 or newer is required when Clang is used with CUDA "
          "Toolkit ${CUDAToolkit_VERSION}. Found CMake ${CMAKE_VERSION}. Older "
          "CMake versions emit a legacy Clang device-link step using "
          "'fatbinary -im', which CUDA 13 no longer supports. Use CMake 4.5.2 "
          "or newer, or use nvcc as CMAKE_CUDA_COMPILER.")
      endif()
    endif()
  endif()

  # When no architecture was requested, try to select every compatible GPU
  # architecture installed on the build host. cuSTL's owning containers and the
  # CUDA device code require compute capability 6.0 or newer (cuManaged 0.7.7
  # supplies system-scope atomics and the Pascal-safe heap); detection also
  # requires CUDA Toolkit support. If detection fails or no installed GPU is
  # compatible, fall back to the portable default: sm_70 for CUDA 12.x, sm_75
  # for CUDA 13.x. An explicit CMAKE_CUDA_ARCHITECTURES or CUDAARCHS value
  # always wins.
  if(NOT _cu_stl_cuda_arch_explicit)
    set(_cu_stl_detected_cuda_arches)

    if(CMAKE_CROSSCOMPILING)
      message(STATUS
          "cuSTL: cross-compiling; using the portable CUDA architecture default")
    elseif(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
      set(_cu_stl_nvcc "${CUDAToolkit_NVCC_EXECUTABLE}")
      if(NOT _cu_stl_nvcc AND CUDAToolkit_BIN_DIR)
        find_program(_CU_STL_NVCC NAMES nvcc
            HINTS "${CUDAToolkit_BIN_DIR}")
        set(_cu_stl_nvcc "${_CU_STL_NVCC}")
      endif()
      if(NOT _cu_stl_nvcc AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        set(_cu_stl_nvcc "${CMAKE_CUDA_COMPILER}")
      endif()

      set(_cu_stl_supported_arches)
      if(_cu_stl_nvcc AND EXISTS "${_cu_stl_nvcc}")
        execute_process(
            COMMAND "${_cu_stl_nvcc}" --list-gpu-arch
            RESULT_VARIABLE _cu_stl_nvcc_result
            OUTPUT_VARIABLE _cu_stl_nvcc_output
            ERROR_QUIET
            OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(_cu_stl_nvcc_result EQUAL 0)
          string(REPLACE "\r" "" _cu_stl_nvcc_output
              "${_cu_stl_nvcc_output}")
          string(REPLACE "\n" ";" _cu_stl_nvcc_lines
              "${_cu_stl_nvcc_output}")
          foreach(_cu_stl_line IN LISTS _cu_stl_nvcc_lines)
            string(STRIP "${_cu_stl_line}" _cu_stl_line)
            if(_cu_stl_line MATCHES "^compute_([0-9]+)$")
              list(APPEND _cu_stl_supported_arches "${CMAKE_MATCH_1}")
            endif()
          endforeach()
        endif()
      endif()

      if(_cu_stl_supported_arches)
        find_program(_CU_STL_NVIDIA_SMI NAMES nvidia-smi)
        if(_CU_STL_NVIDIA_SMI)
          execute_process(
              COMMAND "${_CU_STL_NVIDIA_SMI}"
                  --query-gpu=compute_cap --format=csv,noheader
              RESULT_VARIABLE _cu_stl_smi_result
              OUTPUT_VARIABLE _cu_stl_smi_output
              ERROR_QUIET
              OUTPUT_STRIP_TRAILING_WHITESPACE
              TIMEOUT 5)
          if(_cu_stl_smi_result EQUAL 0)
            string(REPLACE "\r" "" _cu_stl_smi_output
                "${_cu_stl_smi_output}")
            string(REPLACE "\n" ";" _cu_stl_smi_lines
                "${_cu_stl_smi_output}")
            set(_cu_stl_installed_arches)
            foreach(_cu_stl_line IN LISTS _cu_stl_smi_lines)
              string(STRIP "${_cu_stl_line}" _cu_stl_line)
              if(_cu_stl_line MATCHES "^([0-9]+)\\.([0-9]+)$")
                math(EXPR _cu_stl_cc
                    "${CMAKE_MATCH_1} * 10 + ${CMAKE_MATCH_2}")
                list(APPEND _cu_stl_installed_arches "${_cu_stl_cc}")
              endif()
            endforeach()
            list(REMOVE_DUPLICATES _cu_stl_installed_arches)
          endif()
        endif()

        if(_cu_stl_installed_arches)
          set(_cu_stl_excluded_arches)
          foreach(_cu_stl_cc IN LISTS _cu_stl_installed_arches)
            list(FIND _cu_stl_supported_arches
                "${_cu_stl_cc}" _cu_stl_supported_index)
            if(_cu_stl_cc LESS 60 OR
               _cu_stl_supported_index EQUAL -1)
              list(APPEND _cu_stl_excluded_arches "${_cu_stl_cc}")
            else()
              list(APPEND _cu_stl_detected_cuda_arches "${_cu_stl_cc}")
            endif()
          endforeach()
          if(_cu_stl_excluded_arches)
            message(WARNING
                "cuSTL: installed GPU architecture(s) "
                "${_cu_stl_excluded_arches} cannot be targeted by automatic "
                "selection: compute capability 6.0 or newer is required, and "
                "CUDA Toolkit ${CUDAToolkit_VERSION} must support the "
                "architecture. Ignoring them; set CMAKE_CUDA_ARCHITECTURES "
                "explicitly to override.")
          endif()
          if(_cu_stl_detected_cuda_arches)
            list(SORT _cu_stl_detected_cuda_arches COMPARE NATURAL)
            message(STATUS
                "cuSTL: detected compatible installed GPU architecture(s): "
                "${_cu_stl_detected_cuda_arches}")
          else()
            message(STATUS
                "cuSTL: no compatible installed GPU architecture detected; "
                "using the portable CUDA architecture default")
          endif()
        elseif(_CU_STL_NVIDIA_SMI)
          message(STATUS
              "cuSTL: nvidia-smi did not report any installed NVIDIA GPUs; "
              "using the portable CUDA architecture default")
        else()
          message(STATUS
              "cuSTL: nvidia-smi not found; using the portable CUDA "
              "architecture default")
        endif()
      else()
        message(STATUS
            "cuSTL: could not determine the CUDA Toolkit supported "
            "architectures; using the portable CUDA architecture default")
      endif()
    endif()

    if(_cu_stl_detected_cuda_arches)
      set(CMAKE_CUDA_ARCHITECTURES ${_cu_stl_detected_cuda_arches}
          CACHE STRING "CUDA architectures for cuSTL" FORCE)
      message(STATUS
          "cuSTL: selected CMAKE_CUDA_ARCHITECTURES="
          "${CMAKE_CUDA_ARCHITECTURES} from installed GPUs")
    else()
      if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.0)
        set(_cu_stl_default_cuda_arch 75)
      else()
        set(_cu_stl_default_cuda_arch 70)
      endif()
      set(CMAKE_CUDA_ARCHITECTURES ${_cu_stl_default_cuda_arch}
          CACHE STRING "CUDA architectures for cuSTL" FORCE)
      message(STATUS
          "cuSTL: default CMAKE_CUDA_ARCHITECTURES="
          "${CMAKE_CUDA_ARCHITECTURES} (CUDA Toolkit ${CUDAToolkit_VERSION})")
    endif()
  endif()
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
  "v0.7.7"
  CACHE STRING "Pinned cuManaged release tag used when fetching")
set(CU_STL_CU_LAUNCH_REVISION
  "v0.2.1"
  CACHE STRING "Pinned cuLaunch release tag used when fetching")

find_package(cu_launch 0.2.1 CONFIG QUIET)
if(NOT TARGET cu_launch::cu_launch)
  if(NOT _cu_stl_fetch_deps)
    message(FATAL_ERROR
      "cuLaunch 0.2.1 (CMake package 'cu_launch') was not found.\n"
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
  find_package(cu_managed_host 0.7.7 EXACT CONFIG QUIET)
  if(NOT TARGET cu_managed_host::host_only)
    if(NOT _cu_stl_fetch_deps)
      message(FATAL_ERROR
        "cuManaged host package 0.7.7 (CMake package 'cu_managed_host') was not found.\n"
        "Install cuManaged 0.7.7 or configure with -DCU_STL_FETCH_DEPS=ON.")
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
  find_package(cu_managed 0.7.7 EXACT CONFIG QUIET)
  if(NOT TARGET cu_managed::library)
    if(NOT _cu_stl_fetch_deps)
      message(FATAL_ERROR
        "cuManaged 0.7.7 (CMake package 'cu_managed') was not found.\n"
        "Install cuManaged 0.7.7 or configure with -DCU_STL_FETCH_DEPS=ON.")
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
