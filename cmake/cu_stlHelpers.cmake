# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

# Helpers for consumers of cuSTL.
#
# cu_stl_configure(target ...) sets up the part of CUDAManagedHeap that cuSTL
# depends on:
#   - cu_managed_configure()       generates this target's heap configuration
#   - cu_managed_enable_managed_objects()  enables RDC for Object new/delete
#   - cu_managed_enable_host_api()  compiles the host heap API for this target
#
# Link the target to cu_stl::cu_stl first, then call this function. Extra
# arguments are forwarded to cu_managed_configure(), so heap parameters can be
# selected here.

include_guard(GLOBAL)

function(cu_stl_configure target)
    if(NOT TARGET cu_stl::cu_stl)
        message(FATAL_ERROR
            "cu_stl_configure: target cu_stl::cu_stl does not exist; find_package(cu_stl) "
            "or add_subdirectory(cuSTL) first")
    endif()
    if(NOT TARGET ${target})
        message(FATAL_ERROR
            "cu_stl_configure: target '${target}' does not exist")
    endif()

    if(TARGET cu_managed_host::host_only)
        target_link_libraries(${target} PRIVATE cu_managed_host::host_only)
        return()
    endif()
    cu_managed_configure(${target} ${ARGN})
    cu_managed_enable_managed_objects(${target})
    cu_managed_enable_host_api(${target})
endfunction()
