# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

# Helpers for consumers of cuSTL.
#
# cu_stl_configure(target ...) sets up the part of cuManaged that cuSTL
# depends on:
#   - cu_managed_configure()       generates this target's heap configuration
#   - cu_managed_enable_managed_objects()  enables RDC for Object new/delete
#   - cu_managed_enable_host_api()  compiles the host heap API for this target
#
# The function also selects the target's container-lock atomic scope:
#   - The target property CU_STL_DEVICE_SCOPE_LOCKS, if set, overrides the
#     cache option of the same name and defines CU_STL_DEVICE_SCOPE_LOCKS=1/0.
#   - cu_stl_set_device_scope_locks(target ON) must be called before
#     cu_stl_configure() to opt out of system-scope locking for that target.
#
# Link the target to cu_stl::cu_stl first, then call this function. Extra
# arguments are forwarded to cu_managed_configure(), so heap parameters can be
# selected here.

include_guard(GLOBAL)

if(NOT DEFINED CU_STL_DEVICE_SCOPE_LOCKS)
    set(CU_STL_DEVICE_SCOPE_LOCKS OFF)
endif()

function(cu_stl_set_device_scope_locks target enabled)
    if(NOT TARGET ${target})
        message(FATAL_ERROR
            "cu_stl_set_device_scope_locks: target '${target}' does not exist")
    endif()
    set_property(TARGET ${target} PROPERTY CU_STL_DEVICE_SCOPE_LOCKS ${enabled})
endfunction()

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

    get_target_property(_custl_device_scope_locks ${target}
                        CU_STL_DEVICE_SCOPE_LOCKS)
    if(_custl_device_scope_locks STREQUAL
       "_custl_device_scope_locks-NOTFOUND")
        set(_custl_device_scope_locks ${CU_STL_DEVICE_SCOPE_LOCKS})
    endif()
    if(_custl_device_scope_locks)
        set(_custl_device_scope_value 1)
    else()
        set(_custl_device_scope_value 0)
    endif()
    target_compile_definitions(${target} PRIVATE
        CU_STL_DEVICE_SCOPE_LOCKS=${_custl_device_scope_value})

    # Select by the mode cuSTL was built in, not by target existence:
    # a source build of cuManaged exposes cu_managed_host::host_only and
    # cu_managed::library together.
    if(CU_STL_HOST_ONLY)
        target_link_libraries(${target} PRIVATE cu_managed_host::host_only)
        return()
    endif()
    cu_managed_configure(${target} ${ARGN})
    cu_managed_enable_managed_objects(${target})
    cu_managed_enable_host_api(${target})
endfunction()
