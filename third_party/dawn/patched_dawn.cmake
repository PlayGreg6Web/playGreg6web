# Builds Dawn (BSD-3-Clause) from its source at the pinned commit with the local patches in this
# directory applied, once per (commit, patch set), into a cache shared by all build dirs, and sets
# PG6_PATCHED_DAWN_DIR to the install prefix for find_package(Dawn CONFIG). Included from
# runtime/CMakeLists.txt with _pg6_dawn_commit set, only when -DPLAYGTA6_DAWN_PATCHED=ON.
#
# The cache is PLAYGTA6_DAWN_CACHE_DIR, else %LOCALAPPDATA%/playgta6/cache/dawn (Windows) or
# ~/.cache/playgta6/dawn. A patch edit changes the key, so the next configure rebuilds Dawn.
#
# Windows SDK 10.0.26100 without a system-wide install: PLAYGTA6_WINSDK_DIR (cmake variable or
# environment variable) names a folder holding the Microsoft.Windows.SDK.CPP and
# Microsoft.Windows.SDK.CPP.x64 NuGet packages extracted into one tree (it contains
# c/Include/10.0.26100.*, c/um/x64 and c/ucrt/x64; that folder or its c/ subfolder is accepted, and
# tools/fetch_winsdk_nuget.py makes it). Its headers and libraries go first on the include and library
# paths of the Dawn sub-build only; the harness build is unaffected. Unset (the default), the Visual
# Studio SDK selection decides, as before.

file(GLOB _pg6_dawn_patches "${CMAKE_CURRENT_LIST_DIR}/*.patch")
list(SORT _pg6_dawn_patches)
set(_pg6_dawn_key "${_pg6_dawn_commit}")
foreach(_p ${_pg6_dawn_patches})
    file(SHA256 "${_p}" _h)
    string(APPEND _pg6_dawn_key "-${_h}")
endforeach()
string(SHA256 _pg6_dawn_key "${_pg6_dawn_key}")
string(SUBSTRING "${_pg6_dawn_key}" 0 12 _pg6_dawn_key)

if(NOT PLAYGTA6_DAWN_CACHE_DIR AND DEFINED ENV{PLAYGTA6_DAWN_CACHE_DIR})
    set(PLAYGTA6_DAWN_CACHE_DIR "$ENV{PLAYGTA6_DAWN_CACHE_DIR}")
endif()
if(NOT PLAYGTA6_DAWN_CACHE_DIR)
    if(DEFINED ENV{LOCALAPPDATA})
        set(PLAYGTA6_DAWN_CACHE_DIR "$ENV{LOCALAPPDATA}/playgta6/cache/dawn")
    else()
        set(PLAYGTA6_DAWN_CACHE_DIR "$ENV{HOME}/.cache/playgta6/dawn")
    endif()
endif()
file(TO_CMAKE_PATH "${PLAYGTA6_DAWN_CACHE_DIR}" _pg6_dawn_cache)
string(SUBSTRING "${_pg6_dawn_commit}" 0 12 _pg6_dawn_short)
set(_pg6_dawn_root "${_pg6_dawn_cache}/${_pg6_dawn_key}")  # short: Dawn's deepest paths are ~180 chars
set(PG6_PATCHED_DAWN_DIR "${_pg6_dawn_root}/install")

file(MAKE_DIRECTORY "${_pg6_dawn_cache}")
file(LOCK "${_pg6_dawn_root}.lock" TIMEOUT 7200)  # concurrent configures wait for one build
if(NOT EXISTS "${PG6_PATCHED_DAWN_DIR}/pg6-dawn.stamp")
    message(STATUS "Building patched Dawn ${_pg6_dawn_short} into ${_pg6_dawn_root} (once per patch set, takes a while)")
    find_package(Git REQUIRED)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)  # Dawn's code generators and dependency fetch
    set(_s "${_pg6_dawn_root}/s")
    set(_b "${_pg6_dawn_root}/b")
    file(REMOVE_RECURSE "${_s}" "${_b}" "${PG6_PATCHED_DAWN_DIR}")
    file(MAKE_DIRECTORY "${_s}")
    # A shallow fetch of exactly the pinned commit (the commit hash pins the content).
    foreach(_args "init;-q" "fetch;-q;--depth;1;https://github.com/google/dawn.git;${_pg6_dawn_commit}"
                  "-c;advice.detachedHead=false;checkout;-q;FETCH_HEAD")
        execute_process(COMMAND "${GIT_EXECUTABLE}" ${_args} WORKING_DIRECTORY "${_s}" COMMAND_ERROR_IS_FATAL ANY)
    endforeach()
    foreach(_p ${_pg6_dawn_patches})
        execute_process(COMMAND "${GIT_EXECUTABLE}" apply "${_p}" WORKING_DIRECTORY "${_s}" COMMAND_ERROR_IS_FATAL ANY)
    endforeach()
    set(_gen -G "${CMAKE_GENERATOR}")
    if(CMAKE_GENERATOR_PLATFORM)
        list(APPEND _gen -A "${CMAKE_GENERATOR_PLATFORM}")
    endif()
    if(CMAKE_GENERATOR_TOOLSET)
        list(APPEND _gen -T "${CMAKE_GENERATOR_TOOLSET}")
    endif()
    # Dawn's D3D12 backend needs the Windows SDK 10.0.26100 headers (as its own release CI pins).
    if(NOT PLAYGTA6_WINSDK_DIR AND DEFINED ENV{PLAYGTA6_WINSDK_DIR})
        set(PLAYGTA6_WINSDK_DIR "$ENV{PLAYGTA6_WINSDK_DIR}")
    endif()
    set(_pg6_sdk_c_flags "")
    set(_pg6_sdk_cxx_flags "")
    set(_pg6_sdk_link_flags "")
    if(WIN32 AND PLAYGTA6_WINSDK_DIR)
        file(TO_CMAKE_PATH "${PLAYGTA6_WINSDK_DIR}" _pg6_sdk)
        if(NOT IS_DIRECTORY "${_pg6_sdk}/Include" AND IS_DIRECTORY "${_pg6_sdk}/c/Include")
            set(_pg6_sdk "${_pg6_sdk}/c")
        endif()
        file(GLOB _pg6_sdk_incs LIST_DIRECTORIES true "${_pg6_sdk}/Include/10.0.*")
        list(SORT _pg6_sdk_incs COMPARE NATURAL ORDER DESCENDING)
        list(GET _pg6_sdk_incs 0 _pg6_sdk_inc)
        if(NOT _pg6_sdk_inc OR NOT EXISTS "${_pg6_sdk_inc}/um/d3d12.h")
            message(FATAL_ERROR "PLAYGTA6_WINSDK_DIR=${PLAYGTA6_WINSDK_DIR}: no Include/10.0.*/um/d3d12.h under it "
                    "(extract Microsoft.Windows.SDK.CPP and Microsoft.Windows.SDK.CPP.x64, version 10.0.26100.x, into it)")
        endif()
        get_filename_component(_pg6_sdk_ver "${_pg6_sdk_inc}" NAME)
        if(_pg6_sdk_ver VERSION_LESS 10.0.26100)
            message(FATAL_ERROR "PLAYGTA6_WINSDK_DIR holds Windows SDK ${_pg6_sdk_ver}; patched Dawn needs 10.0.26100 or newer")
        endif()
        foreach(_d "${_pg6_sdk}/ucrt/x64" "${_pg6_sdk}/um/x64")
            if(NOT IS_DIRECTORY "${_d}")
                message(FATAL_ERROR "PLAYGTA6_WINSDK_DIR: missing ${_d} (the Microsoft.Windows.SDK.CPP.x64 package)")
            endif()
        endforeach()
        message(STATUS "Patched Dawn: Windows SDK ${_pg6_sdk_ver} from PLAYGTA6_WINSDK_DIR (${_pg6_sdk})")
        # Setting CMAKE_<LANG>_FLAGS replaces CMake's MSVC defaults, so they are repeated here.
        set(_pg6_sdk_c_flags "/DWIN32 /D_WINDOWS")
        set(_pg6_sdk_cxx_flags "/DWIN32 /D_WINDOWS /EHsc /GR")
        set(_pg6_sdk_link_flags "/machine:x64")
        foreach(_i ucrt shared um winrt)
            string(APPEND _pg6_sdk_c_flags " /I\"${_pg6_sdk_inc}/${_i}\"")
            string(APPEND _pg6_sdk_cxx_flags " /I\"${_pg6_sdk_inc}/${_i}\"")
        endforeach()
        foreach(_l ucrt um)
            string(APPEND _pg6_sdk_link_flags " /LIBPATH:\"${_pg6_sdk}/${_l}/x64\"")
        endforeach()
    elseif(CMAKE_VS_WINDOWS_TARGET_PLATFORM_VERSION AND CMAKE_VS_WINDOWS_TARGET_PLATFORM_VERSION VERSION_LESS 10.0.26100)
        message(FATAL_ERROR "Patched Dawn needs Windows SDK 10.0.26100 or newer (found "
                "${CMAKE_VS_WINDOWS_TARGET_PLATFORM_VERSION}): install it with the Visual Studio Installer and "
                "configure with -DCMAKE_SYSTEM_VERSION=10.0.26100.0, or fetch it without installing "
                "(python tools/fetch_winsdk_nuget.py, then -DPLAYGTA6_WINSDK_DIR=<dir>), or drop "
                "-DPLAYGTA6_DAWN_PATCHED=ON to use the prebuilt Dawn.")
    endif()
    if(CMAKE_SYSTEM_VERSION)
        list(APPEND _gen "-DCMAKE_SYSTEM_VERSION=${CMAKE_SYSTEM_VERSION}")
    endif()
    if(_pg6_sdk_cxx_flags)
        list(APPEND _gen "-DCMAKE_C_FLAGS=${_pg6_sdk_c_flags}" "-DCMAKE_CXX_FLAGS=${_pg6_sdk_cxx_flags}"
                         "-DCMAKE_EXE_LINKER_FLAGS=${_pg6_sdk_link_flags}"
                         "-DCMAKE_SHARED_LINKER_FLAGS=${_pg6_sdk_link_flags}")
    endif()
    # Same configuration as the official release packages (static monolithic webgpu_dawn, DXC code
    # paths on Windows), minus what the executor does not use: tests, samples, GLFW, protobuf, the
    # tint command-line tools, the D3D11 backend (D3D12 outranks it in adapter selection) and the DXC
    # build itself (0002 patch: dxcompiler.dll comes from the DXC release runtime/CMakeLists.txt fetches).
    if(WIN32)
        list(APPEND _gen -DDAWN_USE_BUILT_DXC=ON -DDAWN_USE_PREBUILT_DXC_RUNTIME=ON)
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" -S "${_s}" -B "${_b}" ${_gen}
                            "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}" "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
                            "-DPython3_EXECUTABLE=${Python3_EXECUTABLE}" -DCMAKE_BUILD_TYPE=Release
                            -DDAWN_FETCH_DEPENDENCIES=ON -DDAWN_ENABLE_INSTALL=ON -DDAWN_BUILD_SAMPLES=OFF
                            -DDAWN_ENABLE_D3D11=OFF
                            -DDAWN_BUILD_TESTS=OFF -DDAWN_BUILD_PROTOBUF=OFF -DDAWN_USE_GLFW=OFF
                            -DTINT_BUILD_TESTS=OFF -DTINT_BUILD_CMD_TOOLS=OFF
                    COMMAND_ERROR_IS_FATAL ANY)
    # Dawn compiles with /MP, and the Visual Studio generator runs projects in parallel as well, so a many-core
    # host can run out of compiler heap (C1060). PLAYGTA6_DAWN_JOBS=N (variable or environment) caps both at N.
    if(NOT PLAYGTA6_DAWN_JOBS AND DEFINED ENV{PLAYGTA6_DAWN_JOBS})
        set(PLAYGTA6_DAWN_JOBS "$ENV{PLAYGTA6_DAWN_JOBS}")
    endif()
    set(_pg6_dawn_build_args --parallel)
    if(PLAYGTA6_DAWN_JOBS)
        set(_pg6_dawn_build_args --parallel ${PLAYGTA6_DAWN_JOBS})
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            list(APPEND _pg6_dawn_build_args -- "/p:CL_MPCount=${PLAYGTA6_DAWN_JOBS}")
        endif()
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" --build "${_b}" --config Release ${_pg6_dawn_build_args}
                    COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND "${CMAKE_COMMAND}" --install "${_b}" --config Release
                            --prefix "${PG6_PATCHED_DAWN_DIR}"
                    COMMAND_ERROR_IS_FATAL ANY)
    file(REMOVE_RECURSE "${_s}" "${_b}")
    file(WRITE "${PG6_PATCHED_DAWN_DIR}/pg6-dawn.stamp" "${_pg6_dawn_commit} ${_pg6_dawn_key}\n")
endif()
file(LOCK "${_pg6_dawn_root}.lock" RELEASE)
