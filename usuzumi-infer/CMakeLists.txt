cmake_minimum_required(VERSION 3.18)
project(usuzumi-infer LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Universal multi-platform CMake: works on Linux/macOS/Windows with CUDA, Vulkan, Metal, or CPU-only!
option(USUZUMI_CUDA "Enable evolved CUDA fused MoE kernels (auto-detected if libggml-cuda present)" ON)
set(CMAKE_CUDA_ARCHITECTURES "75;86" CACHE STRING "CUDA architectures when USUZUMI_CUDA=ON")

set(INKLING_LLAMACPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "Path to llama.cpp (shibadogcap/llama.cpp branch usuzumi-inkling)")
if (NOT EXISTS "${INKLING_LLAMACPP_DIR}/ggml/include/ggml.h")
    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/ggml/include/ggml.h")
        set(INKLING_LLAMACPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp")
    elseif (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp-inkling/ggml/include/ggml.h")
        set(INKLING_LLAMACPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp-inkling")
    endif()
endif()
set(GGML_LIB_DIR "${INKLING_LLAMACPP_DIR}/build/bin" CACHE PATH "Directory containing prebuilt libggml libraries")

set(_GGML_HINTS
    "${GGML_LIB_DIR}"
    "${GGML_LIB_DIR}/Release"
    "${INKLING_LLAMACPP_DIR}/build/bin"
    "${INKLING_LLAMACPP_DIR}/build/bin/Release"
    "${INKLING_LLAMACPP_DIR}/build/ggml/src"
    "${INKLING_LLAMACPP_DIR}/build/ggml/src/Release"
)
find_library(GGML_LIB      NAMES ggml      HINTS ${_GGML_HINTS} REQUIRED)
find_library(GGML_BASE_LIB NAMES ggml-base HINTS ${_GGML_HINTS} REQUIRED)
find_library(GGML_CPU_LIB  NAMES ggml-cpu  HINTS ${_GGML_HINTS} REQUIRED)
find_library(GGML_CUDA_LIB NAMES ggml-cuda HINTS ${_GGML_HINTS})
find_library(GGML_VK_LIB   NAMES ggml-vulkan HINTS ${_GGML_HINTS})
find_library(GGML_MTL_LIB  NAMES ggml-metal  HINTS ${_GGML_HINTS})

set(USUZUMI_SOURCES
    src/main.cpp
    src/gguf_model.cpp
    src/tokenizer.cpp
    src/vision.cpp
    src/expert_cache.cpp
    src/usuzumi_cpu_ops.cpp
    src/engine.cpp
    src/server.cpp
    "${INKLING_LLAMACPP_DIR}/vendor/cpp-httplib/httplib.cpp"
)

set(USUZUMI_HAVE_CUDA OFF)
if (USUZUMI_CUDA AND GGML_CUDA_LIB)
    include(CheckLanguage)
    check_language(CUDA)
    if (CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        list(APPEND USUZUMI_SOURCES src/usuzumi_cuda_ops.cu)
        set(USUZUMI_HAVE_CUDA ON)
    endif()
endif()

add_executable(usuzumi-infer ${USUZUMI_SOURCES})

target_include_directories(usuzumi-infer PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${INKLING_LLAMACPP_DIR}/ggml/include"
    "${INKLING_LLAMACPP_DIR}/ggml/src"
    "${INKLING_LLAMACPP_DIR}/vendor"
    "${INKLING_LLAMACPP_DIR}/vendor/nlohmann"
    "${INKLING_LLAMACPP_DIR}/vendor/cpp-httplib"
    "${INKLING_LLAMACPP_DIR}/vendor/stb"
)

target_link_libraries(usuzumi-infer PRIVATE
    "${GGML_LIB}"
    "${GGML_BASE_LIB}"
    "${GGML_CPU_LIB}"
)
if (WIN32)
    target_compile_definitions(usuzumi-infer PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN)
    target_link_libraries(usuzumi-infer PRIVATE ws2_32 psapi)
    if (MSVC)
        target_compile_options(usuzumi-infer PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /W3 /wd4244 /wd4267 /wd4996>)
    endif()
else()
    target_link_libraries(usuzumi-infer PRIVATE pthread dl)
endif()

if (USUZUMI_HAVE_CUDA)
    target_compile_definitions(usuzumi-infer PRIVATE USUZUMI_USE_CUDA=1 GGML_CUDA_USE_GRAPHS=1)
    target_include_directories(usuzumi-infer PRIVATE "${INKLING_LLAMACPP_DIR}/ggml/src/ggml-cuda")
    target_link_libraries(usuzumi-infer PRIVATE "${GGML_CUDA_LIB}")
    target_compile_options(usuzumi-infer PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=-Wno-unused-parameter>
    )
    message(STATUS "usuzumi-infer: CUDA evolved fused kernels ENABLED")
else()
    message(STATUS "usuzumi-infer: Portable CPU-SIMD + GGML GPU (Vulkan/Metal) build")
endif()

if (GGML_VK_LIB)
    target_link_libraries(usuzumi-infer PRIVATE "${GGML_VK_LIB}")
    message(STATUS "usuzumi-infer: Linked ggml-vulkan")
endif()
if (GGML_MTL_LIB)
    target_link_libraries(usuzumi-infer PRIVATE "${GGML_MTL_LIB}")
    message(STATUS "usuzumi-infer: Linked ggml-metal")
endif()

if (NOT WIN32)
    set(_USUZUMI_RPATH "${GGML_LIB_DIR}")
    if (DEFINED CUDAToolkit_LIBRARY_DIR AND EXISTS "${CUDAToolkit_LIBRARY_DIR}")
        list(APPEND _USUZUMI_RPATH "${CUDAToolkit_LIBRARY_DIR}")
    endif()
    set_target_properties(usuzumi-infer PROPERTIES
        BUILD_RPATH "${_USUZUMI_RPATH}"
        INSTALL_RPATH "${GGML_LIB_DIR}"
    )
    target_compile_options(usuzumi-infer PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
    )
endif()
