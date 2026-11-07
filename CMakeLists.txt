cmake_minimum_required(VERSION 3.16)
project(skein VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

option(SKEIN_ASAN "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(APPLE)   # (the plugin uses glibc's malloc_trim and posix_fadvise: not ported to macOS yet)
  option(SKEIN_PLUGIN_ONNXRUNTIME "Build the onnxruntime backend plugin" OFF)
else()
  option(SKEIN_PLUGIN_ONNXRUNTIME "Build the onnxruntime backend plugin" ON)
endif()
option(SKEIN_PLUGIN_IREE "Build the iree backend plugin (needs the IREE runtime: -DIREE_RUNTIME_DIR=...)" OFF)
option(SKEIN_PLUGIN_GGML "Build the ggml backend plugin (needs a ggml build: -DGGML_LIB_DIR=<dir of libggml> -DGGML_INCLUDE_DIR=<ggml/include>)" OFF)

add_compile_options(-Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
if(SKEIN_ASAN)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

include(GNUInstallDirs)
set(SKEIN_PLUGIN_DIR "${CMAKE_INSTALL_FULL_LIBDIR}/skein/plugins")

add_subdirectory(core)
add_subdirectory(plugins)

enable_testing()
add_subdirectory(tests)
