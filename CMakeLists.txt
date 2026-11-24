# SPDX-License-Identifier: MIT OR Apache-2.0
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
option(SKEIN_PLUGIN_PJRT "Build the pjrt backend plugin (no build dependencies: a PJRT plugin, e.g. XLA's CUDA plugin, is loaded at run time: SKEIN_PJRT_PLUGIN)" ON)
option(SKEIN_PLUGIN_GGML "Build the ggml backend plugin (needs a ggml build: -DGGML_LIB_DIR=<dir of libggml> -DGGML_INCLUDE_DIR=<ggml/include>)" OFF)

add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-Wall;-Wextra;-Wno-unused-parameter;-Wno-missing-field-initializers>")   # (not for CUDA: the ggml plugin's kernels)
if(SKEIN_ASAN)
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer>")
  add_link_options(-fsanitize=address,undefined)
endif()

include(GNUInstallDirs)
set(SKEIN_PLUGIN_DIR "${CMAKE_INSTALL_FULL_LIBDIR}/skein/plugins" CACHE PATH "the directory libskein loads its plugins from when SKEIN_PLUGIN_PATH is not set (the PHP extension's build from source: <extension_dir>/skein/plugins)")

add_subdirectory(core)
add_subdirectory(plugins)
install(FILES LICENSE-MIT LICENSE-APACHE DESTINATION ${CMAKE_INSTALL_DOCDIR})   # the licence: MIT OR Apache-2.0, at the user's option

option(SKEIN_BUILD_TESTS "Build the C tests and tools (tests/)" ON)
if(SKEIN_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
