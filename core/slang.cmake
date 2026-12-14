# SPDX-License-Identifier: MIT OR Apache-2.0
# Slang, bundled with the extension (generated kernels: skeinlang/README.md). Included by core/CMakeLists.txt.
#
# SKEIN_SLANG = AUTO (the default) | ON | OFF
#   AUTO: Slang is on where the ggml plugin builds its CUDA kernels (GGML_LIB_DIR has ggml-cuda and SKEIN_GGML_CUDA_KERNELS is not OFF), else off.
#   ON: always (a platform with no pinned release below is an error). OFF: never; no kernel is generated, every backend runs the decompositions.
# Where the release comes from (the first that is set):
#   SKEIN_SLANG_DIR   a Slang release already unpacked (include/slang.h, lib/libslang-compiler.so): no download (a build machine without network:
#                     fetch the pinned archive below on another machine, check its sha256, unpack it)
#   else              the pinned release below, downloaded at configure time into SKEIN_SLANG_CACHE (default: the build directory), its sha256 checked
# The runtime, only libslang-compiler (36 MB: the CUDA target needs nothing else) and Slang's licences, is staged in <libskein's directory>/slang/ of
# the build tree and installed next to libskein as <libdir>/slang/, where libskein finds it first (kernel.cpp: slang_open()). Nothing is committed.
set(SKEIN_SLANG_VERSION 2026.23.1)
set(SKEIN_SLANG_URL_BASE https://github.com/shader-slang/slang/releases/download/v${SKEIN_SLANG_VERSION})
# the pinned archives (the release's own sha256 digests). linux-aarch64 is pinned but was not run here.
set(SKEIN_SLANG_ARCHIVE "")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set(SKEIN_SLANG_ARCHIVE slang-${SKEIN_SLANG_VERSION}-linux-x86_64-glibc-2.27.tar.gz)
    set(SKEIN_SLANG_SHA256 eb0745c582337c4b3cfff79cde7890e0f37db5c98842a50f801e518d62a553ae)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    set(SKEIN_SLANG_ARCHIVE slang-${SKEIN_SLANG_VERSION}-linux-aarch64-glibc-2.28.tar.gz)
    set(SKEIN_SLANG_SHA256 49fe1da81ff0b18050644c0cf353150ed5cdd7403c047a22b59f3f54b950a547)
  endif()
endif()

set(SKEIN_SLANG "AUTO" CACHE STRING "Slang for generated kernels: AUTO (on where the CUDA kernels are built), ON, OFF")
set_property(CACHE SKEIN_SLANG PROPERTY STRINGS AUTO ON OFF)
set(SKEIN_SLANG_CACHE "$ENV{SKEIN_SLANG_CACHE}" CACHE PATH "where the pinned Slang release is downloaded and unpacked (default: the build directory)")
set(SKEIN_SLANG_DIR "" CACHE PATH "a Slang release already unpacked (include/slang.h, lib/libslang-compiler.so), instead of the download")

set(skein_slang_want OFF)
if(SKEIN_SLANG STREQUAL "ON" OR SKEIN_SLANG_DIR)
  set(skein_slang_want ON)
elseif(SKEIN_SLANG STREQUAL "AUTO" AND SKEIN_PLUGIN_GGML AND EXISTS ${GGML_LIB_DIR}/libggml-cuda${CMAKE_SHARED_LIBRARY_SUFFIX}
       AND (NOT DEFINED SKEIN_GGML_CUDA_KERNELS OR SKEIN_GGML_CUDA_KERNELS))
  set(skein_slang_want ON)
endif()
if(SKEIN_SLANG STREQUAL "OFF")
  set(skein_slang_want OFF)
  if(SKEIN_SLANG_DIR)
    message(WARNING "SKEIN_SLANG=OFF: SKEIN_SLANG_DIR is ignored")
  endif()
endif()

set(skein_slang_root "")
if(skein_slang_want)
  if(SKEIN_SLANG_DIR)
    set(skein_slang_root ${SKEIN_SLANG_DIR})
  elseif(NOT SKEIN_SLANG_ARCHIVE)
    message(FATAL_ERROR "SKEIN_SLANG=ON: no Slang release is pinned for ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}: pass -DSKEIN_SLANG_DIR=<an unpacked Slang release>, or -DSKEIN_SLANG=OFF")
  else()
    if(NOT SKEIN_SLANG_CACHE)
      set(SKEIN_SLANG_CACHE ${CMAKE_BINARY_DIR}/slang-download)
    endif()
    set(skein_slang_root ${SKEIN_SLANG_CACHE}/${SKEIN_SLANG_ARCHIVE}.dir)
    if(NOT EXISTS ${skein_slang_root}/include/slang.h)
      set(skein_slang_tgz ${SKEIN_SLANG_CACHE}/${SKEIN_SLANG_ARCHIVE})
      message(STATUS "Slang ${SKEIN_SLANG_VERSION}: downloading ${SKEIN_SLANG_ARCHIVE} (30 MB)")
      file(DOWNLOAD ${SKEIN_SLANG_URL_BASE}/${SKEIN_SLANG_ARCHIVE} ${skein_slang_tgz} EXPECTED_HASH SHA256=${SKEIN_SLANG_SHA256} STATUS skein_slang_st)
      list(GET skein_slang_st 0 skein_slang_code)
      if(NOT skein_slang_code EQUAL 0)
        file(REMOVE ${skein_slang_tgz})
        message(FATAL_ERROR "could not download Slang ${SKEIN_SLANG_VERSION} (${skein_slang_st}) from ${SKEIN_SLANG_URL_BASE}/${SKEIN_SLANG_ARCHIVE}.\n"
          "Without network: unpack that archive (sha256 ${SKEIN_SLANG_SHA256}) on a machine that has it and pass -DSKEIN_SLANG_DIR=<the unpacked directory>.\n"
          "Without generated kernels: -DSKEIN_SLANG=OFF.")
      endif()
      file(REMOVE_RECURSE ${skein_slang_root} ${skein_slang_root}.part)
      file(MAKE_DIRECTORY ${skein_slang_root}.part)
      execute_process(COMMAND ${CMAKE_COMMAND} -E tar xzf ${skein_slang_tgz} WORKING_DIRECTORY ${skein_slang_root}.part RESULT_VARIABLE skein_slang_x)
      if(NOT skein_slang_x EQUAL 0 OR NOT EXISTS ${skein_slang_root}.part/include/slang.h)
        file(REMOVE_RECURSE ${skein_slang_root}.part)
        message(FATAL_ERROR "could not unpack ${skein_slang_tgz} (a damaged download: delete it and configure again)")
      endif()
      file(RENAME ${skein_slang_root}.part ${skein_slang_root})
      file(REMOVE ${skein_slang_tgz})
    endif()
  endif()
  if(NOT EXISTS ${skein_slang_root}/include/slang.h)
    message(FATAL_ERROR "SKEIN_SLANG_DIR=${skein_slang_root} has no include/slang.h (an unpacked Slang release)")
  endif()
  # (the release's libslang-compiler.so is a link to the versioned file: one copy, named libslang-compiler.so)
  get_filename_component(skein_slang_lib ${skein_slang_root}/lib/libslang-compiler.so REALPATH)
  if(NOT EXISTS ${skein_slang_lib})
    message(FATAL_ERROR "${skein_slang_root}/lib has no libslang-compiler.so (a Slang release for this platform)")
  endif()
  # the build tree: <libskein's directory>/slang/ holds links to the release's files, as the installed layout holds the files
  set(skein_slang_stage ${CMAKE_CURRENT_BINARY_DIR}/slang)
  file(REMOVE_RECURSE ${skein_slang_stage})
  file(MAKE_DIRECTORY ${skein_slang_stage})
  file(CREATE_LINK ${skein_slang_lib} ${skein_slang_stage}/libslang-compiler.so SYMBOLIC)
  file(CREATE_LINK ${skein_slang_root}/LICENSE ${skein_slang_stage}/LICENSE SYMBOLIC)
  file(CREATE_LINK ${skein_slang_root}/LICENSES ${skein_slang_stage}/LICENSES SYMBOLIC)
  file(CREATE_LINK ${skein_slang_root}/third-party-notices ${skein_slang_stage}/third-party-notices SYMBOLIC)
  message(STATUS "Slang: ${skein_slang_root} (generated kernels; the runtime is installed beside libskein)")
else()
  message(STATUS "Slang: off (SKEIN_SLANG=${SKEIN_SLANG}): generated kernels are not compiled; every backend runs the decompositions")
endif()
