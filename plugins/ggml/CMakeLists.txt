# SPDX-License-Identifier: MIT OR Apache-2.0
# The ggml backend: links ggml (libggml, libggml-base; its CUDA, Vulkan and HIP backends are whatever that build of ggml has: the plugin enumerates
# ggml's devices at run time). GGML_LIB_DIR: the directory of libggml (.so, .dylib on macOS) (llama.cpp's build/bin), GGML_INCLUDE_DIR: ggml/include of the same tree. Tested against llama.cpp 1269cb1ff (ggml 0.18.0): plugins/ggml/NOTES.md.
# With ggml-cuda in GGML_LIB_DIR and a CUDA compiler, the plugin has kernels of its own on ggml-cuda's stream (marlin.cu: the Q4_K product), built
# from the same ggml sources (GGML_INCLUDE_DIR/../src/ggml-cuda) for CMAKE_CUDA_ARCHITECTURES (default: the GPUs of the build machine).
# SKEIN_GGML_CUDA_KERNELS=OFF leaves them out.
if(NOT GGML_LIB_DIR OR NOT GGML_INCLUDE_DIR)
  message(FATAL_ERROR "SKEIN_PLUGIN_GGML needs -DGGML_LIB_DIR=<dir with libggml>  and -DGGML_INCLUDE_DIR=<ggml/include>")
endif()
option(SKEIN_GGML_CUDA_KERNELS "The ggml plugin's own CUDA kernels (when GGML_LIB_DIR has ggml-cuda and a CUDA compiler is found)" ON)
set(ggml_cuda_lib ${GGML_LIB_DIR}/libggml-cuda${CMAKE_SHARED_LIBRARY_SUFFIX})
set(skein_ggml_cuda OFF)
if(SKEIN_GGML_CUDA_KERNELS AND EXISTS ${ggml_cuda_lib})
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(skein_ggml_cuda ON)
  endif()
endif()
add_library(skein-backend-ggml MODULE backend.cpp)
target_include_directories(skein-backend-ggml PRIVATE ${GGML_INCLUDE_DIR} ${GGML_INCLUDE_DIR}/../src)   # (../src: ggml-backend-impl.h, graph_optimize)
target_link_libraries(skein-backend-ggml PRIVATE skein ${GGML_LIB_DIR}/libggml${CMAKE_SHARED_LIBRARY_SUFFIX} ${GGML_LIB_DIR}/libggml-base${CMAKE_SHARED_LIBRARY_SUFFIX} dl pthread m)
if(skein_ggml_cuda)
  target_sources(skein-backend-ggml PRIVATE marlin.cu awq.cu attn_decode.cu gdn_slots.cu gemm_f16.cu run_graph.cu vision.cu qhead.cu)
  # (gdn_slots.cu: ggml-cuda's kernels with its own flags, so that its arithmetic is ggml's to the bit: -use_fast_math, as ggml/src/ggml-cuda/CMakeLists.txt)
  set_source_files_properties(gdn_slots.cu PROPERTIES COMPILE_OPTIONS "-use_fast_math")
  target_compile_definitions(skein-backend-ggml PRIVATE SKEIN_GGML_CUDA_KERNELS=1)
  # (round 91) ggml-cuda's own layout of its backend context: with its CUDA graphs, as ggml builds it by default (GGML_CUDA_GRAPHS=ON); without
  # this the plugin's view of ggml_backend_cuda_context and ggml_cuda_graph differed from the library's. SKEIN_GGML_CUDA_GRAPHS=OFF for a ggml
  # built with GGML_CUDA_GRAPHS=OFF
  option(SKEIN_GGML_CUDA_GRAPHS "the ggml build has ggml-cuda's CUDA graphs (GGML_CUDA_GRAPHS, ggml's default)" ON)
  if(SKEIN_GGML_CUDA_GRAPHS)
    target_compile_definitions(skein-backend-ggml PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:GGML_CUDA_USE_GRAPHS>)
  endif()
  target_include_directories(skein-backend-ggml PRIVATE ${GGML_INCLUDE_DIR}/../src/ggml-cuda)
  target_compile_options(skein-backend-ggml PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
  target_link_libraries(skein-backend-ggml PRIVATE ${ggml_cuda_lib} CUDA::cudart CUDA::cublas)
  set_target_properties(skein-backend-ggml PROPERTIES CUDA_STANDARD 17)
endif()
# SKEIN_GGML_RPATH: where the plugin finds libggml (default GGML_LIB_DIR; the PHP extension's build from source: $ORIGIN/.., ggml beside libskein)
set(SKEIN_GGML_RPATH "${GGML_LIB_DIR}" CACHE STRING "the run path of the ggml plugin (where it finds libggml)")
set_target_properties(skein-backend-ggml PROPERTIES PREFIX "lib" CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden BUILD_RPATH "${SKEIN_GGML_RPATH}" INSTALL_RPATH "${SKEIN_GGML_RPATH}")
install(TARGETS skein-backend-ggml LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/skein/plugins)
