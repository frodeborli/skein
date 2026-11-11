# The ggml backend: links ggml (libggml, libggml-base; its CUDA, Vulkan and HIP backends are whatever that build of ggml has: the plugin enumerates
# ggml's devices at run time). GGML_LIB_DIR: the directory of libggml (.so, .dylib on macOS) (llama.cpp's build/bin), GGML_INCLUDE_DIR: ggml/include of the same tree. Tested against llama.cpp 1269cb1ff (ggml 0.18.0): plugins/ggml/NOTES.md.
if(NOT GGML_LIB_DIR OR NOT GGML_INCLUDE_DIR)
  message(FATAL_ERROR "SKEIN_PLUGIN_GGML needs -DGGML_LIB_DIR=<dir with libggml>  and -DGGML_INCLUDE_DIR=<ggml/include>")
endif()
add_library(skein-backend-ggml MODULE backend.cpp)
target_include_directories(skein-backend-ggml PRIVATE ${GGML_INCLUDE_DIR} ${GGML_INCLUDE_DIR}/../src)   # (../src: ggml-backend-impl.h, graph_optimize)
target_link_libraries(skein-backend-ggml PRIVATE skein ${GGML_LIB_DIR}/libggml${CMAKE_SHARED_LIBRARY_SUFFIX} ${GGML_LIB_DIR}/libggml-base${CMAKE_SHARED_LIBRARY_SUFFIX} dl pthread m)
set_target_properties(skein-backend-ggml PROPERTIES PREFIX "lib" CXX_VISIBILITY_PRESET hidden BUILD_RPATH ${GGML_LIB_DIR} INSTALL_RPATH ${GGML_LIB_DIR})
install(TARGETS skein-backend-ggml LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/skein/plugins)
