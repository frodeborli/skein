# SPDX-License-Identifier: MIT OR Apache-2.0
add_library(skein SHARED
  src/backend.cpp src/batch.cpp src/common.cpp src/context.cpp src/dtype.cpp src/expr.cpp src/fold.cpp src/graph.cpp src/infer.cpp
  src/onnx.cpp src/ops.cpp src/grad.cpp src/onnxw/node.c src/onnxw/write.c src/place/place.c src/place/profile.c src/placement.cpp src/memory.cpp src/project.cpp src/specialize.cpp src/reference.cpp src/run.cpp src/scan.cpp src/control.cpp src/tp.cpp src/eager.cpp src/tensorfile.cpp src/serial.cpp src/zip.cpp src/kernel.cpp
  src/lang/ast.cpp src/lang/check.cpp src/lang/interp.cpp src/lang/dims.cpp src/lang/api.cpp src/lang/skl.c)
target_include_directories(skein PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include/skein>)
# SkeinLang's standard library (skeinlang/std.skein), compiled in as a string
file(READ ${PROJECT_SOURCE_DIR}/skeinlang/std.skein SKL_STD_SOURCE)
configure_file(src/lang/std.h.in ${CMAKE_CURRENT_BINARY_DIR}/lang_std.h @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/skeinlang/std.skein)
target_include_directories(skein PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(skein PRIVATE SKEIN_BUILDING SKEIN_PLUGIN_DIR="${SKEIN_PLUGIN_DIR}")
set_target_properties(skein PROPERTIES CXX_VISIBILITY_PRESET hidden C_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON VERSION ${PROJECT_VERSION} SOVERSION 0)
target_link_libraries(skein PRIVATE dl pthread)
# Generated kernels (compiler rounds 1-2): Slang, bundled (slang.cmake). Without it the lowering still forms the kernel nodes (kernels=true),
# sk_kernel_compile() fails saying why, no backend claims them and every backend runs their decomposition: today's graph (explain() says so).
# The library is opened when first needed (slang_open() in kernel.cpp: SKEIN_SLANG_LIB, else <libskein's directory>/slang/, else the loader's path),
# so a build with Slang runs where Slang is missing.
include(${CMAKE_CURRENT_SOURCE_DIR}/slang.cmake)
set(SKEIN_SLANG_ENABLED ${skein_slang_want} PARENT_SCOPE)   # (tests/: the tests of generated kernels)
if(skein_slang_want)
  target_include_directories(skein PRIVATE ${skein_slang_root}/include)
  target_compile_definitions(skein PRIVATE SKEIN_HAVE_SLANG)
  install(FILES ${skein_slang_lib} RENAME libslang-compiler.so DESTINATION ${CMAKE_INSTALL_LIBDIR}/slang)
  install(FILES ${skein_slang_root}/LICENSE DESTINATION ${CMAKE_INSTALL_LIBDIR}/slang)
  install(DIRECTORY ${skein_slang_root}/LICENSES ${skein_slang_root}/third-party-notices DESTINATION ${CMAKE_INSTALL_LIBDIR}/slang)
endif()
install(TARGETS skein LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES include/skein.h include/skein_plugin.h include/dlpack.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/skein)
