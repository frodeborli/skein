# The iree backend. The IREE runtime is linked in statically (one merged archive with its headers, built by
# tools/build-iree-runtime.sh, default ~/.cache/buffers-iree/runtime); the IREE compiler (libIREECompiler.so) is loaded with dlopen
# the first time something has to be compiled, and the GPU driver libraries are opened by IREE itself.
set(IREE_RUNTIME_DIR "$ENV{HOME}/.cache/buffers-iree/runtime" CACHE PATH "IREE runtime install (lib/libiree_runtime_all.a, include/)")
if(NOT EXISTS "${IREE_RUNTIME_DIR}/lib/libiree_runtime_all.a")
  message(FATAL_ERROR "SKEIN_PLUGIN_IREE: ${IREE_RUNTIME_DIR}/lib/libiree_runtime_all.a not found (set IREE_RUNTIME_DIR)")
endif()
add_library(skein-backend-iree MODULE backend.c compiler.c device.c hlo.c module.c place.c profile.c rt.c)
target_include_directories(skein-backend-iree SYSTEM PRIVATE ${IREE_RUNTIME_DIR}/include)
target_compile_definitions(skein-backend-iree PRIVATE IREE_ALLOCATOR_SYSTEM_CTL=iree_allocator_libc_ctl IREE_THREADING_ENABLE=1)
target_link_libraries(skein-backend-iree PRIVATE skein -Wl,--exclude-libs,ALL ${IREE_RUNTIME_DIR}/lib/libiree_runtime_all.a dl pthread m stdc++)
set_target_properties(skein-backend-iree PROPERTIES PREFIX "lib" C_VISIBILITY_PRESET hidden)
install(TARGETS skein-backend-iree LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/skein/plugins)
install(FILES skein_iree.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/skein)
