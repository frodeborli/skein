# The onnxruntime backend. ONNX Runtime is loaded with dlopen at run time (SKEIN_ONNXRUNTIME_LIBRARY): nothing is linked, only its C API header
# (vendored, MIT) is needed to build.
add_library(skein-backend-onnxruntime MODULE backend.c build.c cuda.c model.c node.c ort.c)
target_include_directories(skein-backend-onnxruntime PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(skein-backend-onnxruntime PRIVATE skein dl pthread m)
set_target_properties(skein-backend-onnxruntime PROPERTIES PREFIX "lib" C_VISIBILITY_PRESET hidden)
install(TARGETS skein-backend-onnxruntime LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/skein/plugins)
install(FILES skein_onnxruntime.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/skein)
