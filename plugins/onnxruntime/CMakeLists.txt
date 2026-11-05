# The onnxruntime backend. ONNX Runtime is loaded with dlopen at run time (SKEIN_ONNXRUNTIME_LIBRARY): nothing is linked, only its C API header
# (vendored, MIT) is needed to build.
add_library(skein-backend-onnxruntime MODULE backend.c cuda.c model.c node.c ops.c ort.c)
# Custom CUDA kernels (kernels/*.cu) when nvcc is there: a fatbin for Ampere and Ada (and PTX for later GPUs), embedded in the plugin and loaded
# with the CUDA driver API at run time. Without nvcc the skein.* operators exist on the CPU provider only.
find_program(SKEIN_NVCC nvcc)
if(SKEIN_NVCC)
  set(fatbin ${CMAKE_CURRENT_BINARY_DIR}/skein_ort_kernels.fatbin)
  add_custom_command(OUTPUT ${fatbin}
    COMMAND ${SKEIN_NVCC} -fatbin -O3 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89
            -gencode arch=compute_80,code=compute_80 -o ${fatbin} ${CMAKE_CURRENT_SOURCE_DIR}/kernels/gdr.cu
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/gdr.cu VERBATIM)
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/skein_ort_kernels.c
    COMMAND ${CMAKE_COMMAND} -DIN=${fatbin} -DOUT=${CMAKE_CURRENT_BINARY_DIR}/skein_ort_kernels.c -DNAME=skein_ort_kernels_fatbin -P ${CMAKE_CURRENT_SOURCE_DIR}/kernels/bin2c.cmake
    DEPENDS ${fatbin} ${CMAKE_CURRENT_SOURCE_DIR}/kernels/bin2c.cmake VERBATIM)
  target_sources(skein-backend-onnxruntime PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/skein_ort_kernels.c)
  target_compile_definitions(skein-backend-onnxruntime PRIVATE SKEIN_ORT_KERNELS)
endif()
target_include_directories(skein-backend-onnxruntime PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(skein-backend-onnxruntime PRIVATE skein dl pthread m)
set_target_properties(skein-backend-onnxruntime PROPERTIES PREFIX "lib" C_VISIBILITY_PRESET hidden)
install(TARGETS skein-backend-onnxruntime LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/skein/plugins)
install(FILES skein_onnxruntime.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/skein)
