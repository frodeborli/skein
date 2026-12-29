# SPDX-License-Identifier: MIT OR Apache-2.0
add_executable(core_smoke core/smoke.c)
target_link_libraries(core_smoke skein)
add_test(NAME core_smoke COMMAND core_smoke)
find_path(SKEIN_OPENSSL_INCLUDE openssl/stack.h)   # (issue #2) skein.h's names next to OpenSSL's sk_ macros, where its headers are installed
if(SKEIN_OPENSSL_INCLUDE)
	add_executable(openssl_names core/openssl_names.c)
	target_include_directories(openssl_names PRIVATE ${SKEIN_OPENSSL_INCLUDE})
	target_link_libraries(openssl_names skein)
	add_test(NAME openssl_names COMMAND openssl_names)
endif()
if(SKEIN_SLANG_ENABLED)   # (bundling Slang) where libskein finds it, from an installed layout: tests/core/slang_layout.sh
	add_executable(slang_find core/slang_find.c)
	target_include_directories(slang_find PRIVATE ${PROJECT_SOURCE_DIR}/core/include)
	target_link_libraries(slang_find dl)
	add_executable(kernel_spirv core/kernel_spirv.c)   # (vulkan round 1) a generated kernel compiled for SPIR-V: its numerics, remainder and x - x
	target_include_directories(kernel_spirv PRIVATE ${PROJECT_SOURCE_DIR}/core/include)
	target_link_libraries(kernel_spirv skein)
	add_test(NAME kernel_spirv COMMAND kernel_spirv)
	set_tests_properties(kernel_spirv PROPERTIES SKIP_RETURN_CODE 77)
	add_test(NAME slang_layout COMMAND sh ${PROJECT_SOURCE_DIR}/tests/core/slang_layout.sh $<TARGET_FILE:slang_find> ${PROJECT_BINARY_DIR}/core ${CMAKE_COMMAND})
endif()
add_executable(mapped_share core/mapped_share.cpp)   # (round 84) a file mapped again while it is mapped: one mapping (core/src/mapped.h)
target_include_directories(mapped_share PRIVATE ${PROJECT_SOURCE_DIR}/core/src ${PROJECT_BINARY_DIR}/core)
target_link_libraries(mapped_share skein)
add_test(NAME mapped_share COMMAND mapped_share)
add_executable(device_index core/device_index.cpp)   # (archs round 6) a policy's device named through its backend finds the backend's device
target_include_directories(device_index PRIVATE ${PROJECT_SOURCE_DIR}/core/src ${PROJECT_BINARY_DIR}/core)
target_link_libraries(device_index skein)
add_test(NAME device_index COMMAND device_index)
add_executable(residency_room core/residency_room.cpp)   # (residency) the room a promoted tensor may take under a project's budget: counted once, refused past the cap
target_include_directories(residency_room PRIVATE ${PROJECT_SOURCE_DIR}/core/src ${PROJECT_BINARY_DIR}/core)
target_link_libraries(residency_room skein)
add_test(NAME residency_room COMMAND residency_room)
add_executable(residency_identity core/residency_identity.cpp)   # (residency) a host tensor's runs are counted by the identity its caller gave it, not by its address
target_include_directories(residency_identity PRIVATE ${PROJECT_SOURCE_DIR}/core/src ${PROJECT_BINARY_DIR}/core)
target_link_libraries(residency_identity skein)
add_test(NAME residency_identity COMMAND residency_identity)
add_executable(residency_backoff core/residency_backoff.cpp)   # (residency) a host tensor that was offered and not made resident is not offered in every run after: 2, 4, 8 ... runs
target_include_directories(residency_backoff PRIVATE ${PROJECT_SOURCE_DIR}/core/src ${PROJECT_BINARY_DIR}/core)
target_link_libraries(residency_backoff skein)
add_test(NAME residency_backoff COMMAND residency_backoff)
add_executable(residency_host_read core/residency_host_read.cpp)   # (residency) a host tensor a run on the CPU read is never offered
target_include_directories(residency_host_read PRIVATE ${PROJECT_SOURCE_DIR}/core/src ${PROJECT_BINARY_DIR}/core)
target_link_libraries(residency_host_read skein)
add_test(NAME residency_host_read COMMAND residency_host_read)
add_executable(lang_states core/lang_states.cpp)   # (round 86) a SkeinLang state equal to its input kept in the target's memory
target_link_libraries(lang_states skein)
add_test(NAME lang_states_reference COMMAND lang_states reference)   # (round 87) its reference part alone, in every build (tools/asan.sh runs it too)
add_executable(ggml_par_for core/ggml_par_for.cpp)   # (widen round 4) the ggml plugin's parallel loop: by the work's size, not the count of rows
target_include_directories(ggml_par_for PRIVATE ${PROJECT_SOURCE_DIR}/plugins/ggml)
find_package(Threads REQUIRED)
target_link_libraries(ggml_par_for Threads::Threads)
add_test(NAME ggml_par_for COMMAND ggml_par_for)
add_executable(ggml_order_src core/ggml_order_src.cpp)   # (ordering-only sources) the operands of a plugin node count without the sources that only order it
target_include_directories(ggml_order_src PRIVATE ${PROJECT_SOURCE_DIR}/plugins/ggml)
add_test(NAME ggml_order_src COMMAND ggml_order_src)
add_executable(callers_back core/callers_back.cpp)   # (cleanup round 1, issue #30) the batcher's callers back: their spacing measured within one pass
target_include_directories(callers_back PRIVATE ${PROJECT_SOURCE_DIR}/core/src)
add_test(NAME callers_back COMMAND callers_back)
add_executable(lookup_reads core/lookup_reads.cpp)   # (cleanup round 1) a lookup-only mapped table read a page a row, not the readahead around each
target_include_directories(lookup_reads PRIVATE ${PROJECT_SOURCE_DIR}/core/src ${PROJECT_BINARY_DIR}/core)
target_link_libraries(lookup_reads skein)
add_test(NAME lookup_reads COMMAND lookup_reads)
set_tests_properties(lookup_reads PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME asan_count COMMAND sh ${PROJECT_SOURCE_DIR}/tests/asan_count.sh)   # (round 84) the ASan gate's count of report lines naming skein code
# SkeinLang: the reference interpreter's CLI (tools/skl) and the conformance suite (skeinlang/conformance)
add_executable(skl ${PROJECT_SOURCE_DIR}/tools/skl/skl.cpp)
target_link_libraries(skl skein)
add_test(NAME skeinlang_conformance COMMAND skl test ${PROJECT_SOURCE_DIR}/skeinlang/conformance)
add_test(NAME skeinlang_lowered COMMAND skl test --lower reference ${PROJECT_SOURCE_DIR}/skeinlang/conformance)   # the lowering on the reference backend, against the interpreter
# (compiler round 1) the lowering with generated kernels: each one formed runs as its decomposition on the reference backend; the gk cases say how many form
add_test(NAME skeinlang_kernels_formed COMMAND skl test --lower reference --kernels ${PROJECT_SOURCE_DIR}/skeinlang/conformance)
# a checkpoint bound to a script's input as a record of its tensors (round 72: sk_lang_run's bind.<input>=<path>), interpreted and lowered
set(skl_bind --bind w=${PROJECT_SOURCE_DIR}/tests/skeinlang/two_layers.safetensors ${PROJECT_SOURCE_DIR}/tests/skeinlang/two_layers.skein)
add_test(NAME skeinlang_bind_checkpoint COMMAND skl run ${skl_bind})
add_test(NAME skeinlang_bind_checkpoint_lowered COMMAND skl run --lower reference ${skl_bind})
set_tests_properties(skeinlang_bind_checkpoint skeinlang_bind_checkpoint_lowered PROPERTIES PASS_REGULAR_EXPRESSION "f32 \\[4\\]: 5.3125 5.3125 5.3125 0\n" FAIL_REGULAR_EXPRESSION "GGML_ASSERT|Assertion|Sanitizer|terminate called")   # (a pass expression makes ctest ignore the exit status: an abort at exit is matched)
# round 79: a merge loop with an if on its position, unrolled when lowered up to 4096 elements, one scan past that; --explain says which
add_test(NAME skeinlang_position_loop_unrolled COMMAND skl run --lower reference --explain ${PROJECT_SOURCE_DIR}/tests/skeinlang/position_cap_4096.skein)
add_test(NAME skeinlang_position_loop_cap COMMAND skl run --lower reference --explain ${PROJECT_SOURCE_DIR}/tests/skeinlang/position_cap_4097.skein)
set_tests_properties(skeinlang_position_loop_unrolled PROPERTIES PASS_REGULAR_EXPRESSION "run element by element \\(4096\\)[^\n]*\n(.*\n)*- f32 \\[\\]: 3\n" FAIL_REGULAR_EXPRESSION "GGML_ASSERT|Assertion|Sanitizer|terminate called")
set_tests_properties(skeinlang_position_loop_cap PROPERTIES PASS_REGULAR_EXPRESSION "kept one scan \\(4097 elements, past the cap of 4096\\)[^\n]*\n(.*\n)*- f32 \\[\\]: 3\n" FAIL_REGULAR_EXPRESSION "GGML_ASSERT|Assertion|Sanitizer|terminate called")
# round 81: whether a loop runs element by element is decided statically: not when its position is used only in data, yes when it reaches
# a record key through a helper function and a lambda
add_test(NAME skeinlang_position_static_no COMMAND skl run --lower reference --explain ${PROJECT_SOURCE_DIR}/tests/skeinlang/position_static_no.skein)
add_test(NAME skeinlang_position_static_helper COMMAND skl run --lower reference --explain ${PROJECT_SOURCE_DIR}/tests/skeinlang/position_static_helper.skein)
set_tests_properties(skeinlang_position_static_no PROPERTIES PASS_REGULAR_EXPRESSION "- f32 \\[\\]: 86\n" FAIL_REGULAR_EXPRESSION "run element by element|GGML_ASSERT|Assertion|Sanitizer|terminate called")
set_tests_properties(skeinlang_position_static_helper PROPERTIES PASS_REGULAR_EXPRESSION "run element by element \\(2\\): its position is used[^\n]*\n(.*\n)*- f64 \\[\\]: 4\n" FAIL_REGULAR_EXPRESSION "GGML_ASSERT|Assertion|Sanitizer|terminate called")
# a compiled decode (round 73: sk_lang_compile / sk_lang_program_run through skl generate --state --position): a state carried between runs
set(skl_decode --state c=f32[8] --position pos --tokens 1,2 --steps 4 ${PROJECT_SOURCE_DIR}/tests/skeinlang/running_sum.skein)
add_test(NAME skeinlang_compiled_decode COMMAND skl generate --lower reference ${skl_decode})
set_tests_properties(skeinlang_compiled_decode PROPERTIES PASS_REGULAR_EXPRESSION "(^|\n)3,6,12,24\n" FAIL_REGULAR_EXPRESSION "GGML_ASSERT|Assertion|Sanitizer|terminate called")
if(SKEIN_PLUGIN_GGML)
  # the lowering on a ggml device, exiting cleanly (round 71: ggml-metal aborted at exit when skl did not call sk_shutdown(); the exit status is the test)
  if(APPLE)
    set(skl_ggml_device ggml-metal:0)
  else()
    set(skl_ggml_device ggml-cpu:0)
  endif()
  add_test(NAME skeinlang_lowered_ggml_exit COMMAND skl test --lower ${skl_ggml_device} ${PROJECT_SOURCE_DIR}/skeinlang/conformance example_flash.skein s01_broadcast.skein fe10_bracket_sum.skein)
  set_tests_properties(skeinlang_lowered_ggml_exit PROPERTIES ENVIRONMENT "SKEIN_PLUGIN_PATH=$<TARGET_FILE:skein-backend-ggml>;SKEIN_PROFILE=none" FAIL_REGULAR_EXPRESSION "GGML_ASSERT|Assertion|Sanitizer|terminate called")
  # (round 72: ggml's plan took a checkpoint's second weight for its first when checking the graph: "a product of mismatched shapes")
  add_test(NAME skeinlang_bind_checkpoint_ggml COMMAND skl run --lower ${skl_ggml_device} ${skl_bind})
  add_test(NAME lang_states COMMAND lang_states)   # (the reference backend, then the first ggml device not in host memory)
  set_tests_properties(lang_states PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "SKEIN_PLUGIN_PATH=$<TARGET_FILE:skein-backend-ggml>;SKEIN_PROFILE=none")
  add_test(NAME skeinlang_compiled_decode_ggml COMMAND skl generate --lower ${skl_ggml_device} ${skl_decode})
  # (compiler round 1) generated kernels on ggml-cuda (the plugin claims them where Slang is found: bundled beside libskein): each one formed must run as generated code
  # and agree with the interpreter (a build with ggml-cuda, the plugin's CUDA kernels and Slang)
  if(EXISTS ${GGML_LIB_DIR}/libggml-cuda${CMAKE_SHARED_LIBRARY_SUFFIX} AND SKEIN_GGML_CUDA_KERNELS AND SKEIN_SLANG_ENABLED)
    add_test(NAME skeinlang_kernels_cuda COMMAND skl test --lower ggml-cuda:0 --generated ${PROJECT_SOURCE_DIR}/skeinlang/conformance)
    set_tests_properties(skeinlang_kernels_cuda PROPERTIES ENVIRONMENT "SKEIN_PLUGIN_PATH=$<TARGET_FILE:skein-backend-ggml>;SKEIN_PROFILE=none" FAIL_REGULAR_EXPRESSION "GGML_ASSERT|Assertion|Sanitizer|terminate called")
  endif()
  # (vulkan round 1) the same on ggml-vulkan (SPIR-V; the plugin built with its Vulkan kernels): each kernel formed runs as generated code and agrees
  if(EXISTS ${GGML_LIB_DIR}/libggml-vulkan${CMAKE_SHARED_LIBRARY_SUFFIX} AND SKEIN_GGML_VULKAN_KERNELS AND SKEIN_SLANG_ENABLED AND TARGET skein-backend-ggml)
    get_target_property(skein_vk_srcs skein-backend-ggml SOURCES)
    if(skein_vk_srcs MATCHES "gen_vulkan")
      add_test(NAME skeinlang_kernels_vulkan COMMAND skl test --lower ggml-vulkan:0 --generated ${PROJECT_SOURCE_DIR}/skeinlang/conformance)
      set_tests_properties(skeinlang_kernels_vulkan PROPERTIES ENVIRONMENT "SKEIN_PLUGIN_PATH=$<TARGET_FILE:skein-backend-ggml>;SKEIN_PROFILE=none;SKEIN_VULKAN_KERNELS=1" FAIL_REGULAR_EXPRESSION "GGML_ASSERT|Assertion|Sanitizer|terminate called")
    endif()
  endif()
  set_tests_properties(skeinlang_compiled_decode_ggml PROPERTIES ENVIRONMENT "SKEIN_PLUGIN_PATH=$<TARGET_FILE:skein-backend-ggml>;SKEIN_PROFILE=none" PASS_REGULAR_EXPRESSION "(^|\n)3,6,12,24\n" FAIL_REGULAR_EXPRESSION "GGML_ASSERT|Assertion|Sanitizer|terminate called")
  set_tests_properties(skeinlang_bind_checkpoint_ggml PROPERTIES ENVIRONMENT "SKEIN_PLUGIN_PATH=$<TARGET_FILE:skein-backend-ggml>;SKEIN_PROFILE=none" PASS_REGULAR_EXPRESSION "f32 \\[4\\]: 5.3125 5.3125 5.3125 0\n" FAIL_REGULAR_EXPRESSION "GGML_ASSERT|Assertion|Sanitizer|terminate called")   # (a pass expression makes ctest ignore the exit status: an abort at exit is matched)
endif()
