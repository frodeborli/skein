# SPDX-License-Identifier: MIT OR Apache-2.0
add_executable(core_smoke core/smoke.c)
target_link_libraries(core_smoke skein)
add_test(NAME core_smoke COMMAND core_smoke)
# SkeinLang: the reference interpreter's CLI (tools/skl) and the conformance suite (skeinlang/conformance)
add_executable(skl ${PROJECT_SOURCE_DIR}/tools/skl/skl.cpp)
target_link_libraries(skl skein)
add_test(NAME skeinlang_conformance COMMAND skl test ${PROJECT_SOURCE_DIR}/skeinlang/conformance)
add_test(NAME skeinlang_lowered COMMAND skl test --lower reference ${PROJECT_SOURCE_DIR}/skeinlang/conformance)   # the lowering on the reference backend, against the interpreter
