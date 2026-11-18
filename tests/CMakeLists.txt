# SPDX-License-Identifier: MIT OR Apache-2.0
add_executable(core_smoke core/smoke.c)
target_link_libraries(core_smoke skein)
add_test(NAME core_smoke COMMAND core_smoke)
