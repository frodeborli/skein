# SPDX-License-Identifier: MIT OR Apache-2.0
# The pjrt backend: StableHLO (plugins/common/hlo.c) compiled and run by a PJRT plugin loaded with dlopen (SKEIN_PJRT_PLUGIN); the PJRT C API
# header of the plugin's version is in third_party (from openxla/xla, Apache 2.0).
add_library(skein-backend-pjrt MODULE backend.c ../common/hlo.c)
target_link_libraries(skein-backend-pjrt PRIVATE skein dl pthread m)
set_target_properties(skein-backend-pjrt PROPERTIES PREFIX "lib" C_VISIBILITY_PRESET hidden)
install(TARGETS skein-backend-pjrt LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/skein/plugins)
