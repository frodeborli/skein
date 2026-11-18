# SPDX-License-Identifier: MIT OR Apache-2.0
if(SKEIN_PLUGIN_GGML)
  add_subdirectory(ggml)
endif()
if(SKEIN_PLUGIN_PJRT)
  add_subdirectory(pjrt)
endif()
