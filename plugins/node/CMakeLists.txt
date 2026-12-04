# SPDX-License-Identifier: MIT OR Apache-2.0
# (round 104) the backend "node": the devices of a skein-node (another machine's, or this one's) as devices here; and skein-node, the server
# (tools/skein-node), which runs the stages placed there with the backends of its machine (SKEIN_PLUGIN_PATH there). No dependencies.
add_library(skein-backend-node MODULE client.cpp)
target_link_libraries(skein-backend-node PRIVATE skein pthread)
set_target_properties(skein-backend-node PROPERTIES PREFIX "lib")
add_executable(skein-node ${PROJECT_SOURCE_DIR}/tools/skein-node/node.cpp)
target_include_directories(skein-node PRIVATE ${PROJECT_SOURCE_DIR}/core/include)
target_link_libraries(skein-node PRIVATE skein pthread)
install(TARGETS skein-backend-node LIBRARY DESTINATION ${SKEIN_PLUGIN_DIR})
install(TARGETS skein-node RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
