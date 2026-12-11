include("${CMAKE_CURRENT_LIST_DIR}/build-info.cmake")
configure_file("${CMAKE_CURRENT_LIST_DIR}/../common/build-info.cpp.in" "${BUILD_INFO_OUTPUT}" @ONLY)
