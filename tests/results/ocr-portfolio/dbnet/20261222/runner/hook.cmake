# Included through CMAKE_PROJECT_crispembed_INCLUDE, so CMakeLists.txt is unchanged.
add_executable(det01-capture EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/capture.cpp)
target_compile_features(det01-capture PRIVATE cxx_std_17)
target_include_directories(det01-capture PRIVATE ${CMAKE_SOURCE_DIR}/ggml/examples)
target_link_libraries(det01-capture PRIVATE crispembed)
