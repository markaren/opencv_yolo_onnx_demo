cmake_minimum_required(VERSION 4.1)
project(onnx_demo)

set(CMAKE_CXX_STANDARD 20)

find_package(OpenCV REQUIRED)

add_executable(onnx_demo main.cpp)
target_link_libraries(onnx_demo PRIVATE ${OpenCV_LIBS})

file(COPY "data/" DESTINATION "${CMAKE_BINARY_DIR}/data")
