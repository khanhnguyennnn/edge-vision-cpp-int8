cmake_minimum_required(VERSION 3.16)
project(edge_vision_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Đường dẫn thư viện ONNX Runtime (giải nén từ gói NuGet)
set(ONNXRUNTIME_DIR "D:/libs/onnxruntime" CACHE PATH "Path to ONNX Runtime directory")

find_package(OpenCV REQUIRED)

set(ORT_INCLUDE_DIR "${ONNXRUNTIME_DIR}/build/native/include")
set(ORT_LIB_DIR "${ONNXRUNTIME_DIR}/runtimes/win-x64/native")

add_executable(edge_vision
    src/main.cpp
    src/detector.cpp
)

target_include_directories(edge_vision PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${ORT_INCLUDE_DIR}
)

target_link_libraries(edge_vision PRIVATE
    ${OpenCV_LIBS}
    "${ORT_LIB_DIR}/onnxruntime.lib"
)

# Tự động copy onnxruntime.dll vào thư mục chứa file .exe sau khi build
add_custom_command(TARGET edge_vision POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${ORT_LIB_DIR}/onnxruntime.dll"
    $<TARGET_FILE_DIR:edge_vision>
)