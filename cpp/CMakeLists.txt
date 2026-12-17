cmake_minimum_required(VERSION 3.18)
project(gasyolo CXX)
set(CMAKE_CXX_STANDARD 17)

# Folder of an unpacked ONNX Runtime release (it holds include/ and lib/). For the GPU use the GPU release,
# e.g. onnxruntime-win-x64-gpu-1.32.0 (needs CUDA and cuDNN); the CPU release onnxruntime-win-x64-1.32.0 runs on the CPU.
set(ONNXRUNTIME_DIR "" CACHE PATH "Unpacked ONNX Runtime release")
find_library(ONNXRUNTIME_LIB onnxruntime PATHS "${ONNXRUNTIME_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

add_executable(gasyolo main.cpp)
target_include_directories(gasyolo PRIVATE "${ONNXRUNTIME_DIR}/include")
target_link_libraries(gasyolo PRIVATE "${ONNXRUNTIME_LIB}" ${OpenCV_LIBS})

if(WIN32)  # the program needs the ONNX Runtime DLLs next to it (onnxruntime_providers_cuda.dll only in the GPU release)
  file(GLOB ORT_DLLS "${ONNXRUNTIME_DIR}/lib/onnxruntime*.dll")
  add_custom_command(TARGET gasyolo POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
                     ${ORT_DLLS} "$<TARGET_FILE_DIR:gasyolo>")
endif()
