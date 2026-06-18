cmake_minimum_required(VERSION 3.24)

project(gpu_perft LANGUAGES CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures")
endif()

add_executable(gpu-perft
  src/main.cpp
  src/chess.cpp
  src/chess_sliders.cpp
  src/perft.cpp
  src/gpu_perft.cu
)

target_include_directories(gpu-perft PRIVATE src)
target_compile_features(gpu-perft PRIVATE cxx_std_20 cuda_std_20)
set_target_properties(gpu-perft PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

target_compile_options(gpu-perft PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)
