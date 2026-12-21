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

include(CTest)
if(BUILD_TESTING)
  add_test(NAME gpu_depth8 COMMAND gpu-perft --startpos --depth 8)
  add_test(NAME gpu_depth8_standard COMMAND gpu-perft --startpos --depth 8 --no-packed)
  set_tests_properties(gpu_depth8 gpu_depth8_standard PROPERTIES PASS_REGULAR_EXPRESSION "nodes: 84998978956[^0-9]")
  foreach(mode IN ITEMS total split)
    set(options "")
    if(mode STREQUAL "split")
      set(options --split)
    endif()
    add_test(NAME gpu_start_${mode} COMMAND gpu-perft --startpos
      --depth 6 --cpu-fallback-depth 0 ${options})
    set_tests_properties(gpu_start_${mode} PROPERTIES PASS_REGULAR_EXPRESSION "nodes: 119060324[^0-9]")
    add_test(NAME gpu_kiwipete_${mode} COMMAND gpu-perft
      --fen "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
      --depth 4 --cpu-fallback-depth 0 ${options})
    set_tests_properties(gpu_kiwipete_${mode} PROPERTIES PASS_REGULAR_EXPRESSION "nodes: 4085603[^0-9]")
  endforeach()
  foreach(mode IN ITEMS cached uncached)
    set(options "")
    if(mode STREQUAL "uncached")
      set(options --no-cache)
    endif()
    add_test(NAME gpu_depth7_${mode} COMMAND gpu-perft --startpos --depth 7 ${options})
    set_tests_properties(gpu_depth7_${mode} PROPERTIES PASS_REGULAR_EXPRESSION "nodes: 3195901860[^0-9]")
  endforeach()
endif()
