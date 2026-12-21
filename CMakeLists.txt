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

find_package(Threads REQUIRED)
target_link_libraries(gpu-perft PRIVATE Threads::Threads)
target_include_directories(gpu-perft PRIVATE src)
target_compile_features(gpu-perft PRIVATE cxx_std_20 cuda_std_20)

target_compile_options(gpu-perft PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)

include(CTest)
if(BUILD_TESTING)
  add_test(NAME gpu_pos3_uncached COMMAND gpu-perft --depth 10 --no-cache
    --fen "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1")
  set_tests_properties(gpu_pos3_uncached PROPERTIES PASS_REGULAR_EXPRESSION "nodes: 860322602309[^0-9]")
  add_test(NAME gpu_leaf_tt COMMAND gpu-perft --startpos --depth 8 --leaf-tt)
  set_tests_properties(gpu_leaf_tt PROPERTIES PASS_REGULAR_EXPRESSION "nodes: 84998978956[^0-9]")
  add_test(NAME gpu_leaf_tt_kiwipete COMMAND gpu-perft --depth 6 --leaf-tt
    --fen "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
  set_tests_properties(gpu_leaf_tt_kiwipete PROPERTIES PASS_REGULAR_EXPRESSION "nodes: 8031647685[^0-9]")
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

if(BUILD_TESTING)
  add_test(NAME raw_start_queue_batches COMMAND gpu-perft --startpos --depth 8 --no-cache)
  set_tests_properties(raw_start_queue_batches PROPERTIES PASS_REGULAR_EXPRESSION "nodes: 84998978956[^0-9]")
  foreach(counter IN ITEMS packed classic)
    set(options "")
    if(counter STREQUAL "classic")
      set(options --classic-count)
    endif()
    add_test(NAME raw_start_${counter} COMMAND gpu-perft --startpos
      --depth 7 --no-cache ${options})
    set_tests_properties(raw_start_${counter} PROPERTIES PASS_REGULAR_EXPRESSION "nodes: 3195901860[^0-9]")
    add_test(NAME raw_kiwi_${counter} COMMAND gpu-perft --depth 6 --no-cache ${options}
      --fen "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
    set_tests_properties(raw_kiwi_${counter} PROPERTIES PASS_REGULAR_EXPRESSION "nodes: 8031647685[^0-9]")
  endforeach()
endif()

if(BUILD_TESTING)
  # Checks both leaf counters against ordinary generation on random games.
  add_executable(bulk-test tests/bulk_test.cpp src/chess.cpp src/chess_sliders.cpp)
  target_include_directories(bulk-test PRIVATE src)
  target_compile_options(bulk-test PRIVATE -O2)
  add_test(NAME cpu_bulk_counters COMMAND bulk-test 1000)
  foreach(mode IN ITEMS materialize no-leaf-tt)
    add_test(NAME gpu_depth8_${mode} COMMAND gpu-perft --startpos --depth 8 --${mode})
    set_tests_properties(gpu_depth8_${mode} PROPERTIES PASS_REGULAR_EXPRESSION "nodes: 84998978956[^0-9]")
  endforeach()
  # Exceeds one batch of the shared table and uses large path weights.
  add_test(NAME gpu_depth10 COMMAND gpu-perft --startpos --depth 10)
  set_tests_properties(gpu_depth10 PROPERTIES PASS_REGULAR_EXPRESSION "nodes: 69352859712417[^0-9]")
endif()

if(BUILD_TESTING)
  # Several workers on one device take the same path as several devices.
  set(multi_cached --depth 9)
  set(multi_partitioned --depth 10)
  set(multi_uncached --depth 8 --no-cache)
  set(multi_split --depth 7 --split)
  set(multi_cached_nodes 2439530234167)
  set(multi_partitioned_nodes 69352859712417)
  set(multi_uncached_nodes 84998978956)
  set(multi_split_nodes 3195901860)
  foreach(mode IN ITEMS cached partitioned uncached split)
    add_test(NAME multi_gpu_${mode} COMMAND gpu-perft --startpos --gpus 0,0,0 ${multi_${mode}})
    set_tests_properties(multi_gpu_${mode} PROPERTIES PASS_REGULAR_EXPRESSION "nodes: ${multi_${mode}_nodes}[^0-9]")
  endforeach()
endif()
