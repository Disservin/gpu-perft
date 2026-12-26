cmake_minimum_required(VERSION 3.24)

project(gpu_perft LANGUAGES CXX)

option(GPU_PERFT_CUDA "Build the programs that use the GPU" ON)
option(GPU_PERFT_NATIVE
  "Let the CPU programs use all instructions of this machine" ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

# Estimates totals from random games without the GPU. All sources are compiled
# for each program, because the options of the core differ.
function(add_cpu_estimator name main)
  add_executable(${name} ${main} mcperft/options.cpp
    mcperft/controlled_mean.cpp src/chess.cpp src/cli.cpp)
  target_link_libraries(${name} PRIVATE Threads::Threads)
  target_include_directories(${name} PRIVATE src mcperft)
  target_compile_options(${name} PRIVATE -O3)
  if(GPU_PERFT_NATIVE)
    target_compile_options(${name} PRIVATE -march=native)
  endif()
endfunction()
add_cpu_estimator(mcperft-cpu mcperft/cpu_main.cpp)
# Generates moves with perft/chess.hpp instead.
add_cpu_estimator(mcperft-chess-library mcperft/library_main.cpp)

if(GPU_PERFT_CUDA)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures")
endif()
enable_language(CUDA)

# Everything that the programs share.
add_library(perft-core STATIC
  src/chess.cpp
  src/checkpoint.cpp
  src/cli.cpp
  src/devices.cpp
  src/gpu_perft.cu
  src/node_count.cpp
  src/parts.cpp
  src/perft.cpp
  src/progress.cpp
)
target_link_libraries(perft-core PUBLIC Threads::Threads)
target_include_directories(perft-core PUBLIC src)
target_compile_features(perft-core PUBLIC cxx_std_20 cuda_std_20)
target_compile_options(perft-core PUBLIC -O3)

add_executable(gpu-perft src/main.cpp)
target_link_libraries(gpu-perft PRIVATE perft-core)

# Estimates totals from random games.
add_executable(mcperft mcperft/main.cpp mcperft/options.cpp
  mcperft/controlled_mean.cpp)
target_link_libraries(mcperft PRIVATE perft-core)
endif()

include(CTest)
if(BUILD_TESTING)
  # Checks both leaf counters against ordinary generation on random games.
  add_executable(bulk-test tests/bulk_test.cpp src/chess.cpp)
  target_include_directories(bulk-test PRIVATE src)
  target_compile_options(bulk-test PRIVATE -O2)
  add_test(NAME cpu_bulk_counters COMMAND bulk-test 1000)

  # Checks that dropping useless castling rights does not change perft.
  add_executable(castling-test tests/castling_test.cpp src/chess.cpp)
  target_include_directories(castling-test PRIVATE src)
  target_compile_options(castling-test PRIVATE -O2)
  add_test(NAME cpu_idle_castling_rights COMMAND castling-test 2000)

  add_executable(checkpoint-test
    tests/checkpoint_test.cpp src/checkpoint.cpp src/node_count.cpp)
  target_include_directories(checkpoint-test PRIVATE src)
  add_test(NAME cpu_checkpoint_file
    COMMAND checkpoint-test ${CMAKE_CURRENT_BINARY_DIR}/unit.checkpoint)

  # Checks that pruning by side keys never loses a position.
  add_executable(side-key-test
    tests/side_key_test.cpp src/parts.cpp src/chess.cpp)
  target_include_directories(side-key-test PRIVATE src)
  target_compile_options(side-key-test PRIVATE -O2)
  add_test(NAME cpu_side_keys COMMAND side-key-test 1000)

  add_executable(controlled-mean-test
    tests/controlled_mean_test.cpp mcperft/controlled_mean.cpp)
  target_include_directories(controlled-mean-test PRIVATE mcperft)
  add_test(NAME cpu_controlled_mean COMMAND controlled-mean-test)

  # Checks the counts of both CPU estimators against each other.
  add_executable(cpu-games-test tests/cpu_games_test.cpp src/chess.cpp)
  target_include_directories(cpu-games-test PRIVATE src mcperft)
  target_compile_options(cpu-games-test PRIVATE -O2)
  add_test(NAME cpu_games COMMAND cpu-games-test)

  # The estimates have to be within four standard errors of the known total.
  function(add_estimate_test name program)
    add_test(NAME ${name} COMMAND ${program} --seed 1 ${ARGN})
    set_tests_properties(${name} PROPERTIES
      PASS_REGULAR_EXPRESSION "[(][+-][0-3][.][0-9]+ standard errors[)]")
  endfunction()
  set(small --depth 7 --exact-plies 2 --games 200000)
  add_estimate_test(cpu_estimate_native mcperft-cpu ${small})
  add_estimate_test(cpu_estimate_library mcperft-chess-library ${small})

  # Everything below needs the GPU programs.
  if(NOT GPU_PERFT_CUDA)
    return()
  endif()
  add_estimate_test(cpu_estimate mcperft ${small} --cpu)
  add_estimate_test(gpu_estimate mcperft --depth 10 --games 200000)

  # Runs gpu-perft with the remaining arguments and checks the node count.
  function(add_perft_test name nodes)
    add_test(NAME ${name} COMMAND gpu-perft ${ARGN})
    set_tests_properties(${name} PROPERTIES
      PASS_REGULAR_EXPRESSION "nodes: ${nodes}[^0-9]")
  endfunction()

  set(kiwipete --fen
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
  set(position3 --fen "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1")
  set(start6 119060324)
  set(start7 3195901860)
  set(start8 84998978956)
  set(start9 2439530234167)
  set(start10 69352859712417)
  set(start11 2097651003696806)
  set(kiwipete4 4085603)
  set(kiwipete6 8031647685)

  # Shallow searches forced onto the GPU.
  set(shallow --cpu-fallback-depth 0)
  add_perft_test(gpu_start_total ${start6} --startpos --depth 6 ${shallow})
  add_perft_test(gpu_start_split ${start6}
    --startpos --depth 6 ${shallow} --split)
  add_perft_test(gpu_kiwipete_total ${kiwipete4} ${kiwipete} --depth 4 ${shallow})
  add_perft_test(gpu_kiwipete_split ${kiwipete4}
    ${kiwipete} --depth 4 ${shallow} --split)

  # Every traversal and leaf counter.
  add_perft_test(gpu_depth7_cached ${start7} --startpos --depth 7)
  add_perft_test(gpu_depth7_uncached ${start7} --startpos --depth 7 --no-cache)
  add_perft_test(gpu_depth8 ${start8} --startpos --depth 8)
  add_perft_test(gpu_depth8_standard ${start8} --startpos --depth 8 --no-packed)
  add_perft_test(gpu_depth8_materialize ${start8}
    --startpos --depth 8 --materialize)
  add_perft_test(gpu_depth8_no-leaf-tt ${start8}
    --startpos --depth 8 --no-leaf-tt)
  add_perft_test(gpu_leaf_tt ${start8} --startpos --depth 8 --leaf-tt)
  add_perft_test(gpu_leaf_tt_kiwipete ${kiwipete6}
    ${kiwipete} --depth 6 --leaf-tt)
  add_perft_test(gpu_pos3_uncached 860322602309
    ${position3} --depth 10 --no-cache)
  add_perft_test(raw_start_queue_batches ${start8}
    --startpos --depth 8 --no-cache)
  add_perft_test(raw_start_packed ${start7} --startpos --depth 7 --no-cache)
  add_perft_test(raw_start_classic ${start7}
    --startpos --depth 7 --no-cache --classic-count)
  add_perft_test(raw_kiwi_packed ${kiwipete6} ${kiwipete} --depth 6 --no-cache)
  add_perft_test(raw_kiwi_classic ${kiwipete6}
    ${kiwipete} --depth 6 --no-cache --classic-count)
  # Exceeds one batch of the shared table and uses large path weights.
  add_perft_test(gpu_depth10 ${start10} --startpos --depth 10)

  # Divides a search into parts, then reads the total back from the file.
  set(checkpoint ${CMAKE_CURRENT_BINARY_DIR}/start10.checkpoint)
  add_test(NAME checkpoint_reset COMMAND ${CMAKE_COMMAND} -E rm -f ${checkpoint})
  add_perft_test(checkpoint_parts ${start10}
    --startpos --depth 10 --gpus 0,0 --checkpoint ${checkpoint})
  add_perft_test(checkpoint_finished ${start10}
    --startpos --depth 10 --checkpoint ${checkpoint})
  set_tests_properties(checkpoint_reset PROPERTIES FIXTURES_SETUP reset)
  set_tests_properties(checkpoint_parts PROPERTIES
    FIXTURES_REQUIRED reset FIXTURES_SETUP finished)
  set_tests_properties(checkpoint_finished PROPERTIES
    FIXTURES_REQUIRED finished)

  # Planned parts, searched in two halves that are then combined.
  set(planned --startpos --depth 11 --plan)
  set(half ${CMAKE_CURRENT_BINARY_DIR}/start11)
  add_test(NAME plan_reset
    COMMAND ${CMAKE_COMMAND} -E rm -f ${half}.first ${half}.second)
  add_test(NAME plan_first COMMAND gpu-perft ${planned}
    --checkpoint ${half}.first --part-range 0)
  add_perft_test(plan_import ${start11} ${planned}
    --checkpoint ${half}.second --import ${half}.first)
  set_tests_properties(plan_reset PROPERTIES FIXTURES_SETUP plan_clean)
  set_tests_properties(plan_first PROPERTIES
    FIXTURES_REQUIRED plan_clean FIXTURES_SETUP plan_half
    PASS_REGULAR_EXPRESSION "incomplete: 1 of")
  set_tests_properties(plan_import PROPERTIES FIXTURES_REQUIRED plan_half)
  add_perft_test(plan_kiwipete 15493944087984 ${kiwipete} --depth 8 --plan)
  add_perft_test(plan_position3 14621463323674 ${position3} --depth 11 --plan)
  # So little memory for each worker that overlapping tables overflow.
  add_perft_test(plan_overflow ${start11} ${planned}
    --gpus 0,0,0,0 --timing)

  # Several workers on one device take the same path as several devices.
  set(workers --startpos --gpus 0,0,0)
  add_perft_test(multi_gpu_cached ${start9} ${workers} --depth 9)
  add_perft_test(multi_gpu_partitioned ${start10} ${workers} --depth 10)
  add_perft_test(multi_gpu_uncached ${start8} ${workers} --depth 8 --no-cache)
  add_perft_test(multi_gpu_split ${start7} ${workers} --depth 7 --split)
endif()
