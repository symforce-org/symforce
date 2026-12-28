# Builds only the Caspar CUDA tests (test/caspar_*_cuda_test.cc) from the checked-in generated code,
# without the rest of SymForce. Follows the CUDA part of test/CMakeLists.txt.
cmake_minimum_required(VERSION 3.18)
project(caspar_cuda_tests LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
find_package(CUDAToolkit REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Catch2 3 REQUIRED)

get_filename_component(ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../../.. ABSOLUTE)
set(RUNTIME ${ROOT}/symforce/caspar/source/runtime)
set(DATA ${ROOT}/test/symforce_function_codegen_test_data/symengine)

add_library(caspar_test_runtime STATIC
  ${RUNTIME}/shared_indices.cu ${RUNTIME}/sort_indices.cu ${RUNTIME}/solver_tools.cu)
target_include_directories(caspar_test_runtime PUBLIC ${RUNTIME})
target_link_libraries(caspar_test_runtime PUBLIC CUDA::cudart)

foreach(NAME backend_coverage padding_lane solver tridiagonal)
  set(DIR ${DATA}/symforce_caspar_${NAME}_test)
  if(NAME STREQUAL "padding_lane")
    set(DIR ${DATA}/symforce_caspar_codegen_test)
  endif()
  file(GLOB SOURCES ${DIR}/*.cu ${DIR}/*.cc)
  add_executable(caspar_${NAME}_cuda_test ${ROOT}/test/caspar_${NAME}_cuda_test.cc ${SOURCES})
  target_include_directories(caspar_${NAME}_cuda_test PRIVATE ${DIR} ${DATA})
  target_link_libraries(caspar_${NAME}_cuda_test
    Catch2::Catch2WithMain caspar_test_runtime Eigen3::Eigen)
endforeach()
