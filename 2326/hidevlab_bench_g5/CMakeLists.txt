cmake_minimum_required(VERSION 3.16)
project(bench_layer_norm_v3 CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2")

set(OPP_ROOT "" CACHE PATH "Built layer_norm_v3_custom operator package path")
if(NOT OPP_ROOT)
    message(FATAL_ERROR "Please pass -DOPP_ROOT=<code_dir>/build/packages/vendors/layer_norm_v3_custom")
endif()

find_path(OP_INCLUDE aclnn_layer_norm_v3.h PATHS "${OPP_ROOT}/op_api/include" NO_DEFAULT_PATH REQUIRED)
find_library(OP_LIBRARY cust_opapi PATHS "${OPP_ROOT}/op_api/lib" NO_DEFAULT_PATH REQUIRED)

add_executable(bench_2326 bench_2326.cpp)
target_include_directories(bench_2326 PRIVATE "${OP_INCLUDE}" "$ENV{ASCEND_HOME_PATH}/include")
target_link_libraries(bench_2326 PRIVATE
    "${OP_LIBRARY}"
    "$ENV{ASCEND_HOME_PATH}/lib64/libascendcl.so"
    "$ENV{ASCEND_HOME_PATH}/lib64/libnnopbase.so"
)
