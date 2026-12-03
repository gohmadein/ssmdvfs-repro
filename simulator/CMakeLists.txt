cmake_minimum_required(VERSION 3.14)
project(ssmdvfs_simulator_modules LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(test_ssmdvfs_engine src/test_engine.cpp)
target_include_directories(test_ssmdvfs_engine PRIVATE include gpgpusim_hooks)

enable_testing()
add_test(NAME ssmdvfs_cpp_unit_test COMMAND test_ssmdvfs_engine)
