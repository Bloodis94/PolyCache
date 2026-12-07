cmake_minimum_required(VERSION 3.16)
project(PolyCache CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)

# The cache: KvCacheProvider (src/kv_cache_provider.hpp) and its block-tree implementation.  No engine type, no GPU.
add_library(polycache STATIC src/block_cache.cpp)
target_include_directories(polycache PUBLIC src)
target_link_libraries(polycache PUBLIC Threads::Threads)

enable_testing()
add_executable(block_cache_test tests/block_cache_test.cpp)
target_link_libraries(block_cache_test PRIVATE polycache)
add_test(NAME block_cache_test COMMAND block_cache_test)
add_executable(block_resume_test tests/block_resume_test.cpp)
target_link_libraries(block_resume_test PRIVATE polycache)
add_test(NAME block_resume_test COMMAND block_resume_test)
