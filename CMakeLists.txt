cmake_minimum_required(VERSION 3.16)
project(PolyCache LANGUAGES CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(_polycache_top_level ON)
else()
  set(_polycache_top_level OFF)
endif()
option(POLYCACHE_BUILD_TESTS "Build the GPU-free tests and register them with ctest" ${_polycache_top_level})
option(POLYCACHE_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(POLYCACHE_TSAN "Build with ThreadSanitizer" OFF)
if(POLYCACHE_SANITIZE AND POLYCACHE_TSAN)
  message(FATAL_ERROR "POLYCACHE_SANITIZE and POLYCACHE_TSAN exclude each other: configure two build directories")
endif()

# The cache: KvCacheProvider (src/kv_cache_provider.hpp), its block-tree implementation (src/block_cache.*) and the
# engine-side resume logic (src/block_resume.hpp, header only).  No engine type, no GPU.
add_library(polycache STATIC src/block_cache.cpp)
target_include_directories(polycache PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(polycache PUBLIC cxx_std_17)
target_link_libraries(polycache PUBLIC Threads::Threads)

# Sanitizer flags are PUBLIC: every target linking polycache is instrumented and linked with the same runtime.
if(POLYCACHE_SANITIZE)
  set(_polycache_san -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
elseif(POLYCACHE_TSAN)
  set(_polycache_san -fsanitize=thread -fno-omit-frame-pointer)
endif()
if(_polycache_san)
  target_compile_options(polycache PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:${_polycache_san};-g>")
  target_link_options(polycache PUBLIC ${_polycache_san})
endif()

if(POLYCACHE_BUILD_TESTS)
  enable_testing()
  # Each test empties the directory it is given, at its start and at its end.
  foreach(_t block_cache_test block_resume_test)
    add_executable(${_t} tests/${_t}.cpp)
    target_link_libraries(${_t} PRIVATE polycache)
    add_test(NAME ${_t} COMMAND ${_t} ${CMAKE_CURRENT_BINARY_DIR}/test-data/${_t})
  endforeach()
endif()
