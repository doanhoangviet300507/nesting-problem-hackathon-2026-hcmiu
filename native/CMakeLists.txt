cmake_minimum_required(VERSION 3.16)
project(nesting_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(_native SHARED bindings.cpp)
set_target_properties(_native PROPERTIES
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/../solver"
)
if(MSVC)
    target_compile_options(_native PRIVATE /O2)
else()
    target_compile_options(_native PRIVATE -O3 -ffast-math -fno-finite-math-only)
endif()
