cmake_minimum_required(VERSION 3.20)
project(frenet_planner LANGUAGES CXX)

option(FRENET_BUILD_PYTHON "Build the _frenet_planner nanobind module" ON)
option(FRENET_BUILD_TESTS "Build the C++ smoke test" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Single-config generators only; with Visual Studio pass `--config Release`.
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Optimization is limited to release builds because MSVC rejects /O2 with /RTC1.
if(MSVC)
  set(FRENET_WARNINGS /W4 /permissive-)
  set(FRENET_OPTIMIZE /O2)
else()
  set(FRENET_WARNINGS -Wall -Wextra -Wpedantic)
  set(FRENET_OPTIMIZE -O3)
endif()

add_library(frenet_core STATIC src/frenet_planner.cpp)
target_include_directories(frenet_core PUBLIC include)
set_target_properties(frenet_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(frenet_core PRIVATE
  ${FRENET_WARNINGS} "$<$<CONFIG:Release,RelWithDebInfo>:${FRENET_OPTIMIZE}>")

if(FRENET_BUILD_PYTHON)
  find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
  # Ask the active interpreter where nanobind lives (pip install nanobind).
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_ROOT
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_package(nanobind CONFIG REQUIRED)

  nanobind_add_module(_frenet_planner NB_STATIC src/bindings.cpp)
  target_link_libraries(_frenet_planner PRIVATE frenet_core)
  target_compile_options(_frenet_planner PRIVATE ${FRENET_WARNINGS})
endif()

if(FRENET_BUILD_TESTS)
  enable_testing()
  add_executable(frenet_smoke_test tests/smoke_test.cpp)
  target_link_libraries(frenet_smoke_test PRIVATE frenet_core)
  target_compile_options(frenet_smoke_test PRIVATE ${FRENET_WARNINGS})
  add_test(NAME frenet_smoke_test COMMAND frenet_smoke_test)
endif()
