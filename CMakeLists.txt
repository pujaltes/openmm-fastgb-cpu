cmake_minimum_required(VERSION 3.17)
project(FastGB LANGUAGES CXX)

if(NOT (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$"))
  message(FATAL_ERROR
    "openmm-fastgb-cpu requires Linux x86_64 (Linux futex/affinity thread pool and x86-64 AVX-512 kernels).")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Never enable -ffast-math: IEEE-754 exactness is required for cutoff/neck tie-breaks and reference parity.
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

include(CheckCXXCompilerFlag)

# OpenMM discovery: -DOPENMM_DIR -> $OPENMM_DIR -> $CONDA_PREFIX -> $CONDA_ENV -> Python prefix -> standard paths.
set(OPENMM_DIR "" CACHE PATH "OpenMM installation prefix containing include/OpenMM.h and lib/")
set(_openmm_hints)
if(OPENMM_DIR)
  list(APPEND _openmm_hints "${OPENMM_DIR}")
endif()
foreach(_env_var OPENMM_DIR CONDA_PREFIX CONDA_ENV)
  if(DEFINED ENV{${_env_var}} AND NOT "$ENV{${_env_var}}" STREQUAL "")
    list(APPEND _openmm_hints "$ENV{${_env_var}}")
  endif()
endforeach()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
      "import pathlib, sys
hints = [sys.base_prefix, sys.prefix]
try:
    import openmm.version as v
    hints.insert(0, str(pathlib.Path(v.openmm_library_path).resolve().parent))
except Exception:
    pass
print(';'.join(dict.fromkeys(h for h in hints if h)))"
    OUTPUT_VARIABLE _py_hints
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(_py_hints)
    list(APPEND _openmm_hints ${_py_hints})
  endif()
endif()
list(APPEND _openmm_hints /usr/local/openmm /usr/local /usr)

find_path(OPENMM_INCLUDE_DIR
  NAMES OpenMM.h
  HINTS ${_openmm_hints}
  PATH_SUFFIXES include
)
find_path(OPENMM_REF_INCLUDE_DIR
  NAMES ReferencePlatform.h
  HINTS "${OPENMM_INCLUDE_DIR}" ${_openmm_hints}
  PATH_SUFFIXES openmm/reference include/openmm/reference
)
find_library(OPENMM_LIBRARY
  NAMES OpenMM
  HINTS ${_openmm_hints}
  PATH_SUFFIXES lib lib64
)

if(NOT OPENMM_INCLUDE_DIR OR NOT OPENMM_REF_INCLUDE_DIR OR NOT OPENMM_LIBRARY)
  message(FATAL_ERROR
    "Could not locate OpenMM (OpenMM.h, openmm/reference/ReferencePlatform.h, libOpenMM).\n"
    "Pass -DOPENMM_DIR=/path/to/openmm (or export OPENMM_DIR=/path/to/conda_env).\n"
    "Searched: ${_openmm_hints}")
endif()
get_filename_component(OPENMM_LIB_DIR "${OPENMM_LIBRARY}" DIRECTORY)
message(STATUS "Found OpenMM: include=${OPENMM_INCLUDE_DIR} lib=${OPENMM_LIBRARY}")

# AVX-512 flags applied strictly to platforms/fast/src/*.cpp (not baseline TUs or mt/Pool.cpp).
if(NOT DEFINED FASTGB_SIMD_FLAGS OR "${FASTGB_SIMD_FLAGS}" STREQUAL "")
  check_cxx_compiler_flag("-march=x86-64-v4" FASTGB_HAS_X86_64_V4)
  if(NOT FASTGB_HAS_X86_64_V4)
    message(FATAL_ERROR
      "Compiler '${CMAKE_CXX_COMPILER}' does not support -march=x86-64-v4.\n"
      "Use GCC >= 11 or Clang >= 12 (e.g. 'conda install gxx_linux-64' or 'module load gcc').")
  endif()
  check_cxx_compiler_flag("-mtune=sapphirerapids" FASTGB_HAS_MTUNE_SPR)
  if(FASTGB_HAS_MTUNE_SPR)
    set(_default_simd_flags "-march=x86-64-v4 -mtune=sapphirerapids")
  else()
    set(_default_simd_flags "-march=x86-64-v4")
    message(STATUS "Compiler lacks -mtune=sapphirerapids; using -march=x86-64-v4")
  endif()
  set(FASTGB_SIMD_FLAGS "${_default_simd_flags}" CACHE STRING "Compiler flags for AVX-512 kernel sources")
else()
  set(FASTGB_SIMD_FLAGS "${FASTGB_SIMD_FLAGS}" CACHE STRING "Compiler flags for AVX-512 kernel sources")
endif()

check_cxx_compiler_flag("-ffp-contract=off" FASTGB_HAS_NO_FP_CONTRACT)

set(API_SRC
  openmmapi/src/FastBondedForce.cpp
  openmmapi/src/FastGBForce.cpp
  openmmapi/src/FastGBForceImpl.cpp
  serialization/src/FastGBForceProxy.cpp
  serialization/src/FastIntegratorProxy.cpp
)

set(REF_SRC
  platforms/reference/src/BondedKernel.cpp
  platforms/reference/src/FastCommon.cpp
  platforms/reference/src/FastGBEngine.cpp
  platforms/reference/src/FastGBKernelFactory.cpp
  platforms/reference/src/FastLangevinMiddleIntegrator.cpp
  platforms/reference/src/LangevinCore.cpp
  platforms/reference/src/ReferenceGBEngine.cpp
  platforms/reference/src/ScalarGBEngine.cpp
)

# Thread pool compiles with baseline flags: its static object runs at library load on every x86-64 host.
set(MT_SRC
  platforms/fast/src/mt/Pool.cpp
)

# Avx512BornNoNeck.cpp stays a separate TU from Avx512Born.cpp so GCC's per-TU inlining budget stays intact.
set(FAST_SRC
  platforms/fast/src/Avx512Bonded.cpp
  platforms/fast/src/Avx512Born.cpp
  platforms/fast/src/Avx512BornNoNeck.cpp
  platforms/fast/src/Avx512Energy.cpp
  platforms/fast/src/Avx512Engine.cpp
  platforms/fast/src/Avx512Langevin.cpp
  platforms/fast/src/Avx512Pair.cpp
)

add_library(FastGB SHARED ${API_SRC} ${REF_SRC} ${MT_SRC} ${FAST_SRC})

target_include_directories(FastGB PRIVATE
  ${OPENMM_INCLUDE_DIR}
  ${OPENMM_REF_INCLUDE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/openmmapi/include
  ${CMAKE_CURRENT_SOURCE_DIR}/platforms/reference/src
  ${CMAKE_CURRENT_SOURCE_DIR}/platforms/fast/src
)

set_source_files_properties(${FAST_SRC} PROPERTIES COMPILE_FLAGS "${FASTGB_SIMD_FLAGS}")

# ExactGeometry in FastCommon.cpp must reproduce OpenMM Reference double rounding without FMA contraction.
if(FASTGB_HAS_NO_FP_CONTRACT)
  set_source_files_properties(platforms/reference/src/FastCommon.cpp PROPERTIES COMPILE_FLAGS "-ffp-contract=off")
endif()

find_package(Threads REQUIRED)
target_link_libraries(FastGB PRIVATE ${OPENMM_LIBRARY} Threads::Threads)
set_target_properties(FastGB PROPERTIES
  BUILD_RPATH "${OPENMM_LIB_DIR}"
  INSTALL_RPATH "${OPENMM_LIB_DIR}"
)

if(DEFINED SKBUILD)
  install(TARGETS FastGB LIBRARY DESTINATION fastgb)
else()
  install(TARGETS FastGB LIBRARY DESTINATION lib)
  install(DIRECTORY openmmapi/include/ DESTINATION include)
endif()

option(FASTGB_BUILD_TOOLS "Build standalone C++ kernel benchmark (kbench)" OFF)
if(FASTGB_BUILD_TOOLS)
  add_executable(kbench tools/kbench.cpp)
  target_include_directories(kbench PRIVATE
    ${OPENMM_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/openmmapi/include
    ${CMAKE_CURRENT_SOURCE_DIR}/platforms/reference/src
  )
  target_link_libraries(kbench PRIVATE FastGB ${OPENMM_LIBRARY})
  if(EXISTS "${OPENMM_LIB_DIR}/libstdc++.so.6")
    # When OpenMM ships a newer libstdc++ (e.g. conda-forge) than a cluster module GCC, resolve it at link & run time.
    target_link_directories(kbench BEFORE PRIVATE "${OPENMM_LIB_DIR}")
    target_link_options(kbench BEFORE PRIVATE "-Wl,-rpath,${OPENMM_LIB_DIR}" "-Wl,-rpath-link,${OPENMM_LIB_DIR}" "-Wl,--enable-new-dtags")
  endif()
  set_target_properties(kbench PROPERTIES
    BUILD_RPATH "${OPENMM_LIB_DIR};$<TARGET_FILE_DIR:FastGB>"
    INSTALL_RPATH "${OPENMM_LIB_DIR};$ORIGIN/../lib"
  )
endif()
