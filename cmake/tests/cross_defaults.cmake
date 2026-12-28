cmake_minimum_required(VERSION 3.20)

# Use the host compiler with CMake's Generic system to verify the cross-build
# defaults. This is a configure regression, not evidence of an MCU build.
set(build_dir "${BINARY_ROOT}/generic-cross")
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${SOURCE_DIR}" -B "${build_dir}"
    -G "${GENERATOR}" "-DCMAKE_CXX_COMPILER=${CXX}" "-DCMAKE_MAKE_PROGRAM=${MAKE_PROGRAM}"
    "-DEigen3_DIR=${EIGEN_DIR}" -DCMAKE_SYSTEM_NAME=Generic
    -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    -UCONTROLLIBRARY_POSITION_INDEPENDENT_CODE -UCONTROLLIBRARY_BUILD_EXAMPLES
    COMMAND_ERROR_IS_FATAL ANY)
file(READ "${build_dir}/CMakeCache.txt" cache)
foreach(option IN ITEMS CONTROLLIBRARY_POSITION_INDEPENDENT_CODE CONTROLLIBRARY_BUILD_EXAMPLES)
    if(NOT cache MATCHES "(^|\n)${option}:BOOL=OFF(\r?\n|$)")
        message(FATAL_ERROR "${option} must default to OFF in a Generic cross-build")
    endif()
endforeach()
file(READ "${build_dir}/compile_commands.json" commands)
string(JSON count LENGTH "${commands}")
if(count LESS 1)
    message(FATAL_ERROR "Generic defaults must compile the library")
endif()
math(EXPR last "${count} - 1")
set(saw_library FALSE)
foreach(i RANGE 0 "${last}")
    string(JSON source_file GET "${commands}" "${i}" file)
    file(TO_CMAKE_PATH "${source_file}" source_file)
    file(RELATIVE_PATH relative "${SOURCE_DIR}" "${source_file}")
    if(relative MATCHES "^(tests|examples)/")
        message(FATAL_ERROR "Generic defaults built a host executable: ${relative}")
    elseif(relative STREQUAL "src/modeling.cpp")
        set(saw_library TRUE)
    endif()
endforeach()
if(NOT saw_library)
    message(FATAL_ERROR "Generic defaults omitted the library")
endif()
if(EXISTS "${build_dir}/CTestTestfile.cmake")
    file(READ "${build_dir}/CTestTestfile.cmake" ctest_input)
    if(ctest_input MATCHES "add_test\\(")
        message(FATAL_ERROR "Non-emulated MCU executables must not enter host CTest")
    endif()
endif()

# A toolchain or consumer can opt back into PIC; this check does not require
# the host compiler to support the Generic platform's shared-library flags.
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${SOURCE_DIR}" -B "${build_dir}"
    -DCONTROLLIBRARY_POSITION_INDEPENDENT_CODE=ON COMMAND_ERROR_IS_FATAL ANY)
file(READ "${build_dir}/CMakeCache.txt" cache)
if(NOT cache MATCHES "(^|\n)CONTROLLIBRARY_POSITION_INDEPENDENT_CODE:BOOL=ON(\r?\n|$)")
    message(FATAL_ERROR "Explicit PIC override did not reach the cross-build")
endif()
