cmake_minimum_required(VERSION 3.20)
project(ControlLibraryDocumentation LANGUAGES NONE)

find_package(Doxygen 1.9.4 REQUIRED)
get_filename_component(CONTROLLIBRARY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
configure_file(Doxyfile.in "${CMAKE_CURRENT_BINARY_DIR}/Doxyfile" @ONLY)

add_custom_target(docs
    COMMAND Doxygen::doxygen "${CMAKE_CURRENT_BINARY_DIR}/Doxyfile"
    COMMAND "${CMAKE_COMMAND}"
        "-DSOURCE_DIR=${CONTROLLIBRARY_ROOT}" "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/VerifyReference.cmake"
    WORKING_DIRECTORY "${CONTROLLIBRARY_ROOT}"
    COMMENT "Generating the ControlLibrary API reference"
    VERBATIM USES_TERMINAL
)
