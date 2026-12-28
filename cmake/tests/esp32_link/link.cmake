# Link a real, hardware-free firmware example with the installed Arduino-ESP32 SDK.
# Invoke with cmake -D... -P .../link.cmake. Never uploads or connects to a device.
cmake_minimum_required(VERSION 3.20)

if(NOT CONTROL_ESP_TARGET MATCHES "^(esp32|esp32c3)$")
    message(FATAL_ERROR "CONTROL_ESP_TARGET must be esp32 or esp32c3")
endif()
if(NOT ARDUINO_CLI)
    find_program(ARDUINO_CLI NAMES arduino-cli REQUIRED)
endif()
foreach(path IN ITEMS CONTROL_BUILD EIGEN_INCLUDE_DIR)
    if(NOT IS_DIRECTORY "${${path}}")
        message(FATAL_ERROR "Pass -D${path}=<directory>")
    endif()
endforeach()

file(REAL_PATH "${CONTROL_BUILD}" build)
file(REAL_PATH "${EIGEN_INCLUDE_DIR}" eigen)
file(REAL_PATH "${CMAKE_CURRENT_LIST_DIR}/../../../include" headers)
set(archive "${build}/libControlLibrary.a")
if(NOT EXISTS "${archive}" OR NOT EXISTS "${eigen}/Eigen/Core" OR
   NOT EXISTS "${headers}/control_library/modeling.hpp")
    message(FATAL_ERROR "Missing the cross-compiled library, project headers, or Eigen headers")
endif()

set(sketch "${build}/arduino/esp_link")
set(output "${build}/arduino/image")
file(MAKE_DIRECTORY "${sketch}")
file(WRITE "${sketch}/esp_link.ino" "// Link-only test. See smoke.cpp.\n")
configure_file("${CMAKE_CURRENT_LIST_DIR}/smoke.cpp" "${sketch}/smoke.cpp" COPYONLY)
execute_process(COMMAND "${ARDUINO_CLI}" compile -b "esp32:esp32:${CONTROL_ESP_TARGET}"
    --jobs 1 --build-path "${output}"
    --build-property "compiler.cpp.extra_flags=\"-I${headers}\" \"-isystem${eigen}\""
    --build-property "build.extra_libs=\"${archive}\""
    "${sketch}" COMMAND_ERROR_IS_FATAL ANY)
set(firmware "${output}/esp_link.ino.elf")
if(NOT EXISTS "${firmware}")
    message(FATAL_ERROR "Compiler did not produce the expected firmware ELF")
endif()
# Check the linked image, not just the CLI exit code. Both targets use
# little-endian ELF32; e_type=ET_EXEC, e_machine=EM_XTENSA or EM_RISCV.
file(READ "${firmware}" ident LIMIT 6 HEX)
file(READ "${firmware}" target OFFSET 16 LIMIT 4 HEX)
if(NOT ident STREQUAL "7f454c460101" OR
   (CONTROL_ESP_TARGET STREQUAL "esp32" AND NOT target STREQUAL "02005e00") OR
   (CONTROL_ESP_TARGET STREQUAL "esp32c3" AND NOT target STREQUAL "0200f300"))
    message(FATAL_ERROR "Unexpected ELF type or target: ${ident} ${target}")
endif()
file(SHA256 "${firmware}" digest)
message(STATUS "Link-only smoke image: ${firmware}, SHA256 ${digest}")
