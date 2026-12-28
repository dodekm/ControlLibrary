cmake_minimum_required(VERSION 3.20)
project(ControlLibraryStm32Smoke LANGUAGES CXX)

find_package(ControlLibrary CONFIG REQUIRED)
add_executable(stm32_smoke smoke.cpp)
target_link_libraries(stm32_smoke PRIVATE ControlLibrary::ControlLibrary)

if(CMAKE_CROSSCOMPILING)
    target_compile_definitions(stm32_smoke PRIVATE CONTROLLIBRARY_CHECK_M4F)
    # This is a link check, not board startup or a flashable application.
    target_link_options(stm32_smoke PRIVATE --specs=nosys.specs "-Wl,-Map=stm32_smoke.map")
    set_target_properties(stm32_smoke PROPERTIES SUFFIX ".elf")
else()
    enable_testing()
    add_test(NAME stm32_smoke_native COMMAND stm32_smoke)
endif()
