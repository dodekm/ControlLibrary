# Bare-metal Arm GNU toolchain for STM32 parts with a Cortex-M4F.
# Configure in a fresh build directory. This selects the CPU and ABI only:
# the final firmware supplies startup, board linker script and system calls.
set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR arm)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
find_program(CMAKE_CXX_COMPILER NAMES arm-none-eabi-g++ REQUIRED)

set(CMAKE_CXX_FLAGS_INIT
    "-mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -ffunction-sections -fdata-sections")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-Wl,--gc-sections")
