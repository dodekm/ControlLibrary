# Bare-metal STM32: Cortex-M4F cross-build

This configuration is for a **Cortex-M4 with the FPv4-SP-D16 FPU** and a hard-float ABI. It builds the regular C++17/Eigen library, not a feature-reduced port. Choose a different toolchain for a CPU without this FPU or a firmware image using another ABI. The firmware and all linked libraries must agree on CPU, floating-point calling convention and C++ ABI.

## Build and link from the installed package

Use CMake 3.20+, Ninja, Arm GNU Toolchain (arm-none-eabi-g++, binutils, libstdc++ and newlib), and an Eigen 3.4 installation. Put these tools on PATH and point Eigen3_DIR at the directory containing Eigen3Config.cmake. From the project root, in PowerShell:

~~~powershell
$tc = (Resolve-Path cmake/toolchains/stm32-m4f.cmake).Path
$eigen = 'C:/path/to/share/eigen3/cmake'
$prefix = Join-Path $PWD 'build/m4f-install'

cmake -S . -B build/m4f -G Ninja "-DCMAKE_TOOLCHAIN_FILE=$tc" "-DEigen3_DIR=$eigen" -DCMAKE_BUILD_TYPE=MinSizeRel
cmake --build build/m4f --target ControlLibrary --parallel 2
cmake --install build/m4f --prefix "$prefix"
cmake -S cmake/tests/stm32 -B build/m4f-smoke -G Ninja "-DCMAKE_TOOLCHAIN_FILE=$tc" "-DEigen3_DIR=$eigen" "-DControlLibrary_DIR=$prefix/lib/cmake/ControlLibrary" -DCMAKE_BUILD_TYPE=MinSizeRel
cmake --build build/m4f-smoke
arm-none-eabi-size build/m4f-smoke/stm32_smoke.elf
arm-none-eabi-readelf -h -A build/m4f-smoke/stm32_smoke.elf
~~~

Configure and compile each target in a **fresh build tree**, separate from host builds. Generic cross-builds without an emulator omit the desktop examples and tests by default. Function and data sections let the linker discard unused code. The full static archive size is **not** the amount of flash a particular program will need.

The independent smoke project imports the installed ControlLibrary::ControlLibrary target and umbrella header. It links a discrete thermal model and a sampled proportional controller. The expected temperature after eight steps of the synthetic system is exactly 255/512. The smoke source checks the target ABI at compile time. For a native runtime check, configure that same project without the cross-toolchain file and with a **native** ControlLibrary_DIR, then build it and run `ctest --test-dir <native-smoke-build> --output-on-failure --no-tests=error`.

## What is not established by this check

The ELF uses the toolchain's default linker layout and `nosys.specs` solely for a link check. It is **not a board image**. No STM32 startup, vector table, peripheral configuration or board-specific memory map is provided. For firmware integration supply the board's startup and linker script and a suitable C/C++ runtime, including heap and system-call support. Keep exceptions enabled for the full library. Dynamic Eigen objects, callbacks and standard containers can allocate; the library does not guarantee bounded memory or hard real-time execution. Do not enable fast-math assumptions that remove finite-value checks.

The M4F FPU handles single precision, while this API uses double precision for its dynamic linear algebra. Host execution times cannot be extrapolated to that target. Check stack, heap, linked image size and numerical timing on the intended application and hardware before deployment.
