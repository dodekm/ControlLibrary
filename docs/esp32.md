# ESP32 cross-build and link test

This is a **static-library and firmware-link** check, not a demonstration of
hardware timing or available working memory. Classic ESP32 is Xtensa;
ESP32-C3 is 32-bit RISC-V. Neither target uses an Arm compiler.

## Toolchain and build

Use CMake 3.20+, Ninja, Eigen 3.4 headers and the corresponding Espressif
GCC binaries. The toolchain accepts these exact targets and drivers:

| CONTROL_ESP_TARGET | C++ compiler | Arduino-ESP32 package directory |
| --- | --- | --- |
| `esp32` | `xtensa-esp32-elf-g++` | `tools/esp-x32/2601/bin` |
| `esp32c3` | `riscv32-esp-elf-g++` | `tools/esp-rv32/2601/bin` |

The commands below are PowerShell from the source root. The example uses
Arduino-ESP32 3.3.12 with GCC 14.2.0 and Espressif's IDF 5.5.5 SDK. Adjust
the installed paths, including `Eigen3_DIR` (which must contain
`Eigen3Config.cmake`) and `EIGEN_INCLUDE_DIR` (which must contain `Eigen/Core`).
Always use separate build trees for the two architectures.

```powershell
$tools = "$env:LOCALAPPDATA/Arduino15/packages/esp32/tools"
$eigen = "C:/path/to/eigen-prefix"
$cli = "C:/Program Files/Arduino IDE/resources/app/lib/backend/resources/arduino-cli.exe"
foreach ($t in "esp32", "esp32c3") {
    $arch = if ($t -eq "esp32") { "esp-x32" } else { "esp-rv32" }
    $out = "build/$t"
    cmake -S . -B $out -G Ninja -DCMAKE_BUILD_TYPE=MinSizeRel `
        "-DCMAKE_TOOLCHAIN_FILE=$PWD/cmake/toolchains/esp32-gcc.cmake" `
        "-DCONTROL_ESP_TARGET=$t" "-DCONTROL_ESP_BIN=$tools/$arch/2601/bin" `
        "-DEigen3_DIR=$eigen/share/eigen3/cmake"
    if ($LASTEXITCODE) { throw "Cross configuration failed: $t" }
    cmake --build $out --target ControlLibrary --parallel 2
    if ($LASTEXITCODE) { throw "Cross build failed: $t" }
    cmake "-DARDUINO_CLI=$cli" "-DCONTROL_BUILD=$out" `
        "-DCONTROL_ESP_TARGET=$t" "-DEIGEN_INCLUDE_DIR=$eigen/include/eigen3" `
        -P cmake/tests/esp32_link/link.cmake
    if ($LASTEXITCODE) { throw "Firmware link failed: $t" }
}
```

The first two commands build the entire static archive. The optional third
step runs Arduino CLI **compile only**, with no serial port or upload. A
minimal sketch calls the actual discrete state-space `step` function from
the archive. Its scalar example has `A=0.5, B=1, x=2, u=3`, so the expected
next state is 4. The script checks the linked ELF32 executable's target.
Link-time section garbage collection retains only referenced code. The ELF
size is **not** the footprint of every possible ControlLibrary algorithm.
The link check is not execution of the ELF or a native `idf.py` project.

## Compatibility limits

- Keep position-independent code off for a generic bare-metal build. The
  ESP32-C3 SDK linker can reject code that requires a discarded `.got.plt`
  section. The toolchain sets the processor options and uses a static
  try-compile, so the compiler probe needs no startup image or host executable.
- The full library uses exceptions, standard containers, dynamic Eigen
  matrices and double precision. Match the application's C++ ABI and Eigen
  configuration. For a standalone ESP-IDF project, enable
  [C++ exceptions](https://docs.espressif.com/projects/esp-idf/en/v5.5.5/esp32/api-guides/cplusplus.html#exception-handling)
  and provide the normal Espressif runtime. A library compiled with exceptions
  does not add exception support to a firmware SDK that lacks it.
- Budget stack, heap and flash for each selected algorithm and matrix size.
  Measure the application on the intended board before making real-time
  claims; do not rely on the linker's static-data totals as peak usage.
