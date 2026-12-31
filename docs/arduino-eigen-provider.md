# ControlLibrary Arduino and Eigen provider

For the textbook chapter *Embedded Arduino profiles*, see `handbook/chapters/arduino-embedded-profile/standalone.tex` in the source checkout or source distribution. The historical 51 successful stock compile/link results and resource profiles describe the exact 0.2.0 package; they are not physical execution or whole-library availability claims.

ControlLibrary's Arduino work preserves the existing Eigen-based numerical API. The source recipes use genuine pinned upstream Eigen 3.4.1, with explicit target-profile boundaries, not a replacement matrix type. The source checkout does not contain a vendored upstream Eigen tree; the generated ZIP contains the selected original upstream header/signature files and required external adapters.

## Canonical ControlLibrary Arduino 0.2.0

**Recommended package:** the exact self-contained `ControlLibrary-0.2.0-source-candidate.zip` (library and installed folder `ControlLibrary`, version `0.2.0`, SHA-256 `46ba6b445dfb632b4962e93b90cf023e4c0470f76dd07d4e69bc1f3db38901ca`, 2,247,298 bytes). It has one primary include, `ControlLibrary.h`, 670 archive files and 17 examples. All 530 original pinned Eigen header/signature files are unchanged, including the supported and unsupported header trees. The archive's original development README/provenance predates the subsequent native compile matrix; its bytes remain immutable and the verified scope below is newer.

### Install and verify

1. If the previous `ControlLibrary AVR Experimental` 0.1.0 is installed, keep its original ZIP and any edited examples outside the Arduino libraries folder. Find the **Sketchbook location** in IDE Preferences, close the IDE, and move only the verified `<Sketchbook>/libraries/ControlLibrary_AVR_Experimental` folder outside `libraries` after checking `library.properties` name and version. Do not merely rename it inside `libraries`. If a different `ControlLibrary` folder already exists, preserve its edits and identify it before changing anything.
2. Open Arduino IDE, choose **Sketch > Include Library > Add .ZIP Library...**, and select only the canonical new ZIP. Select one supported test board from the table below and open **File > Examples > ControlLibrary > PortableControlSmoke**.
3. Click **Verify**, not Upload. This compile/link smoke is intentionally silent and requires no connected board. The actual supplied examples use the single main include:

   ```cpp
   #include <ControlLibrary.h>
   ```

The example shows the active `control_library::arduino_profile::profile_consistent()` check. Use the same profile in every C++ translation unit; do not add a different Eigen provider. `HeaterPid` and `HysteresisTemperature` are simulated examples designed to print values through Serial at 115200 baud if executed; they do not operate physical actuators. `ScalarSignalEstimation` and other silent smoke examples expose debugger-visible results. No target execution is claimed here.

These steps follow the [official Arduino install guide](https://support.arduino.cc/hc/en-us/articles/5145457742236-Install-libraries-in-the-Arduino-IDE), [find the sketchbook](https://support.arduino.cc/hc/en-us/articles/4412950938514-Open-the-Sketchbook-folder), and [remove a library](https://support.arduino.cc/hc/en-us/articles/360016077340-Uninstall-libraries-from-Arduino-IDE). A graphical Windows IDE run has not yet been independently verified.

### Verified stock board matrix

Actual official Arduino CLI 1.6.1 on Linux in a private installation: all 670 installed source files were verified before/after builds. All 17 examples compiled and linked on each of the three exact board/core configurations, with ordinary stock commands, no manual compiler flags or library override.

| Arduino board | Core / FQBN | Compile/link | Largest example program bytes | Largest example static SRAM bytes |
| --- | --- | ---: | ---: | ---: |
| Arduino Uno | AVR 1.8.8; `arduino:avr:uno` | 17/17 | 20,520 | 285 |
| Nucleo-64, Nucleo F446RE | STM32 3.1.0; `STMicroelectronics:stm32:Nucleo_64:pnum=NUCLEO_F446RE` | 17/17 | 17,700 | 1,320 |
| ESP32 Dev Module | ESP32 3.3.12; `esp32:esp32:esp32` | 17/17 | 280,088 | 22,308 |

**51/51 successful compile/link checks**, with independent native dependency/image review. The exact measured per-example values and receipt digests are distributed as a path-free machine-readable source record in `arduino/control-library/validation-matrix.json`. An additional old-first coexistence check on Uno selected the canonical 0.2.0 library and did not use the old provider; the smoke ELF/HEX matched the canonical-only build exactly (3,058 program bytes, 23 static SRAM bytes). This is not a general side-by-side support promise. The normal workflow installs only one ControlLibrary package.

Static SRAM excludes stack and heap peaks. Compile/link does not certify target execution, numerical known answers, timing, physical operation, or arbitrary other board/core combinations. The `architectures` metadata is not a support certificate. No automatic upload or Arduino Library Manager release is implied.

### Available APIs and expansion scope

- Common portable scalar APIs: sampled PID, hysteresis relay, clamp, dead zone, slew-rate limit, first-order lowpass, fixed moving average, running moments and scalar Kalman.
- Common genuine Eigen fixed APIs: state-space step/output, observer and feedback, finite-horizon Gramians, Krylov matrices/rank, a fixed LQR backward step and bounded runtime-shape storage. The main header transitively imports Eigen Core, LU and Cholesky; additional original module headers remain bundled.
- The actual compiler selects the external stock-AVR ABI compatibility or native standard-library route. The native route does not impose the AVR no-malloc or stack-allocation policy. Original QR, SVD, eigensolvers, sparse, geometry and other headers need module/target-specific build, resource and numerical checks; external-backend adapters can require their own dependencies. Source availability is not proof of unrestricted execution.
- The full desktop C++17 ControlLibrary API is not yet packaged for Arduino. Native full-method coverage remains an expansion goal, preserving algorithms and explicit error semantics. In particular, stock STM32 uses C++17 but disables exceptions/RTTI; porting desktop algorithms requires explicit status/error handling rather than discarding features or silently converting failures.

### Rollback

Close Arduino IDE, preserve your edits, verify `<Sketchbook>/libraries/ControlLibrary/library.properties` identifies ControlLibrary 0.2.0, and move only that folder outside the sketchbook's `libraries` directory. Restore your saved `ControlLibrary_AVR_Experimental` folder **or** install the exact old 0.1.0 ZIP (not both). Its SHA-256 is `d74a36db098bf8d9dba5a2c10f42fe158c8cad9ac85e6f8895707d8ef9868766`. Restart Arduino IDE, choose the previously used compatible board, and Verify the old example. Do not remove board platforms or unrelated third-party libraries. These are reversible manual steps; your particular graphical IDE rollback remains a separate test.

### Reproduce the exact canonical ZIP from source

The canonical recipe is `arduino/control-library/generate.py`. See that source directory's README and `canonical.lock.json` for the four-step, two-compression-runtime reconstruction from pinned upstream files and exact predecessor ZIPs. The AVR predecessor and canonical final generation use Python 3.12.14/zlib 1.3.2; the exact historical modern provider uses Python 3.14.7/zlib-ng 1.3.1. All four archive hashes have been actually regenerated on those legitimate runtimes, including byte-identical final 0.2.0 output and complete member readback. The alternative modern compression environment produced the same 543 raw members but a different ZIP hash; do not use that output as an exact input. The public wrapper verifies input sizes/hashes, frozen recipe files, member manifest, previous V2b stream and final archive hash before accepting the result. It never fetches automatically, installs or overwrites; use a fresh output outside the checkout and sketchbook. End users need only the already supplied final ZIP.

## Historical provider profiles (reconstruction inputs or fallback)

- **Modern native-standard-library profile:** pristine upstream Eigen (zero upstream source overlays). Local focused Arduino compile/link checks have exercised the pristine provider on STM32 and ESP32 toolchains. This does not certify every module, board, storage or runtime behavior.
- **Stock AVR compatibility profile:** generated, explicit narrow compatibility overlays for the stock 16-bit-int, binary32-scalar toolchain; actual genuine Eigen fixed-size real numerical operations are retained. The current seven-overlay adapter passed focused Arduino Uno Core, wrapper and scalar-width compile/link checks plus two intended rejection controls. Earlier compatibility-profile fixed-size examples remain separately scoped evidence. This does not establish all Eigen algorithms, dynamic matrices, complex arithmetic, full C++ standard-library behavior, binary64 semantics or physical operation. Choose dimensions that fit actual target Flash, SRAM and stack, and validate the specific method.

The two historical separate provider variants intentionally share one library identity (`ControlLibrary Eigen`, adapter version `0.1.0`). They are reconstruction inputs or separate scoped fallback options, not additional dependencies to install alongside the current canonical package; the generated-patch AVR fallback is not the final provider. The fixed-size control API and the optional scalar portable supplement are separate from the desktop C++17/Eigen library. Native precision and method capability determine applicability, not the board family label alone. Desktop CMake, Eigen aliases and installed interfaces retain their existing behavior.

## Historical separate provider generator

The adapter, pinned upstream lock, licenses, and optional Python tool are included in the **source distribution**, not the desktop binary installation. From a source checkout, follow `arduino/eigen/README.md` and use `tools/generate_arduino_eigen.py`. The generator checks the exact 530 pinned upstream header/signature files and the selected profile, streams a source ZIP without changing upstream or installing a library, and never fetches automatically. It preserves all applicable upstream licenses and generated patch provenance.

A source ZIP or compile/link proof is not a hardware test. Actual compiler/dependency identities, resource usage and method known answers matter; no automatic device upload is performed. No public Arduino Library Manager release is implied by these source files.

## Experimental stock AVR raw-file-pristine

A separate source recipe, `arduino/eigen-avr-experimental/`, explores the user's preferred approach: preserve the **original Eigen source files byte-for-byte** instead of applying generated Eigen file patches. Its distinctly named Arduino library is `ControlLibrary Eigen AVR Experimental` (folder `ControlLibraryEigenAVRExperimental`, root include `<ControlLibraryEigenPristineAVR.h>`). This earlier provider-only recipe is an exact reconstruction input for the old AVR-only ZIP, with its separately scoped native evidence below. It is not the recommended separate installation when using the canonical package.

This is genuine pinned Eigen 3.4.1 (revision `28ded8800c26864e537852658428ab44c8399e87`), not a different matrix library. All 530 original Eigen header/signature files remain raw-file-pristine. **Unchanged bytes are not unchanged preprocessing semantics:** the experimental adapter deliberately supplies narrowly scoped external standard-library, assertion, BF16, sentinel, log2 and nested-evaluator compatibility behavior. It uses selected genuine Arduino_AVRSTL source headers from official commit `d8552dbb453f16153c7bece306bbc9982c273da5`, not the complete compiled Arduino_AVRSTL runtime. Relative original include hierarchy and selected forwarding headers are retained. The recipe does not patch upstream files, globally install another standard-library provider, or supply arbitrary missing C++ runtime implementations. Preserve all bundled Eigen and AVRSTL licenses and notices; this generated provider is not MIT-only.

The experimental target scope is the stock AVR-GCC 7.3 / avr-libc 2.0.0 ABI, with 16-bit native `int`, pointers, `size_t` and default Eigen `Index`; `float`, `double` and `long double` are binary32. Do not select this profile for hardware with a wider native floating ABI, assume C++17 desktop numerical behavior, or change Eigen's compile-time configuration in one translation unit. Use one Eigen provider per sketch and all its C++ files. The distinct entry point and explicit active ABI anchor complement, rather than replace, consistent configuration of every translation unit.

### Historical AVR-only 0.1.0 rollback package

The previous **ControlLibrary AVR Experimental** ZIP (`ControlLibraryAVRExperimental.zip`, SHA-256 `d74a36db098bf8d9dba5a2c10f42fe158c8cad9ac85e6f8895707d8ef9868766`) was installed byte-for-byte in a private Arduino CLI configuration and all 17 examples compiled and linked for stock Arduino Uno on Linux. It remains immutable as the separate rollback archive and exact source-reconstruction input; it is not an additional dependency of canonical 0.2.0. Follow the rollback steps above if needed. The earlier profile's entry is also `ControlLibrary.h` but the older ABI witness namespace differs, so do not mix the two packages. The historical compile matrix and provider-only checks below do not imply additional target runtime coverage.

### Historical AVR source-generation stages (inputs to the canonical recipe)

After the separate recipe is present in the source checkout, use Python 3.9 or newer and provide the exact pinned local source roots. The second root is the clean extraction of the exact official Arduino_AVRSTL source archive, not an installed replacement library or a Git working directory with extra metadata/build files. The generator verifies the entire 124-file official inventory, including files that are not copied into the package.

```powershell
python arduino/eigen-avr-experimental/generate.py --eigen-root "<verified Eigen include root>" --avrstl-root "<verified Arduino_AVRSTL source root>" --validate-only
python arduino/eigen-avr-experimental/generate.py --eigen-root "<verified Eigen include root>" --avrstl-root "<verified Arduino_AVRSTL source root>" --out "<fresh private path.zip>"
```

The separate provider generator verifies exact upstream source locks, produces only a source ZIP when requested, and does not download, compile, install or upload firmware. Validation-only reconstructs and checks the archive in memory without writing a ZIP. Keep generated packages and upstream dependency trees outside the project source and use an isolated Arduino sketchbook/library search path for later testing. Do not combine this ZIP with the `ControlLibrary Eigen` modern or stock-AVR fallback variant or a separate global AVRSTL compatibility provider. The recipe is source-distribution-only, not part of desktop binary installation.

For developer assembly of the single ControlLibrary ZIP, use the exact provider ZIP as input to the second source recipe `arduino/control-library-avr-experimental/`. This is a developer generation step, **not two IDE installations**:

```powershell
python arduino/control-library-avr-experimental/generate.py --provider-zip "<exact verified provider source.zip>" --validate-only
python arduino/control-library-avr-experimental/generate.py --provider-zip "<exact verified provider source.zip>" --out "<fresh ControlLibraryAVRExperimental.zip>"
```

The combined generator verifies the exact pinned provider ZIP size and SHA-256, as well as the ControlLibrary source overlay. Matching uncompressed member bytes alone does not guarantee matching compressed ZIP bytes across Python/zlib versions. Use the validated generation environment or the exact pinned provider archive; the generator refuses recompressed or substituted input. This produces the exact old AVR 0.1.0 source input; the canonical recipe also requires the exact historical modern-pristine provider. End users install only the final canonical ZIP.

The experimental provider entry point must be the first Eigen or C++ compatibility header in a provider-only sketch (Arduino.h may already be injected). Call the active ABI witness from each participating translation unit; a missing call is not a universal link-time guard for arbitrary user code. The recipe provides `FixedCoreLUSmoke`, `BoundedCoreSmoke` and `TwoTUProfile` examples, which passed the separate provider-only stock Uno compile/link checks described below.

```cpp
#include <ControlLibraryEigenPristineAVR.h>

void setup() {
    if (!control_library::arduino_pristine_external::profile_consistent()) return;
    Eigen::Matrix<float, 2, 2> A;
    A << 2.f, 3.f, 1.f, 4.f;
}
void loop() {}
```

This minimal snippet illustrates the provider-only interface; the actual compile/link evidence uses the supplied named smoke examples, not this exact snippet or a graphical IDE run. Keep assertions enabled and do not bypass requested profile or shape checks.

### Evidence and remaining gates

These are separate, bounded evidence levels; earlier bare AVR fixtures do not certify a later packaged adapter.

| Exact scope | Demonstrated status |
| --- | --- |
| `modern-pristine`, STM32 and ESP32 | Earlier focused native compile/link checks with unmodified Eigen headers. Not a complete runtime or module certification. |
| `avr-stock-fixed` compatibility profile | Existing seven-overlay adapter focused Uno compile/link and intended rejection controls. Separate from this experimental recipe. |
| Experimental external nested-v2b adapter, bare AVR compiler | Eleven actual syntax controls: three positive and eight intended negative; upstream width warnings remain. Syntax only, not a link or runtime result. |
| Earlier raw-file-pristine external AVR Core/PartialPivLU | Separate 2-by-2 and 4-by-4 simulator known-answer fixtures (6 and 24 returned scalar values) on earlier adapter generations. No final-package or hardware claim. |
| Earlier sentinel/log2 and bounded Core resize/Map fixtures | Separate simulator known answers and bounded allocator-instrumentation controls, not evidence that arbitrary Eigen operations allocate no heap. |
| Earlier fixed 2-by-2 LLT and LDLT bare AVR fixtures | Separate exact simulator known answers on an earlier source profile. Not a complete Cholesky-module or new package result. |
| Separate bare fixed QR targets | The earlier non-LTO link failed on unresolved allocation/static-initialization symbols. A later stock-profile LTO link exited successfully, but the image used 33,754 program bytes against the Uno application limit of 32,256 bytes (1,498 bytes over), with 51 bytes static SRAM. It therefore failed the Uno fit gate. No QR runtime or packaged-module success is established. |
| Earlier explicit two-translation-unit Index ABI experiment | Same-profile fixed-size known answers for stock Index16 and an optional Index32 experimental variant; deliberately mismatched links refused. The packaged profile remains stock Index16 and needs its own anchor/ownership proof. |
| New experimental source generator | Actual offline deterministic reconstruction and readback of a 628-member source ZIP in memory: 530 original Eigen files unchanged, 36 selected original AVRSTL headers, 34 external forwarding headers, complete 124-file AVRSTL source verification. The identical source ZIP was later generated privately and readback-verified. Not a native Arduino build or installed package. |
| Separate experimental Eigen-provider-only ZIP, stock Arduino Uno CLI | Three actual default compile/link cases, with scoped non-system dependency evidence: `FixedCoreLUSmoke` 4,334 bytes program storage / 40 bytes global SRAM; `BoundedCoreSmoke` 4,008 / 48; `TwoTUProfile` 1,094 / 24. Intended conflicting-profile compile rejected. No manual flags. The initial incomplete instrumented attempt is retained as separate evidence; the ordinary builds succeeded. Full system dependency/link-map provenance and package runtime remain separate gates. |
| Historical single-ZIP ControlLibrary AVR Experimental 0.1.0 | Exact 664-member source ZIP installed via official Arduino CLI in a private configuration, all 664 installed members byte-identical; 530 original Eigen files unchanged, 35 locked ControlLibrary overlay files, one `ControlLibrary.h`. All 17 stock Uno examples actually compiled and linked on Linux, without manual flags. Separate Windows graphical IDE, numerical runtime/stack and physical upload checks remain outstanding. |

### Historical 0.1.0 ZIP: measured stock Uno compile/link sizes

The following values come from the same exact installed ZIP, Arduino CLI 1.6.1 (Linux x86_64), AVR core 1.8.8, stock `arduino:avr:uno`. All 17 compile/link exits were zero. Program bytes and static SRAM bytes are compiler-reported storage, not numerical execution or worst-case stack measurements.

| Example | Program bytes | Static SRAM bytes |
| --- | ---: | ---: |
| `BoundedCoreSmoke` | 4,008 | 48 |
| `FixedCoreLUSmoke` | 4,334 | 40 |
| `FixedFiniteHorizonGramians` | 5,766 | 15 |
| `FixedKrylovRank` | 7,002 | 16 |
| `FixedLqrStep` | 20,520 | 30 |
| `FixedStateSpaceObserver` | 4,782 | 133 |
| `HeaterPid` | 5,732 | 285 |
| `HysteresisTemperature` | 3,952 | 246 |
| `IndependentFixedGramiansSmoke` | 7,468 | 120 |
| `IndependentFixedKrylovSmoke` | 17,892 | 172 |
| `IndependentFixedStateSpaceSmoke` | 5,110 | 197 |
| `PortableControlSmoke` | 3,058 | 23 |
| `PortableV2DoubleSmoke` | 4,644 | 20 |
| `PortableV2FloatSmoke` | 4,644 | 20 |
| `ScalarKalmanTinyCovarianceSmoke` | 10,324 | 180 |
| `ScalarSignalEstimation` | 7,556 | 114 |
| `TwoTUProfile` | 1,094 | 24 |

For these earlier separate AVR provider scopes, only small fixed-size real numerical use and the specifically bounded storage experiments have narrow evidence. The canonical compile matrix above is distinct and newer. General dynamic storage, complete standard-library runtime, arbitrary matrix widths, Sparse, Cholesky/QR/SVD/Eigenvalues, Half and complex arithmetic remain outside the packaged profile's verified scope. The original source compatibility issues not covered by the external adapters still require explicit testing or refusal. Learn the result of the exact target test before selecting a broader Eigen module.
