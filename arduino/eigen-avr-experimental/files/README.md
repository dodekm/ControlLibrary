# Experimental AVR genuine Eigen, raw-file-pristine external adapter

Private source-only alternate Arduino IDE/CLI package candidate. Existing
ControlLibrary Eigen modern/V4 AVR fallback unchanged; distinct library name,
folder and root include. Select exactly one Eigen provider per sketch and all
its C++ translation units.

Eigen 3.4.1 release-line revision 28ded8800c26864e537852658428ab44c8399e87:
all 530 files locked and copied byte-for-byte, zero upstream file changes or
derived header patches. This does not mean untouched preprocessing or global
upstream semantics. The external adapter uses genuine AVRSTL headers, external
limits/math compatibility, private assertion macro and BF16 overloads, scoped
sentinel/log2/nested_eval redirects. Latest nested v2b has actual bare AVR
syntax evidence for Core and legal custom metadata; other width defects remain.

Exact tested native ABI: stock AVR-GCC 7.3 / avr-libc 2.0.0, binary32
float/double/long double, 16-bit native pointers, size_t, int and default
Eigen Index. Keep assertions enabled, no conflicting macro options. Other
native widths/configurations require their own measured proof. Modern
STM32/ESP32 Eigen provider separate and pristine.

Official AVRSTL header closure is genuine raw source, not a complete compiled
Arduino_AVRSTL C++ runtime. Relative quote-include hierarchy is preserved;
flat angle-include forwarding headers cover only exact native observed
dependencies. No AVRSTL implementation .cpp files, new/delete replacements,
or global separate Arduino_AVRSTL installation. Operations requiring an
unprovided standard-library runtime are not certified. Original Eigen license
texts, AVRSTL repository license and per-file original notices kept separate;
no MIT-only relicense or public distribution implied.

Fixed float small Core, fixed PartialPivLU, finite-max runtime-shape Matrix
resize and validated caller-owned Map have earlier bare AVR known-answer
evidence. This new Arduino package, external v2b runtime, macro gateway,
provider resolution and ABI link anchor require fresh native proof: prior
fixed 2x2/4x4 cost/BF16 and bounded nested-v1 runtime are different adapters.
Full Sparse, Cholesky/QR/SVD/Eigenvalues, Half/complex, unbounded dynamic
allocation, general width/numerics, hardware, performance, stack/heap not
certified.

## Local generation
Python 3.9+ standard library only, provide both exact local roots:

    python generate.py --eigen-root "<exact Eigen include root>" --avrstl-root "<exact official Arduino_AVRSTL source folder>" --validate-only
    python generate.py --eigen-root "<exact Eigen include root>" --avrstl-root "<exact official Arduino_AVRSTL source folder>" --out "<fresh private output.zip>"

The generator checks 530-file lock and all 124 AVRSTL provenance entries,
selected header closure, no upstream compiler TUs, deterministic ordering,
case-fold uniqueness, raw file identity and in-memory ZIP readback. No network,
compiler, installer, live-tree writes or source patch. Validate-only writes no
duplicate raw tree or ZIP. A fresh explicit output path is optional.

## Entry point

    #include <ControlLibraryEigenPristineAVR.h>
    void setup() {
      if (!control_library::arduino_pristine_external::profile_consistent()) return;
      Eigen::Matrix<float, 2, 2> A;
      A << 2.f, 3.f, 1.f, 4.f;
    }
    void loop() {}

Arduino.h may be injected before the sketch. This must be the first Eigen or
C++ compatibility header. It scopes and restores the established nine Arduino
macro names min/max/abs/round/F/B0/B1/A0/A1 while parsing, not globally in user
code. Avoid raw module includes before wrapper; later optional modules require
reviewed gateways. It rejects known profile conflicts and asserts exact
ABI/layout/private metadata. The typed active ABI anchor records default Index
type/width, fixture layout and generation; call it from every active TU using
this profile. It does not certify foreign or inactive TUs that skip the header:
inspect actual dependency traces and cross-TU link paths.

## Root-only native admission plan (not executed)

1. Stage freshly generated package in a short isolated library root, verify
   every source hash before native use. Arduino CLI installed arduino:avr core
   1.8.8 and AVR-GCC 7.3.0-atmel3.6.1-arduino7, exact Uno FQBN
   arduino:avr:uno; confirm actual versions/toolchain paths and dependencies.
   Keep root owned Windows Job and resource/commit/disk/CPU guard unchanged.
   No uploads, installation, physical devices or other native actions by this
   source generator.
2. First compile the three included sketches in separate short fresh
   build/cache paths, library resolution explicit. FixedCoreLUSmoke expected
   six binary32 values 13,1,9,-2,1,2. BoundedCoreSmoke expected
   4,8,13,17,1,3,2,4, status1 and invalid resize rollback. TwoTUProfile
   caller/producer both active ABI marker, expected 4,8. Require actual linker
   map and every TU -MD/include trace ownership; all real Eigen raw
   dependencies exactly match generated source tree lock, actual AVRSTL
   forwarding+raw origin, no V4/fallback/global stdlib contamination. Resolve
   CLI include order from actual evidence. Only own anchor source TU compiled;
   no raw Eigen/AVRSTL TUs. Real Arduino core allocator definitions separate;
   no heap inference just from link flags.
3. Isolated compile negatives: raw Eigen first / V4 mixed / another AVRSTL
   before root / nonmatching user Eigen Index / assertions disabled refuse.
   Custom legal nested v2b guard cases pass, eight exact raw-bound/type
   negatives refuse with intended diagnostics. Intentional mixed active
   two-TU ABI anchor generation/tag mismatch refuses link, same-profile pair
   passes. Check actual mangled ownership, verify non-LTO/native default LTO
   if building with either.
4. Actual AVR ELF/map/selected owners, Flash/SRAM size and branch scopes,
   separate exact result-marker simulator test required for runtime claim.
   Arduino startup/core ISR and allocator paths differ from bare AVR. Use
   audited offline host harness, no physical board. Exact known-answer bytes
   and status, no forbidden width/abort paths. No-allocation evidence needs
   positive real allocator entry trace and zero bounded-fixture hits under
   same target route, not merely absence of symbol, flags or wraps.
5. Higher-memory AVR boards (e.g. Mega2560) may receive individual compile,
   size/runtime after Uno, actual ABI and core guards. No arbitrary cap on
   method or matrix size; genuine finite-max shape obeys native Index/size_t/
   int product constraints; actual object metadata/padding/stack/expression
   storage matter. Cholesky and further modules require exact separate scope
   and macro restoration tests, not automatic availability.
