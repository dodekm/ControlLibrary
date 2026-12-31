# Arduino Eigen provider generator

ControlLibrary's Arduino Eigen provider uses genuine upstream Eigen 3.4.1 (revision `28ded8800c26864e537852658428ab44c8399e87`) and a small adapter. The upstream source is not vendored in this repository or modified in place. The adapter package version is separately `0.1.0`. This is not ArduinoEigen or replacement matrix algebra.

## Profiles

| Profile | Generated source |
| --- | --- |
| `modern-pristine` | Original Eigen headers, actual target standard library, zero compatibility overlays. |
| `avr-stock-fixed` | Original headers plus seven explicit, generated AVR compatibility overlays and a narrow stock-toolchain library bridge. Native binary32 real fixed-size usage; dynamic, complex, full desktop and other scalar ABIs are not implied. |

Use a single `ControlLibrary Eigen` provider variant per sketch. Version and upstream revision are pinned; a different Eigen provider must not be resolved silently. AVR compatibility is selected explicitly rather than inferred from the library name; modern mode uses original Eigen only. A successful compile/link does not establish physical runtime correctness, stack or heap sufficiency, or support for every Eigen module. The existing desktop CMake build does not use or fetch this generator.

## Source generation

Python 3.9 or newer, standard library only. Provide the exact pinned local Eigen include root (or set `CONTROLLIBRARY_EIGEN_ROOT`); the generator verifies all 530 files against `provider.lock.json`. For example, from the ControlLibrary source checkout:

```powershell
python tools/generate_arduino_eigen.py --profile modern-pristine --eigen-root "<verified Eigen include root>" --validate-only
python tools/generate_arduino_eigen.py --profile avr-stock-fixed --eigen-root "<verified Eigen include root>" --out "<new private path.zip>"
```

The output is a single-root Arduino source ZIP, not a global installation or firmware upload. The complete upstream license texts are included, along with exact source provenance and the AVR cumulative overlay where applicable. A readback-verified receipt records its identity. `--expected-lock-sha` can additionally pin the lock digest. `--validate-only --plan-sparse-layout` gives a read-only local overlay/junction plan: no duplicate raw source tree, no materialization or write-through. Use a short isolated build/cache path for Windows target experiments and verify exact compiler dependencies, MCU/FQBN, resource limits and runtime separately.

An exact local upstream revision archive is supported with `--upstream-archive`. Network fetch is deliberately opt-in only (`--fetch-official --download-cache <new private archive file>`); the official pinned GitLab archive is checked against every header and license SHA before writing a new cache, never extracted over an existing upstream tree. Missing or different bytes are refused, not substituted with another Eigen provider. No network request is performed by default.

Optional offline generator regression (requires the pinned installed include root, no compiler/network/install):

```powershell
python tools/test_generate_arduino_eigen.py --eigen-root "<verified Eigen include root>"
```

This tests exact in-memory archive member reconstruction and unsafe/mismatched member rejection, not a fetched archive or target runtime. The generated AVR overlay is reproducibly applied in memory; the original upstream files remain unchanged.

For user-facing target scope and the relationship to the ControlLibrary API, see [Arduino Eigen provider](../../docs/arduino-eigen-provider.md). Source-only package generation does not establish release status. A generated provider must be separately verified with actual Arduino toolchains before use.
