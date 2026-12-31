# Scalar-root reproducible public-only example

An independently verified historical Windows GCC/UCRT focused run freshly compiled this tutorial translation unit and linked to a certified strict owner. It returned exit zero with 14 sampled callback records and four terminal cases. The observed data are `observed-trace.csv` and `observed-terminal.csv`. The analytical reference CSV/JSON are independent predictions, not program output. The accepted 11-page standalone chapter PDF provenance is in `../../verification/scalar-root.json`; the observed vector figure is retained once.

The included CMake project links `ControlLibrary::ControlLibrary`, but the installed-package route has not been separately validated. With ControlLibrary 0.2.0 and compatible Eigen installed, from this example directory configure a fresh external build:

```sh
cmake -S . -B /path/to/private/example-build -DCMAKE_PREFIX_PATH=/path/to/install -DCMAKE_BUILD_TYPE=Release
cmake --build /path/to/private/example-build --config Release
```

Run the resulting `handbook_scalar_root` executable under ordinary nontrapping nearest-even binary64 arithmetic in a fresh private output directory. Capture stdout as `trace.csv` and stderr as `terminal.csv`, and capture the actual exit code independently. Both streams are CSV. Expect affine/cosine success, same-sign infeasible, and adjacent tolerance not met. A version match alone does not establish exact source identity; record actual compiler, flags, source/archive/dependency hashes, link ownership and executable. Observed traces can differ when a different libm or toolchain rounds differently.

`plot_trace.py` requires Python, ReportLab and pypdf and an independently verified actual run receipt with exact evidence members. It never substitutes analytical data, and it does not install dependencies. Keep generated data, logs, executables and chapter PDFs outside the source tree. Historical accepted vector figure is supplied unchanged; identical PDF bytes across toolchains are not promised.

Receipt schema (records have relative paths within that directory, byte count and SHA-256):

```json
{
  "kind": "SCALAR_ROOT_HANDBOOK_ACTUAL_VERIFIED_RUN",
  "run_exit": 0,
  "independent_validation": "GREEN",
  "owner_cpp_sha256": "exact source hash",
  "public_header_sha256": "exact source hash",
  "example_cpp_sha256": "exact source hash",
  "actual_trace_csv": {"relative_path":"trace.csv","bytes":0,"sha256":"actual digest"},
  "actual_terminal_csv": {"relative_path":"terminal.csv","bytes":0,"sha256":"actual digest"},
  "native_command_log": {"relative_path":"commands.jsonl","bytes":0,"sha256":"actual digest"},
  "native_link_and_dependency_proof": {"relative_path":"ownership.json","bytes":0,"sha256":"actual digest"},
  "independent_run_proof": {"relative_path":"run-peer.json","bytes":0,"sha256":"actual digest"},
  "actual_executable": {"relative_path":"example.exe","bytes":0,"sha256":"actual digest"}
}
```

This is a schema illustration, **not an execution receipt**; zero lengths and placeholders do not satisfy the script. The independent verifier must establish actual process chronology, compiler/link identity, exact callback/result fields and all reference controls before writing a receipt. The plotter rechecks bytes and selected trace invariants; it is not itself proof of execution. A newly generated plot may be included in the chapter only after its receipt and visual peer are accepted.
