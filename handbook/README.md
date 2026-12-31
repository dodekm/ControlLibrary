# ControlLibrary Handbook

English, modular textbook treatments of selected ControlLibrary methods: mathematical derivation, stated numerical assumptions, actual API, reproducible examples and independently labelled analytical or observed results. This complements the [API reference](../docs/reference/index.md) and [method guides](../docs/roadmap.md).

| Chapter | Standalone source | Guide and example | Verification |
| --- | --- | --- | --- |
| Safeguarded scalar root finding | [LaTeX driver](chapters/scalar-root/standalone.tex), [chapter](chapters/scalar-root/body.tex) | [Method guide](../docs/scalar-root.md), [example and data](examples/scalar-root/README.md) | [Actual focused source and standalone PDF provenance](verification/scalar-root.json) |
| Covariance-based autoregressive prediction | [LaTeX driver](chapters/yule-walker/standalone.tex), [chapter](chapters/yule-walker/body.tex) | [Method guide](../docs/yule-walker.md), [example and analytical data](examples/yule-walker/README.md) | [Focused tutorial and standalone PDF provenance](verification/yule-walker.json) |
| Two-sided tabular Page CUSUM | [LaTeX driver](chapters/page-cusum/standalone.tex), [chapter](chapters/page-cusum/body.tex) | [Method guide](../docs/page-cusum.md), [exact inline example](examples/page-cusum/inline-example.cpp), [reference rows](chapters/page-cusum/analytical-reference.csv), [calibration rows](chapters/page-cusum/calibration-analytic-enumeration.csv) | [Focused tutorial and standalone PDF provenance](verification/page-cusum.json) |
| Embedded Arduino profiles | [LaTeX driver](chapters/arduino-embedded-profile/standalone.tex), [chapter](chapters/arduino-embedded-profile/body.tex) | [Arduino/Eigen guide](../docs/arduino-eigen-provider.md) | [51 compile/link results and standalone PDF provenance](verification/arduino-embedded-profile.json) |

The four exact standalone sources produced historical accepted PDFs: scalar root 11 pages (including its observed vector figure), Yule-Walker 10, Page CUSUM 8, and embedded profiles 6. Each passed strict final TeX/BibTeX checks, structural validation, clean 150 dpi all-page rendering and manual visual review. Only the reusable source inputs and compact provenance records are distributed; the accepted PDF binaries, per-page raster renders, build logs and caches are not copied. The scalar vector figure is an exact required source input, not a duplicate chapter PDF. Yule-Walker checked six cases with an observed success marker but emitted no numerical CSV; its 15 reference rows are analytical. Page CUSUM ran silently with one scenario and four explicit return-check groups and emitted no numerical trace. The embedded chapter records actual stock compile/link results for 51 examples/board combinations, not device execution.

The [machine-readable chapter registry](chapters.json) lists accepted source inputs and evidence status. The [unified master](handbook.tex) includes the same four bodies and exact chapter/shared bibliographies without duplicate chapters. The master is source-only, not a separately compiled or visually verified PDF yet. New chapters may be added independently with one body, one standalone driver, references, examples and provenance where needed.

## Build locally from the handbook root

Use an already installed LaTeX distribution with pdfLaTeX, BibTeX, Latin Modern and the packages listed in `shared/preamble.tex`. The desktop CMake build does not invoke LaTeX or download packages. For MiKTeX disable automatic package installation; do not enable shell escape. Use a fresh output directory outside this source tree.

From the `handbook` directory, a POSIX-style example:

```sh
mkdir -p ../handbook-output
pdflatex --no-shell-escape -halt-on-error -interaction=nonstopmode -recorder -jobname=scalar-root -output-directory=../handbook-output chapters/scalar-root/standalone.tex
(cd ../handbook-output && BIBINPUTS="../handbook:" bibtex scalar-root)
pdflatex --no-shell-escape -halt-on-error -interaction=nonstopmode -recorder -jobname=scalar-root -output-directory=../handbook-output chapters/scalar-root/standalone.tex
pdflatex --no-shell-escape -halt-on-error -interaction=nonstopmode -recorder -jobname=scalar-root -output-directory=../handbook-output chapters/scalar-root/standalone.tex
```

Adapt paths to the actual toolchain; for MiKTeX use its explicit include-directory and installer-disabled options. Repeat the final TeX pass only until cross-references converge. For the unified master use `handbook.tex` and a distinct job name/output directory. Check warnings, citations, labels, recorded input dependencies and every rendered page before accepting any newly generated PDF. Generated PDF chapters, raster page renders and cache files must remain outside the source tree.

The handbook is educational scientific documentation, not a physical-process guarantee. Verification is specific to the stated source, compiler, outputs and numerical method; an installed package or another target requires separate validation.
