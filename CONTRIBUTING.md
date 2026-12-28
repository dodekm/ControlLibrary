# Contributing to ControlLibrary

Use the smallest interface that expresses the method's mathematical requirements. Start with a caller-side example when adding a public type. An extension should fit an existing plant, measurement, trajectory, or optimization contract when its coordinates and timing agree.

When proposing a numerical method, record the source and variant, problem dimensions, sign and unit conventions, applicability conditions, failure behavior, and relevant numerical scale. Include an independent check such as an analytical solution or a reproducible reference calculation. Add a public API test or example when the feature depends on sampling, state ownership, or data passed between modules. Prefer deterministic fixtures and explain tolerances near zero, rank decisions, and iteration limits.

Run the configure, build, and CTest commands in the [quickstart](README.md). For changes to public headers or packaging, also configure a separate consumer against a clean installation prefix. When changing a performance-sensitive path, state what changed and measure it with the same model, problem size, compiler, configuration, and acceptance threshold.

Keep method descriptions with the corresponding module documentation. Follow the [architecture](docs/architecture.md) conventions so new algorithms and examples can be understood independently.

Write public API documentation in English. Describe preconditions, dimensions, units, and ownership alongside the declaration. Explain what result fields mean when an algorithm terminates early and document which calls update stored state. Give public headers a Doxygen file comment and link them to the relevant module in `docs/reference/modules.dox`. Add reusable examples to `docs/reference/examples.dox` when they illustrate a distinct workflow.

Before submitting a public API change, rebuild the HTML reference. Doxygen warnings fail the documentation target, including missing public member, parameter, and return documentation. [Documentation build instructions](README.md#api-reference)
