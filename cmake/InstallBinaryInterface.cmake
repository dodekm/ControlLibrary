# Shared by the real installation and the compiler-free packaging regression.
# Keep the binary header install aligned with source-distribution header types.
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h"
    PATTERN ".*" EXCLUDE PATTERN "AGENTS.md" EXCLUDE
    PATTERN "build" EXCLUDE PATTERN "_build" EXCLUDE PATTERN "cmake-build-*" EXCLUDE
    PATTERN "_CPack_Packages" EXCLUDE)

# Documentation has a deliberate allowlist; update it for new asset formats.
install(DIRECTORY docs/ DESTINATION ${CMAKE_INSTALL_DATADIR}/ControlLibrary/docs
    FILES_MATCHING PATTERN "*.md" PATTERN "*.dox" PATTERN "performance-method-inventory.csv"
    PATTERN ".*" EXCLUDE PATTERN "AGENTS.md" EXCLUDE
    PATTERN "build" EXCLUDE PATTERN "_build" EXCLUDE PATTERN "cmake-build-*" EXCLUDE
    PATTERN "_CPack_Packages" EXCLUDE)
